"""Multi-Strategy & Multi-Partition Simulation Runner for FedMedAI.

Executes a grid of federated learning experiments across multiple aggregation strategies,
data partition modes, and datasets.
"""

import argparse
import atexit
import ctypes
import datetime
import gc
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import psutil
except ImportError:
    psutil = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.medmnist_code import (
    SUPPORTED_DATASETS,
    SUPPORTED_IMAGE_SIZES,
    ensure_medmnist_mmap_cache,
    get_medmnist_datasets,
    parse_image_size,
)
from datasets.partition import (
    dirichlet_partition,
    ideal_iid_partition,
    pathological_partition,
    practical_partition,
    save_partition,
    visualize_partition,
    has_local_test,
    get_partition_path,
    get_partition_plot_path,
)
from monitoring.metrics import compute_convergence_round
from utils.path_utils import sanitize_run_name


# ──────────────────────────────────────────────────────────────────────────────
# Helper Functions: Network, Sockets, Logging & Resource Reclamation
# ──────────────────────────────────────────────────────────────────────────────

class DualLogger:
    """Tee logger that writes simultaneously to console stream and terminal.log file."""

    def __init__(self, filepath: Path, original_stream):
        self.filepath = Path(filepath)
        self.original_stream = original_stream
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.filepath, "a", encoding="utf-8", buffering=1)

    def write(self, message):
        try:
            self.original_stream.write(message)
            self.original_stream.flush()
        except Exception:
            pass
        try:
            self.file.write(message)
            self.file.flush()
        except Exception:
            pass

    def flush(self):
        try:
            self.original_stream.flush()
        except Exception:
            pass
        try:
            self.file.flush()
        except Exception:
            pass

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass


def reclaim_system_resources(
    server_proc: Optional[subprocess.Popen] = None,
    client_procs: Optional[List[subprocess.Popen]] = None,
) -> None:
    """Reclaim system RAM, GPU VRAM, POSIX shared memory, and reaped processes after a run.
    
    Cross-platform safe: operates cleanly on both Windows (PC) and Linux (Cloud VM / Jetson).
    """
    # 1. Ensure all child and client/server processes are terminated and reaped (preventing zombies)
    procs: List[subprocess.Popen] = []
    if server_proc is not None:
        procs.append(server_proc)
    if client_procs:
        procs.extend(client_procs)

    for p in procs:
        try:
            if psutil is not None:
                try:
                    parent = psutil.Process(p.pid)
                    for child in parent.children(recursive=True):
                        try:
                            child.kill()
                        except Exception:
                            pass
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if p.poll() is None:
                p.kill()
            p.wait(timeout=2)
        except Exception:
            pass

    # 2. Python garbage collection
    gc.collect()

    # 3. Host virtual memory / heap trimming
    if sys.platform.startswith("linux"):
        # Linux: instruct glibc to release free memory arenas back to the OS kernel
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass
        # Linux: clean orphaned PyTorch DataLoader shared memory segments in /dev/shm
        try:
            for shm_pattern in ("/dev/shm/torch_*", "/dev/shm/cuda_*"):
                for shm_path in glob.glob(shm_pattern):
                    try:
                        os.unlink(shm_path)
                    except OSError:
                        pass
        except Exception:
            pass
    elif sys.platform == "win32":
        # Windows PC: flush unreferenced working set pages back to standby pool
        try:
            ctypes.windll.kernel32.SetProcessWorkingSetSize(
                ctypes.windll.kernel32.GetCurrentProcess(), -1, -1
            )
        except Exception:
            pass

    # 4. Clean PyTorch CUDA memory and IPC caches if PyTorch has initialized CUDA
    if "torch" in sys.modules:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass


def get_free_port() -> int:
    """Find and return an available ephemeral TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(
    host: str,
    port: int,
    server_proc: Optional[subprocess.Popen] = None,
    timeout: float = 20.0,
) -> bool:
    """Poll server socket until it starts accepting TCP connections.
    
    If server_proc is provided, actively checks if the process has terminated
    early to fail fast rather than idling for the entire timeout duration.
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        if server_proc is not None and server_proc.poll() is not None:
            return False
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.3)
    return False


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load configuration dictionary from YAML file."""
    if not os.path.exists(config_path):
        print(f"[Warning] Config file not found at '{config_path}'. Using empty defaults.")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ──────────────────────────────────────────────────────────────────────────────
# Data Partition Validation & Auto-Generation
# ──────────────────────────────────────────────────────────────────────────────

def ensure_partition_exists(
    dataset_name: str,
    partition_mode: str,
    num_clients: int,
    seed: int = 42,
    partition_dir: str = "data/partitions",
    local_test: bool = False,
    img_size: int = 28,
) -> Path:
    """Ensure partition JSON exists for (dataset_name, partition_mode, num_clients).

    If missing or lacking local_test when local_test is requested, automatically generates the partition.
    """
    resolved_img_size = parse_image_size(img_size)
    part_dir = Path(partition_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    part_file = get_partition_path(
        dataset_name=dataset_name,
        partition_mode=partition_mode,
        seed=seed,
        num_clients=num_clients,
        local_test=local_test,
        save_dir=part_dir,
    )

    if part_file.exists():
        if not local_test or has_local_test(part_file):
            return part_file
        print(f"\n[Partition] Existing partition {part_file.name} lacks local test partition. Regenerating with local_test=True...")
    else:
        print(f"\n[Partition] Missing partition: {part_file.name}. Generating automatically (local_test={local_test}, img_size={resolved_img_size}x{resolved_img_size})...")

    train_dataset, _, test_dataset, _ = get_medmnist_datasets(
        dataset_name=dataset_name,
        download=True,
        img_size=resolved_img_size,
    )
    target_test_dataset = test_dataset if local_test else None
    
    if partition_mode == "ideal_iid":
        res = ideal_iid_partition(train_dataset, num_clients, seed=seed, test_dataset=target_test_dataset)
    elif partition_mode == "pathological":
        res = pathological_partition(train_dataset, num_clients, seed, test_dataset=target_test_dataset)
    elif partition_mode == "practical":
        res = practical_partition(train_dataset, num_clients, seed, test_dataset=target_test_dataset)
    elif partition_mode == "dirichlet":
        alpha = 0.3
        res = dirichlet_partition(train_dataset, num_clients, alpha, seed, test_dataset=target_test_dataset)
    elif partition_mode.startswith("dirichlet_"):
        alpha = float(partition_mode.split("_")[1])
        res = dirichlet_partition(train_dataset, num_clients, alpha, seed, test_dataset=target_test_dataset)
    else:
        raise ValueError(f"Unknown partition mode: {partition_mode}")

    if local_test:
        partition, test_partition = res
    else:
        partition = res
        test_partition = None

    # Validate integrity
    total_assigned = sum(len(indices) for indices in partition)
    assert total_assigned == len(train_dataset), "Partition train sample count mismatch!"
    all_indices = [idx for sublist in partition for idx in sublist]
    assert len(all_indices) == len(set(all_indices)), "Found duplicate sample indices across clients in train!"

    if local_test:
        total_test_assigned = sum(len(indices) for indices in test_partition)
        assert total_test_assigned == len(test_dataset), "Partition test sample count mismatch!"
        all_test_indices = [idx for sublist in test_partition for idx in sublist]
        assert len(all_test_indices) == len(set(all_test_indices)), "Found duplicate sample indices across clients in test!"

    # Save mapping and visualization
    saved_path = save_partition(
        partition,
        train_dataset,
        dataset_name,
        partition_mode,
        seed,
        num_clients,
        test_dataset=test_dataset if local_test else None,
        test_indices=test_partition if local_test else None,
        save_dir=str(part_dir),
        img_size=resolved_img_size,
    )
    plot_path = get_partition_plot_path(
        dataset_name=dataset_name,
        partition_mode=partition_mode,
        seed=seed,
        num_clients=num_clients,
        local_test=local_test,
        save_dir=part_dir,
    )
    try:
        visualize_partition(
            partition,
            train_dataset,
            dataset_name,
            partition_mode,
            num_clients,
            seed=seed,
            save_path=str(plot_path.resolve()),
            test_partition=test_partition if local_test else None,
            test_dataset=test_dataset if local_test else None,
        )
    except Exception as e:
        print(f"[Partition] Warning: Could not generate visualization plot: {e}")
    print(f"[Partition] Generated and verified: {saved_path} (plot: {plot_path})")

    return saved_path


# ──────────────────────────────────────────────────────────────────────────────
# Single FL Experiment Runner (Subprocess Architecture)
# ──────────────────────────────────────────────────────────────────────────────

def run_single_experiment(
    strategy: str,
    partition_mode: str,
    dataset_name: str,
    partition_path: Path,
    num_clients: int,
    rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    lr_mode: str,
    client_lr_patience: int,
    client_lr_factor: float,
    client_lr_min: float,
    lr_decay_steps: int,
    lr_decay_gamma: float,
    server_lr_min: float,
    proximal_mu: float,
    early_stop_patience: int,
    early_stop_metric: str,
    server_eval: bool,
    device_type: str,
    save_client_metrics: bool,
    timeout_per_run: int,
    run_dir: Path,
    config_path: str,
    num_workers: int = 0,
    client_cpu_threads: int = 0,
    python_exe: str = sys.executable,
    local_test: bool = False,
    model: str = "baseline_bn",
    seed: int = 42,
    optimizer: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    augment: bool = True,
    random_crop: bool = True,
    random_flip: bool = True,
    client_module: str = "experiments.simulation_client",
    fedsol_rho: float = 2.0,
    fedsol_target: str = "head",
    fedsol_loss_type: str = "kl",
    fedsol_temperature: float = 3.0,
    fedsol_adaptive: bool = False,
    switch_round: Optional[int] = None,
    fedswitch_weighting_mode: str = "bounded_sum",
    fedswitch_coverage: float = 0.9,
    fedswitch_epsilon: float = 1.0,
    fedswitch_c_bound: int = 50,
    clip_grad_norm: Optional[float] = None,
    fedsld_epsilon: float = 1e-6,
    fedsld_reduction: str = "mean",
    img_size: int = 28,
    server_eval_every: int = 1,
    server_eval_batch_size: int = 256,
    record_3d_metrics: bool = False,
) -> Dict[str, Any]:
    """Execute a single FL training run (1 Server + N Clients) as isolated subprocesses."""
    resolved_img_size = parse_image_size(img_size)
    run_dir.mkdir(parents=True, exist_ok=True)
    server_log_path = run_dir / "server.log"
    clients_dir = run_dir / "clients"
    clients_dir.mkdir(parents=True, exist_ok=True)

    port = get_free_port()
    host = "127.0.0.1"

    print(f"\n{'-'*65}")
    print(f"  Launching FL Server: {strategy.upper()} | Model: {model.upper()} | Optimizer: {optimizer.upper()} | Dataset: {dataset_name} ({resolved_img_size}x{resolved_img_size}) | Partition: {partition_mode} | Port: {port} | LocalTest: {local_test} | Seed: {seed}")
    print(f"  Artifact Directory : {run_dir}")
    print(f"{'-'*65}")

    # Pre-extract uncompressed .npy mmap cache once so parallel clients share OS page cache
    try:
        ensure_medmnist_mmap_cache(
            dataset_name=dataset_name,
            img_size=resolved_img_size,
            splits=("train", "test"),
            download=True,
        )
    except Exception as cache_exc:
        print(f"  [Warning] Could not pre-build MedMNIST mmap cache: {cache_exc}")

    # Build server command
    server_cmd = [
        python_exe, "-u", "-m", "server.server",
        "--config", str(config_path),
        "--strategy", strategy,
        "--dataset", dataset_name,
        "--img_size", str(resolved_img_size),
        "--partition_path", str(partition_path),
        "--model", model,
        "--optimizer", optimizer,
        "--momentum", str(momentum),
        "--weight_decay", str(weight_decay),
        "--seed", str(seed),
        "--rounds", str(rounds),
        "--min_clients", str(num_clients),
        "--local_epochs", str(local_epochs),
        "--learning_rate", str(learning_rate),
        "--lr_mode", lr_mode,
        "--client_lr_patience", str(client_lr_patience),
        "--client_lr_factor", str(client_lr_factor),
        "--client_lr_min", str(client_lr_min),
        "--lr_decay_steps", str(lr_decay_steps),
        "--lr_decay_gamma", str(lr_decay_gamma),
        "--server_lr_min", str(server_lr_min),
        "--proximal_mu", str(proximal_mu),
        "--fedsld_epsilon", str(fedsld_epsilon),
        "--fedsld_reduction", str(fedsld_reduction),
        "--fedsol_rho", str(fedsol_rho),
        "--fedsol_target", str(fedsol_target),
        "--fedsol_loss_type", str(fedsol_loss_type),
        "--fedsol_temperature", str(fedsol_temperature),
        "--fedswitch_weighting_mode", str(fedswitch_weighting_mode),
        "--fedswitch_coverage", str(fedswitch_coverage),
        "--fedswitch_epsilon", str(fedswitch_epsilon),
        "--fedswitch_c_bound", str(fedswitch_c_bound),
        "--early_stop_patience", str(early_stop_patience),
        "--early_stop_metric", early_stop_metric,
        "--host", host,
        "--port", str(port),
        "--save_dir", str(run_dir),
    ]
    if fedsol_adaptive:
        server_cmd.append("--fedsol_adaptive")
    else:
        server_cmd.append("--no-fedsol_adaptive")
    if switch_round is not None:
        server_cmd.extend(["--switch_round", str(switch_round)])
    if clip_grad_norm is not None and clip_grad_norm > 0:
        server_cmd.extend(["--clip_grad_norm", str(clip_grad_norm)])
    if server_eval:
        server_cmd.append("--server_eval")
    else:
        server_cmd.append("--no-server_eval")
    server_cmd.extend(["--server_eval_every", str(max(1, int(server_eval_every)))])
    server_cmd.extend(["--server_eval_batch_size", str(max(1, int(server_eval_batch_size)))])
    if local_test:
        server_cmd.append("--local_test")
    else:
        server_cmd.append("--no-local_test")
    if record_3d_metrics:
        server_cmd.append("--record_3d_metrics")

    server_log_file = open(server_log_path, "w", encoding="utf-8")
    
    lock_path = run_dir / ".gpu.lock"
    if lock_path.exists():
        try:
            lock_path.unlink()
        except Exception:
            pass

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["FEDMEDAI_SIMULATION_LOCK_PATH"] = str(lock_path.resolve())
    if client_cpu_threads > 0:
        env["OMP_NUM_THREADS"] = str(client_cpu_threads)
        env["MKL_NUM_THREADS"] = str(client_cpu_threads)
        env["OPENBLAS_NUM_THREADS"] = str(client_cpu_threads)
        env["VECLIB_MAXIMUM_THREADS"] = str(client_cpu_threads)
        env["NUMEXPR_NUM_THREADS"] = str(client_cpu_threads)

    server_proc = subprocess.Popen(
        server_cmd,
        cwd=str(PROJECT_ROOT),
        stdout=server_log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )

    client_procs = []
    client_log_files = []
    server_log_reader = None
    run_start_time = time.time()
    status = "failed"
    run_metrics: Dict[str, Any] = {}

    try:
        if not wait_for_server(host, port, server_proc=server_proc, timeout=180.0):
            server_log_file.flush()
            err_snippet = ""
            if server_log_path.exists():
                try:
                    with open(server_log_path, "r", encoding="utf-8", errors="ignore") as f:
                        lines = f.readlines()
                        err_snippet = "".join(lines[-35:]).strip()
                except Exception:
                    pass

            server_exit = server_proc.poll()
            if server_exit is not None:
                raise RuntimeError(
                    f"Server process terminated unexpectedly on startup (exit code {server_exit}).\n"
                    f"  {'='*55}\n"
                    f"  Tail of {server_log_path}:\n"
                    f"  {'='*55}\n"
                    f"{err_snippet or '  (no output recorded in server.log)'}\n"
                    f"  {'='*55}"
                )
            raise TimeoutError(
                f"Server on {host}:{port} did not start listening within timeout (PID {server_proc.pid} still running).\n"
                f"  {'='*55}\n"
                f"  Tail of {server_log_path}:\n"
                f"  {'='*55}\n"
                f"{err_snippet or '  (no output recorded in server.log)'}\n"
                f"  {'='*55}"
            )

        print(f"  [Server] Listening. Launching {num_clients} client workers (Module: {client_module})...")

        for cid in range(num_clients):
            c_dir = clients_dir / f"client_{cid}"
            c_dir.mkdir(parents=True, exist_ok=True)
            c_log_path = c_dir / "client.log"
            c_log_file = open(c_log_path, "w", encoding="utf-8")
            client_log_files.append(c_log_file)

            client_cmd = [
                python_exe, "-u", "-m", client_module,
                "--config", str(config_path),
                "--dataset", dataset_name,
                "--img_size", str(resolved_img_size),
                "--client_id", str(cid),
                "--server_address", f"{host}:{port}",
                "--partition_path", str(partition_path),
                "--partition_mode", partition_mode,
                "--num_clients", str(num_clients),
                "--local_epochs", str(local_epochs),
                "--learning_rate", str(learning_rate),
                "--lr_mode", lr_mode,
                "--lr_patience", str(client_lr_patience),
                "--lr_factor", str(client_lr_factor),
                "--lr_min", str(client_lr_min),
                "--batch_size", str(batch_size),
                "--num_workers", str(num_workers),
                "--device_type", device_type,
                "--strategy", strategy,
                "--client_dir", str(c_dir),
                "--model", model,
                "--optimizer", optimizer,
                "--momentum", str(momentum),
                "--weight_decay", str(weight_decay),
                "--seed", str(seed),
                "--fedsol_rho", str(fedsol_rho),
                "--fedsol_target", str(fedsol_target),
                "--fedsol_loss_type", str(fedsol_loss_type),
                "--fedsol_temperature", str(fedsol_temperature),
            ]
            if fedsol_adaptive:
                client_cmd.append("--fedsol_adaptive")
            else:
                client_cmd.append("--no-fedsol_adaptive")
            if clip_grad_norm is not None and clip_grad_norm > 0:
                client_cmd.extend(["--clip_grad_norm", str(clip_grad_norm)])
            if local_test:
                client_cmd.append("--local_test")
            else:
                client_cmd.append("--no-local_test")
            if augment:
                client_cmd.append("--augment")
            else:
                client_cmd.append("--no-augment")
            if random_crop:
                client_cmd.append("--random_crop")
            else:
                client_cmd.append("--no-random_crop")
            if random_flip:
                client_cmd.append("--random_flip")
            else:
                client_cmd.append("--no-random_flip")
            if not save_client_metrics:
                client_cmd.append("--no_save_metrics")
            client_cmd.append("--no-auto_resume")

            c_proc = subprocess.Popen(
                client_cmd,
                cwd=str(PROJECT_ROOT),
                stdout=c_log_file,
                stderr=subprocess.STDOUT,
                env=env,
            )
            client_procs.append(c_proc)

        loop_start = time.time()
        last_heartbeat = loop_start
        current_active_round = 0
        server_log_reader = None

        while True:
            # Dynamically attach reader to server.log to stream live round progress to console
            if server_log_reader is None and server_log_path.exists():
                try:
                    server_log_reader = open(server_log_path, "r", encoding="utf-8", errors="ignore")
                except Exception:
                    server_log_reader = None

            if server_log_reader is not None:
                try:
                    while True:
                        line = server_log_reader.readline()
                        if not line:
                            break
                        clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
                        clean_line = re.sub(r'^(INFO|WARNING|ERROR)\s*:\s*', '', clean_line).strip()
                        if not clean_line:
                            continue

                        if "[CLIENT_ROUND_METRICS]" in clean_line or "[CLIENT_FINAL_METRICS]" in clean_line:
                            print(clean_line, flush=True)
                            last_heartbeat = time.time()
                            continue

                        # Round header: [ROUND X]
                        m_rd = re.search(r'\[ROUND\s+(\d+)\]', clean_line, re.IGNORECASE)
                        if m_rd:
                            current_active_round = int(m_rd.group(1))
                            print(f"  [ROUND {current_active_round}]", flush=True)
                            last_heartbeat = time.time()
                            continue

                        # Distributed Evaluation progress (BMCTA / BTA)
                        if " Eval | MCTA:" in clean_line or " Eval |" in clean_line:
                            print(f"  [Progress] {clean_line}")
                            sys.stdout.flush()
                            last_heartbeat = time.time()
                            continue

                        # Centralized / Distributed evaluation progress
                        if (
                            "Global Evaluation" in clean_line
                            or "Distributed Client Evaluation" in clean_line
                            or "Macro Precision:" in clean_line
                            or ("Loss:" in clean_line and "Accuracy:" in clean_line)
                        ):
                            print(f"  [Progress] {clean_line}")
                            sys.stdout.flush()
                            last_heartbeat = time.time()
                            continue

                        # Fit round timing / reporting
                        if " | clients=" in clean_line and " failures=" in clean_line:
                            print(f"  [Fit] {clean_line}")
                            sys.stdout.flush()
                            last_heartbeat = time.time()
                            continue

                        # Early stopping or model checkpoint notices
                        if "[EarlyStop]" in clean_line or "[BestModel]" in clean_line:
                            print(f"  {clean_line}")
                            sys.stdout.flush()
                            last_heartbeat = time.time()
                            continue
                except Exception:
                    pass

            server_exit = server_proc.poll()
            if server_exit is not None:
                if server_exit == 0:
                    status = "completed"
                else:
                    status = f"server_error({server_exit})"
                break

            failed_clients = []
            for c_idx, cp in enumerate(client_procs):
                c_exit = cp.poll()
                if c_exit is not None and c_exit != 0:
                    failed_clients.append((c_idx, c_exit))

            if failed_clients:
                cid, err_code = failed_clients[0]
                status = f"client_error({err_code})"
                print(f"  [Error] Client {cid} exited with error code {err_code}!")
                server_proc.kill()
                for cp in client_procs:
                    cp.kill()
                break

            if timeout_per_run and timeout_per_run > 0 and (time.time() - loop_start > timeout_per_run):
                print(f"  [Timeout] Run exceeded timeout limit of {timeout_per_run}s.")
                server_proc.kill()
                for cp in client_procs:
                    cp.kill()
                status = "timeout"
                break

            # Heartbeat every 25 seconds if no log output occurred
            now = time.time()
            if now - last_heartbeat >= 25.0:
                elapsed_min = (now - loop_start) / 60.0
                rd_str = f"Round {current_active_round}/{rounds}" if current_active_round > 0 else "Initializing"
                print(f"  [Active] {rd_str} | Running on GPU ({num_clients} clients active) | Elapsed: {elapsed_min:.1f}m")
                sys.stdout.flush()
                last_heartbeat = now

            time.sleep(0.5)

        for c_proc in client_procs:
            try:
                c_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                c_proc.kill()

    except subprocess.TimeoutExpired:
        status = "timeout"
        server_proc.kill()
        for c_proc in client_procs:
            c_proc.kill()
    except KeyboardInterrupt:
        server_proc.kill()
        for c_proc in client_procs:
            c_proc.kill()
        raise
    except Exception as e:
        status = f"error: {type(e).__name__}"
        print(f"\n  [Run Error] {strategy.upper()} ({partition_mode}) failed:\n{e}\n")
        server_proc.kill()
        for c_proc in client_procs:
            c_proc.kill()
    finally:
        if server_log_reader is not None:
            try:
                server_log_reader.close()
            except Exception:
                pass
        try:
            server_log_file.close()
        except Exception:
            pass
        for f in client_log_files:
            try:
                f.close()
            except Exception:
                pass
        if lock_path.exists():
            try:
                lock_path.unlink()
            except Exception:
                pass
        # Complete cross-platform resource and memory reclamation (RAM, VRAM, shm, process reaping)
        reclaim_system_resources(server_proc=server_proc, client_procs=client_procs)

    total_wall_time = time.time() - run_start_time

    results_json_path = run_dir / "fl_results.json"
    if results_json_path.exists():
        try:
            with open(results_json_path, "r", encoding="utf-8") as f:
                fl_data = json.load(f)
            summary = fl_data.get("summary", {})
            metadata = fl_data.get("metadata", {})
            rounds_history = fl_data.get("rounds_history", [])

            def _opt_float(val: Any) -> Optional[float]:
                return float(val) if val is not None else None

            def _opt_int(val: Any) -> Optional[int]:
                return int(val) if val is not None else None

            bta_conv_round = _opt_int(summary.get("bta_conv_round"))
            if bta_conv_round is None and summary.get("bta") is not None and rounds_history:
                bta_conv_round = compute_convergence_round(
                    [(rh.get("round"), rh.get("wcta")) for rh in rounds_history]
                )
            bmcta_conv_round = _opt_int(summary.get("bmcta_conv_round"))
            if bmcta_conv_round is None and summary.get("bmcta") is not None and rounds_history:
                bmcta_conv_round = compute_convergence_round(
                    [(rh.get("round"), rh.get("mcta")) for rh in rounds_history]
                )
            global_conv_round = _opt_int(summary.get("global_conv_round"))
            if global_conv_round is None and summary.get("best_global_accuracy") is not None and rounds_history:
                global_conv_round = compute_convergence_round(
                    [(rh.get("round"), rh.get("eval_accuracy")) for rh in rounds_history]
                )

            run_metrics = {
                "strategy": strategy,
                "partition_mode": partition_mode,
                "dataset": dataset_name,
                "img_size": int(resolved_img_size),
                "model": model,
                "optimizer": optimizer,
                "momentum": momentum,
                "weight_decay": weight_decay,
                "seed": seed,
                "num_clients": num_clients,
                "rounds_requested": rounds,
                "rounds_completed": metadata.get("num_rounds_completed", len(rounds_history)),
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "lr_mode": lr_mode,
                "learning_rate": learning_rate,
                "local_test": bool(local_test),
                "bta": _opt_float(summary.get("bta")),
                "bta_round": _opt_int(summary.get("bta_round")),
                "bta_conv_round": bta_conv_round,
                "bta_loss": _opt_float(summary.get("bta_loss")),
                "bta_precision": _opt_float(summary.get("bta_precision")),
                "bta_recall": _opt_float(summary.get("bta_recall")),
                "bta_f1_score": _opt_float(summary.get("bta_f1_score")),
                "final_client_wcta": _opt_float(summary.get("final_client_wcta")),
                "final_client_wctl": _opt_float(summary.get("final_client_wctl")),
                "bmcta": _opt_float(summary.get("bmcta")),
                "bmcta_round": _opt_int(summary.get("bmcta_round")),
                "bmcta_conv_round": bmcta_conv_round,
                "bmcta_loss": _opt_float(summary.get("bmcta_loss")),
                "server_eval": bool(server_eval),
                "server_eval_every": int(metadata.get("server_eval_every", server_eval_every)),
                "best_global_accuracy": _opt_float(summary.get("best_global_accuracy")),
                "best_global_accuracy_round": _opt_int(summary.get("best_global_accuracy_round")),
                "global_conv_round": global_conv_round,
                "best_global_loss": _opt_float(summary.get("best_global_loss")),
                "final_global_accuracy": _opt_float(summary.get("final_global_accuracy")),
                "final_global_loss": _opt_float(summary.get("final_global_loss")),
                "best_global_precision": _opt_float(summary.get("best_global_precision")),
                "best_global_recall": _opt_float(summary.get("best_global_recall")),
                "best_global_f1_score": _opt_float(summary.get("best_global_f1_score")),
                "total_parameters": _opt_int(summary.get("total_parameters")),
                "weight_size_kb": _opt_float(summary.get("weight_payload_size_kb")),
                "checkpoint_file_size_kb": _opt_float(summary.get("checkpoint_file_size_kb")),
                "augment": augment,
                "random_crop": random_crop,
                "random_flip": random_flip,
                "total_time_seconds": float(summary.get("total_wall_clock_time_seconds", total_wall_time)),
                "avg_round_time_seconds": float(summary.get("avg_round_time_seconds", 0.0)),
                "early_stopped": bool(summary.get("early_stopped", False) or metadata.get("early_stopped", False)),
                "status": status,
                "run_dir": str(run_dir),
                "rounds_history": rounds_history,
            }

            def _fmt_cb(conv_v: Optional[int], best_v: Optional[int]) -> str:
                if best_v is None:
                    return "N/A"
                return f"Conv R{conv_v} / Best R{best_v}" if conv_v is not None else f"R{best_v}"

            parts_msg = []
            if run_metrics.get("bta") is not None:
                parts_msg.append(
                    f"BTA: {run_metrics['bta']*100:.2f}% ({_fmt_cb(run_metrics['bta_conv_round'], run_metrics['bta_round'])})"
                )
            if run_metrics.get("bmcta") is not None:
                parts_msg.append(
                    f"BMCTA: {run_metrics['bmcta']*100:.2f}% ({_fmt_cb(run_metrics['bmcta_conv_round'], run_metrics['bmcta_round'])})"
                )
            if run_metrics.get("best_global_accuracy") is not None:
                parts_msg.append(
                    f"Global: {run_metrics['best_global_accuracy']*100:.2f}% ({_fmt_cb(run_metrics['global_conv_round'], run_metrics['best_global_accuracy_round'])})"
                )
            parts_msg.append(f"Time: {run_metrics['total_time_seconds']:.1f}s")
            print(f"  [Success] Finished {strategy.upper()} ({partition_mode}): " + " | ".join(parts_msg))
            return run_metrics
        except Exception as e:
            pass

    # Fallback: Parse server.log if fl_results.json was not generated (e.g., timeout or interrupt)
    fallback_history = []
    server_log_path = run_dir / "server.log"
    if server_log_path.exists():
        try:
            with open(server_log_path, "r", encoding="utf-8", errors="ignore") as f:
                log_text = f.read()
            pattern = re.compile(r"fit progress:\s*\(\s*(\d+),\s*([0-9.]+),\s*\{'accuracy':\s*([0-9.]+)\},\s*([0-9.]+)\)")
            for match in pattern.finditer(log_text):
                r_num = int(match.group(1))
                r_loss = float(match.group(2))
                r_acc = float(match.group(3))
                r_time = float(match.group(4))
                fallback_history.append({
                    "round": r_num,
                    "eval_accuracy": r_acc,
                    "eval_loss": r_loss,
                    "train_accuracy_avg": 0.0,
                    "train_loss_avg": 0.0,
                    "round_time_seconds": 0.0,
                    "total_elapsed_seconds": r_time,
                })
        except Exception:
            pass

    best_acc = max((h["eval_accuracy"] for h in fallback_history), default=None)
    best_r = next((h["round"] for h in fallback_history if h["eval_accuracy"] == best_acc), None) if (fallback_history and best_acc is not None) else None
    final_acc = fallback_history[-1]["eval_accuracy"] if fallback_history else None
    final_loss = fallback_history[-1]["eval_loss"] if fallback_history else None
    best_loss = min((h["eval_loss"] for h in fallback_history), default=None)
    global_conv_fb = compute_convergence_round(
        [(h["round"], h["eval_accuracy"]) for h in fallback_history]
    ) if fallback_history else None

    run_metrics = {
        "strategy": strategy,
        "partition_mode": partition_mode,
        "dataset": dataset_name,
        "img_size": int(resolved_img_size),
        "model": model,
        "optimizer": optimizer,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "seed": seed,
        "num_clients": num_clients,
        "rounds_requested": rounds,
        "rounds_completed": len(fallback_history),
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "lr_mode": lr_mode,
        "learning_rate": learning_rate,
        "local_test": bool(local_test),
        "bta": None,
        "bta_round": None,
        "bta_conv_round": None,
        "bta_loss": None,
        "bta_precision": None,
        "bta_recall": None,
        "bta_f1_score": None,
        "final_client_wcta": None,
        "final_client_wctl": None,
        "bmcta": None,
        "bmcta_round": None,
        "bmcta_conv_round": None,
        "bmcta_loss": None,
        "server_eval": bool(server_eval),
        "server_eval_every": int(server_eval_every),
        "best_global_accuracy": best_acc,
        "best_global_accuracy_round": best_r,
        "global_conv_round": global_conv_fb,
        "best_global_loss": best_loss,
        "final_global_accuracy": final_acc,
        "final_global_loss": final_loss,
        "best_global_precision": None,
        "best_global_recall": None,
        "best_global_f1_score": None,
        "augment": augment,
        "random_crop": random_crop,
        "random_flip": random_flip,
        "total_time_seconds": total_wall_time,
        "avg_round_time_seconds": (total_wall_time / max(len(fallback_history), 1)) if fallback_history else 0.0,
        "early_stopped": False,
        "status": status,
        "run_dir": str(run_dir),
        "rounds_history": fallback_history,
    }
    if fallback_history and best_acc is not None:
        print(f"  [Partial Recovery] Recovered {len(fallback_history)} rounds from server.log: "
              f"Best Global Acc: {best_acc*100:.2f}% (R{best_r}) | Time: {total_wall_time:.1f}s")
    return run_metrics


# ──────────────────────────────────────────────────────────────────────────────
# Visualization & Comparison Artifact Generators
# ──────────────────────────────────────────────────────────────────────────────

STRATEGY_COLORS = {
    "fedavg": "#2563eb",
    "fedprox": "#16a34a",
    "fedbn": "#9333ea",
    "scaffold": "#dc2626",
    "fedbns": "#0891b2",
    "fedbn_scaffold": "#0891b2",
    "bn_scaffold": "#0891b2",
    "scaffold_fedbn": "#0891b2",
    "proposed": "#0891b2",
    "fedsld": "#d97706",
    "fed_sld": "#d97706",
    "fedsol": "#e11d48",
    "fed_sol": "#e11d48",
    "fedswitch": "#7c3aed",
    "fed_switch": "#7c3aed",
}

STRATEGY_MARKERS = {
    "fedavg": "o",
    "fedprox": "s",
    "fedbn": "D",
    "scaffold": "v",
    "fedbns": "P",
    "fedbn_scaffold": "P",
    "bn_scaffold": "P",
    "scaffold_fedbn": "P",
    "proposed": "P",
    "fedsld": "d",
    "fed_sld": "d",
    "fedsol": "^",
    "fed_sol": "^",
    "fedswitch": "X",
    "fed_switch": "X",
}


def plot_accuracy_curves(df_history: pd.DataFrame, dataset_name: str, partitions: List[str], output_path: Path):
    if df_history.empty:
        return

    num_parts = len(partitions)
    fig, axes = plt.subplots(1, num_parts, figsize=(5.5 * num_parts, 4.5), sharey=True, squeeze=False)
    axes = axes[0]

    for idx, part in enumerate(partitions):
        ax = axes[idx]
        sub_df = df_history[df_history["partition_mode"] == part]

        for strat, strat_group in sub_df.groupby("strategy"):
            strat_group = strat_group.sort_values("round")
            color = STRATEGY_COLORS.get(strat.lower(), "#64748b")
            marker = STRATEGY_MARKERS.get(strat.lower(), "o")
            if "eval_accuracy" in strat_group.columns and strat_group["eval_accuracy"].notna().any():
                acc_series = strat_group["eval_accuracy"]
            elif "wcta" in strat_group.columns and strat_group["wcta"].notna().any():
                acc_series = strat_group["wcta"]
            else:
                acc_series = strat_group.get("mcta")
            if acc_series is None or not acc_series.notna().any():
                continue
            acc_pct = acc_series * 100
            ax.plot(
                strat_group["round"], acc_pct, label=strat.upper(),
                color=color, marker=marker, markersize=4.5, linewidth=1.8, alpha=0.9,
            )

        ax.set_title(f"Partition = {part}", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Federated Round", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Global Test Accuracy (%)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle(f"Accuracy Convergence Across Strategies ({dataset_name.upper()})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(df_history: pd.DataFrame, dataset_name: str, partitions: List[str], output_path: Path):
    if df_history.empty:
        return

    num_parts = len(partitions)
    fig, axes = plt.subplots(1, num_parts, figsize=(5.5 * num_parts, 4.5), sharey=True, squeeze=False)
    axes = axes[0]

    for idx, part in enumerate(partitions):
        ax = axes[idx]
        sub_df = df_history[df_history["partition_mode"] == part]

        for strat, strat_group in sub_df.groupby("strategy"):
            strat_group = strat_group.sort_values("round")
            color = STRATEGY_COLORS.get(strat.lower(), "#64748b")
            marker = STRATEGY_MARKERS.get(strat.lower(), "o")
            if "eval_loss" in strat_group.columns and strat_group["eval_loss"].notna().any():
                loss_series = strat_group["eval_loss"]
            elif "wctl" in strat_group.columns and strat_group["wctl"].notna().any():
                loss_series = strat_group["wctl"]
            else:
                loss_series = strat_group.get("mctl")
            if loss_series is None or not loss_series.notna().any():
                continue
            ax.plot(
                strat_group["round"], loss_series, label=strat.upper(),
                color=color, marker=marker, markersize=4.5, linewidth=1.8, alpha=0.9,
            )

        ax.set_title(f"Partition = {part}", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Federated Round", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Global Test Loss", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle(f"Loss Convergence Across Strategies ({dataset_name.upper()})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_barchart(
    df_summary: pd.DataFrame,
    dataset_name: str,
    strategies: List[str],
    partitions: List[str],
    output_path: Path,
    metric_col: str = "bta",
    metric_label: str = "Client BTA",
):
    if df_summary.empty or metric_col not in df_summary.columns or not df_summary[metric_col].notna().any():
        return

    pivot_acc = df_summary.pivot(index="partition_mode", columns="strategy", values=metric_col) * 100
    existing_strats = [s for s in strategies if s in pivot_acc.columns]
    existing_parts = [p for p in partitions if p in pivot_acc.index]
    pivot_acc = pivot_acc.reindex(index=existing_parts, columns=existing_strats)
    if pivot_acc.dropna(how="all").empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(existing_parts))
    width = 0.8 / max(len(existing_strats), 1)

    for i, strat in enumerate(existing_strats):
        vals = pivot_acc[strat].values
        color = STRATEGY_COLORS.get(strat.lower(), "#64748b")
        rects = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=strat.upper(), color=color, alpha=0.9, edgecolor="black", linewidth=0.5)
        for rect in rects:
            h = rect.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_ylabel(f"{metric_label} (%)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Partition Mode", fontsize=10, fontweight="bold")
    ax.set_title(f"{metric_label} Comparison ({dataset_name.upper()})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}" for p in existing_parts], fontsize=9)
    max_val = np.nanmax(pivot_acc.values)
    ax.set_ylim(0, min(100, max(float(max_val) * 1.15 if np.isfinite(max_val) else 50.0, 50.0)))
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_barchart(df_summary: pd.DataFrame, dataset_name: str, strategies: List[str], partitions: List[str], output_path: Path):
    if df_summary.empty:
        return

    pivot_time = df_summary.pivot(index="partition_mode", columns="strategy", values="total_time_seconds")
    existing_strats = [s for s in strategies if s in pivot_time.columns]
    existing_parts = [p for p in partitions if p in pivot_time.index]
    pivot_time = pivot_time.reindex(index=existing_parts, columns=existing_strats)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(existing_parts))
    width = 0.8 / max(len(existing_strats), 1)

    for i, strat in enumerate(existing_strats):
        vals = pivot_time[strat].values
        color = STRATEGY_COLORS.get(strat.lower(), "#64748b")
        rects = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=strat.upper(), color=color, alpha=0.9, edgecolor="black", linewidth=0.5)
        for rect in rects:
            h = rect.get_height()
            if not np.isnan(h) and h > 0:
                ax.annotate(f"{h:.0f}s", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Total Wall-Clock Time (seconds)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Partition Mode", fontsize=10, fontweight="bold")
    ax.set_title(f"Runtime Comparison ({dataset_name.upper()})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}" for p in existing_parts], fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_heatmap(
    df_summary: pd.DataFrame,
    dataset_name: str,
    strategies: List[str],
    partitions: List[str],
    output_path: Path,
    metric_col: str = "bta",
    metric_label: str = "Client BTA",
):
    if df_summary.empty or metric_col not in df_summary.columns or not df_summary[metric_col].notna().any():
        return

    pivot_acc = df_summary.pivot(index="strategy", columns="partition_mode", values=metric_col) * 100
    existing_strats = [s for s in strategies if s in pivot_acc.index]
    existing_parts = [p for p in partitions if p in pivot_acc.columns]
    pivot_acc = pivot_acc.reindex(index=existing_strats, columns=existing_parts)
    if pivot_acc.dropna(how="all").empty:
        return

    fig, ax = plt.subplots(figsize=(6.5, max(4.0, len(existing_strats) * 0.8)))
    data = pivot_acc.values

    im = ax.imshow(data, cmap="YlGnBu", aspect="auto")

    for i in range(len(existing_strats)):
        for j in range(len(existing_parts)):
            val = data[i, j]
            if not np.isnan(val):
                text_color = "white" if val > (np.nanmax(data) + np.nanmin(data)) / 2 else "black"
                ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=text_color, fontweight="bold", fontsize=10)

    ax.set_xticks(np.arange(len(existing_parts)))
    ax.set_yticks(np.arange(len(existing_strats)))
    ax.set_xticklabels([f"{p}" for p in existing_parts], fontsize=10, fontweight="bold")
    ax.set_yticklabels([s.upper() for s in existing_strats], fontsize=10, fontweight="bold")
    ax.set_title(f"{metric_label} Heatmap ({dataset_name.upper()})", fontsize=11, fontweight="bold", pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{metric_label} (%)", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_markdown_report(
    df_summary: pd.DataFrame,
    strategies: List[str],
    datasets: List[str],
    partitions: List[str],
    sim_config: Dict[str, Any],
    output_path: Path,
):
    lines = [
        "# FedMedAI Simulation Benchmark Report",
        "",
        f"**Generated At:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        (f"**Run Name:** `{sim_config['name']}` | " if sim_config.get("name") else "") +
        f"**Model:** `{sim_config.get('model', 'baseline_bn')}` | "
        f"**Image Size:** `{sim_config.get('img_size', 28)}x{sim_config.get('img_size', 28)}` | "
        f"**Seed:** `{sim_config.get('seed', 42)}` | "
        f"**Rounds:** {sim_config.get('rounds')} | **Clients:** {sim_config.get('num_clients')} | "
        f"**Local Epochs:** {sim_config.get('local_epochs')} | **LR Mode:** `{sim_config.get('lr_mode')}` | "
        f"**Local Test:** `{'Enabled' if sim_config.get('local_test') else 'Disabled'}`  ",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
    ]

    if df_summary.empty or "dataset" not in df_summary.columns:
        lines.append("No completed simulation runs recorded.")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return

    def _fmt_conv_best_md(conv_v: Any, best_v: Any) -> str:
        has_b = pd.notna(best_v)
        has_c = pd.notna(conv_v)
        if has_c and has_b:
            return f"R{int(conv_v)} / R{int(best_v)}"
        if has_b:
            return f"R{int(best_v)}"
        return "N/A"

    def _fmt_prf_md(p_v: Any, r_v: Any, f_v: Any) -> str:
        if pd.notna(p_v) and pd.notna(r_v) and pd.notna(f_v):
            return f"{float(p_v):.4f} / {float(r_v):.4f} / {float(f_v):.4f}"
        return "N/A"

    for d in datasets:
        sub_d = df_summary[df_summary["dataset"] == d]
        if sub_d.empty:
            continue
        lines.append(f"### Dataset: **{d.upper()}**")
        for p in partitions:
            sub = sub_d[sub_d["partition_mode"] == p]
            if not sub.empty:
                summary_bits = []
                if "bta" in sub.columns and sub["bta"].notna().any():
                    best_bta_row = sub.loc[sub["bta"].idxmax()]
                    bta_rnd_str = _fmt_conv_best_md(best_bta_row.get("bta_conv_round"), best_bta_row.get("bta_round"))
                    summary_bits.append(
                        f"**Client BTA:** **{best_bta_row['strategy'].upper()}** = **{best_bta_row['bta']*100:.2f}%** ({bta_rnd_str})"
                    )
                if "best_global_accuracy" in sub.columns and sub["best_global_accuracy"].notna().any():
                    best_gl_row = sub.loc[sub["best_global_accuracy"].idxmax()]
                    gl_rnd_str = _fmt_conv_best_md(best_gl_row.get("global_conv_round"), best_gl_row.get("best_global_accuracy_round"))
                    summary_bits.append(
                        f"**Server Global:** **{best_gl_row['strategy'].upper()}** = **{best_gl_row['best_global_accuracy']*100:.2f}%** ({gl_rnd_str})"
                    )
                if summary_bits:
                    lines.append(f"- **Partition = {p}:** " + " | ".join(summary_bits))
        lines.append("")

    has_model = "model" in df_summary.columns
    has_params = "total_parameters" in df_summary.columns and df_summary["total_parameters"].notna().any()
    has_opt = "optimizer" in df_summary.columns
    has_aug = "augment" in df_summary.columns

    model_hdr = " Model |" if has_model else ""
    model_sep = " :---: |" if has_model else ""
    param_hdr = " Params | Weight |" if has_params else ""
    param_sep = " :---: | :---: |" if has_params else ""
    opt_hdr = " Opt |" if has_opt else ""
    opt_sep = " :---: |" if has_opt else ""
    aug_hdr = " Aug |" if has_aug else ""
    aug_sep = " :---: |" if has_aug else ""

    header = (
        f"| Dataset |{model_hdr}{param_hdr}{opt_hdr}{aug_hdr} Strategy | Partition | "
        f"BTA (%) | BTA Round (Conv/Best) | BTA P / R / F1 | BMCTA (%) | BMCTA Round (Conv/Best) | BTA Loss | "
        f"Global Acc (%) | Global Round (Conv/Best) | Global P / R / F1 | Global Loss | Total Time |"
    )
    sep = (
        f"| :--- |{model_sep}{param_sep}{opt_sep}{aug_sep} :--- | :--- | "
        f":---: | :---: | :---: | :---: | :---: | :---: | "
        f":---: | :---: | :---: | :---: | :---: |"
    )
    lines.extend([
        "---",
        "## 2. Full Simulation Results Matrix",
        "",
        header,
        sep,
    ])
    for _, row in df_summary.iterrows():
        model_col = f"`{row['model']}` | " if has_model else ""
        if has_params:
            p_cnt = f"{int(row['total_parameters']):,}" if pd.notna(row.get("total_parameters")) else "N/A"
            w_sz = f"{row['weight_size_kb']:.1f} KB" if pd.notna(row.get("weight_size_kb")) else "N/A"
            param_col = f"{p_cnt} | {w_sz} | "
        else:
            param_col = ""
        opt_col = f"`{row['optimizer']}` | " if has_opt else ""
        aug_col = f"{'Yes' if row.get('augment', True) else 'No'} | " if has_aug else ""

        bta_val = f"**{row['bta']*100:.2f}%**" if pd.notna(row.get("bta")) else "N/A"
        bta_rnd_col = _fmt_conv_best_md(row.get("bta_conv_round"), row.get("bta_round"))
        bta_prf_col = _fmt_prf_md(row.get("bta_precision"), row.get("bta_recall"), row.get("bta_f1_score"))
        bmcta_val = f"**{row['bmcta']*100:.2f}%**" if pd.notna(row.get("bmcta")) else "N/A"
        bmcta_rnd_col = _fmt_conv_best_md(row.get("bmcta_conv_round"), row.get("bmcta_round"))
        bta_loss_val = f"{row['bta_loss']:.4f}" if pd.notna(row.get("bta_loss")) else "N/A"

        g_acc_val = f"**{row['best_global_accuracy']*100:.2f}%**" if pd.notna(row.get("best_global_accuracy")) else "N/A"
        g_rnd_col = _fmt_conv_best_md(row.get("global_conv_round"), row.get("best_global_accuracy_round"))
        g_prf_col = _fmt_prf_md(row.get("best_global_precision"), row.get("best_global_recall"), row.get("best_global_f1_score"))
        g_loss_val = f"{row['best_global_loss']:.4f}" if pd.notna(row.get("best_global_loss")) else "N/A"

        lines.append(
            f"| **{row['dataset']}** | {model_col}{param_col}{opt_col}{aug_col}"
            f"**{row['strategy'].upper()}** | `{row['partition_mode']}` | "
            f"{bta_val} | {bta_rnd_col} | {bta_prf_col} | {bmcta_val} | {bmcta_rnd_col} | {bta_loss_val} | "
            f"{g_acc_val} | {g_rnd_col} | {g_prf_col} | {g_loss_val} | {row['total_time_seconds']:.1f}s |"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ──────────────────────────────────────────────────────────────────────────────
# Main Simulation Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FedMedAI Automated Multi-Strategy & Multi-Partition Simulation")
    parser.add_argument("--config", type=str, default="configs/simulation.yaml")
    parser.add_argument("--num_clients", type=int, default=None)
    parser.add_argument("--datasets", type=str, nargs="+", default=None, help="Datasets to benchmark (e.g. bloodmnist pathmnist organamnist)")
    parser.add_argument("--img_size", "--image_size", dest="img_size", type=int, choices=list(SUPPORTED_IMAGE_SIZES), default=None, help="MedMNIST image resolution (28, 64, 128, 224)")
    parser.add_argument("--partitions", type=str, nargs="+", default=None)
    parser.add_argument("--strategies", type=str, nargs="+", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", "--lr", type=float, default=None)
    parser.add_argument("--lr_mode", type=str, choices=["client_loss", "server_decay", "fixed"], default=None)
    parser.add_argument("--name", "-n", type=str, default=None, help="Designated simulation run name for output directory (default: timestamp)")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--timeout_per_run", type=int, default=None, help="Max run timeout in seconds (<=0 to disable)")
    parser.add_argument("--no_timeout", dest="no_timeout", action="store_true", help="Disable run timeout completely")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--client_cpu_threads", type=int, default=None)
    parser.add_argument("--server_eval", dest="server_eval", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--server_eval_every", type=int, default=None, help="Run server_eval every N rounds (final round always evaluated)")
    parser.add_argument("--server_eval_batch_size", type=int, default=None, help="Batch size for centralized server evaluation DataLoader")
    parser.add_argument("--local_test", dest="local_test", action=argparse.BooleanOptionalAction, default=None, help="Partition test set across clients and track BMCTA/BTA")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=[
            "baseline", "paper", "classic_cnn",
            "baseline_bn", "baselinecnn_bn", "classic_bn",
            "mobilenet_v3_small", "mobilenetv3_small",
        ],
        help="Model architecture ('baseline_bn', 'baseline', 'mobilenet_v3_small')",
    )
    parser.add_argument("--optimizer", type=str, default=None, choices=["adam", "sgd", "adamw"], help="Optimizer type ('adam', 'sgd', or 'adamw')")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum for SGD optimizer")
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay penalty")
    parser.add_argument("--seed", type=int, default=None, help="Global random seed")
    parser.add_argument("--augment", dest="augment", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable training data augmentation")
    parser.add_argument("--random_crop", dest="random_crop", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable random crop during training")
    parser.add_argument("--random_flip", dest="random_flip", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable random horizontal flip during training")
    parser.add_argument("--client_module", type=str, default=None, help="Python module to launch for clients (default: reads from config, fallback 'client.client')")
    parser.add_argument("--early_stop_patience", type=int, default=None, help="Patience rounds for early stopping (0 = disabled)")
    parser.add_argument("--early_stop_metric", type=str, choices=["accuracy", "loss"], default=None, help="Metric to monitor for early stopping")
    parser.add_argument("--lr_decay_steps", type=int, default=None, help="Communication rounds between step decays in server_decay mode")
    parser.add_argument("--lr_decay_gamma", type=float, default=None, help="Multiplicative decay factor in server_decay mode")
    parser.add_argument("--server_lr_min", "--lr_decay_min", type=float, default=None, help="Minimum learning rate floor for server_decay mode")
    parser.add_argument("--client_lr_patience", type=int, default=None, help="Local epochs without improvement before reducing client LR")
    parser.add_argument("--client_lr_factor", type=float, default=None, help="Factor for reducing client LR on plateau")
    parser.add_argument("--client_lr_min", type=float, default=None, help="Minimum client learning rate bound")
    parser.add_argument("--proximal_mu", type=float, default=None, help="Proximal coefficient for FedProx")
    parser.add_argument("--fedsol_rho", type=float, default=None, help="FedSOL perturbation radius rho")
    parser.add_argument("--fedsol_target", type=str, choices=["head", "all"], default=None, help="FedSOL perturbation target layers ('head' or 'all')")
    parser.add_argument("--fedsol_loss_type", type=str, choices=["kl", "l2"], default=None, help="FedSOL discrepancy loss ('kl' or 'l2')")
    parser.add_argument("--fedsol_temperature", type=float, default=None, help="FedSOL softmax temperature T")
    parser.add_argument("--fedsol_adaptive", dest="fedsol_adaptive", action=argparse.BooleanOptionalAction, default=None, help="FedSOL adaptive perturbation radius")
    parser.add_argument("--switch_round", type=int, default=None, help="FedSwitch switching round R*")
    parser.add_argument("--fedswitch_weighting_mode", type=str, choices=["bounded_sum", "stratified"], default=None, help="FedSwitch aggregation weighting mode")
    parser.add_argument("--fedswitch_coverage", type=float, default=None, help="FedSwitch target coverage probability rho")
    parser.add_argument("--fedswitch_epsilon", type=float, default=None, help="FedSwitch DP privacy budget epsilon")
    parser.add_argument("--fedswitch_c_bound", type=int, default=None, help="FedSwitch DP sensitivity clipping bound C")
    parser.add_argument("--clip_grad_norm", type=float, default=None, help="Max gradient L2 norm for clipping")
    parser.add_argument("--fedsld_epsilon", type=float, default=None, help="FedSLD smoothing epsilon")
    parser.add_argument("--fedsld_reduction", type=str, choices=["mean", "sum"], default=None, help="FedSLD loss reduction mode")
    parser.add_argument("--record_3d_metrics", dest="record_3d_metrics", action=argparse.BooleanOptionalAction, default=None, help="Record per-round 3D weight-direction & BN-state metrics")
    parser.add_argument("--run_ideal_iid", dest="run_ideal_iid", action=argparse.BooleanOptionalAction, default=None, help="Also run FedAvg on a balanced Stratified Ideal IID partition per dataset")
    parser.add_argument("--ideal_iid_seed", type=int, default=None, help="Seed for Stratified Ideal IID partition (default: 123)")

    args = parser.parse_args()
    cfg = load_yaml_config(args.config)

    num_clients = args.num_clients if args.num_clients is not None else cfg.get("num_clients", cfg.get("min_clients", 12))

    raw_datasets = args.datasets if args.datasets is not None else cfg.get("datasets", cfg.get("dataset", ["bloodmnist"]))
    if isinstance(raw_datasets, str):
        datasets = [raw_datasets]
    else:
        datasets = list(raw_datasets)

    raw_partitions = args.partitions if args.partitions is not None else cfg.get("partitions", cfg.get("partition", cfg.get("partition_mode", ["dirichlet_0.3", "pathological", "practical"])))
    if isinstance(raw_partitions, str):
        partitions = [raw_partitions]
    else:
        partitions = list(raw_partitions)

    raw_strategies = args.strategies if args.strategies is not None else cfg.get("strategies", cfg.get("strategy", ["fedavg", "fedprox", "fedbn", "scaffold"]))
    if isinstance(raw_strategies, str):
        strategies = [raw_strategies]
    else:
        strategies = list(raw_strategies)

    rounds = args.rounds if args.rounds is not None else cfg.get("rounds", cfg.get("fl_rounds", 80))
    local_epochs = args.local_epochs if args.local_epochs is not None else cfg.get("local_epochs", 5)
    batch_size = args.batch_size if args.batch_size is not None else cfg.get("batch_size", 256)
    num_workers = args.num_workers if args.num_workers is not None else cfg.get("num_workers", 0 if sys.platform == "win32" else 0)
    client_cpu_threads = args.client_cpu_threads if args.client_cpu_threads is not None else cfg.get("client_cpu_threads", 1)
    learning_rate = args.learning_rate if args.learning_rate is not None else cfg.get("learning_rate", cfg.get("lr", 0.01))
    lr_mode = args.lr_mode if args.lr_mode is not None else cfg.get("lr_mode", "fixed")
    client_module = args.client_module if args.client_module is not None else cfg.get("client_module", "client.client")
    client_lr_patience = args.client_lr_patience if args.client_lr_patience is not None else cfg.get("client_lr_patience", 2)
    client_lr_factor = args.client_lr_factor if args.client_lr_factor is not None else cfg.get("client_lr_factor", 0.5)
    client_lr_min = args.client_lr_min if args.client_lr_min is not None else cfg.get("client_lr_min", 1e-6)
    lr_decay_steps = args.lr_decay_steps if args.lr_decay_steps is not None else cfg.get("lr_decay_steps", 3)
    lr_decay_gamma = args.lr_decay_gamma if args.lr_decay_gamma is not None else cfg.get("lr_decay_gamma", 0.5)
    server_lr_min = args.server_lr_min if args.server_lr_min is not None else cfg.get("server_lr_min", cfg.get("lr_decay_min", 1e-5))
    proximal_mu = args.proximal_mu if args.proximal_mu is not None else cfg.get("proximal_mu", 0.01)
    fedsol_rho = args.fedsol_rho if args.fedsol_rho is not None else cfg.get("fedsol_rho", 2.0)
    fedsol_target = args.fedsol_target if args.fedsol_target is not None else cfg.get("fedsol_target", "head")
    fedsol_loss_type = args.fedsol_loss_type if args.fedsol_loss_type is not None else cfg.get("fedsol_loss_type", "kl")
    fedsol_temperature = args.fedsol_temperature if args.fedsol_temperature is not None else cfg.get("fedsol_temperature", 3.0)
    fedsol_adaptive = args.fedsol_adaptive if args.fedsol_adaptive is not None else cfg.get("fedsol_adaptive", False)
    switch_round = args.switch_round if args.switch_round is not None else cfg.get("switch_round", None)
    fedswitch_weighting_mode = args.fedswitch_weighting_mode if args.fedswitch_weighting_mode is not None else cfg.get("fedswitch_weighting_mode", "bounded_sum")
    fedswitch_coverage = args.fedswitch_coverage if args.fedswitch_coverage is not None else cfg.get("fedswitch_coverage", 0.9)
    fedswitch_epsilon = args.fedswitch_epsilon if args.fedswitch_epsilon is not None else cfg.get("fedswitch_epsilon", 1.0)
    fedswitch_c_bound = args.fedswitch_c_bound if args.fedswitch_c_bound is not None else cfg.get("fedswitch_c_bound", 50)
    clip_grad_norm = args.clip_grad_norm if args.clip_grad_norm is not None else cfg.get("clip_grad_norm", None)
    fedsld_epsilon = args.fedsld_epsilon if args.fedsld_epsilon is not None else cfg.get("fedsld_epsilon", 1e-6)
    fedsld_reduction = args.fedsld_reduction if args.fedsld_reduction is not None else cfg.get("fedsld_reduction", "mean")
    record_3d_metrics = args.record_3d_metrics if args.record_3d_metrics is not None else cfg.get("record_3d_metrics", False)
    run_ideal_iid = args.run_ideal_iid if args.run_ideal_iid is not None else cfg.get("run_ideal_iid", False)
    ideal_iid_seed = args.ideal_iid_seed if args.ideal_iid_seed is not None else cfg.get("ideal_iid_seed", 123)
    early_stop_patience = args.early_stop_patience if args.early_stop_patience is not None else cfg.get("early_stop_patience", 0)
    early_stop_metric = args.early_stop_metric if args.early_stop_metric is not None else cfg.get("early_stop_metric", "accuracy")
    server_eval = args.server_eval if args.server_eval is not None else cfg.get("server_eval", True)
    server_eval_every = max(
        1,
        int(args.server_eval_every if args.server_eval_every is not None else cfg.get("server_eval_every", 1)),
    )
    server_eval_batch_size = max(
        1,
        int(args.server_eval_batch_size if args.server_eval_batch_size is not None else cfg.get("server_eval_batch_size", 256)),
    )
    local_test = args.local_test if args.local_test is not None else cfg.get("local_test", False)
    device_type = cfg.get("device_type", "pc")
    save_client_metrics = cfg.get("save_client_metrics", True)
    model = args.model if args.model is not None else cfg.get("model", "baseline_bn")
    optimizer = args.optimizer if args.optimizer is not None else cfg.get("optimizer", "sgd")
    momentum = args.momentum if args.momentum is not None else cfg.get("momentum", 0.9)
    weight_decay = args.weight_decay if args.weight_decay is not None else cfg.get("weight_decay", 1e-4)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    augment = args.augment if args.augment is not None else cfg.get("augment", True)
    random_crop = args.random_crop if args.random_crop is not None else cfg.get("random_crop", True)
    random_flip = args.random_flip if args.random_flip is not None else cfg.get("random_flip", True)

    if getattr(args, "no_timeout", False):
        timeout_per_run = 0
    elif args.timeout_per_run is not None:
        timeout_per_run = args.timeout_per_run
    else:
        timeout_per_run = cfg.get("timeout_per_run", 0)
    if timeout_per_run is None or timeout_per_run <= 0:
        timeout_per_run = 0
    datasets = [d.lower().strip() for d in datasets]
    for ds_item in datasets:
        if ds_item not in SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset '{ds_item}'. Supported datasets: {SUPPORTED_DATASETS}")
    img_size = parse_image_size(
        args.img_size if args.img_size is not None else cfg.get("img_size", cfg.get("image_size", 28))
    )
    partitions = ["dirichlet_0.3" if p.lower().strip() == "dirichlet" else p.lower().strip() for p in partitions]
    strategies = [s.lower().strip() for s in strategies]

    raw_name = args.name or cfg.get("name")
    run_name = sanitize_run_name(raw_name) if raw_name else None
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.output_dir:
        base_parent = Path(args.output_dir)
        base_output_dir = base_parent / run_name if run_name else base_parent
    elif run_name:
        base_output_dir = Path(cfg.get("output_dir", "results/simulation")) / run_name
    else:
        base_output_dir = Path(cfg.get("output_dir", "results/simulation")) / timestamp_str
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize live terminal.log mirroring so SSH/headless progress is always preserved
    terminal_log_path = base_output_dir / "terminal.log"
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    dual_stdout = DualLogger(terminal_log_path, orig_stdout)
    dual_stderr = DualLogger(terminal_log_path, orig_stderr)
    sys.stdout = dual_stdout
    sys.stderr = dual_stderr

    def _close_dual_loggers():
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        dual_stdout.close()
        dual_stderr.close()

    atexit.register(_close_dual_loggers)

    timeout_desc = f"{timeout_per_run}s" if timeout_per_run > 0 else "Disabled (Infinite)"
    print(f"\n{'='*70}")
    print(f"  FedMedAI Automated Simulation Benchmark")
    print(f"{'='*70}")
    print(f"  Run Name         : {run_name or timestamp_str}")
    print(f"  Output Directory : {base_output_dir}")
    print(f"  Terminal Log     : {terminal_log_path}")
    print(f"  Model            : {model.upper()}")
    print(f"  Optimizer        : {optimizer.upper()}" + (f" (momentum={momentum})" if optimizer == "sgd" else ""))
    print(f"  Augmentation     : {'Enabled' if augment else 'Disabled'} (crop={random_crop}, flip={random_flip})")
    print(f"  Seed             : {seed}")
    print(f"  Clients          : {num_clients}")
    print(f"  Rounds per Run   : {rounds}")
    print(f"  Local Epochs     : {local_epochs}")
    print(f"  Local Test Eval  : {'Enabled (BMCTA/BTA tracking)' if local_test else 'Disabled (Global Test)'}")
    if server_eval:
        every_part = f"every {server_eval_every} rounds, " if server_eval_every > 1 else ""
        print(f"  Server Eval      : Enabled ({every_part}batch_size={server_eval_batch_size})")
    else:
        print("  Server Eval      : Disabled")
    print(f"  Client Module    : {client_module} ({'Parallel Execution' if client_module == 'client.client' else 'Sequential GPU Lock'})")
    print(f"  Timeout per Run  : {timeout_desc}")
    print(f"  Datasets         : {datasets}")
    print(f"  Image Size       : {img_size}x{img_size}")
    print(f"  Partitions       : {partitions}" + (" (+ ideal_iid FedAvg baseline)" if run_ideal_iid else ""))
    print(f"  Strategies       : {strategies}")
    print(f"  3D Metrics Rec   : {'Enabled' if record_3d_metrics else 'Disabled'}")
    total_runs = len(datasets) * (len(partitions) * len(strategies) + (1 if run_ideal_iid else 0))
    print(f"  Total Runs Grid  : {total_runs} combinations")
    print(f"{'='*70}\n")

    print("Verifying data partition files for all dataset and partition combinations...")
    partition_map: Dict[Tuple[str, str], Path] = {}
    for d in datasets:
        for p in partitions:
            p_path = ensure_partition_exists(
                dataset_name=d,
                partition_mode=p,
                num_clients=num_clients,
                seed=seed,
                local_test=local_test,
                img_size=img_size,
            )
            partition_map[(d, p)] = p_path
        if run_ideal_iid:
            ideal_p_path = ensure_partition_exists(
                dataset_name=d,
                partition_mode="ideal_iid",
                num_clients=num_clients,
                seed=ideal_iid_seed,
                local_test=local_test,
                img_size=img_size,
            )
            partition_map[(d, "ideal_iid")] = ideal_p_path

    results_list: List[Dict[str, Any]] = []
    failed_results: List[Dict[str, Any]] = []
    rounds_history_list: List[Dict[str, Any]] = []
    current_run_idx = 0
    sim_start_time = time.time()

    for d in datasets:
        run_specs: List[Tuple[str, str]] = [(p, s) for p in partitions for s in strategies]
        if run_ideal_iid:
            run_specs.append(("ideal_iid", "fedavg"))
        for p, s in run_specs:
            partition_file = partition_map[(d, p)]
            current_run_idx += 1
            run_output_dir = base_output_dir / d / p / s

            print(f"\n>>> [Simulation Matrix {current_run_idx}/{total_runs}] Starting: Dataset={d} | Partition={p} | Strategy={s.upper()}")

            metrics = run_single_experiment(
                strategy=s,
                partition_mode=p,
                dataset_name=d,
                partition_path=partition_file,
                num_clients=num_clients,
                rounds=rounds,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                lr_mode=lr_mode,
                client_lr_patience=client_lr_patience,
                client_lr_factor=client_lr_factor,
                client_lr_min=client_lr_min,
                lr_decay_steps=lr_decay_steps,
                lr_decay_gamma=lr_decay_gamma,
                server_lr_min=server_lr_min,
                proximal_mu=proximal_mu,
                fedsol_rho=fedsol_rho,
                fedsol_target=fedsol_target,
                fedsol_loss_type=fedsol_loss_type,
                fedsol_temperature=fedsol_temperature,
                fedsol_adaptive=fedsol_adaptive,
                switch_round=switch_round,
                fedswitch_weighting_mode=fedswitch_weighting_mode,
                fedswitch_coverage=fedswitch_coverage,
                fedswitch_epsilon=fedswitch_epsilon,
                fedswitch_c_bound=fedswitch_c_bound,
                clip_grad_norm=clip_grad_norm,
                fedsld_epsilon=fedsld_epsilon,
                fedsld_reduction=fedsld_reduction,
                early_stop_patience=early_stop_patience,
                early_stop_metric=early_stop_metric,
                server_eval=server_eval,
                server_eval_every=server_eval_every,
                server_eval_batch_size=server_eval_batch_size,
                local_test=local_test,
                model=model,
                seed=seed,
                optimizer=optimizer,
                momentum=momentum,
                weight_decay=weight_decay,
                augment=augment,
                random_crop=random_crop,
                random_flip=random_flip,
                device_type=device_type,
                save_client_metrics=save_client_metrics,
                timeout_per_run=timeout_per_run,
                run_dir=run_output_dir,
                config_path=args.config,
                num_workers=num_workers,
                client_cpu_threads=client_cpu_threads,
                client_module=client_module,
                img_size=img_size,
                record_3d_metrics=record_3d_metrics,
            )

            summary_row = {k: v for k, v in metrics.items() if k != "rounds_history"}
            run_completed = (metrics.get("status") == "completed"
                             and int(metrics.get("rounds_completed") or 0) > 0)
            if run_completed:
                results_list.append(summary_row)
            else:
                failed_results.append(summary_row)
                print(f"  [Failed] {d}/{p}/{s}: {metrics.get('status')} "
                      f"({metrics.get('rounds_completed', 0)} partial rounds)")

            completed_history = metrics.get("rounds_history", []) if run_completed else []
            for rh in completed_history:
                rounds_history_list.append({
                    "dataset": d,
                    "partition_mode": p,
                    "strategy": s,
                    "round": rh.get("round", 0),
                    "eval_accuracy": rh.get("eval_accuracy"),
                    "eval_loss": rh.get("eval_loss"),
                    "wcta": rh.get("wcta"),
                    "wctl": rh.get("wctl"),
                    "mcta": rh.get("mcta"),
                    "mctl": rh.get("mctl"),
                    "bmcta": rh.get("bmcta"),
                    "bta": rh.get("bta"),
                    "train_accuracy_avg": rh.get("train_accuracy_avg", 0.0),
                    "train_loss_avg": rh.get("train_loss_avg", 0.0),
                    "round_time_seconds": rh.get("round_time_seconds", 0.0),
                    "total_elapsed_seconds": rh.get("total_elapsed_seconds", 0.0),
                })

            df_summary_temp = pd.DataFrame(results_list)
            df_summary_temp.to_csv(base_output_dir / "simulation_summary.csv", index=False)

            # Inter-run settle delay: allows TCP sockets in TIME_WAIT to clear and GPU memory to settle
            time.sleep(1.0)

    total_sim_time = time.time() - sim_start_time

    df_summary = pd.DataFrame(results_list)
    df_history = pd.DataFrame(rounds_history_list)

    summary_csv_path = base_output_dir / "simulation_summary.csv"
    history_csv_path = base_output_dir / "simulation_rounds_history.csv"
    df_summary.to_csv(summary_csv_path, index=False)
    df_history.to_csv(history_csv_path, index=False)

    print("\nGenerating multi-strategy comparison plots grouped by dataset...")
    if not df_history.empty and "dataset" in df_history.columns:
        for d in datasets:
            d_hist = df_history[df_history["dataset"] == d]
            d_summ = df_summary[df_summary["dataset"] == d] if (not df_summary.empty and "dataset" in df_summary.columns) else pd.DataFrame()
            if not d_hist.empty:
                plot_accuracy_curves(d_hist, d, partitions, base_output_dir / f"{d}_compare_accuracy_curves.png")
                plot_loss_curves(d_hist, d, partitions, base_output_dir / f"{d}_compare_loss_curves.png")
            if not d_summ.empty:
                has_bta_col = "bta" in d_summ.columns and d_summ["bta"].notna().any()
                has_gl_col = "best_global_accuracy" in d_summ.columns and d_summ["best_global_accuracy"].notna().any()
                if has_bta_col:
                    plot_accuracy_barchart(d_summ, d, strategies, partitions, base_output_dir / f"{d}_compare_accuracy_barchart.png", metric_col="bta", metric_label="Client BTA")
                    plot_accuracy_heatmap(d_summ, d, strategies, partitions, base_output_dir / f"{d}_compare_accuracy_heatmap.png", metric_col="bta", metric_label="Client BTA")
                if has_gl_col:
                    bar_name = f"{d}_compare_global_accuracy_barchart.png" if has_bta_col else f"{d}_compare_accuracy_barchart.png"
                    hm_name = f"{d}_compare_global_accuracy_heatmap.png" if has_bta_col else f"{d}_compare_accuracy_heatmap.png"
                    plot_accuracy_barchart(d_summ, d, strategies, partitions, base_output_dir / bar_name, metric_col="best_global_accuracy", metric_label="Server Global Accuracy")
                    plot_accuracy_heatmap(d_summ, d, strategies, partitions, base_output_dir / hm_name, metric_col="best_global_accuracy", metric_label="Server Global Accuracy")
                plot_runtime_barchart(d_summ, d, strategies, partitions, base_output_dir / f"{d}_compare_runtime_barchart.png")
    else:
        print("  [Notice] No rounds history available to plot (runs may have timed out or failed before completing).")

    sim_meta = {
        "run_name": run_name or timestamp_str,
        "timestamp": timestamp_str,
        "config": cfg,
        "total_wall_clock_time_seconds": total_sim_time,
        "total_runs": total_runs,
        "completed_runs": len(results_list),
        "failed_runs": len(failed_results),
        "failures": failed_results,
        "results": results_list,
    }
    with open(base_output_dir / "simulation_results.json", "w", encoding="utf-8") as f:
        json.dump(sim_meta, f, indent=4)

    report_path = base_output_dir / "simulation_report.md"
    generate_markdown_report(
        df_summary=df_summary,
        strategies=strategies,
        datasets=datasets,
        partitions=partitions,
        sim_config={
            "name": run_name,
            "model": model,
            "img_size": int(img_size),
            "seed": seed,
            "rounds": rounds,
            "num_clients": num_clients,
            "local_epochs": local_epochs,
            "lr_mode": lr_mode,
            "local_test": local_test,
        },
        output_path=report_path,
    )
    if failed_results:
        with open(report_path, "a", encoding="utf-8") as report:
            report.write("\n## Failed runs (excluded from plots and scores)\n\n")
            for failed in failed_results:
                report.write(f"- `{failed['dataset']}/{failed['partition_mode']}/"
                             f"{failed['strategy']}`: `{failed['status']}`; "
                             f"partial rounds: {failed.get('rounds_completed', 0)}\n")

    print(f"\n{'='*75}")
    print(f"  FedMedAI Simulation Finished: {len(results_list)} completed, "
          f"{len(failed_results)} failed. Total Wall-Clock Time: {total_sim_time/60:.1f} minutes")
    print(f"{'='*75}")
    print(f"  Artifacts Saved in Directory: {base_output_dir}")
    print(f"  - Executive Report     : {report_path.name}")
    print(f"  - Terminal Log         : {terminal_log_path.name}")
    print(f"{'='*75}\n")

    _close_dual_loggers()
    if failed_results:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
