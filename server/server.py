"""FL Server entry point with Step LR Decay, Early Stopping, and YAML config support.

Starts a Flower server with a user-selectable aggregation strategy from
the algorithms/ folder (FedAvg, FedProx, FedBN, SCAFFOLD, FedBNS, FedSLD, FedSOL, FedSwitch).

Usage:
    # Run with default settings from configs/experiment.yaml:
    python -m server.server

    # Override parameters via CLI:
    python -m server.server --strategy fedavg --rounds 50 --lr_decay_steps 10 --lr_decay_gamma 0.5

    # FedProx with custom proximal_mu:
    python -m server.server --strategy fedprox --proximal_mu 0.05

    # Early stopping enabled with patience=5:
    python -m server.server --early_stop_patience 5 --early_stop_metric accuracy
"""

import argparse
import contextlib
import json
import os
import sys
import time
import timeit
import datetime
from logging import INFO, WARNING
from typing import Callable, Dict, List, Optional, Tuple, Any

# Ensure stdout and stderr handle unicode characters safely across platforms/encodings
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import flwr as fl
from flwr.common import (
    EvaluateIns,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    Scalar,
)
from flwr.common.logger import log
from flwr.server.server import evaluate_clients

from models import get_model, set_seed, get_parameters, set_parameters
from algorithms import get_strategy
from datasets.medmnist_code import SUPPORTED_DATASETS, SUPPORTED_IMAGE_SIZES, parse_image_size
from monitoring.metrics import FLMetricsRecorder, compute_metrics_from_confusion_matrix
from utils.path_utils import sanitize_run_name
from monitoring.network import get_device_ipv4


# ──────────────────────────────────────────────────────────────
# YAML Config Loader
# ──────────────────────────────────────────────────────────────

def load_yaml_config(config_path: str = "configs/experiment.yaml") -> Dict[str, Any]:
    """Load configuration dictionary from YAML file if available."""
    if not os.path.exists(config_path):
        return {}
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg
    except Exception as e:
        log(WARNING, "Failed to load YAML configuration from %s: %s", config_path, e)
        return {}


# ──────────────────────────────────────────────────────────────
# Interruptible Client Manager (enables Ctrl+C on Windows)
# ──────────────────────────────────────────────────────────────

class InterruptibleClientManager(fl.server.SimpleClientManager):
    """ClientManager subclass that periodically polls with 0.5s timeout.

    On Windows, the default wait_for(timeout=86400) blocks inside a C runtime
    condition variable for 24 hours, preventing Python from processing console
    signals like Ctrl+C / SIGINT. Polling in 0.5s intervals allows Python
    bytecode execution so KeyboardInterrupt is delivered immediately.
    """

    def wait_for(self, num_clients: int, timeout: int = 86400) -> bool:
        """Wait until at least `num_clients` are connected, allowing Ctrl+C."""
        end_time = time.time() + timeout
        while time.time() < end_time:
            with self._cv:
                if len(self.clients) >= num_clients:
                    return True
                self._cv.wait(timeout=0.5)
        with self._cv:
            return len(self.clients) >= num_clients


# ──────────────────────────────────────────────────────────────
# Custom Flower Server with Immediate Early Stopping Support
# ──────────────────────────────────────────────────────────────

class FedMedAIServer(fl.server.Server):
    """Custom Flower Server subclass with active early stopping support, eval reconnect retry, and weights preservation."""

    def __init__(
        self,
        *,
        client_manager,
        strategy=None,
        eval_reconnect_grace_seconds: float = 30.0,
        max_eval_retries: int = 5,
    ):
        super().__init__(client_manager=client_manager, strategy=strategy)
        self.eval_reconnect_grace_seconds = float(eval_reconnect_grace_seconds)
        self.max_eval_retries = int(max_eval_retries)
        self._last_fit_client_count: int = 0

    def _wait_for_new_eval_clients(
        self,
        exclude_cids: set,
        needed: int,
        wait_timeout: float,
    ) -> List[Any]:
        """Poll ClientManager until `needed` new client proxies register or `wait_timeout` expires."""
        end_time = time.time() + max(0.0, float(wait_timeout))
        cv = getattr(self._client_manager, "_cv", None)
        while True:
            all_clients = list(self._client_manager.all().values())
            new_proxies = [p for p in all_clients if p.cid not in exclude_cids]
            if len(new_proxies) >= needed or time.time() >= end_time:
                return new_proxies
            remaining = end_time - time.time()
            step = min(0.25, max(0.01, remaining))
            if cv is not None:
                with cv:
                    all_clients = list(self._client_manager.all().values())
                    new_proxies = [p for p in all_clients if p.cid not in exclude_cids]
                    if len(new_proxies) >= needed:
                        return new_proxies
                    cv.wait(timeout=step)
            else:
                time.sleep(step)

    def evaluate_round(
        self,
        server_round: int,
        timeout: Optional[float],
    ):
        """Evaluate current global model on clients, retrying evaluation for disconnected/reconnected clients."""
        min_eval_clients = max(1, int(getattr(self.strategy, "min_evaluate_clients", 1)))
        expected_eval_clients = max(min_eval_clients, int(getattr(self, "_last_fit_client_count", 0)))

        # Wait briefly if a client that just completed fit disconnected right before evaluate
        if min_eval_clients <= self._client_manager.num_available() < expected_eval_clients:
            log(
                WARNING,
                "[Server] Round %d evaluate: %d/%d fit clients available; waiting up to %.1fs for reconnecting client(s)...",
                server_round,
                self._client_manager.num_available(),
                expected_eval_clients,
                self.eval_reconnect_grace_seconds,
            )
            grace_end = time.time() + max(0.0, self.eval_reconnect_grace_seconds)
            cv = getattr(self._client_manager, "_cv", None)
            while time.time() < grace_end:
                if self._client_manager.num_available() >= expected_eval_clients:
                    break
                remaining = grace_end - time.time()
                step = min(0.25, max(0.01, remaining))
                if cv is not None:
                    with cv:
                        if self._client_manager.num_available() >= expected_eval_clients:
                            break
                        cv.wait(timeout=step)
                else:
                    time.sleep(step)

        client_instructions = self.strategy.configure_evaluate(
            server_round=server_round,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )
        if not client_instructions:
            log(INFO, "configure_evaluate: no clients selected, skipping evaluation")
            return None

        log(
            INFO,
            "configure_evaluate: strategy sampled %s clients (out of %s)",
            len(client_instructions),
            self._client_manager.num_available(),
        )

        template_ins = client_instructions[0][1]
        target_eval_clients = max(min_eval_clients, len(client_instructions))

        batch_results, batch_failures = evaluate_clients(
            client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=server_round,
        )

        succeeded_results = list(batch_results)
        done_proxy_cids = {p.cid for p, _ in succeeded_results}
        failed_proxy_cids: set = set()
        last_failures = list(batch_failures)

        for proxy, _ in client_instructions:
            if proxy.cid not in done_proxy_cids:
                failed_proxy_cids.add(proxy.cid)
                try:
                    self._client_manager.unregister(proxy)
                except Exception:
                    pass

        retry_attempt = 0
        while last_failures and len(succeeded_results) < target_eval_clients and retry_attempt < self.max_eval_retries:
            retry_attempt += 1
            need_quorum = len(succeeded_results) < min_eval_clients
            missing = (min_eval_clients if need_quorum else target_eval_clients) - len(succeeded_results)
            wait_timeout = (
                (float(timeout) if timeout is not None else 86400.0)
                if need_quorum
                else float(self.eval_reconnect_grace_seconds)
            )
            log(
                WARNING,
                "[Server] Round %d evaluate: %d failure(s) (%d/%d completed). Waiting up to %.1fs for reconnected client(s) (attempt %d/%d)...",
                server_round,
                len(last_failures),
                len(succeeded_results),
                target_eval_clients,
                wait_timeout,
                retry_attempt,
                self.max_eval_retries,
            )
            new_proxies = self._wait_for_new_eval_clients(
                done_proxy_cids | failed_proxy_cids,
                needed=missing,
                wait_timeout=wait_timeout,
            )
            if not new_proxies:
                break

            retry_proxies = new_proxies[: max(1, target_eval_clients - len(succeeded_results))]
            retry_instructions = [
                (
                    p,
                    EvaluateIns(
                        parameters=template_ins.parameters,
                        config=dict(template_ins.config or {}),
                    ),
                )
                for p in retry_proxies
            ]
            r_results, r_failures = evaluate_clients(
                retry_instructions,
                max_workers=self.max_workers,
                timeout=timeout,
                group_id=server_round,
            )
            succeeded_results.extend(r_results)
            done_proxy_cids.update(p.cid for p, _ in r_results)
            for proxy, _ in retry_instructions:
                if proxy.cid not in done_proxy_cids:
                    failed_proxy_cids.add(proxy.cid)
                    try:
                        self._client_manager.unregister(proxy)
                    except Exception:
                        pass
            last_failures = list(r_failures)

        log(
            INFO,
            "aggregate_evaluate: received %s results and %s failures",
            len(succeeded_results),
            len(last_failures),
        )

        aggregated_result = self.strategy.aggregate_evaluate(
            server_round, succeeded_results, last_failures
        )
        loss_aggregated, metrics_aggregated = aggregated_result
        return loss_aggregated, metrics_aggregated, (succeeded_results, last_failures)

    def fit(self, num_rounds: int, timeout: Optional[float] = None) -> Tuple[fl.server.history.History, float]:
        """Run federated averaging with immediate early stopping detection and graceful exit."""
        history = fl.server.history.History()

        # Initialize parameters
        log(INFO, "[INIT]")
        self.parameters = self._get_initial_parameters(server_round=0, timeout=timeout)
        log(INFO, "Starting evaluation of initial global parameters")
        res = self.strategy.evaluate(0, parameters=self.parameters)
        if res is not None:
            log(
                INFO,
                "initial parameters (loss, other metrics): %s, %s",
                res[0],
                res[1],
            )
            history.add_loss_centralized(server_round=0, loss=res[0])
            history.add_metrics_centralized(server_round=0, metrics=res[1])
        else:
            log(INFO, "Evaluation returned no results (`None`)")

        start_time = timeit.default_timer()

        for current_round in range(1, num_rounds + 1):
            # Check if strategy signaled early stopping prior to starting round
            if getattr(self.strategy, "should_stop", False):
                log(
                    WARNING,
                    "[Server] Early stopping condition active before round %d. Stopping.",
                    current_round,
                )
                break

            log(INFO, "")
            log(INFO, "[ROUND %s]", current_round)

            # Train model and replace previous global model
            res_fit = self.fit_round(
                server_round=current_round,
                timeout=timeout,
            )
            if res_fit is not None:
                parameters_prime, fit_metrics, fit_res_tuple = res_fit
                if isinstance(fit_res_tuple, (tuple, list)) and len(fit_res_tuple) >= 1:
                    self._last_fit_client_count = len(fit_res_tuple[0])
                if parameters_prime:
                    self.parameters = parameters_prime
                history.add_metrics_distributed_fit(
                    server_round=current_round, metrics=fit_metrics
                )

            # Evaluate model using strategy implementation (centralized server evaluation)
            res_cen = self.strategy.evaluate(current_round, parameters=self.parameters)
            if res_cen is not None:
                loss_cen, metrics_cen = res_cen
                log(
                    INFO,
                    "fit progress: (%s, %s, %s, %s)",
                    current_round,
                    loss_cen,
                    metrics_cen,
                    timeit.default_timer() - start_time,
                )
                history.add_loss_centralized(server_round=current_round, loss=loss_cen)
                history.add_metrics_centralized(
                    server_round=current_round, metrics=metrics_cen
                )
                # Defensively evaluate early stopping if not already tripped
                if hasattr(self.strategy, "check_early_stopping") and not getattr(self.strategy, "should_stop", False):
                    self.strategy.check_early_stopping(
                        server_round=current_round,
                        metrics=metrics_cen,
                        loss=loss_cen,
                        parameters=self.parameters,
                    )

            # Evaluate model on a sample of available clients (federated client evaluation)
            res_fed = self.evaluate_round(server_round=current_round, timeout=timeout)
            if res_fed is not None:
                loss_fed, evaluate_metrics_fed, _ = res_fed
                if loss_fed is not None:
                    history.add_loss_distributed(
                        server_round=current_round, loss=loss_fed
                    )
                    history.add_metrics_distributed(
                        server_round=current_round, metrics=evaluate_metrics_fed
                    )
                    if res_cen is None:
                        acc_fed = float(evaluate_metrics_fed.get("accuracy", 0.0))
                        print(
                            f"\n{'='*60}\n"
                            f"  [Server] Round {current_round} Distributed Client Evaluation\n"
                            f"  Loss: {loss_fed:.4f} | Accuracy: {acc_fed:.4f} ({acc_fed*100:.2f}%)\n"
                            f"{'='*60}\n"
                        )

            # Check if early stopping was triggered during evaluation in this round
            if getattr(self.strategy, "should_stop", False):
                log(
                    WARNING,
                    "[Server] Early stopping triggered at Round %d. Halting training loop.",
                    current_round,
                )
                break

            end_time = timeit.default_timer()
            elapsed = end_time - start_time
        return history, elapsed


# ──────────────────────────────────────────────────────────────
# Server-side evaluate function (centralized evaluation)
# ──────────────────────────────────────────────────────────────

def _get_evaluate_fn(
    dataset_name: str = "bloodmnist",
    num_classes: int = 8,
    recorder: Optional[FLMetricsRecorder] = None,
    model_name: str = "baseline_bn",
    img_size: int = 28,
    bn_states_getter: Optional[Callable[[], Dict[str, Dict[str, torch.Tensor]]]] = None,
    require_multi_bn: bool = False,
    server_eval_every: int = 1,
    total_rounds: Optional[int] = None,
    eval_batch_size: int = 256,
):
    """Return a server-side evaluation function for centralized evaluation on test set."""
    from datasets.medmnist_code import get_medmnist_datasets
    from torch.utils.data import DataLoader

    eval_every = max(1, int(server_eval_every))
    resolved_eval_bs = max(1, int(eval_batch_size))
    resolved_size = parse_image_size(img_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    _, _, test_dataset, _ = get_medmnist_datasets(
        dataset_name,
        download=True,
        img_size=resolved_size,
        load_train=False,
        load_val=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=resolved_eval_bs,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )
    base_model = get_model(
        model_name, num_classes=num_classes, input_size=(resolved_size, resolved_size)
    ).to(device)

    def evaluate(
        server_round: int,
        parameters_ndarrays: List[np.ndarray],
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        if server_round > 0 and eval_every > 1:
            is_scheduled = (server_round % eval_every == 0)
            is_final = (total_rounds is not None and server_round >= int(total_rounds))
            if not (is_scheduled or is_final):
                return None
        set_parameters(base_model, parameters_ndarrays)
        base_model.eval()

        eval_model: torch.nn.Module = base_model
        eval_mode_tag = ""
        if bn_states_getter is not None:
            bn_states = bn_states_getter() or {}
            valid_bn = {cid: sd for cid, sd in bn_states.items() if sd}
            if require_multi_bn and not valid_bn:
                print(
                    f"\n[Server] Round {server_round} Global Evaluation skipped "
                    f"(Multi-BN waiting for client BN states)."
                )
                return None
            if valid_bn:
                from models.multi_bn import MultiBNWrapper

                eval_model = MultiBNWrapper(
                    base_model, valid_bn, routing_mode="min_entropy"
                ).to(device)
                eval_model.eval()
                eval_mode_tag = f" [Multi-BN min_entropy, K={len(valid_bn)}]"

        criterion = torch.nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)

        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=use_cuda)
                labels = labels.view(-1).long().to(device, non_blocking=use_cuda)
                with (
                    torch.amp.autocast("cuda", dtype=torch.float16)
                    if use_cuda
                    else contextlib.nullcontext()
                ):
                    outputs = eval_model(images)
                outputs_f32 = outputs.float()
                loss = criterion(outputs_f32, labels)
                total_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs_f32.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                labels_np = labels.detach().cpu().numpy().astype(np.int64, copy=False)
                preds_np = predicted.detach().cpu().numpy().astype(np.int64, copy=False)
                valid_mask = (
                    (labels_np >= 0) & (labels_np < num_classes)
                    & (preds_np >= 0) & (preds_np < num_classes)
                )
                if np.any(valid_mask):
                    np.add.at(cm, (labels_np[valid_mask], preds_np[valid_mask]), 1)

        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        report = None
        is_new_best_global = False
        if recorder is not None:
            prev_best_global = recorder.best_eval_accuracy
            prev_best_global_round = recorder.best_eval_round
            recorder.record_eval_results(
                server_round=server_round,
                loss=avg_loss,
                accuracy=accuracy,
                is_server_eval=True,
            )
            if server_round > 0:
                is_new_best_global = (
                    recorder.best_eval_round == server_round
                    and (prev_best_global_round == 0 or recorder.best_eval_accuracy > prev_best_global + 1e-5)
                )
            if (
                server_round > 0
                and cm.sum() > 0
                and hasattr(recorder, "record_server_eval_confusion_matrix")
            ):
                report = recorder.record_server_eval_confusion_matrix(
                    server_round=server_round,
                    cm_total=cm,
                    is_new_best_global=is_new_best_global,
                )

        if report is None and cm.sum() > 0:
            report = compute_metrics_from_confusion_matrix(cm)

        best_global_str = (
            f" | Best Global: {recorder.best_eval_accuracy*100:.2f}% @ R{recorder.best_eval_round}"
            if recorder is not None and recorder.best_eval_round > 0
            else ""
        )
        best_tag = " [NEW BEST GLOBAL]" if is_new_best_global else ""
        cls_line = (
            f"  Global Macro Precision: {report['precision']:.4f} | "
            f"Recall: {report['recall']:.4f} | "
            f"F1: {report['f1_score']:.4f}{best_tag}\n"
            if report is not None
            else ""
        )

        print(
            f"\n{'='*60}\n"
            f"  [Server] Round {server_round} Global Evaluation{eval_mode_tag}\n"
            f"  Global Loss: {avg_loss:.4f} | Global Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%){best_global_str}\n"
            f"{cls_line}"
            f"{'='*60}\n"
        )

        metrics_out: Dict[str, Scalar] = {"accuracy": float(accuracy)}
        if report is not None:
            metrics_out["precision"] = float(report["precision"])
            metrics_out["recall"] = float(report["recall"])
            metrics_out["f1_score"] = float(report["f1_score"])

        return float(avg_loss), metrics_out

    return evaluate


# ──────────────────────────────────────────────────────────────
# on_fit_config_fn: send config and LR to clients each round
# ──────────────────────────────────────────────────────────────

def _make_on_fit_config_fn(
    strategy_name: str = "fedavg",
    total_rounds: int = 50,
    local_epochs: int = 5,
    learning_rate: float = 0.01,
    lr_mode: str = "fixed",
    lr_decay_steps: int = 3,
    lr_decay_gamma: float = 0.5,
    server_lr_min: float = 1e-5,
    proximal_mu: float = 0.0,
    client_lr_patience: int = 2,
    client_lr_factor: float = 0.5,
    client_lr_min: float = 1e-6,
    optimizer: str = "sgd",
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    fedsol_rho: float = 2.0,
    fedsol_target: str = "head",
    fedsol_loss_type: str = "kl",
    fedsol_temperature: float = 3.0,
    fedsol_adaptive: bool = False,
    clip_grad_norm: Optional[float] = None,
):
    """Create a function that calculates and sends training config to clients each round."""
    mode = str(lr_mode).lower().strip()
    opt_name = str(optimizer).lower().strip()

    def on_fit_config(server_round: int) -> Dict[str, Scalar]:
        config: Dict[str, Scalar] = {
            "strategy": strategy_name.lower(),
            "server_round": server_round,
            "total_rounds": int(total_rounds),
            "is_final_round": bool(server_round >= int(total_rounds)),
            "local_epochs": local_epochs,
            "lr_mode": mode,
            "initial_lr": float(learning_rate),
            "optimizer": opt_name,
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
        }

        if proximal_mu > 0.0:
            config["proximal_mu"] = proximal_mu

        if strategy_name.lower() in ("fedsol", "fed_sol"):
            config["fedsol_rho"] = float(fedsol_rho)
            config["fedsol_target"] = str(fedsol_target).lower()
            config["fedsol_loss_type"] = str(fedsol_loss_type).lower()
            config["fedsol_temperature"] = float(fedsol_temperature)
            config["fedsol_adaptive"] = bool(fedsol_adaptive)

        if clip_grad_norm is not None and clip_grad_norm > 0:
            config["clip_grad_norm"] = float(clip_grad_norm)

        if mode == "fixed":
            config["learning_rate"] = float(learning_rate)
            log(
                INFO,
                "[Server] Config for Round %d: strategy=%s, local_epochs=%d, LR=%.6f (fixed)",
                server_round,
                strategy_name.upper(),
                local_epochs,
                learning_rate,
            )
        elif mode in ("server_decay", "server", "step"):
            if lr_decay_steps > 0 and server_round > 1:
                step_count = (server_round - 1) // lr_decay_steps
                decayed_lr = learning_rate * (lr_decay_gamma ** step_count)
                scheduled_lr = max(decayed_lr, server_lr_min)
            else:
                scheduled_lr = max(learning_rate, server_lr_min)
            config["learning_rate"] = float(scheduled_lr)
            log(
                INFO,
                "[Server] Config for Round %d: strategy=%s, local_epochs=%d, LR=%.6f (server_decay step=%d, gamma=%.2f, min=%.6f)",
                server_round,
                strategy_name.upper(),
                local_epochs,
                scheduled_lr,
                lr_decay_steps,
                lr_decay_gamma,
                server_lr_min,
            )
        else:
            config["client_lr_patience"] = int(client_lr_patience)
            config["client_lr_factor"] = float(client_lr_factor)
            config["client_lr_min"] = float(client_lr_min)
            if server_round == 1:
                config["learning_rate"] = float(learning_rate)
                log(
                    INFO,
                    "[Server] Config for Round %d: strategy=%s, local_epochs=%d, init_lr=%.6f (clients reduce LR locally based on loss)",
                    server_round,
                    strategy_name.upper(),
                    local_epochs,
                    learning_rate,
                )
            else:
                log(
                    INFO,
                    "[Server] Config for Round %d: strategy=%s, local_epochs=%d (client_loss mode: clients manage LR on local loss)",
                    server_round,
                    strategy_name.upper(),
                    local_epochs,
                )

        return config

    return on_fit_config


# ──────────────────────────────────────────────────────────────
# Evaluate metrics aggregation (federated evaluation)
# ──────────────────────────────────────────────────────────────

def _evaluate_metrics_aggregation_fn(
    eval_metrics: List[Tuple[int, Dict[str, Scalar]]],
) -> Dict[str, Scalar]:
    """Aggregate evaluation metrics from clients (weighted average accuracy)."""
    total_examples = sum(n for n, _ in eval_metrics)
    weighted_acc = sum(
        n * float(m.get("accuracy", 0.0)) for n, m in eval_metrics
    )
    return {"accuracy": weighted_acc / total_examples if total_examples > 0 else 0.0}


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to YAML experiment configuration file (default: configs/experiment.yaml)",
    )
    pre_args, remaining_argv = pre_parser.parse_known_args()

    yaml_cfg = load_yaml_config(pre_args.config)

    server_host = yaml_cfg.get("server_host", "127.0.0.1")
    if server_host == "0.0.0.0":
        server_host = "127.0.0.1"
    server_port = yaml_cfg.get("server_port", 8080)
    default_server_address = f"{server_host}:{server_port}"

    parser = argparse.ArgumentParser(
        description="FedMedAI FL Server with Configurable LR Scheduling, Early Stopping, and YAML config",
        parents=[pre_parser],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=yaml_cfg.get("dataset", "bloodmnist"),
        help=f"Dataset name (bloodmnist, pathmnist, organamnist) (default: {yaml_cfg.get('dataset', 'bloodmnist')})",
    )
    default_img_size = parse_image_size(yaml_cfg.get("img_size", yaml_cfg.get("image_size", 28)))
    parser.add_argument(
        "--img_size",
        "--image_size",
        dest="img_size",
        type=int,
        choices=list(SUPPORTED_IMAGE_SIZES),
        default=default_img_size,
        help=f"MedMNIST image resolution (28, 64, 128, 224) (default: {default_img_size})",
    )
    parser.add_argument("--partition_path", type=str,
                        default=yaml_cfg.get("partition_path"),
                        help="Training partition JSON required by FedSLD and FedSwitch")
    parser.add_argument(
        "--partition_mode",
        type=str,
        default=yaml_cfg.get("partition_mode", "practical"),
        help=f"Partition mode for partition path resolution (default: {yaml_cfg.get('partition_mode', 'practical')})",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=yaml_cfg.get("strategy", "fedavg"),
        choices=[
            "fedavg",
            "fedprox",
            "fedbn",
            "scaffold",
            "fedbns",
            "proposed",
            "fedbn_scaffold",
            "fedsld",
            "fed_sld",
            "fedsol",
            "fed_sol",
            "fedswitch",
            "fed_switch",
        ],
        help=f"FL aggregation strategy (default: {yaml_cfg.get('strategy', 'fedavg')})",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=yaml_cfg.get("rounds", yaml_cfg.get("fl_rounds", 50)),
        help=f"Number of FL rounds (default: {yaml_cfg.get('rounds', yaml_cfg.get('fl_rounds', 50))})",
    )
    parser.add_argument(
        "--min_clients",
        type=int,
        default=yaml_cfg.get("min_clients", yaml_cfg.get("num_clients", 3)),
        help=f"Minimum number of clients required to start a round (default: {yaml_cfg.get('min_clients', yaml_cfg.get('num_clients', 3))})",
    )
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=yaml_cfg.get("local_epochs", 5),
        help=f"Number of client local epochs per round (default: {yaml_cfg.get('local_epochs', 5)})",
    )
    parser.add_argument(
        "--lr_mode",
        type=str,
        default=yaml_cfg.get("lr_mode", "fixed"),
        choices=["client_loss", "server_decay", "fixed"],
        help=f"LR schedule mode: 'client_loss' | 'server_decay' | 'fixed' (default: {yaml_cfg.get('lr_mode', 'fixed')})",
    )
    parser.add_argument(
        "--learning_rate",
        "--lr",
        type=float,
        default=yaml_cfg.get("learning_rate", 0.01),
        dest="learning_rate",
        help=f"Initial base learning rate (default: {yaml_cfg.get('learning_rate', 0.01)})",
    )
    parser.add_argument(
        "--lr_decay_steps",
        type=int,
        default=yaml_cfg.get("lr_decay_steps", 3),
        help=f"Rounds between LR step decays for 'server_decay' mode (default: {yaml_cfg.get('lr_decay_steps', 3)})",
    )
    parser.add_argument(
        "--lr_decay_gamma",
        type=float,
        default=yaml_cfg.get("lr_decay_gamma", 0.5),
        help=f"Multiplicative factor of LR decay for 'server_decay' mode (default: {yaml_cfg.get('lr_decay_gamma', 0.5)})",
    )
    parser.add_argument(
        "--server_lr_min",
        "--lr_decay_min",
        type=float,
        default=yaml_cfg.get("server_lr_min", yaml_cfg.get("lr_decay_min", 1e-5)),
        help=f"Minimum learning rate floor for 'server_decay' mode (default: {yaml_cfg.get('server_lr_min', yaml_cfg.get('lr_decay_min', 1e-5))})",
    )
    parser.add_argument(
        "--client_lr_patience",
        type=int,
        default=yaml_cfg.get("client_lr_patience", 2),
        help=f"Client local epochs without loss improvement before reducing LR (default: {yaml_cfg.get('client_lr_patience', 2)})",
    )
    parser.add_argument(
        "--client_lr_factor",
        type=float,
        default=yaml_cfg.get("client_lr_factor", 0.5),
        help=f"Multiplicative factor for client LR reduction (default: {yaml_cfg.get('client_lr_factor', 0.5)})",
    )
    parser.add_argument(
        "--client_lr_min",
        type=float,
        default=yaml_cfg.get("client_lr_min", 1e-6),
        help=f"Minimum client learning rate bound (default: {yaml_cfg.get('client_lr_min', 1e-6)})",
    )
    parser.add_argument(
        "--proximal_mu",
        type=float,
        default=yaml_cfg.get("proximal_mu", 0.01),
        help=f"FedProx proximal mu parameter (default: {yaml_cfg.get('proximal_mu', 0.01)})",
    )
    parser.add_argument(
        "--fedsld_epsilon",
        type=float,
        default=yaml_cfg.get("fedsld_epsilon", 1e-6),
        help=f"FedSLD smoothing epsilon (default: {yaml_cfg.get('fedsld_epsilon', 1e-6)})",
    )
    parser.add_argument(
        "--fedsld_reduction",
        type=str,
        default=yaml_cfg.get("fedsld_reduction", "mean"),
        choices=["mean", "sum"],
        help=f"FedSLD loss reduction mode (default: {yaml_cfg.get('fedsld_reduction', 'mean')})",
    )
    parser.add_argument(
        "--fedsol_rho",
        type=float,
        default=yaml_cfg.get("fedsol_rho", 2.0),
        help=f"FedSOL perturbation radius rho (default: {yaml_cfg.get('fedsol_rho', 2.0)})",
    )
    parser.add_argument(
        "--fedsol_target",
        type=str,
        default=yaml_cfg.get("fedsol_target", "head"),
        choices=["head", "all"],
        help=f"FedSOL perturbation target layers ('head' for classifier only as per paper Sec 3.4, or 'all') (default: {yaml_cfg.get('fedsol_target', 'head')})",
    )
    parser.add_argument(
        "--fedsol_loss_type",
        type=str,
        default=yaml_cfg.get("fedsol_loss_type", "kl"),
        choices=["kl", "l2"],
        help=f"FedSOL proximal discrepancy loss type ('kl' or 'l2') (default: {yaml_cfg.get('fedsol_loss_type', 'kl')})",
    )
    parser.add_argument(
        "--fedsol_temperature",
        type=float,
        default=yaml_cfg.get("fedsol_temperature", 3.0),
        help=f"FedSOL softmax temperature T for KL divergence (default: {yaml_cfg.get('fedsol_temperature', 3.0)})",
    )
    parser.add_argument(
        "--fedsol_adaptive",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("fedsol_adaptive", False),
        help=f"Enable adaptive perturbation radius for FedSOL (default: {yaml_cfg.get('fedsol_adaptive', False)})",
    )
    parser.add_argument(
        "--switch_round",
        type=int,
        default=yaml_cfg.get("switch_round", None),
        help="FedSwitch switching round R* (default: auto-computed via closed-form)",
    )
    parser.add_argument(
        "--fedswitch_weighting_mode",
        type=str,
        default=yaml_cfg.get("fedswitch_weighting_mode", "bounded_sum"),
        choices=["bounded_sum", "stratified"],
        help=f"FedSwitch aggregation weighting mode: 'bounded_sum' (paper Eq. 6) or 'stratified' (default: {yaml_cfg.get('fedswitch_weighting_mode', 'bounded_sum')})",
    )
    parser.add_argument(
        "--fedswitch_coverage",
        type=float,
        default=yaml_cfg.get("fedswitch_coverage", 0.9),
        help=f"FedSwitch target client coverage prob rho (default: {yaml_cfg.get('fedswitch_coverage', 0.9)})",
    )
    parser.add_argument(
        "--fedswitch_epsilon",
        type=float,
        default=yaml_cfg.get("fedswitch_epsilon", 1.0),
        help=f"FedSwitch DP privacy budget epsilon (default: {yaml_cfg.get('fedswitch_epsilon', 1.0)})",
    )
    parser.add_argument(
        "--fedswitch_c_bound",
        type=int,
        default=yaml_cfg.get("fedswitch_c_bound", 50),
        help=f"FedSwitch DP clipping sensitivity bound C (default: {yaml_cfg.get('fedswitch_c_bound', 50)})",
    )
    parser.add_argument(
        "--clip_grad_norm",
        type=float,
        default=yaml_cfg.get("clip_grad_norm", None),
        help=f"Max gradient L2 norm for clipping (default: {yaml_cfg.get('clip_grad_norm', None)})",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=yaml_cfg.get("early_stop_patience", 10),
        help=f"Server-side early stopping patience in rounds, 0 to disable (default: {yaml_cfg.get('early_stop_patience', 10)})",
    )
    parser.add_argument(
        "--early_stop_metric",
        type=str,
        default=yaml_cfg.get("early_stop_metric", "accuracy"),
        choices=["accuracy", "loss"],
        help=f"Target metric for early stopping (default: {yaml_cfg.get('early_stop_metric', 'accuracy')})",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=yaml_cfg.get("server_host", "0.0.0.0"),
        help=f"Server listen address (default: {yaml_cfg.get('server_host', '0.0.0.0')})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=yaml_cfg.get("server_port", 8080),
        help=f"Server listen port (default: {yaml_cfg.get('server_port', 8080)})",
    )
    parser.add_argument(
        "--server_eval",
        dest="server_eval",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("server_eval", True),
        help=f"Enable server-side centralized evaluation (default: {yaml_cfg.get('server_eval', True)})",
    )
    parser.add_argument(
        "--server_eval_every",
        type=int,
        default=yaml_cfg.get("server_eval_every", 1),
        help=f"Run server-side centralized evaluation every N rounds (final round always evaluated) (default: {yaml_cfg.get('server_eval_every', 1)})",
    )
    parser.add_argument(
        "--server_eval_batch_size",
        type=int,
        default=yaml_cfg.get("server_eval_batch_size", 256),
        help=f"Batch size for server-side centralized evaluation DataLoader (default: {yaml_cfg.get('server_eval_batch_size', 256)})",
    )
    parser.add_argument(
        "--local_test",
        action=argparse.BooleanOptionalAction,
        default=yaml_cfg.get("local_test", False),
        help=f"Enable local test partition evaluation across clients and track BMCTA/BTA (default: {yaml_cfg.get('local_test', False)})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=yaml_cfg.get("model", "baseline_bn"),
        choices=[
            "baseline", "paper", "classic_cnn",
            "baseline_bn", "baselinecnn_bn", "classic_bn",
            "mobilenet_v3_small", "mobilenetv3_small",
        ],
        help=f"Model architecture to train (default: {yaml_cfg.get('model', 'baseline_bn')})",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default=yaml_cfg.get("optimizer", "sgd"),
        choices=["adam", "sgd", "adamw"],
        help=f"Client local optimizer type: 'sgd' (default), 'adam', or 'adamw' (default: {yaml_cfg.get('optimizer', 'sgd')})",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=yaml_cfg.get("momentum", 0.9),
        help=f"SGD momentum parameter when --optimizer sgd is used (default: {yaml_cfg.get('momentum', 0.9)})",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=yaml_cfg.get("weight_decay", 1e-4),
        help=f"Weight decay penalty (default: {yaml_cfg.get('weight_decay', 1e-4)})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=yaml_cfg.get("seed", 42),
        help=f"Global random seed for initialization reproducibility (default: {yaml_cfg.get('seed', 42)})",
    )
    parser.add_argument(
        "--name",
        "-n",
        type=str,
        default=yaml_cfg.get("name", None),
        help="Designated run name for output directory (default: timestamp)",
    )
    parser.add_argument(
        "--save_dir",
        "--output_dir",
        dest="save_dir",
        type=str,
        default=None,
        help="Custom directory path to save FL artifacts (default: results/federated/<strategy>/<name_or_timestamp>)",
    )
    parser.add_argument(
        "--record_3d_metrics",
        dest="record_3d_metrics",
        action=argparse.BooleanOptionalAction,
        default=bool(yaml_cfg.get("record_3d_metrics", False)),
        help="Record per-round 3D weight-direction, BN-state, and mechanistic drift metrics (default: False)",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    if not args.partition_path:
        from datasets.partition import get_partition_path
        candidate_p = get_partition_path(
            dataset_name=args.dataset,
            partition_mode=args.partition_mode,
            seed=args.seed,
            num_clients=args.min_clients,
            local_test=args.local_test,
        )
        if candidate_p.exists():
            args.partition_path = str(candidate_p)
        else:
            strat_key = args.strategy.lower()
            if strat_key in ("fedsld", "fed_sld", "fedswitch", "fed_switch"):
                print(f"[Server] Strategy {args.strategy.upper()} requires partition but {candidate_p.name} does not exist.")
                print(f"[Server] Auto-generating missing partition for dataset={args.dataset}, mode={args.partition_mode}, clients={args.min_clients} (seed={args.seed})...")
                try:
                    from experiments.run_partition import run_one
                    run_one(
                        dataset_name=args.dataset,
                        partition_mode=args.partition_mode,
                        num_clients=args.min_clients,
                        seed=args.seed,
                        local_test=args.local_test,
                        img_size=args.img_size,
                    )
                    if candidate_p.exists():
                        args.partition_path = str(candidate_p)
                        print(f"[Server] Partition generated: {candidate_p}")
                except Exception as e:
                    print(f"[Server] Warning: Failed to auto-generate partition: {e}")

    server_ipv4 = get_device_ipv4()

    from medmnist import INFO
    data_flag = args.dataset.lower().strip()
    if data_flag not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset '{args.dataset}'. Supported datasets: {SUPPORTED_DATASETS}")
    if data_flag not in INFO:
        raise ValueError(f"Dataset '{args.dataset}' not found in MedMNIST INFO. Available datasets: {list(INFO.keys())}")
    num_classes = len(INFO[data_flag]['label'])
    args.img_size = parse_image_size(args.img_size)
    args.server_eval_every = max(1, int(args.server_eval_every or 1))
    args.server_eval_batch_size = max(1, int(args.server_eval_batch_size or 256))

    print(f"\n{'='*60}")
    print(f"  FedMedAI FL Server")
    print(f"  Config Source: {pre_args.config}")
    print(f"  Dataset      : {args.dataset} (Classes: {num_classes})")
    print(f"  Image Size   : {args.img_size}x{args.img_size}")
    print(f"  Model        : {args.model.upper()}")
    print(f"  Optimizer    : {args.optimizer.upper()}" + (f" (momentum={args.momentum})" if args.optimizer == "sgd" else "") + f" | weight_decay={args.weight_decay}")
    print(f"  Seed         : {args.seed}")
    print(f"  Strategy     : {args.strategy.upper()}")
    print(f"  Server IPv4  : {server_ipv4}")
    print(f"  Client Target: {server_ipv4}:{args.port}")
    print(f"  Rounds       : {args.rounds}")
    print(f"  Min Clients  : {args.min_clients}")
    print(f"  Local Epochs : {args.local_epochs}")
    print(f"  LR Mode      : {args.lr_mode.upper()}")
    print(f"  Base LR      : {args.learning_rate}")
    if args.lr_mode in ("server_decay", "server", "step"):
        print(f"  Server Decay : Step decay every {args.lr_decay_steps} rounds (gamma={args.lr_decay_gamma})")
    elif args.lr_mode == "client_loss":
        print(f"  Client Reducer: Initial LR passed on Round 1 | patience={args.client_lr_patience}, factor={args.client_lr_factor}, min={args.client_lr_min}")
    else:
        print(f"  LR Policy    : Fixed constant learning rate across all rounds")
    if args.strategy == "fedprox":
        print(f"  Proximal mu  : {args.proximal_mu}")
    if args.strategy.lower() in ("fedsld", "fed_sld"):
        print(f"  FedSLD       : partition={args.partition_path}")
    if args.strategy.lower() in ("fedsol", "fed_sol"):
        print(f"  FedSOL       : rho={args.fedsol_rho}, target={args.fedsol_target}, loss_type={args.fedsol_loss_type}, T={args.fedsol_temperature}, adaptive={args.fedsol_adaptive}")
    if args.strategy.lower() in ("fedswitch", "fed_switch"):
        print(f"  FedSwitch    : switch_round={args.switch_round}, weighting_mode={args.fedswitch_weighting_mode}, coverage={args.fedswitch_coverage}, epsilon={args.fedswitch_epsilon}, c_bound={args.fedswitch_c_bound}")
    if args.clip_grad_norm is not None:
        print(f"  Grad Clip    : max_norm={args.clip_grad_norm}")
    print(f"  Early Stop   : Patience={args.early_stop_patience} (metric: {args.early_stop_metric})")
    fedbn_strategies = (
        "fedbn", "proposed", "fedbns",
        "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn",
    )
    is_fedbn_strat = args.strategy.lower() in fedbn_strategies
    if args.server_eval:
        every_part = f"every {args.server_eval_every} rounds, final round always, " if args.server_eval_every > 1 else ""
        print(f"  Server Eval  : {args.server_eval} ({every_part}batch_size={args.server_eval_batch_size})")
    else:
        print(f"  Server Eval  : {args.server_eval}")
    if is_fedbn_strat:
        print(f"  Multi-BN     : {bool(args.server_eval)}")
    print(f"  Local Test   : {args.local_test}")
    print(f"  Listen       : {args.host}:{args.port}")
    print(f"{'='*60}\n")

    initial_model = get_model(args.model, num_classes=num_classes, input_size=(args.img_size, args.img_size))
    initial_params = ndarrays_to_parameters(get_parameters(initial_model))

    recorder = FLMetricsRecorder(
        strategy_name=args.strategy,
        proximal_mu=args.proximal_mu if args.strategy == "fedprox" else None,
        model_name=args.model,
        model=initial_model,
        dataset_name=args.dataset,
    )

    partition_path = getattr(args, "partition_path", None)
    if partition_path and os.path.exists(partition_path):
        try:
            with open(partition_path, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            clients_meta = pdata.get("clients", {})
            if isinstance(clients_meta, dict):
                if not hasattr(recorder, "client_class_distributions"):
                    recorder.client_class_distributions = {}
                for cid_key, cinfo in clients_meta.items():
                    if isinstance(cinfo, dict) and "class_distribution" in cinfo:
                        try:
                            recorder.client_class_distributions[int(cid_key)] = dict(cinfo["class_distribution"])
                        except (TypeError, ValueError):
                            pass
        except Exception as e:
            print(f"[Server] Warning: Could not preload class distributions from partition file: {e}")

    strategy_kwargs = {
        "min_fit_clients": args.min_clients,
        "min_evaluate_clients": args.min_clients,
        "min_available_clients": args.min_clients,
        "initial_parameters": initial_params,
        "metrics_recorder": recorder,
        "local_test": args.local_test,
        "server_eval": args.server_eval,
        "on_fit_config_fn": _make_on_fit_config_fn(
            strategy_name=args.strategy,
            total_rounds=args.rounds,
            local_epochs=args.local_epochs,
            learning_rate=args.learning_rate,
            lr_mode=args.lr_mode,
            lr_decay_steps=args.lr_decay_steps,
            lr_decay_gamma=args.lr_decay_gamma,
            server_lr_min=args.server_lr_min,
            proximal_mu=args.proximal_mu if args.strategy == "fedprox" else 0.0,
            client_lr_patience=args.client_lr_patience,
            client_lr_factor=args.client_lr_factor,
            client_lr_min=args.client_lr_min,
            optimizer=args.optimizer,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            fedsol_rho=args.fedsol_rho,
            fedsol_target=args.fedsol_target,
            fedsol_loss_type=args.fedsol_loss_type,
            fedsol_temperature=args.fedsol_temperature,
            fedsol_adaptive=args.fedsol_adaptive,
            clip_grad_norm=args.clip_grad_norm,
        ),
        "evaluate_metrics_aggregation_fn": _evaluate_metrics_aggregation_fn,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
    }

    strat_key = args.strategy.lower()
    if strat_key == "fedprox":
        strategy_kwargs["proximal_mu"] = args.proximal_mu
    elif strat_key == "fedbn":
        strategy_kwargs["model"] = initial_model
    elif strat_key in ("fedsld", "fed_sld"):
        strategy_kwargs.update({
            "model": initial_model,
            "partition_path": args.partition_path,
            "num_classes": num_classes,
            "fedsld_epsilon": args.fedsld_epsilon,
            "fedsld_reduction": args.fedsld_reduction,
        })
    elif strat_key in ("fedsol", "fed_sol"):
        strategy_kwargs.update({
            "model": initial_model,
            "fedsol_rho": args.fedsol_rho,
            "fedsol_target": args.fedsol_target,
            "fedsol_loss_type": args.fedsol_loss_type,
            "fedsol_temperature": args.fedsol_temperature,
            "fedsol_adaptive": args.fedsol_adaptive,
        })
    elif strat_key in ("fedswitch", "fed_switch"):
        strategy_kwargs.update({
            "model": initial_model,
            "partition_path": args.partition_path,
            "num_classes": num_classes,
            "num_total_clients": args.min_clients,
            "switch_round": args.switch_round,
            "weighting_mode": args.fedswitch_weighting_mode,
            "total_rounds": args.rounds,
            "switch_coverage": args.fedswitch_coverage,
            "switch_epsilon": args.fedswitch_epsilon,
            "switch_c_bound": args.fedswitch_c_bound,
        })
    elif strat_key in (
        "scaffold",
        "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn",
        "proposed", "fedbns",
    ):
        strategy_kwargs["num_total_clients"] = args.min_clients
        strategy_kwargs["model"] = initial_model

    strategy = get_strategy(args.strategy, **strategy_kwargs)

    if args.server_eval:
        bn_getter = (
            strategy.get_latest_client_bn_states
            if (is_fedbn_strat and hasattr(strategy, "get_latest_client_bn_states"))
            else None
        )
        require_multi_bn = bool(is_fedbn_strat and getattr(strategy, "num_bn_layers", 0) > 0)
        strategy.evaluate_fn = _get_evaluate_fn(
            dataset_name=args.dataset,
            num_classes=num_classes,
            recorder=recorder,
            model_name=args.model,
            img_size=args.img_size,
            bn_states_getter=bn_getter,
            require_multi_bn=require_multi_bn,
            server_eval_every=args.server_eval_every,
            total_rounds=args.rounds,
            eval_batch_size=args.server_eval_batch_size,
        )
        if is_fedbn_strat:
            print("  [Server] Centralized server evaluation enabled with Multi-BN (min_entropy routing).")
    elif is_fedbn_strat:
        print("  [Server] Centralized server evaluation is disabled (--no-server_eval);\n"
              "           Multi-BN global eval & checkpoint wrapping are also disabled.")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = sanitize_run_name(args.name) if args.name else None

    if args.save_dir:
        save_dir = args.save_dir
    elif run_name:
        save_dir = f"results/federated/{args.strategy}/{run_name}"
    else:
        save_dir = f"results/federated/{args.strategy}/{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    trajectory_3d_recorder = None
    if getattr(args, "record_3d_metrics", False):
        from pathlib import Path as _Path
        from monitoring.trajectory_3d import Trajectory3DRecorder

        trajectory_3d_recorder = Trajectory3DRecorder(
            model=initial_model,
            model_name=args.model,
            strategy_name=args.strategy,
            num_clients=args.min_clients,
            total_rounds=args.rounds,
            out_dir=_Path(save_dir) / "trajectory_3d",
        )
        trajectory_3d_recorder.attach_to_strategy(strategy)
        print(f"  [Server] 3D Weight-Direction & BN-State recording enabled -> {os.path.join(save_dir, 'trajectory_3d')}")

    print(f"[Server] Strategy created: {type(strategy).__name__}")
    print(f"[Server] Waiting for {args.min_clients} clients on {args.host}:{args.port} (Connect target: {server_ipv4}:{args.port})...\n")

    # Instantiate custom server with early stopping halt capability and interruptible client manager
    server = FedMedAIServer(
        client_manager=InterruptibleClientManager(),
        strategy=strategy,
    )

    total_start = time.time()

    try:
        history = fl.server.start_server(
            server_address=f"{args.host}:{args.port}",
            config=fl.server.ServerConfig(num_rounds=args.rounds),
            server=server,
        )
    except KeyboardInterrupt:
        print("\n[Server] Interrupted by user (Ctrl+C). Shutting down FL server gracefully...")
        sys.exit(0)

    total_time = time.time() - total_start

    summary = strategy.get_summary()
    print(f"\n{'='*60}")
    print(f"  FL Training Complete!")
    print(f"{'='*60}")
    print(f"  Strategy       : {args.strategy.upper()}")
    print(f"  Total Rounds   : {summary.get('total_rounds', args.rounds)}")
    print(f"  Total Time     : {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"  Avg Round Time : {summary.get('avg_round_time_seconds', 0):.1f}s")
    print(f"  Best Metric    : {summary.get('best_metric', 'N/A')} (Round {summary.get('best_round', 'N/A')})")
    if summary.get("best_global_accuracy") is not None:
        g_best_r = summary.get("best_global_accuracy_round", "N/A")
        g_conv_r = summary.get("global_conv_round")
        g_rnd_str = f"Conv R{g_conv_r} / Best R{g_best_r}" if g_conv_r is not None else f"Round {g_best_r}"
        print(
            f"  Best Global Acc: {summary['best_global_accuracy']*100:.2f}% ({g_rnd_str})"
        )
    if summary.get("best_global_loss") is not None:
        print(f"  Best Global Loss: {summary['best_global_loss']:.4f}")
    if summary.get("final_global_accuracy") is not None:
        print(f"  Final Global Acc: {summary['final_global_accuracy']*100:.2f}%")
    if summary.get("best_global_f1_score") is not None:
        print(
            f"  Global P/R/F1  : "
            f"Precision={summary.get('best_global_precision', 0.0):.4f} | "
            f"Recall={summary.get('best_global_recall', 0.0):.4f} | "
            f"F1={summary.get('best_global_f1_score', 0.0):.4f}"
        )
    if summary.get("bmcta") is not None:
        m_best_r = summary.get("bmcta_round", "N/A")
        m_conv_r = summary.get("bmcta_conv_round")
        m_rnd_str = f"Conv R{m_conv_r} / Best R{m_best_r}" if m_conv_r is not None else f"Round {m_best_r}"
        print(f"  BMCTA          : {summary['bmcta']*100:.2f}% ({m_rnd_str})")
    if summary.get("bmcta_loss") is not None:
        print(f"  BMCTA Loss     : {summary['bmcta_loss']:.4f}")
    if summary.get("bta") is not None:
        b_best_r = summary.get("bta_round", "N/A")
        b_conv_r = summary.get("bta_conv_round")
        b_rnd_str = f"Conv R{b_conv_r} / Best R{b_best_r}" if b_conv_r is not None else f"Round {b_best_r}"
        print(f"  BTA (Client)   : {summary['bta']*100:.2f}% ({b_rnd_str})")
    if summary.get("bta_loss") is not None:
        print(f"  BTA Loss       : {summary['bta_loss']:.4f}")
    if summary.get("bta_f1_score") is not None:
        print(
            f"  BTA P / R / F1 : "
            f"Precision={summary.get('bta_precision', 0.0):.4f} | "
            f"Recall={summary.get('bta_recall', 0.0):.4f} | "
            f"F1={summary.get('bta_f1_score', 0.0):.4f}"
        )
    if summary.get("best_eval_loss") is not None:
        print(f"  Best Eval Loss : {summary['best_eval_loss']:.4f}")
    if summary.get("final_eval_loss") is not None:
        print(f"  Final Eval Loss: {summary['final_eval_loss']:.4f}")
    print(f"  Early Stopped  : {summary.get('early_stopped', False)}")
    if "proximal_mu" in summary or args.strategy == "fedprox":
        print(f"  Proximal mu    : {summary.get('proximal_mu', getattr(args, 'proximal_mu', 'N/A'))}")
    if "num_bn_layers_local" in summary:
        print(f"  Local BN Layers: {summary.get('num_bn_layers_local', 'N/A')}")
        print(f"  Aggregated Non-BN: {summary.get('num_non_bn_layers_aggregated', 'N/A')}")
    if "server_c_norm" in summary:
        print(f"  Final Server c Norm: {summary.get('server_c_norm', 'N/A')}")
    print(f"{'='*60}\n")

    extra_metadata = {
        "run_name": run_name or timestamp,
        "dataset": args.dataset,
        "img_size": int(args.img_size),
        "strategy": args.strategy,
        "model": args.model,
        "optimizer": args.optimizer,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "num_rounds_requested": args.rounds,
        "min_clients": args.min_clients,
        "local_epochs": args.local_epochs,
        "initial_learning_rate": args.learning_rate,
        "lr_decay_steps": args.lr_decay_steps,
        "lr_decay_gamma": args.lr_decay_gamma,
        "server_lr_min": args.server_lr_min,
        "server_eval_enabled": args.server_eval,
        "server_eval_every": int(args.server_eval_every),
        "server_eval_batch_size": int(args.server_eval_batch_size),
        "multi_bn_enabled": bool(args.server_eval and is_fedbn_strat),
        "server_address": f"{args.host}:{args.port}",
        "early_stop_patience": args.early_stop_patience,
        "early_stop_metric": args.early_stop_metric,
        "early_stopped": summary.get("early_stopped", False),
        "best_metric": summary.get("best_metric"),
        "best_round": summary.get("best_round"),
    }
    if "proximal_mu" in summary or args.strategy == "fedprox":
        extra_metadata["proximal_mu"] = summary.get("proximal_mu", getattr(args, "proximal_mu", None))
    if "num_bn_layers_local" in summary:
        extra_metadata["num_bn_layers_local"] = summary.get("num_bn_layers_local")
        extra_metadata["num_non_bn_layers_aggregated"] = summary.get("num_non_bn_layers_aggregated")
    if "server_c_norm" in summary:
        extra_metadata["server_c_norm"] = summary.get("server_c_norm")

    # Save model weights checkpoints
    best_pth_size = None
    has_multi_bn_api = hasattr(strategy, "get_best_client_bn_states")
    use_multi_bn = bool(args.server_eval) and has_multi_bn_api
    best_bn_states = strategy.get_best_client_bn_states() if use_multi_bn else {}
    latest_bn_states = (
        strategy.get_latest_client_bn_states()
        if (use_multi_bn and hasattr(strategy, "get_latest_client_bn_states"))
        else {}
    )
    in_channels = int(getattr(initial_model, "in_channels", 3))

    best_params = strategy.get_best_parameters()
    if best_params is not None:
        best_model = get_model(args.model, num_classes=num_classes, input_size=(args.img_size, args.img_size))
        set_parameters(best_model, parameters_to_ndarrays(best_params))
        best_model_path = os.path.join(save_dir, "best_model.pth")
        if use_multi_bn and best_bn_states and any(best_bn_states.values()):
            valid_best_bn = {cid: sd for cid, sd in best_bn_states.items() if sd}
            from models.multi_bn import build_multi_bn_checkpoint
            best_ckpt = build_multi_bn_checkpoint(
                shared_state_dict=best_model.state_dict(),
                client_bn_states=valid_best_bn,
                model_name=args.model,
                num_classes=num_classes,
                in_channels=in_channels,
                img_size=int(args.img_size),
                dataset=args.dataset,
                strategy=args.strategy,
                best_round=summary.get("best_round"),
            )
            torch.save(best_ckpt, best_model_path)
            best_pth_size = os.path.getsize(best_model_path) / 1024.0
            print(
                f"  Saved Best Model Checkpoint (Multi-BN, K={len(valid_best_bn)}): "
                f"{os.path.basename(best_model_path)} ({best_pth_size:.2f} KB)"
            )
        else:
            if has_multi_bn_api and not args.server_eval:
                print(
                    f"  [Notice] Multi-BN disabled (--no-server_eval); "
                    f"saving plain state_dict for {os.path.basename(best_model_path)}."
                )
            elif use_multi_bn:
                print(
                    f"  [Notice] Model '{args.model}' has no cached BatchNorm states; "
                    f"saving plain state_dict for {os.path.basename(best_model_path)}."
                )
            torch.save(best_model.state_dict(), best_model_path)
            best_pth_size = os.path.getsize(best_model_path) / 1024.0
            print(f"  Saved Best Model Checkpoint: {os.path.basename(best_model_path)} ({best_pth_size:.2f} KB)")

    if server.parameters is not None:
        final_model = get_model(args.model, num_classes=num_classes, input_size=(args.img_size, args.img_size))
        set_parameters(final_model, parameters_to_ndarrays(server.parameters))
        final_model_path = os.path.join(save_dir, "final_model.pth")
        has_latest_bn = bool(latest_bn_states and any(latest_bn_states.values()))
        has_best_bn = bool(best_bn_states and any(best_bn_states.values()))
        final_bn_states = latest_bn_states if has_latest_bn else (best_bn_states if has_best_bn else {})
        if use_multi_bn and final_bn_states and any(final_bn_states.values()):
            valid_final_bn = {cid: sd for cid, sd in final_bn_states.items() if sd}
            from models.multi_bn import build_multi_bn_checkpoint
            final_ckpt = build_multi_bn_checkpoint(
                shared_state_dict=final_model.state_dict(),
                client_bn_states=valid_final_bn,
                model_name=args.model,
                num_classes=num_classes,
                in_channels=in_channels,
                img_size=int(args.img_size),
                dataset=args.dataset,
                strategy=args.strategy,
                best_round=None,
            )
            torch.save(final_ckpt, final_model_path)
            final_pth_size = os.path.getsize(final_model_path) / 1024.0
            print(
                f"  Saved Final Model Checkpoint (Multi-BN, K={len(valid_final_bn)}): "
                f"{os.path.basename(final_model_path)} ({final_pth_size:.2f} KB)"
            )
        else:
            if has_multi_bn_api and not args.server_eval:
                print(
                    f"  [Notice] Multi-BN disabled (--no-server_eval); "
                    f"saving plain state_dict for {os.path.basename(final_model_path)}."
                )
            elif use_multi_bn:
                print(
                    f"  [Notice] Model '{args.model}' has no cached BatchNorm states; "
                    f"saving plain state_dict for {os.path.basename(final_model_path)}."
                )
            torch.save(final_model.state_dict(), final_model_path)
            final_pth_size = os.path.getsize(final_model_path) / 1024.0
            print(f"  Saved Final Model Checkpoint: {os.path.basename(final_model_path)} ({final_pth_size:.2f} KB)")
        if best_pth_size is None:
            best_pth_size = final_pth_size

    if recorder is not None:
        recorder.set_model_info(
            model_name=args.model,
            model=initial_model,
            model_file_size_kb=best_pth_size,
        )

    extra_metadata["model"] = args.model
    if trajectory_3d_recorder is not None:
        trajectory_3d_recorder.finalize(
            extra_meta={
                "dataset": args.dataset,
                "img_size": int(args.img_size),
                "partition_path": str(args.partition_path or ""),
                "seed": int(args.seed),
                "local_epochs": int(args.local_epochs),
                "learning_rate": float(args.learning_rate),
                "momentum": float(args.momentum),
                "weight_decay": float(args.weight_decay),
                "final_global_accuracy": summary.get("final_global_accuracy"),
                "best_global_accuracy": summary.get("best_global_accuracy"),
            }
        )
    print("[Server] Generating and saving CSV metrics, comparison plots, and rich fl_results.json...")
    saved_artifacts = strategy.save_artifacts(save_dir=save_dir, extra_metadata=extra_metadata)

    print(f"\n{'='*60}")
    print(f"  FedMedAI FL Artifacts Saved Successfully!")
    print(f"{'='*60}")
    print(f"  Output Directory : {save_dir}")
    print(f"  Summary JSON     : {saved_artifacts.get('json_path')}")
    print(f"  CSV Metrics      :")
    for csv_key, csv_file in saved_artifacts.get("csv_paths", {}).items():
        print(f"    - {csv_key}: {os.path.basename(csv_file)}")
    print(f"  Comparison Plots :")
    for plot_file in saved_artifacts.get("plot_paths", []):
        print(f"    - {os.path.basename(plot_file)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
