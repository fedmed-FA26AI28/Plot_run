"""Post-process FedMedAI 3D simulation runs & render all 2D/3D mechanistic proof plots.

Reads outputs produced by `python -m experiments.run_simulation` (with `record_3d_metrics: true`
and optional `run_ideal_iid: true`) under `results/simulation/<run_name>/<dataset>/`:
  - Computes exact low-RAM chunked Gram-matrix PCA -> `client_weight_directions_r{R}.json`
    (including `ideal_iid` projected onto the exact same 3D orthonormal basis)
  - Calibrates per-client BN `Ideal Goals` (G_k*) from `ideal_iid/fedavg/final_model.pth`
    -> `paths_bn_r{R}.json` (including the green `Ideal IID (FedAvg) Path`)
  - Exports `round_metrics.csv` and `partition_counts.json`
  - Renders all 2D & 3D figures into `results/simulation/<run_name>/<dataset>/plots_3d/`:
      1. `data_partition.png` & `data_partition_ideal_iid.png`
      2. `2d_r{R}_convergence_summary.png` (Accuracy, Loss, Drift — incl. Ideal IID)
      3. `2d_r{R}_mechanistic_proof.png` (BN Reset Shock, CV Volatility, BN-Affine CV Norm, Per-Stage Drift)
      4. `3d_client_weight_directions_r{T}.png` (2x3 with `5. Ideal IID (FedAvg)` + Summary Table + `angle_variants/`)
      5. `3d_trajectories_bn_r{R}.png` (with green `Ideal IID (FedAvg) Path` + `Ideal Goals` + `angle_variants/`)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import torch
import torch.nn as nn
import yaml
from medmnist import INFO

from datasets.medmnist_code import get_medmnist_datasets
from datasets.partition import get_client_dataloader, load_partition
from models import get_model
from models.utils import is_bn_key


STRAT_LIST = [
    ("fedavg", "FedAvg"),
    ("fedbn", "FedBN"),
    ("scaffold", "SCAFFOLD"),
    ("fedbns", "FedBNS"),
]

C_GLOB = "#0F172A"
C_AXIS = "#475569"
C_GOAL = "#16A34A"
C_ERR = "#DC2626"
C_TOP4 = ["#2563EB", "#0D9488", "#EA580C", "#7C3AED"]
TOP4_MARKERS = ["o", "^", "D", "v"]
TOP4_SYMS = ["●", "▲", "◆", "▼"]
PILL = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", lw=0.9, alpha=0.96)
CARD = dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.15)

STRAT_STYLE = {
    "FedAvg":     {"color": "#64748B", "ls": "--", "mk": "o"},
    "SCAFFOLD":   {"color": "#EA580C", "ls": "-.", "mk": "^"},
    "FedBN":      {"color": "#2563EB", "ls": "-",  "mk": "s"},
    "FedBNS":     {"color": "#7C3AED", "ls": "-",  "mk": "D"},
    "Ideal_IID":  {"color": "#16A34A", "ls": ":",  "mk": "*"},
}

CLASS_PALETTE = [
    "#0D9488", "#2563EB", "#DC2626", "#F59E0B", "#7C3AED",
    "#64748B", "#16A34A", "#EC4899", "#0891B2", "#EA580C", "#4F46E5",
]

DATASET_DISPLAY = {
    "organamnist": "OrganAMNIST",
    "bloodmnist": "BloodMNIST",
    "pathmnist": "PathMNIST",
}


class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = (xs, ys, zs)

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def add_arrow3d(ax, p0, p1, color, lw=1.5, mut=10.0, alpha=0.90, ls="-", zorder=20):
    ax.add_artist(
        Arrow3D(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            [p0[2], p1[2]],
            mutation_scale=mut,
            lw=lw,
            linestyle=ls,
            arrowstyle="-|>",
            color=color,
            alpha=alpha,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def _style_2d(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")


def _dataset_title(dataset: str, img_size: int) -> str:
    base = DATASET_DISPLAY.get(dataset.lower(), dataset)
    return f"{base} {img_size}×{img_size}" if img_size >= 64 else base


def _class_names(dataset: str) -> List[str]:
    info = INFO.get(dataset.lower(), {})
    lbl_map = info.get("label", {})
    if lbl_map:
        return [f"{k}: {lbl_map[str(k)]}" for k in sorted((int(x) for x in lbl_map.keys()))]
    return [f"Class {i}" for i in range(11)]


# ──────────────────────────────────────────────────────────────────────────────
# Exact Chunked Gram-Matrix PCA (Low-RAM)
# ──────────────────────────────────────────────────────────────────────────────

def compute_3d_weight_basis_chunked(
    traj_dirs: Dict[str, Path],
    w0: np.ndarray,
    top4: List[int],
    n_clients: int,
    total_rounds: int,
    target_r: int,
    block_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    d_w = int(w0.shape[0])
    w0_f64 = w0.astype(np.float64)

    srv_maps = {
        s: np.memmap(traj_dirs[s] / "srv_ws.dat", dtype=np.float32, mode="r", shape=(total_rounds + 1, d_w))
        for s, _ in STRAT_LIST
    }
    cli_maps = {
        s: np.memmap(traj_dirs[s] / "client_ws.dat", dtype=np.float32, mode="r", shape=(n_clients, total_rounds + 1, d_w))
        for s, _ in STRAT_LIST
    }

    v_prog = np.mean([srv_maps[s][target_r].astype(np.float64) - w0_f64 for s, _ in STRAT_LIST], axis=0)
    u1 = v_prog / max(float(np.linalg.norm(v_prog)), 1e-12)

    specs: List[Tuple[str, int, int]] = []
    for s, _ in STRAT_LIST:
        for r_i in range(1, target_r + 1):
            for cid in top4:
                specs.append((s, r_i, cid))
    m_rows = len(specs)

    def load_block(start: int, end: int) -> np.ndarray:
        blk = np.empty((end - start, d_w), dtype=np.float64)
        for bi, (s, r_i, cid) in enumerate(specs[start:end]):
            d = cli_maps[s][cid, r_i].astype(np.float64) - srv_maps[s][r_i].astype(np.float64)
            d -= float(np.dot(d, u1)) * u1
            blk[bi] = d
        return blk

    G = np.zeros((m_rows, m_rows), dtype=np.float64)
    for i0 in range(0, m_rows, block_size):
        i1 = min(m_rows, i0 + block_size)
        Bi = load_block(i0, i1)
        G[i0:i1, i0:i1] = Bi @ Bi.T
        for j0 in range(i1, m_rows, block_size):
            j1 = min(m_rows, j0 + block_size)
            Bj = load_block(j0, j1)
            Gij = Bi @ Bj.T
            G[i0:i1, j0:j1] = Gij
            G[j0:j1, i0:i1] = Gij.T

    eigvals, eigvecs = np.linalg.eigh(G)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    tot_v = float(np.sum(eigvals))
    var_u2 = float(eigvals[0] / max(tot_v, 1e-12)) * 100.0
    var_u3 = float(eigvals[1] / max(tot_v, 1e-12)) * 100.0

    v0 = eigvecs[:, 0]
    v1 = eigvecs[:, 1]
    u2 = np.zeros(d_w, dtype=np.float64)
    u3 = np.zeros(d_w, dtype=np.float64)
    for i0 in range(0, m_rows, block_size):
        i1 = min(m_rows, i0 + block_size)
        Bi = load_block(i0, i1)
        u2 += v0[i0:i1] @ Bi
        u3 += v1[i0:i1] @ Bi

    u2 -= float(np.dot(u2, u1)) * u1
    u2 /= max(float(np.linalg.norm(u2)), 1e-12)
    u3 -= float(np.dot(u3, u1)) * u1 + float(np.dot(u3, u2)) * u2
    u3 /= max(float(np.linalg.norm(u3)), 1e-12)

    c0_d = (cli_maps["fedavg"][top4[0], target_r] - srv_maps["fedavg"][target_r]).astype(np.float64)
    c1_d = (cli_maps["fedavg"][top4[1], target_r] - srv_maps["fedavg"][target_r]).astype(np.float64)
    if float(np.dot(c0_d, u3)) < 0:
        u3 = -u3
    if float(np.dot(c1_d, u2)) > 0:
        u2 = -u2

    return u1, u2, u3, var_u2, var_u3


@torch.no_grad()
def calibrate_bn_on_loader(model: nn.Module, loader, device: torch.device, passes: int = 2) -> nn.Module:
    m = copy.deepcopy(model).to(device)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    for _ in range(passes):
        for xb, _ in loader:
            if xb.shape[0] < 2:
                continue
            _ = m(xb.to(device, non_blocking=True))
    m.eval()
    return m.cpu()


def flatten_bn_stats_from_model(model: nn.Module) -> np.ndarray:
    sd = model.state_dict()
    keys = [k for k in sd.keys() if is_bn_key(model, k) and (k.endswith("running_mean") or k.endswith("running_var"))]
    if not keys:
        return np.zeros((0,), dtype=np.float64)
    return np.concatenate([sd[k].detach().cpu().numpy().astype(np.float64).reshape(-1) for k in keys])


# ──────────────────────────────────────────────────────────────────────────────
# Build Compact Data Artifacts (CSV + JSON) from Recorded Simulation Runs
# ──────────────────────────────────────────────────────────────────────────────

def _load_cv_metrics_from_client_histories(strat_dir: Path) -> Dict[int, Tuple[float, float]]:
    """Recover per-round mean (cv_volatility, bn_affine_cv_norm) from client_full_histories.json."""
    hist_path = strat_dir / "client_full_histories.json"
    if not hist_path.is_file():
        return {}
    try:
        payload = json.loads(hist_path.read_text(encoding="utf-8"))
        histories = payload.get("histories", payload)
        if not isinstance(histories, dict):
            return {}
        by_r_vol: Dict[int, List[float]] = {}
        by_r_bn: Dict[int, List[float]] = {}
        for hist in histories.values():
            if not isinstance(hist, list):
                continue
            for rec in hist:
                if not isinstance(rec, dict):
                    continue
                r = int(rec.get("server_round", rec.get("round", 0)))
                if r < 1:
                    continue
                if "cv_volatility" in rec:
                    by_r_vol.setdefault(r, []).append(float(rec["cv_volatility"]))
                if "bn_affine_cv_norm" in rec:
                    by_r_bn.setdefault(r, []).append(float(rec["bn_affine_cv_norm"]))
        out: Dict[int, Tuple[float, float]] = {}
        for r in sorted(set(by_r_vol.keys()) | set(by_r_bn.keys())):
            v = float(np.mean(by_r_vol[r])) if r in by_r_vol else 0.0
            b = float(np.mean(by_r_bn[r])) if r in by_r_bn else 0.0
            out[r] = (v, b)
        return out
    except Exception:
        return {}


def _backfill_round_metrics_csv_cv(part_dir: Path, out_dir: Path) -> bool:
    """Backfill cv_volatility and bn_affine_cv_norm in round_metrics.csv if missing on early rounds."""
    csv_path = out_dir / "round_metrics.csv"
    if not csv_path.is_file():
        return False
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames or "cv_volatility" not in fieldnames:
        return False

    disp_to_key = {disp: s_key for s_key, disp in STRAT_LIST}
    updated = False
    for disp in ("SCAFFOLD", "FedBNS"):
        s_key = disp_to_key[disp]
        m_rows = [r for r in rows if r["method"] == disp and int(r["round"]) >= 1]
        if len(m_rows) < 2:
            continue
        early_nonzero = any(abs(float(r.get("cv_volatility", 0.0))) > 1e-12 for r in m_rows[:-1])
        if early_nonzero:
            continue
        cv_map = _load_cv_metrics_from_client_histories(part_dir / s_key)
        if not cv_map:
            continue
        for r in m_rows:
            rd = int(r["round"])
            if rd in cv_map:
                v, b = cv_map[rd]
                r["cv_volatility"] = f"{v:.6f}"
                r["bn_affine_cv_norm"] = f"{b:.6f}"
                updated = True

    if updated:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Backfill] Restored full per-round CV metrics from client_full_histories.json -> {csv_path}", flush=True)
    return updated


def _resolve_ideal_run_dir(
    ds_dir: Path,
    dataset: str,
    ideal_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Locate an Ideal IID run directory containing trajectory_3d/trajectory_round_metrics.json."""
    candidates: List[Path] = []
    if ideal_dir is not None:
        base = Path(ideal_dir)
        candidates.extend([
            base,
            base / "fedavg",
            base / "ideal_iid" / "fedavg",
            base / dataset / "ideal_iid" / "fedavg",
        ])
        if base.is_dir():
            for tdir in sorted(base.rglob("trajectory_3d")):
                candidates.append(tdir.parent)
    candidates.append(ds_dir / "ideal_iid" / "fedavg")

    seen = set()
    for c in candidates:
        c_res = c.resolve() if c.exists() else c
        if c_res in seen:
            continue
        seen.add(c_res)
        if (c / "trajectory_3d" / "trajectory_round_metrics.json").is_file():
            return c
    return None


def _extract_non_bn_vector_from_ckpt(ckpt_path: Path, model_name: str, num_classes: int, img_size: int) -> np.ndarray:
    model = get_model(model_name, num_classes=num_classes, input_size=(img_size, img_size))
    bn_keys = {k for k in model.state_dict().keys() if is_bn_key(model, k)}
    non_bn_param_keys = [k for k, p in model.named_parameters() if p.requires_grad and k not in bn_keys]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for field in ("model_state_dict", "shared_state_dict", "state_dict"):
        if isinstance(ckpt, dict) and field in ckpt:
            sd = ckpt[field]
            break
    else:
        sd = ckpt
    return np.concatenate([sd[k].detach().cpu().numpy().astype(np.float64).reshape(-1) for k in non_bn_param_keys])


def merge_ideal_into_existing_artifacts(
    ds_dir: Path,
    partition_mode: str,
    out_dir: Path,
    ideal_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Merge a separately-run Ideal IID folder into existing plots_3d artifacts (zero retraining).

    - Always updates round_metrics.csv and partition_counts.json with Ideal IID.
    - If plots_3d/pca_basis_r{T}.npz exists, projects Ideal IID (full .dat trajectory or final_model.pth goal)
      into the exact (u1, u2, u3) 3D weight-direction space!
    """
    wd_files = sorted(out_dir.glob("client_weight_directions_r*.json"))
    if not wd_files:
        raise FileNotFoundError(f"No client_weight_directions_r*.json found in {out_dir}")
    wd_path = wd_files[-1]
    wd_data = json.loads(wd_path.read_text(encoding="utf-8"))
    dataset = str(wd_data["dataset"])
    img_size = int(wd_data.get("img_size", 128))
    model_name = str(wd_data.get("model", "mobilenet_v3_small"))
    n_clients = int(wd_data["num_clients"])
    rounds = int(wd_data["rounds"])
    top4 = [int(c) for c in wd_data["top4_client_ids"]]
    stage_order = list(wd_data.get("stage_order", ["Stem", "Early (B1-4)", "Mid (B5-8)", "Late (B9-12)", "Classifier"]))
    num_classes = len(INFO.get(dataset.lower(), {}).get("label", {})) or 11

    ideal_run = _resolve_ideal_run_dir(ds_dir=ds_dir, dataset=dataset, ideal_dir=ideal_dir)
    if ideal_run is None:
        raise FileNotFoundError(f"Could not find Ideal IID trajectory_3d under {ideal_dir or ds_dir}")

    ideal_tdir = ideal_run / "trajectory_3d"
    ideal_meta = json.loads((ideal_tdir / "trajectory_round_metrics.json").read_text(encoding="utf-8"))

    # Verify w0 exact match against Non-IID study
    ref_w0_path = ds_dir / partition_mode / "fedavg" / "trajectory_3d" / "w0.npy"
    id_w0_path = ideal_tdir / "w0.npy"
    if ref_w0_path.is_file() and id_w0_path.is_file():
        diff_w0 = float(np.max(np.abs(np.load(ref_w0_path) - np.load(id_w0_path))))
        print(f"[Ideal-Merge] w0 max_abs_diff vs Non-IID study: {diff_w0:.3e}", flush=True)
        if diff_w0 > 1e-4:
            print("[WARNING] Ideal IID w0 differs from Non-IID study w0! Ensure both runs used the same seed.", flush=True)

    # 1. Update round_metrics.csv with Ideal_IID rows (replacing any prior Ideal_IID rows)
    csv_path = out_dir / "round_metrics.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            existing_rows = [r for r in reader if r.get("method") != "Ideal_IID"]
        new_rows = []
        for st in ideal_meta["stats"][: rounds + 1]:
            sd_map = st.get("stage_drifts", {})
            row = {
                "method": "Ideal_IID",
                "round": str(st["round"]),
                "mean_local_acc_pct": f"{st.get('mean_local_acc_pct', 0.0):.4f}",
                "weighted_local_acc_pct": f"{st.get('weighted_local_acc_pct', 0.0):.4f}",
                "worst_client_acc_pct": f"{st.get('worst_client_acc_pct', 0.0):.4f}",
                "mean_local_loss": f"{st.get('mean_local_loss', 0.0):.6f}",
                "mean_drift": f"{st.get('mean_drift', 0.0):.6f}",
                "mean_angle_deg": f"{st.get('mean_angle_deg', 0.0):.4f}",
                "update_coherence": f"{st.get('update_coherence', 1.0):.6f}",
                "srv_step_norm": f"{st.get('srv_step_norm', 0.0):.6f}",
                "bn_reset_shock": f"{st.get('bn_reset_shock', 0.0):.6f}",
                "cv_volatility": f"{st.get('cv_volatility', 0.0):.6f}",
                "bn_affine_cv_norm": f"{st.get('bn_affine_cv_norm', 0.0):.6f}",
            }
            for i, st_name in enumerate(stage_order):
                row[f"stage_{i}"] = f"{sd_map.get(st_name, 0.0):.6f}"
            new_rows.append(row)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows + new_rows)
        print(f"[Ideal-Merge] Merged Ideal_IID ({len(new_rows)} rounds) -> {csv_path}", flush=True)

    # 2. Update partition_counts.json if Ideal IID partition JSON exists
    pc_path = out_dir / "partition_counts.json"
    id_part_str = str(ideal_meta.get("partition_path", ""))
    id_part_cands = [Path(id_part_str), PROJECT_ROOT / id_part_str] if id_part_str else []
    id_part_file = next((p for p in id_part_cands if p.is_file()), None)
    if pc_path.is_file() and id_part_file is not None:
        pc = json.loads(pc_path.read_text(encoding="utf-8"))
        pdata = json.loads(id_part_file.read_text(encoding="utf-8"))
        tr_mat, ev_mat = [], []
        for cid in range(n_clients):
            cobj = pdata["clients"][str(cid)]
            cd = cobj.get("class_distribution", {})
            tr_mat.append([int(cd.get(str(k), 0)) for k in range(num_classes)])
            tcd = cobj.get("test_class_distribution", {})
            ev_mat.append([int(tcd.get(str(k), 0)) for k in range(num_classes)])
        pc["ideal_iid"] = {"train": tr_mat, "eval": ev_mat}
        pc_path.write_text(json.dumps(pc, indent=2), encoding="utf-8")
        print(f"[Ideal-Merge] Updated ideal_iid counts -> {pc_path}", flush=True)

    # 3. Project Ideal IID into saved 3D PCA basis (if pca_basis_r{T}.npz exists!)
    id_total_rounds = int(ideal_meta.get("total_rounds", rounds))
    d_w = int(ideal_meta["d_w"])
    has_dat = (ideal_tdir / "srv_ws.dat").is_file() and (ideal_tdir / "client_ws.dat").is_file()
    final_pth = ideal_run / "final_model.pth"
    w_ideal_final = _extract_non_bn_vector_from_ckpt(final_pth, model_name, num_classes, img_size) if final_pth.is_file() else None

    projected_any_3d = False
    for target_r in wd_data.get("snapshot_rounds", [rounds]):
        basis_path = out_dir / f"pca_basis_r{int(target_r)}.npz"
        if not basis_path.is_file():
            continue
        b = np.load(basis_path)
        u1 = b["u1"].astype(np.float64)
        u2 = b["u2"].astype(np.float64)
        u3 = b["u3"].astype(np.float64)
        w0_f64 = b["w0"].astype(np.float64)
        U_mat = np.column_stack([u1, u2, u3])
        snap = wd_data["snapshots"][f"r{int(target_r)}"]

        if has_dat:
            srv_mm = np.memmap(ideal_tdir / "srv_ws.dat", dtype=np.float32, mode="r", shape=(id_total_rounds + 1, d_w))
            cli_mm = np.memmap(ideal_tdir / "client_ws.dat", dtype=np.float32, mode="r", shape=(n_clients, id_total_rounds + 1, d_w))
            g3 = np.zeros((int(target_r) + 1, 3), dtype=np.float64)
            for r_i in range(int(target_r) + 1):
                g3[r_i] = (srv_mm[r_i].astype(np.float64) - w0_f64) @ U_mat
            cs3 = []
            for cid in range(n_clients):
                c_arr = np.zeros((int(target_r) + 1, 3), dtype=np.float64)
                for r_i in range(int(target_r) + 1):
                    c_arr[r_i] = (cli_mm[cid, r_i].astype(np.float64) - w0_f64) @ U_mat
                cs3.append(c_arr)
            del srv_mm, cli_mm

            stats_s = ideal_meta["stats"][: int(target_r) + 1]
            proj_drifts_top4 = [
                float(np.mean([np.linalg.norm(cs3[cid][r_i, 1:] - g3[r_i, 1:]) for cid in top4]))
                for r_i in range(int(target_r) + 1)
            ]
            half = max(1, int(target_r) // 2 + 1)
            snap["methods"]["ideal_iid"] = {
                "global": g3.tolist(),
                "clients": [c.tolist() for c in cs3],
                "round_stats": stats_s,
                "proj_drifts_top4": proj_drifts_top4,
                "late_drift_all12": float(np.mean([st["mean_drift"] for st in stats_s[half:]])),
                "late_drift_top4": float(np.mean([np.mean([st["client_drifts"][c] for c in top4]) for st in stats_s[half:]])),
                "late_coherence": float(np.mean([st["update_coherence"] for st in stats_s[half:]])),
            }
            snap["ideal_goal_end"] = g3[-1].tolist()
            projected_any_3d = True
            print(f"[Ideal-Merge] Projected full Ideal IID trajectory into R{target_r} PCA basis -> Goal={np.round(g3[-1], 3)}", flush=True)
        elif int(target_r) == rounds and w_ideal_final is not None:
            g_end_id = (w_ideal_final - w0_f64) @ U_mat
            snap["ideal_goal_end"] = g_end_id.tolist()
            projected_any_3d = True
            print(f"[Ideal-Merge] Projected Ideal IID final_model.pth into R{target_r} PCA basis -> Goal={np.round(g_end_id, 3)}", flush=True)

    if projected_any_3d:
        wd_path.write_text(json.dumps(wd_data, indent=2), encoding="utf-8")
        print(f"[Ideal-Merge] Updated 3D JSON with Ideal IID goal -> {wd_path}", flush=True)
    else:
        print(
            "[Ideal-Merge] Notice: No saved pca_basis_r*.npz found in plots_3d/, so 3D (u2, u3) Ideal Goal projection "
            "requires running the full study once with the patched analyze_3d_study.py (which saves pca_basis_r*.npz).",
            flush=True,
        )

    bn_path = out_dir / f"paths_bn_r{rounds}.json"
    bn_raw = json.loads(bn_path.read_text(encoding="utf-8")) if bn_path.exists() else build_bn_payload_without_ideal(ds_dir / partition_mode, wd_data, out_dir)
    return {"wd_data": wd_data, "bn_raw": bn_raw, "stage_order": stage_order}


def build_analysis_artifacts(
    ds_dir: Path,
    partition_mode: str,
    out_dir: Path,
    pca_block_size: int = 32,
    keep_cache: bool = False,
    ideal_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir = ds_dir / partition_mode
    traj_dirs: Dict[str, Path] = {}
    metas: Dict[str, dict] = {}

    for s_key, _ in STRAT_LIST:
        tdir = part_dir / s_key / "trajectory_3d"
        mpath = tdir / "trajectory_round_metrics.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing 3D trajectory metrics at {mpath}. Run with --record_3d_metrics.")
        traj_dirs[s_key] = tdir
        meta_obj = json.loads(mpath.read_text(encoding="utf-8"))
        if s_key in ("scaffold", "fedbns"):
            stats_list = meta_obj.get("stats", [])
            early_nz = any(abs(float(st.get("cv_volatility", 0.0))) > 1e-12 for st in stats_list[1:-1])
            if not early_nz:
                cv_map = _load_cv_metrics_from_client_histories(part_dir / s_key)
                if cv_map:
                    for st in stats_list:
                        rd = int(st.get("round", 0))
                        if rd in cv_map:
                            st["cv_volatility"], st["bn_affine_cv_norm"] = cv_map[rd]
        metas[s_key] = meta_obj

    ideal_run_dir = _resolve_ideal_run_dir(ds_dir=ds_dir, dataset=ds_dir.name, ideal_dir=ideal_dir)
    ideal_tdir = (ideal_run_dir / "trajectory_3d") if ideal_run_dir is not None else (ds_dir / "ideal_iid" / "fedavg" / "trajectory_3d")
    ideal_model_path = (ideal_run_dir / "final_model.pth") if ideal_run_dir is not None else (ds_dir / "ideal_iid" / "fedavg" / "final_model.pth")
    has_ideal = (ideal_tdir / "trajectory_round_metrics.json").exists()
    if has_ideal:
        print(f"[Ideal] Using Ideal IID run: {ideal_tdir.parent}", flush=True)
        traj_dirs["ideal_iid"] = ideal_tdir
        metas["ideal_iid"] = json.loads((ideal_tdir / "trajectory_round_metrics.json").read_text(encoding="utf-8"))

    ref_meta = metas["fedavg"]
    dataset = str(ref_meta.get("dataset", ds_dir.name))
    img_size = int(ref_meta.get("img_size", 128))
    model_name = str(ref_meta.get("model", "mobilenet_v3_small"))
    n_clients = int(ref_meta["num_clients"])
    total_rounds = int(ref_meta["total_rounds"])
    completed_rounds = min(int(m["completed_rounds"]) for m in metas.values())
    d_w = int(ref_meta["d_w"])
    d_b = int(ref_meta["d_b"])
    stage_order = list(ref_meta.get("stage_order", ["Stem", "Early (B1-4)", "Mid (B5-8)", "Late (B9-12)", "Classifier"]))
    w0 = np.load(traj_dirs["fedavg"] / "w0.npy").astype(np.float32)
    b0 = np.load(traj_dirs["fedavg"] / "b0.npy").astype(np.float32)

    # 1. Partition counts JSON (directly from partition JSONs used during simulation)
    non_iid_part_path = Path(ref_meta.get("partition_path", ""))
    train_counts = [0] * n_clients
    num_classes = len(INFO.get(dataset.lower(), {}).get("label", {})) or 11
    part_counts_payload: Dict[str, Any] = {
        "dataset": dataset,
        "img_size": img_size,
        "num_clients": n_clients,
        "num_classes": num_classes,
        "partition_mode": partition_mode,
    }

    def _extract_counts_from_part_json(p_path: Path) -> Optional[Dict[str, List[List[int]]]]:
        if not p_path.is_file():
            cand = PROJECT_ROOT / p_path
            if cand.is_file():
                p_path = cand
            else:
                return None
        pdata = json.loads(p_path.read_text(encoding="utf-8"))
        tr_mat, ev_mat = [], []
        for cid in range(n_clients):
            cobj = pdata["clients"][str(cid)]
            cd = cobj.get("class_distribution", {})
            tr_mat.append([int(cd.get(str(k), 0)) for k in range(num_classes)])
            tcd = cobj.get("test_class_distribution", {})
            ev_mat.append([int(tcd.get(str(k), 0)) for k in range(num_classes)])
        return {"train": tr_mat, "eval": ev_mat}

    ni_counts = _extract_counts_from_part_json(non_iid_part_path)
    if ni_counts is not None:
        part_counts_payload["non_iid"] = ni_counts
        train_counts = [int(sum(row)) for row in ni_counts["train"]]
    if has_ideal:
        id_part_path = Path(metas["ideal_iid"].get("partition_path", ""))
        id_counts = _extract_counts_from_part_json(id_part_path)
        if id_counts is not None:
            part_counts_payload["ideal_iid"] = id_counts
    (out_dir / "partition_counts.json").write_text(json.dumps(part_counts_payload, indent=2), encoding="utf-8")

    # 2. Save round_metrics.csv
    all_for_csv = [(disp, metas[s_key]) for s_key, disp in STRAT_LIST]
    if has_ideal:
        all_for_csv.append(("Ideal_IID", metas["ideal_iid"]))

    stage_col_names = [f"stage_{i}" for i in range(len(stage_order))]
    with (out_dir / "round_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method", "round", "mean_local_acc_pct", "weighted_local_acc_pct",
                "worst_client_acc_pct", "mean_local_loss", "mean_drift",
                "mean_angle_deg", "update_coherence", "srv_step_norm",
                "bn_reset_shock", "cv_volatility", "bn_affine_cv_norm",
                *stage_col_names,
            ]
        )
        for disp, meta in all_for_csv:
            for st in meta["stats"][: completed_rounds + 1]:
                sd_map = st.get("stage_drifts", {})
                w.writerow(
                    [
                        disp,
                        st["round"],
                        f"{st.get('mean_local_acc_pct', 0.0):.4f}",
                        f"{st.get('weighted_local_acc_pct', 0.0):.4f}",
                        f"{st.get('worst_client_acc_pct', 0.0):.4f}",
                        f"{st.get('mean_local_loss', 0.0):.6f}",
                        f"{st.get('mean_drift', 0.0):.6f}",
                        f"{st.get('mean_angle_deg', 0.0):.4f}",
                        f"{st.get('update_coherence', 1.0):.6f}",
                        f"{st.get('srv_step_norm', 0.0):.6f}",
                        f"{st.get('bn_reset_shock', 0.0):.6f}",
                        f"{st.get('cv_volatility', 0.0):.6f}",
                        f"{st.get('bn_affine_cv_norm', 0.0):.6f}",
                        *[f"{sd_map.get(st_name, 0.0):.6f}" for st_name in stage_order],
                    ]
                )

    # 3. Rank all clients by cumulative non-BN weight change across R1..R_end
    half_idx = max(1, completed_rounds // 2)
    client_ranking = []
    for cid in range(n_clients):
        step_by_s, drift_by_s, late_drift_by_s = {}, {}, {}
        for s_key, _ in STRAT_LIST:
            sts = metas[s_key]["stats"][1 : completed_rounds + 1]
            step_by_s[s_key] = float(np.sum([st["client_step_norms"][cid] for st in sts]))
            drift_by_s[s_key] = float(np.mean([st["client_drifts"][cid] for st in sts]))
            late_drift_by_s[s_key] = float(np.mean([st["client_drifts"][cid] for st in sts[half_idx:]]))
        client_ranking.append(
            {
                "client_id": cid,
                "train_samples": train_counts[cid],
                "mean_cum_local_step": float(np.mean(list(step_by_s.values()))),
                "mean_drift_all4": float(np.mean(list(drift_by_s.values()))),
                "drift_by_strategy": drift_by_s,
                "late_drift_by_strategy": late_drift_by_s,
                "step_by_strategy": step_by_s,
            }
        )
    ranked = sorted(client_ranking, key=lambda x: x["mean_cum_local_step"], reverse=True)
    top4 = [row["client_id"] for row in ranked[:4]]
    print(f"[Analyze] Selected Top-4 Most-Changing Clients: {['C' + str(c) for c in top4]}", flush=True)

    # 4. Exact 3D Weight-Direction snapshots (R20, R40, R80 or scaled)
    if completed_rounds >= 80:
        snap_rounds = sorted(set([20, 40, completed_rounds]))
    elif completed_rounds >= 4:
        snap_rounds = sorted(set([max(1, completed_rounds // 2), completed_rounds]))
    else:
        snap_rounds = [completed_rounds]

    snapshots: Dict[str, Any] = {}
    w0_f64 = w0.astype(np.float64)
    proj_keys = [s_key for s_key, _ in STRAT_LIST] + (["ideal_iid"] if has_ideal else [])

    for target_r in snap_rounds:
        print(f"[PCA] Computing exact chunked 3D weight-direction basis for R{target_r}...", flush=True)
        u1, u2, u3, var_u2, var_u3 = compute_3d_weight_basis_chunked(
            traj_dirs=traj_dirs,
            w0=w0,
            top4=top4,
            n_clients=n_clients,
            total_rounds=total_rounds,
            target_r=target_r,
            block_size=pca_block_size,
        )
        # Persist compact (~18 MB) 3D PCA basis so separately-run Ideal IID folders can be projected even after .dat cleanup
        np.savez_compressed(
            out_dir / f"pca_basis_r{target_r}.npz",
            u1=u1.astype(np.float32),
            u2=u2.astype(np.float32),
            u3=u3.astype(np.float32),
            w0=w0.astype(np.float32),
            var_u2_pct=np.float64(var_u2),
            var_u3_pct=np.float64(var_u3),
        )
        U_mat = np.column_stack([u1, u2, u3]).astype(np.float64)

        methods_snap = {}
        for s_key in proj_keys:
            srv_mm = np.memmap(traj_dirs[s_key] / "srv_ws.dat", dtype=np.float32, mode="r", shape=(total_rounds + 1, d_w))
            cli_mm = np.memmap(traj_dirs[s_key] / "client_ws.dat", dtype=np.float32, mode="r", shape=(n_clients, total_rounds + 1, d_w))
            g3 = np.zeros((target_r + 1, 3), dtype=np.float64)
            for r_i in range(target_r + 1):
                g3[r_i] = (srv_mm[r_i].astype(np.float64) - w0_f64) @ U_mat

            cs3 = []
            for cid in range(n_clients):
                c_arr = np.zeros((target_r + 1, 3), dtype=np.float64)
                for r_i in range(target_r + 1):
                    c_arr[r_i] = (cli_mm[cid, r_i].astype(np.float64) - w0_f64) @ U_mat
                cs3.append(c_arr)
            del srv_mm, cli_mm

            stats_s = metas[s_key]["stats"][: target_r + 1]
            proj_drifts_top4 = [
                float(np.mean([np.linalg.norm(cs3[cid][r_i, 1:] - g3[r_i, 1:]) for cid in top4]))
                for r_i in range(target_r + 1)
            ]
            half = max(1, target_r // 2 + 1)
            late_all = float(np.mean([st["mean_drift"] for st in stats_s[half:]]))
            late_top4 = float(np.mean([np.mean([st["client_drifts"][c] for c in top4]) for st in stats_s[half:]]))
            late_coh = float(np.mean([st["update_coherence"] for st in stats_s[half:]]))
            methods_snap[s_key] = {
                "global": g3.tolist(),
                "clients": [c.tolist() for c in cs3],
                "round_stats": stats_s,
                "proj_drifts_top4": proj_drifts_top4,
                "late_drift_all12": late_all,
                "late_drift_top4": late_top4,
                "late_coherence": late_coh,
            }

        snapshots[f"r{target_r}"] = {
            "target_round": target_r,
            "var_u2_pct": var_u2,
            "var_u3_pct": var_u3,
            "var_2d_pct": var_u2 + var_u3,
            "methods": methods_snap,
            **({"ideal_goal_end": methods_snap["ideal_iid"]["global"][-1]} if "ideal_iid" in methods_snap else {}),
        }

    wd_payload = {
        "dataset": dataset,
        "img_size": img_size,
        "model": model_name,
        "partition_mode": partition_mode,
        "num_clients": n_clients,
        "rounds": completed_rounds,
        "stage_order": stage_order,
        "top4_client_ids": top4,
        "train_counts": train_counts,
        "snapshot_rounds": snap_rounds,
        "client_ranking": ranked,
        "snapshots": snapshots,
    }
    (out_dir / f"client_weight_directions_r{completed_rounds}.json").write_text(
        json.dumps(wd_payload, indent=2), encoding="utf-8"
    )

    # 5. Build 3D BN-State + Calibrated Ideal Goals (`paths_bn_r{R}.json`)
    bn_payload = None
    if has_ideal and d_b > 0 and ideal_model_path.exists():
        print("[BN-3D] Calibrating Ideal IID (FedAvg) BN goals for Top-4 clients...", flush=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ideal_model = get_model(model_name, num_classes=num_classes, input_size=(img_size, img_size))
        ckpt = torch.load(ideal_model_path, map_location="cpu", weights_only=False)
        sd_loaded = ckpt["shared_state_dict"] if (isinstance(ckpt, dict) and "shared_state_dict" in ckpt) else ckpt
        ideal_model.load_state_dict(sd_loaded)

        train_ds, _, _, _ = get_medmnist_datasets(dataset_name=dataset, download=True, img_size=img_size)
        p_resolve = non_iid_part_path if non_iid_part_path.is_file() else (PROJECT_ROOT / non_iid_part_path)
        part_tr_map = load_partition(str(p_resolve))

        b_cal_stars = {}
        for cid in top4:
            loader_c = get_client_dataloader(train_ds, part_tr_map[cid], batch_size=128, shuffle=False, num_workers=0)
            cal_m = calibrate_bn_on_loader(ideal_model, loader_c, device=device, passes=2)
            b_cal_stars[cid] = flatten_bn_stats_from_model(cal_m)
            del cal_m

        b0_f64 = b0.astype(np.float64)
        B_stars = np.stack([b_cal_stars[cid] for cid in top4], axis=0)
        B_centered = B_stars - B_stars.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(B_centered, full_matrices=False)
        u_bn = vt[0]
        if float((B_stars[0] - b0_f64) @ u_bn) < float((B_stars[-1] - b0_f64) @ u_bn):
            u_bn = -u_bn

        srv_ends = {}
        for s_key in proj_keys:
            srv_mm = np.memmap(traj_dirs[s_key] / "srv_ws.dat", dtype=np.float32, mode="r", shape=(total_rounds + 1, d_w))
            srv_ends[s_key] = srv_mm[completed_rounds].astype(np.float64)
            del srv_mm

        w_ideal_end = srv_ends["ideal_iid"]
        v_ideal = w_ideal_end - w0_f64
        x_ideal = float(np.linalg.norm(v_ideal))
        u1_i = v_ideal / max(x_ideal, 1e-8)

        v_drift = 0.5 * (srv_ends["scaffold"] + srv_ends["fedbns"]) - 0.5 * (srv_ends["fedavg"] + srv_ends["fedbn"])
        v_drift_orth = v_drift - np.dot(v_drift, u1_i) * u1_i
        u2_i = v_drift_orth / max(float(np.linalg.norm(v_drift_orth)), 1e-8)
        if np.dot(srv_ends["fedavg"] - srv_ends["fedbns"], u2_i) > 0:
            u2_i = -u2_i
        U_i = np.column_stack([u1_i, u2_i])

        goals = {str(cid): [x_ideal, 0.0, float((b_cal_stars[cid] - b0_f64) @ u_bn)] for cid in top4}
        bn_methods = {}
        for s_key in proj_keys:
            srv_mm = np.memmap(traj_dirs[s_key] / "srv_ws.dat", dtype=np.float32, mode="r", shape=(total_rounds + 1, d_w))
            cli_mm = np.memmap(traj_dirs[s_key] / "client_ws.dat", dtype=np.float32, mode="r", shape=(n_clients, total_rounds + 1, d_w))
            s_bs = np.load(traj_dirs[s_key] / "srv_bs.npy").astype(np.float64)
            c_bs = np.load(traj_dirs[s_key] / "client_bs.npy").astype(np.float64)
            c_bs_post = np.load(traj_dirs[s_key] / "client_bs_post.npy").astype(np.float64)

            g3 = np.zeros((completed_rounds + 1, 3), dtype=np.float64)
            for r_i in range(completed_rounds + 1):
                xy = (srv_mm[r_i].astype(np.float64) - w0_f64) @ U_i
                g3[r_i] = [xy[0], xy[1], float((s_bs[r_i] - b0_f64) @ u_bn)]

            cs3_pre, cs3_post = {}, {}
            for cid in top4:
                arr_pre = np.zeros((completed_rounds + 1, 3), dtype=np.float64)
                arr_post = np.zeros((completed_rounds + 1, 3), dtype=np.float64)
                for r_i in range(completed_rounds + 1):
                    xy = (cli_mm[cid, r_i].astype(np.float64) - w0_f64) @ U_i
                    arr_pre[r_i] = [xy[0], xy[1], float((c_bs[cid, r_i] - b0_f64) @ u_bn)]
                    arr_post[r_i] = [xy[0], xy[1], float((c_bs_post[cid, r_i] - b0_f64) @ u_bn)]
                cs3_pre[str(cid)] = arr_pre
                cs3_post[str(cid)] = arr_post
            del srv_mm, cli_mm

            bn_err_pre = float(np.mean([abs(cs3_pre[str(cid)][-1, 2] - goals[str(cid)][2]) for cid in top4]))
            y_err = float(np.mean([abs(cs3_pre[str(cid)][-1, 1] - goals[str(cid)][1]) for cid in top4]))
            dist_pre = float(np.mean([np.linalg.norm(cs3_pre[str(cid)][-1] - np.array(goals[str(cid)])) for cid in top4]))
            full_w_dist = float(np.linalg.norm(srv_ends[s_key] - w_ideal_end))
            st_e = metas[s_key]["stats"][completed_rounds]
            top4_acc = float(np.mean([st_e["client_accs_pct"][c] for c in top4]))
            f_glob = metas[s_key].get("final_global_accuracy")
            glob_pct = float(f_glob) * 100.0 if (f_glob is not None and float(f_glob) <= 1.0) else float(f_glob or 0.0)
            bn_methods[s_key] = {
                "global": g3.tolist(),
                "clients_pre": {k: v.tolist() for k, v in cs3_pre.items()},
                "clients_post": {k: v.tolist() for k, v in cs3_post.items()},
                "mean_local_acc_pct": st_e["mean_local_acc_pct"],
                "mean_local_loss": st_e["mean_local_loss"],
                "top4_local_acc_pct": top4_acc,
                "global_acc_pct": glob_pct,
                "full_w_dist_to_ideal": full_w_dist,
                "y_err": y_err,
                "bn_err_pre": bn_err_pre,
                "dist_pre": dist_pre,
            }

        bn_payload = {
            "dataset": dataset,
            "img_size": img_size,
            "model": model_name,
            "partition_mode": partition_mode,
            "num_clients": n_clients,
            "rounds": completed_rounds,
            "top4_client_ids": top4,
            "train_counts": train_counts,
            "ideal_local_acc_pct": metas["ideal_iid"]["stats"][completed_rounds]["mean_local_acc_pct"],
            "ideal_local_loss": metas["ideal_iid"]["stats"][completed_rounds]["mean_local_loss"],
            "goals": goals,
            "methods": bn_methods,
        }
        (out_dir / f"paths_bn_r{completed_rounds}.json").write_text(
            json.dumps(bn_payload, indent=2), encoding="utf-8"
        )

    if bn_payload is None and d_b > 0:
        bn_payload = build_bn_payload_without_ideal(part_dir=part_dir, wd_data=wd_payload, out_dir=out_dir)

    # 6. Clean up large temporary float32 `.dat` weight memmaps unless --keep-cache is passed
    if not keep_cache:
        removed_mb = 0.0
        for s_key in proj_keys:
            for p in traj_dirs[s_key].glob("*.dat"):
                removed_mb += p.stat().st_size / (1024**2)
                p.unlink(missing_ok=True)
        if removed_mb > 0:
            print(f"[Cleanup] Freed {removed_mb / 1024.0:.2f} GB temporary weight memmap cache.", flush=True)

    return {"wd_data": wd_payload, "bn_raw": bn_payload, "stage_order": stage_order}


# ──────────────────────────────────────────────────────────────────────────────
# Clean, Simple-Titled 2D & 3D Plotting Suite
# ──────────────────────────────────────────────────────────────────────────────

def _draw_partition_panel(ax: plt.Axes, counts: np.ndarray, class_names: List[str], ylabel: str, title: str) -> None:
    _style_2d(ax)
    ax.xaxis.grid(False)
    n_clients, n_classes = counts.shape
    x = np.arange(n_clients)
    bottom = np.zeros(n_clients, dtype=np.float64)
    totals = counts.sum(axis=1)
    y_max = max(float(totals.max()), 1.0)

    for cls_id in range(n_classes):
        vals = counts[:, cls_id]
        ax.bar(
            x, vals, bottom=bottom, width=0.68,
            color=CLASS_PALETTE[cls_id % len(CLASS_PALETTE)],
            edgecolor="white", linewidth=0.6,
            label=class_names[cls_id] if cls_id < len(class_names) else f"Class {cls_id}",
            zorder=3,
        )
        bottom += vals

    for cid in range(n_clients):
        ax.text(
            x[cid], totals[cid] + y_max * 0.018, f"{int(totals[cid]):,}",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"C{cid}" for cid in range(n_clients)], fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, y_max * 1.15)
    ax.set_xlabel("Client", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold", color="#0F172A")
    ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=9)


def plot_data_partitions(out_dir: Path) -> None:
    pc_path = out_dir / "partition_counts.json"
    if not pc_path.exists():
        return
    pc = json.loads(pc_path.read_text(encoding="utf-8"))
    ds_title = _dataset_title(pc["dataset"], int(pc.get("img_size", 128)))
    cls_names = _class_names(pc["dataset"])

    for split_key, fname, suffix, title_color in [
        ("non_iid", "data_partition.png", "Data Partition", "#0F172A"),
        ("ideal_iid", "data_partition_ideal_iid.png", "Ideal IID Partition", "#15803D"),
    ]:
        if split_key not in pc:
            continue
        tr_counts = np.array(pc[split_key]["train"], dtype=int)
        ev_counts = np.array(pc[split_key]["eval"], dtype=int)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=220)
        fig.patch.set_facecolor("white")
        _draw_partition_panel(ax1, tr_counts, cls_names, "Samples", f"A. Train Split ({int(tr_counts.sum()):,})")
        _draw_partition_panel(ax2, ev_counts, cls_names, "Samples", f"B. Evaluation Split ({int(ev_counts.sum()):,})")
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="center right", bbox_to_anchor=(0.992, 0.49),
            frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
            fontsize=8.2, title=f"Classes ({len(cls_names)})", title_fontsize=8.8,
        )
        fig.suptitle(f"{ds_title} — {suffix}", fontsize=12.6, fontweight="bold", color=title_color, y=0.97)
        fig.subplots_adjust(left=0.06, right=0.825, bottom=0.12, top=0.85, wspace=0.22)
        out = out_dir / fname
        fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"Saved: {out}")


def plot_2d_convergence(out_dir: Path, ds_title: str, rounds: int) -> None:
    rows_by_m: Dict[str, List[dict]] = {}
    with (out_dir / "round_metrics.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_by_m.setdefault(row["method"], []).append(row)
    for k in rows_by_m:
        rows_by_m[k].sort(key=lambda r: int(r["round"]))

    half_r = max(1, rounds // 2 + 1)
    has_ideal = "Ideal_IID" in rows_by_m
    order = ["FedAvg", "SCAFFOLD", "FedBN", "FedBNS"] + (["Ideal_IID"] if has_ideal else [])

    def late_drift(m: str) -> float:
        vals = [float(r["mean_drift"]) for r in rows_by_m[m] if int(r["round"]) >= half_r]
        return float(np.mean(vals)) if vals else 0.0

    ld_avg, ld_scaf, ld_bns = late_drift("FedAvg"), late_drift("SCAFFOLD"), late_drift("FedBNS")
    pct_vs_avg = (1.0 - ld_bns / max(ld_avg, 1e-12)) * 100.0
    pct_vs_scaf = (1.0 - ld_bns / max(ld_scaf, 1e-12)) * 100.0
    max_drift = max(float(r["mean_drift"]) for m in order for r in rows_by_m[m] if int(r["round"]) >= 1)
    max_loss = max(float(r["mean_local_loss"]) for m in order for r in rows_by_m[m] if int(r["round"]) >= 1)

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), dpi=220)
    fig.patch.set_facecolor("white")
    panels = [
        (0, "mean_local_acc_pct", "Mean Local Accuracy (%)", f"A. Local Accuracy (R1 → R{rounds})", (0, 104), "lower right"),
        (1, "mean_local_loss", "Mean Local Loss ($E$)", f"B. Local Loss (R1 → R{rounds})", (0, min(max(2.6, max_loss * 1.08), 5.0)), "upper right"),
        (2, "mean_drift", r"Non-BN Client Drift $\|w_k - w_{\mathrm{srv}}\|_2$", f"C. Client Parameter Drift (R1 → R{rounds})", (0, max(max_drift * 1.15, 0.2)), "upper right"),
    ]
    markevery = max(1, rounds // 8)

    for ax_i, col_key, ylabel, title, ylim, leg_loc in panels:
        ax = axes[ax_i]
        _style_2d(ax)
        for m in order:
            st = STRAT_STYLE[m]
            rows_r = [r for r in rows_by_m[m] if int(r["round"]) >= 1]
            rs = [int(r["round"]) for r in rows_r]
            ys = [float(r[col_key]) for r in rows_r]
            disp = "Ideal IID" if m == "Ideal_IID" else m
            end_v = ys[-1]
            lbl = f"{disp} (R{rounds}: {end_v:.2f}%)" if ax_i == 0 else f"{disp} (R{rounds}: {end_v:.3f})"
            ax.plot(
                rs, np.clip(ys, ylim[0], ylim[1]), color=st["color"], ls=st["ls"],
                lw=2.6 if m == "FedBNS" else 2.1, marker=st["mk"],
                markersize=6.2 if m == "Ideal_IID" else 4.8,
                markevery=markevery, zorder=10 if m == "FedBNS" else 8, label=lbl,
            )

        if ax_i == 2 and rounds >= 4:
            ax.axvspan(half_r, rounds, color="#F3E8FF", alpha=0.35, zorder=1)
            ax.text(
                0.5 * (half_r + rounds), ylim[1] * 0.58,
                f"Late Half (R{half_r}–R{rounds})\nFedBNS: −{pct_vs_avg:.1f}% vs FedAvg\n−{pct_vs_scaf:.1f}% vs SCAFFOLD",
                fontsize=7.7, fontweight="bold", color="#6D28D9", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#C4B5FD", lw=0.9, alpha=0.95),
                zorder=12,
            )

        ax.set_xlim(0, rounds + max(1, rounds * 0.025))
        ax.set_ylim(*ylim)
        ax.set_xlabel("Communication Round", fontsize=10.2, fontweight="bold", color="#0F172A")
        ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=9)
        ax.legend(loc=leg_loc, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.0)

    fig.suptitle(f"{ds_title} — Convergence & Drift", fontsize=12.4, fontweight="bold", color="#0F172A", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out = out_dir / f"2d_r{rounds}_convergence_summary.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_2d_bn_drift_analysis(out_dir: Path, ds_title: str, rounds: int, stage_order: List[str]) -> None:
    rows_by_m: Dict[str, List[dict]] = {}
    with (out_dir / "round_metrics.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_by_m.setdefault(row["method"], []).append(row)
    for k in rows_by_m:
        rows_by_m[k].sort(key=lambda r: int(r["round"]))

    half_r = max(1, rounds // 2 + 1)
    markevery = max(1, rounds // 8)
    has_ideal = "Ideal_IID" in rows_by_m
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: BN Reset Shock
    ax = axes[0, 0]
    _style_2d(ax)
    for m in ["FedAvg", "SCAFFOLD", "FedBN", "FedBNS"] + (["Ideal_IID"] if has_ideal else []):
        st = STRAT_STYLE[m]
        disp = "Ideal IID" if m == "Ideal_IID" else m
        rs = [int(r["round"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        ys = [float(r["bn_reset_shock"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        late_v = float(np.mean([float(r["bn_reset_shock"]) for r in rows_by_m[m] if int(r["round"]) >= half_r]))
        ax.plot(rs, ys, color=st["color"], ls=st["ls"], lw=2.4 if m == "FedBNS" else 2.0,
                marker=st["mk"], markersize=5.8 if m == "Ideal_IID" else 4.5, markevery=markevery,
                label=f"{disp} (Late: {late_v:.2f})")
    ax.set_title("A. BN Reset Shock", fontsize=11.0, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Communication Round", fontsize=9.8, fontweight="bold")
    ax.set_ylabel(r"$\|b_k^{\mathrm{pre}} - b_k^{\mathrm{post}}\|_2$", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3)

    # Panel B: Non-BN Control Variate Volatility (SCAFFOLD vs FedBNS)
    ax = axes[0, 1]
    _style_2d(ax)
    for m in ("SCAFFOLD", "FedBNS"):
        st = STRAT_STYLE[m]
        rs = [int(r["round"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        ys = [float(r["cv_volatility"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        late_v = float(np.mean([float(r["cv_volatility"]) for r in rows_by_m[m] if int(r["round"]) >= half_r]))
        ax.plot(rs, ys, color=st["color"], ls=st["ls"], lw=2.5 if m == "FedBNS" else 2.1,
                marker=st["mk"], markersize=5.0, markevery=markevery, label=f"{m} (Late: {late_v:.3f})")
    ax.set_title("B. Non-BN Control Variate Volatility", fontsize=11.0, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Communication Round", fontsize=9.8, fontweight="bold")
    ax.set_ylabel(r"Mean $\|c_k^{\mathrm{new}} - c_k^{\mathrm{old}}\|_2$ (Non-BN)", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel C: BN-Affine Control Variate Norm (SCAFFOLD vs FedBNS)
    ax = axes[1, 0]
    _style_2d(ax)
    for m in ("SCAFFOLD", "FedBNS"):
        st = STRAT_STYLE[m]
        rs = [int(r["round"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        ys = [float(r["bn_affine_cv_norm"]) for r in rows_by_m[m] if int(r["round"]) >= 1]
        late_v = float(np.mean([float(r["bn_affine_cv_norm"]) for r in rows_by_m[m] if int(r["round"]) >= half_r]))
        ax.plot(rs, ys, color=st["color"], ls=st["ls"], lw=2.5 if m == "FedBNS" else 2.1,
                marker=st["mk"], markersize=5.0, markevery=markevery, label=f"{m} (Late: {late_v:.4f})")
    ax.set_title("C. BN-Affine Control Variate Norm", fontsize=11.0, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Communication Round", fontsize=9.8, fontweight="bold")
    ax.set_ylabel(r"Mean $\|c_{k,\mathrm{BN}}\|_2$", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5)

    # Panel D: Per-Stage Late Non-BN Drift
    ax = axes[1, 1]
    _style_2d(ax)
    x = np.arange(len(stage_order))
    methods_d = ["FedAvg", "SCAFFOLD", "FedBN", "FedBNS"] + (["Ideal_IID"] if has_ideal else [])
    width = 0.80 / len(methods_d)
    for idx_m, m in enumerate(methods_d):
        st = STRAT_STYLE[m]
        disp = "Ideal IID" if m == "Ideal_IID" else m
        vals = [
            float(np.mean([float(r[f"stage_{i}"]) for r in rows_by_m[m] if int(r["round"]) >= half_r]))
            for i in range(len(stage_order))
        ]
        offset = (idx_m - (len(methods_d) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, color=st["color"], alpha=0.90, label=disp, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n") for s in stage_order], fontsize=9.0, fontweight="bold")
    ax.set_ylabel(f"Late-Half (R{half_r}–R{rounds}) Mean Non-BN Drift", fontsize=9.8, fontweight="bold")
    ax.set_title("D. Per-Stage Non-BN Drift", fontsize=11.0, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)

    fig.suptitle(f"{ds_title} — BN & Drift Analysis", fontsize=12.4, fontweight="bold", color="#0F172A", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out = out_dir / f"2d_r{rounds}_mechanistic_proof.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_3d_weight_directions(
    wd_data: dict,
    out_dir: Path,
    target_round: int,
    elev: int = 23,
    azim: int = -118,
    out_override: Optional[Path] = None,
    show_ideal_panel: bool = True,
) -> None:
    snap = wd_data["snapshots"][f"r{target_round}"]
    methods = snap["methods"]
    top4 = [int(c) for c in wd_data["top4_client_ids"]]
    train_counts = wd_data["train_counts"]
    var_u2 = float(snap["var_u2_pct"])
    var_u3 = float(snap["var_u3_pct"])
    n_clients = int(wd_data["num_clients"])
    ds_title = _dataset_title(wd_data["dataset"], int(wd_data.get("img_size", 128)))

    has_ideal_method = "ideal_iid" in methods
    has_ideal = has_ideal_method and show_ideal_panel
    g_ideal_end: Optional[np.ndarray] = None
    if "ideal_goal_end" in snap and snap["ideal_goal_end"] is not None:
        g_ideal_end = np.array(snap["ideal_goal_end"], dtype=np.float64)
    elif has_ideal_method:
        g_ideal_end = np.array(methods["ideal_iid"]["global"][-1], dtype=np.float64)
    has_goal_dir = g_ideal_end is not None

    plot_method_keys = ["fedavg", "fedbn", "scaffold", "fedbns"] + (["ideal_iid"] if has_ideal else [])
    all_pts = np.vstack([
        np.vstack([methods[k]["global"]] + [methods[k]["clients"][cid] for cid in top4])
        for k in plot_method_keys
    ])
    x_min = min(-0.35, float(np.min(all_pts[:, 0])) - 0.25)
    x_max = max(float(np.max(all_pts[:, 0])) * 1.15, 0.8)
    y_min = float(np.min(all_pts[:, 1])) - 0.30
    y_max = float(np.max(all_pts[:, 1])) + 0.35
    z_min = float(np.min(all_pts[:, 2])) - 0.28
    z_max = float(np.max(all_pts[:, 2])) + 0.38
    z_span = max(z_max - z_min, 1e-4)

    u_ideal: Optional[np.ndarray] = None
    ray_tip: Optional[np.ndarray] = None
    max_r_yz = 0.0
    for k in plot_method_keys:
        m = methods[k]
        g_end_k = np.array(m["global"][-1])
        for cid in top4:
            c_end = np.array(m["clients"][cid][-1])
            max_r_yz = max(max_r_yz, float(np.linalg.norm(c_end[1:] - g_end_k[1:])))
    if has_goal_dir and g_ideal_end is not None:
        u_ideal = g_ideal_end / max(float(np.linalg.norm(g_ideal_end)), 1e-12)
        ray_tip = (x_max * 0.91 / max(float(u_ideal[0]), 1e-12)) * u_ideal
        for k in plot_method_keys:
            g_e = np.array(methods[k]["global"][-1], dtype=np.float64)
            ray_at_x = (g_e[0] / max(float(u_ideal[0]), 1e-12)) * u_ideal
            max_r_yz = max(max_r_yz, float(np.linalg.norm(ray_at_x[1:] - g_e[1:])))
    inset_lim = max(max_r_yz * 1.38, 0.15)

    if target_round >= 60:
        branch_rounds = sorted(set([1, 10, 25, 50, target_round]))
        drop_rounds = sorted(set([1, 20, 40, 60, target_round]))
        spine_arrows = [r for r in (10, 30, 55, 75) if r <= target_round]
        dot_step = 10
    elif target_round >= 20:
        branch_rounds = sorted(set([1, max(2, target_round // 5), target_round // 2, (3 * target_round) // 4, target_round]))
        drop_rounds = sorted(set([1, target_round // 4, target_round // 2, (3 * target_round) // 4, target_round]))
        spine_arrows = [r for r in (max(2, target_round // 6), target_round // 2, max(2, target_round - 4)) if r <= target_round]
        dot_step = 5
    else:
        branch_rounds = sorted(set([1, target_round]))
        drop_rounds = sorted(set([1, target_round]))
        spine_arrows = [target_round] if target_round >= 2 else []
        dot_step = 1

    if has_ideal:
        fig = plt.figure(figsize=(24.2, 15.0), dpi=220)
        configs = [
            ("fedavg",    "1. FedAvg"),
            ("fedbn",     "2. FedBN"),
            ("scaffold",  "3. SCAFFOLD"),
            ("fedbns",    "4. FedBNS"),
            ("ideal_iid", "5. Ideal IID (FedAvg)"),
        ]
        panel_rects = [
            [0.012, 0.485, 0.318, 0.425],
            [0.341, 0.485, 0.318, 0.425],
            [0.670, 0.485, 0.318, 0.425],
            [0.012, 0.032, 0.318, 0.425],
            [0.341, 0.032, 0.318, 0.425],
        ]
    else:
        fig = plt.figure(figsize=(18.6, 15.8), dpi=220)
        configs = [
            ("fedavg",   "1. FedAvg"),
            ("fedbn",    "2. FedBN"),
            ("scaffold", "3. SCAFFOLD"),
            ("fedbns",   "4. FedBNS"),
        ]
        panel_rects = [
            [0.015, 0.485, 0.475, 0.425],
            [0.505, 0.485, 0.475, 0.425],
            [0.015, 0.035, 0.475, 0.425],
            [0.505, 0.035, 0.475, 0.425],
        ]
    fig.patch.set_facecolor("white")

    for idx, (key, title) in enumerate(configs):
        rect = panel_rects[idx]
        ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
        ax.set_facecolor("white")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        ax.set_box_aspect((1.50, 1.08, 1.06))
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)

        zf = z_min + 0.04 * z_span
        x_ticks = np.linspace(0.0, x_max * 0.90, 5)
        y_ticks = np.linspace(y_min * 0.88, y_max * 0.88, 5)
        fx = [0.0, x_ticks[-1], x_ticks[-1], 0.0, 0.0]
        fy = [y_ticks[0], y_ticks[0], y_ticks[-1], y_ticks[-1], y_ticks[0]]
        ax.plot(fx, fy, [zf] * 5, color="#CBD5E1", lw=1.0, zorder=1)
        for xt in x_ticks[1:-1]:
            ax.plot([xt, xt], [y_ticks[0], y_ticks[-1]], [zf, zf], color="#E2E8F0", lw=0.75, ls=":", zorder=1)
        for yt in y_ticks[1:-1]:
            ax.plot([0.0, x_ticks[-1]], [yt, yt], [zf, zf], color="#E2E8F0", lw=0.75, ls=":", zorder=1)
        ax.plot([0.0, x_ticks[-1]], [0.0, 0.0], [zf, zf], color="#94A3B8", lw=0.95, ls="--", alpha=0.55, zorder=2)

        add_arrow3d(ax, [0.0, 0.0, 0.0], [x_max * 0.96, 0.0, 0.0], C_AXIS, lw=1.35, mut=11.0, alpha=0.85, zorder=4)
        ax.plot([0.0, 0.0], [y_min * 0.86, 0.0], [0.0, 0.0], color=C_AXIS, lw=1.15, alpha=0.65, zorder=4)
        add_arrow3d(ax, [0.0, 0.0, 0.0], [0.0, y_max * 0.92, 0.0], C_AXIS, lw=1.35, mut=11.0, alpha=0.85, zorder=4)
        ax.plot([0.0, 0.0], [0.0, 0.0], [zf, 0.0], color=C_AXIS, lw=1.15, alpha=0.65, zorder=4)
        add_arrow3d(ax, [0.0, 0.0, 0.0], [0.0, 0.0, z_max * 0.96], C_AXIS, lw=1.35, mut=11.0, alpha=0.85, zorder=4)

        if azim >= -100:
            ax.text(x_max * 0.90, 0.0, 0.14 * z_span, "$x$ (Global Progress $u_1$)", fontsize=8.0, fontweight="bold", color="#334155", ha="center", va="bottom")
        else:
            ax.text(x_max * 0.96, 0.0, 0.09 * z_span, "$x$ (Global Progress $u_1$)", fontsize=8.0, fontweight="bold", color="#334155", ha="left", va="bottom")
        ax.text(-0.22, y_max * 0.98, -0.05 if elev >= 30 else 0.08, f"$y$ (Top-4 Drift $u_2$, {var_u2:.0f}%)",
                fontsize=7.8, fontweight="bold", color="#334155", ha="right", va="bottom")
        ax.text(0.0, 0.0, z_max * 1.05, f"$z$ (Top-4 Drift $u_3$, {var_u3:.0f}%)",
                fontsize=7.8, fontweight="bold", color="#334155", ha="center", va="bottom")

        m = methods[key]
        g_pts = np.array(m["global"])
        c_pts_list = [np.array(m["clients"][cid]) for cid in top4]

        ax.plot(g_pts[:, 0], g_pts[:, 1], np.full(len(g_pts), zf), color="#64748B", lw=1.2, ls=":", alpha=0.55, zorder=3)
        for rd in drop_rounds:
            gp = g_pts[rd]
            ax.plot([gp[0], gp[0]], [gp[1], gp[1]], [zf, gp[2]], color="#94A3B8", lw=0.85, ls=":", alpha=0.55, zorder=4)
            ax.scatter([gp[0]], [gp[1]], [zf], color="#94A3B8", s=12, alpha=0.55, zorder=4, depthshade=False)

        ax.plot(g_pts[:, 0], g_pts[:, 1], g_pts[:, 2], color=C_GLOB, lw=2.8, alpha=0.92, solid_capstyle="round", zorder=16)
        for r_a in spine_arrows:
            p0, p1 = g_pts[max(0, r_a - 2)], g_pts[r_a]
            if np.linalg.norm(p1 - p0) > 0.04:
                add_arrow3d(ax, p0, p1, C_GLOB, lw=2.0, mut=10.0, alpha=0.90, zorder=18)

        for slot, cid in enumerate(top4):
            c_pts = c_pts_list[slot]
            col = C_TOP4[slot]
            mk = TOP4_MARKERS[slot]
            ax.plot(c_pts[:, 0], c_pts[:, 1], c_pts[:, 2], color=col, lw=1.65, alpha=0.80, solid_capstyle="round", zorder=11 + slot)
            dot_idxs = [r for r in range(dot_step, target_round, dot_step)]
            if dot_idxs:
                ax.scatter(c_pts[dot_idxs, 0], c_pts[dot_idxs, 1], c_pts[dot_idxs, 2],
                           color=col, edgecolors="white", lw=0.55, s=18, alpha=0.82, zorder=13 + slot, depthshade=False)
            for r_b in branch_rounds:
                p_from, p_to = g_pts[r_b - 1], c_pts[r_b]
                if np.linalg.norm(p_to - p_from) > 0.04:
                    is_last = (r_b == target_round)
                    add_arrow3d(ax, p_from, p_to, col, lw=2.0 if is_last else 1.25, mut=11.0 if is_last else 8.2,
                                alpha=0.94 if is_last else 0.66, zorder=22 if is_last else 14 + slot)
            end = c_pts[-1]
            ax.scatter([end[0]], [end[1]], [end[2]], color="white", marker=mk, edgecolors="#0F172A", lw=1.0, s=165, zorder=26, depthshade=False)
            ax.scatter([end[0]], [end[1]], [end[2]], color=col, marker=mk, edgecolors="white", lw=1.2, s=105, zorder=27, depthshade=False)

        g_end = g_pts[-1]
        ax.scatter([g_end[0]], [g_end[1]], [g_end[2]], color="white", marker="s", edgecolors="#0F172A", lw=1.25, s=185, zorder=28, depthshade=False)
        ax.scatter([g_end[0]], [g_end[1]], [g_end[2]], color=C_GLOB, marker="s", edgecolors="white", lw=1.3, s=118, zorder=29, depthshade=False)

        goal_ang_deg = 0.0
        d_ideal_yz = np.zeros(2, dtype=np.float64)
        if has_goal_dir and g_ideal_end is not None and u_ideal is not None and ray_tip is not None:
            g_norm = max(float(np.linalg.norm(g_end)), 1e-12)
            goal_ang_deg = float(np.degrees(np.arccos(np.clip(np.dot(g_end / g_norm, u_ideal), -1.0, 1.0))))
            ray_at_x = (g_end[0] / max(float(u_ideal[0]), 1e-12)) * u_ideal
            d_ideal_yz = ray_at_x[1:] - g_end[1:]
            ax.plot([0.0, g_ideal_end[0]], [0.0, g_ideal_end[1]], [0.0, g_ideal_end[2]],
                    color=C_GOAL, lw=2.0, ls="--", alpha=0.88, zorder=19)
            add_arrow3d(ax, g_ideal_end, ray_tip, C_GOAL, lw=2.0, mut=13.0, alpha=0.92, ls="--", zorder=25)
            ax.plot([g_ideal_end[0], g_ideal_end[0]], [g_ideal_end[1], g_ideal_end[1]], [zf, g_ideal_end[2]],
                    color=C_GOAL, lw=0.85, ls=":", alpha=0.55, zorder=5)
            ax.scatter([g_ideal_end[0]], [g_ideal_end[1]], [zf], color=C_GOAL, s=16, alpha=0.55, zorder=5, depthshade=False)
            ax.scatter([g_ideal_end[0]], [g_ideal_end[1]], [g_ideal_end[2]],
                       color=C_GOAL, marker="*", edgecolors="#0F172A", lw=0.85, s=240, zorder=31, depthshade=False)
            lbl_pos = (ray_tip[0] + 0.02 * x_max, ray_tip[1], ray_tip[2] + 0.16 * z_span)
            ax.plot([ray_tip[0], lbl_pos[0]], [ray_tip[1], lbl_pos[1]], [ray_tip[2], lbl_pos[2] - 0.02 * z_span],
                    color=C_GOAL, lw=0.85, ls=":", alpha=0.78, zorder=26)
            ax.text(
                lbl_pos[0], lbl_pos[1], lbl_pos[2],
                f"Ideal R{target_round} Goal Dir",
                fontsize=6.9, fontweight="bold", color="#15803D", ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.85, alpha=0.95),
                zorder=32,
            )

        yz_rel = np.array([c_pts_list[s][-1, 1:] - g_end[1:] for s in range(4)])
        ang_order = np.argsort(np.arctan2(yz_rel[:, 1], yz_rel[:, 0]))
        hull_pts = np.array([c_pts_list[s][-1] for s in ang_order])
        hull_loop = np.vstack([hull_pts, hull_pts[0:1]])
        ax.plot(hull_loop[:, 0], hull_loop[:, 1], hull_loop[:, 2], color="#DC2626", lw=1.25, ls="--", alpha=0.75, zorder=24)

        ax.scatter([0.0], [0.0], [0.0], color="#1E293B", edgecolors="white", lw=1.6, s=105, zorder=30, depthshade=False)
        ax.text(-0.30, 0.30, -0.26, "R0 Start", fontsize=7.8, fontweight="bold", color="#0F172A", ha="right", va="top", bbox=PILL, zorder=31)

        st_end = m["round_stats"][-1]
        late_all = float(m["late_drift_all12"])
        late_top4 = float(m["late_drift_top4"])
        late_coh = float(m["late_coherence"])
        r_proj_end = float(m["proj_drifts_top4"][-1])
        end_top4_drift = float(np.mean([st_end["client_drifts"][c] for c in top4]))
        top4_acc = float(np.mean([st_end["client_accs_pct"][c] for c in top4]))

        def fmt_pt(pt):
            return f"({pt[0]:.2f}, {pt[1]:+.2f}, {pt[2]:+.2f})"

        line1 = (
            f"All-{n_clients} Acc = {st_end['mean_local_acc_pct']:.2f}% (Top-4 = {top4_acc:.2f}%, Loss = {st_end['mean_local_loss']:.3f})  |  "
            f"R{target_round} Drift = {st_end['mean_drift']:.3f}  |  Late Drift = {late_all:.3f}"
        )
        line2 = (
            f"Top-4 (C{top4[0]},C{top4[1]},C{top4[2]},C{top4[3]}): R{target_round} Drift = {end_top4_drift:.3f}  |  "
            f"Late = {late_top4:.3f}  |  Fan r_yz = {r_proj_end:.3f}  |  Coh = {late_coh:.3f}"
        )
        goal_tag = f" [Goal ∠={goal_ang_deg:.2f}°]" if has_goal_dir else ""
        line3 = f"R{target_round}  ■ G {fmt_pt(g_end)}{goal_tag} | {TOP4_SYMS[0]} C{top4[0]} {fmt_pt(c_pts_list[0][-1])} | {TOP4_SYMS[1]} C{top4[1]} {fmt_pt(c_pts_list[1][-1])}"
        line4 = f"{TOP4_SYMS[2]} C{top4[2]} {fmt_pt(c_pts_list[2][-1])} | {TOP4_SYMS[3]} C{top4[3]} {fmt_pt(c_pts_list[3][-1])}"
        note = f"{line1}\n{line2}\n{line3}\n{line4}"

        ax.text2D(0.50, 0.955, title, transform=ax.transAxes, ha="center", va="top",
                  fontsize=10.8, fontweight="bold", color="#15803D" if key == "ideal_iid" else "#0F172A")
        ax.text2D(0.50, 0.004, note, transform=ax.transAxes, ha="center", va="bottom",
                  fontsize=6.4 if has_ideal else 7.2, fontweight="bold", color="#0F172A", linespacing=1.32, bbox=CARD)

        in_w, in_h = (0.088, 0.122) if has_ideal else (0.122, 0.122)
        in_x = rect[0] + rect[2] - in_w - (0.008 if has_ideal else 0.012)
        in_y = rect[1] + (0.095 if has_ideal else 0.080)
        ax_in = fig.add_axes([in_x, in_y, in_w, in_h])
        ax_in.set_facecolor("#F8FAFC")
        ax_in.set_aspect("equal", adjustable="box")
        ax_in.set_xlim(-inset_lim, inset_lim)
        ax_in.set_ylim(-inset_lim, inset_lim)
        for sp in ax_in.spines.values():
            sp.set_color("#94A3B8")
            sp.set_linewidth(1.0)
        ax_in.axhline(0.0, color="#CBD5E1", lw=0.8, ls=":")
        ax_in.axvline(0.0, color="#CBD5E1", lw=0.8, ls=":")
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.add_patch(Circle((0, 0), inset_lim * 0.88, fill=False, ec="#CBD5E1", lw=0.8, ls=":"))
        ax_in.add_patch(Circle((0, 0), max(r_proj_end, inset_lim * 0.025), fill=True, fc="#FEE2E2", ec="#DC2626", lw=1.1, ls="--", alpha=0.48, zorder=2))
        for slot, cid in enumerate(top4):
            d_yz = c_pts_list[slot][-1, 1:] - g_end[1:]
            col = C_TOP4[slot]
            norm_v = float(np.linalg.norm(d_yz))
            if norm_v > inset_lim * 0.02:
                ax_in.annotate("", xy=(d_yz[0], d_yz[1]), xytext=(0.0, 0.0),
                               arrowprops=dict(arrowstyle="-|>,head_length=0.48,head_width=0.28", color=col, lw=1.8, shrinkA=0, shrinkB=0), zorder=5)
            ax_in.scatter([d_yz[0]], [d_yz[1]], color=col, marker=TOP4_MARKERS[slot], edgecolors="white", lw=0.7, s=42, zorder=6)
            if norm_v > inset_lim * 0.10:
                ax_in.text(d_yz[0] + 0.17 * inset_lim * (d_yz[0] / norm_v), d_yz[1] + 0.17 * inset_lim * (d_yz[1] / norm_v),
                           f"C{cid}", fontsize=6.8, fontweight="bold", color=col, ha="center", va="center", zorder=8)
        ax_in.scatter([0.0], [0.0], color=C_GLOB, marker="s", edgecolors="white", lw=0.8, s=42, zorder=7)
        if has_goal_dir:
            g_off = float(np.linalg.norm(d_ideal_yz))
            if g_off > inset_lim * 0.04:
                ax_in.plot([0.0, d_ideal_yz[0]], [0.0, d_ideal_yz[1]],
                           color=C_GOAL, lw=1.25, ls="--", alpha=0.85, zorder=7)
            ax_in.scatter([d_ideal_yz[0]], [d_ideal_yz[1]], color=C_GOAL, marker="*",
                          edgecolors="#0F172A", lw=0.65, s=115, zorder=8)
            if g_off > inset_lim * 0.12:
                ax_in.text(d_ideal_yz[0] - 0.06 * inset_lim, d_ideal_yz[1] + 0.18 * inset_lim, "Goal",
                           fontsize=6.4, fontweight="bold", color="#15803D", ha="center", va="center", zorder=9)
        ax_in.set_title(f"R{target_round} Top-4 $(y,z)$ Drift Fan\nMean $r_{{yz}}$ = {r_proj_end:.3f}", fontsize=7.25, fontweight="bold", color="#0F172A", pad=3)
        ax_in.text(0.96, 0.04, "$+y→$", transform=ax_in.transAxes, fontsize=6.2, color="#64748B", ha="right", va="bottom")
        ax_in.text(0.04, 0.96, "$↑+z$", transform=ax_in.transAxes, fontsize=6.2, color="#64748B", ha="left", va="top")

    if has_ideal:
        ax_tbl = fig.add_axes([0.678, 0.070, 0.304, 0.360])
        ax_tbl.axis("off")
        ax_tbl.set_title(f"R{target_round} Summary Comparison", fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
        col_labels = ["Method", "Acc (%)", "Loss", f"R{target_round} Drift", "Late Drift", "Fan r_yz", "Late Coh", "Goal ∠"]
        table_rows, row_colors = [], []
        for k_row, lbl_row, bg in [
            ("fedavg", "FedAvg", "#F8FAFC"),
            ("fedbn", "FedBN", "#EFF6FF"),
            ("scaffold", "SCAFFOLD", "#FFF7ED"),
            ("fedbns", "FedBNS", "#F5F3FF"),
            ("ideal_iid", "Ideal IID", "#F0FDF4"),
        ]:
            mm = methods[k_row]
            st_r = mm["round_stats"][-1]
            g_r = np.array(mm["global"][-1], dtype=np.float64)
            ang_r = float(np.degrees(np.arccos(np.clip(
                np.dot(g_r / max(float(np.linalg.norm(g_r)), 1e-12), u_ideal), -1.0, 1.0
            )))) if u_ideal is not None else 0.0
            table_rows.append([
                lbl_row,
                f"{st_r['mean_local_acc_pct']:.2f}",
                f"{st_r['mean_local_loss']:.3f}",
                f"{st_r['mean_drift']:.3f}",
                f"{float(mm['late_drift_all12']):.3f}",
                f"{float(mm['proj_drifts_top4'][-1]):.3f}",
                f"{float(mm['late_coherence']):.3f}",
                f"{ang_r:.2f}°",
            ])
            row_colors.append([bg] * len(col_labels))
        tbl = ax_tbl.table(cellText=table_rows, colLabels=col_labels, cellColours=row_colors,
                           colColours=["#E2E8F0"] * len(col_labels), loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.9)
        tbl.scale(1.0, 2.05)
        for (r_t, _), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r_t == 0:
                cell.set_text_props(weight="bold", color="#0F172A")
            elif r_t == 4:
                cell.set_text_props(weight="bold", color="#6D28D9")
            elif r_t == 5:
                cell.set_text_props(weight="bold", color="#15803D")

    handles = [Line2D([0], [0], color=C_GLOB, lw=2.8, marker="s", markersize=8.0, markeredgecolor="white", label=f"Global Spine (R{target_round} = ■)")]
    for slot, cid in enumerate(top4):
        handles.append(Line2D([0], [0], color=C_TOP4[slot], lw=2.1, marker=TOP4_MARKERS[slot], markersize=8.0,
                              markeredgecolor="white", label=f"C{cid} (n={train_counts[cid]:,}, {TOP4_SYMS[slot]})"))
    handles.append(Line2D([0], [0], color="#DC2626", lw=1.4, ls="--", label=f"R{target_round} Drift Hull"))
    if has_goal_dir:
        handles.append(Line2D([0], [0], color=C_GOAL, lw=2.0, ls="--", marker="*", markersize=11.0,
                              markerfacecolor=C_GOAL, markeredgecolor="#0F172A",
                              label=f"Ideal IID R{target_round} Goal Direction (★)"))

    fig.suptitle(f"{ds_title} — 3D Weight Directions (R{target_round})", fontsize=12.4, fontweight="bold", color="#0F172A", y=0.986)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(handles),
               frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)
    out_path = out_override or (out_dir / f"3d_client_weight_directions_r{target_round}.png")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


def build_bn_payload_without_ideal(
    part_dir: Path,
    wd_data: dict,
    out_dir: Path,
) -> Optional[dict]:
    """Build 3D BN-State trajectories directly from saved BN .npy files + R_end (u1, u2) coords."""
    rounds = int(wd_data["rounds"])
    snap_key = f"r{rounds}"
    if snap_key not in wd_data.get("snapshots", {}):
        return None
    snap = wd_data["snapshots"][snap_key]
    top4 = [int(c) for c in wd_data["top4_client_ids"]]
    train_counts = wd_data["train_counts"]
    n_clients = int(wd_data["num_clients"])

    b0_path = part_dir / "fedavg" / "trajectory_3d" / "b0.npy"
    if not b0_path.is_file():
        return None
    b0 = np.load(b0_path).astype(np.float64)
    if b0.size == 0:
        return None

    # Uncentered PC1 of R_end Top-4 client BN deltas (b_k - b_0) across all 4 strategies
    b_rows = []
    for s_key, _ in STRAT_LIST:
        cb_p = part_dir / s_key / "trajectory_3d" / "client_bs.npy"
        if not cb_p.is_file():
            return None
        cb = np.load(cb_p).astype(np.float64)
        for cid in top4:
            b_rows.append(cb[cid, rounds] - b0)
    B_all = np.stack(b_rows, axis=0)
    _, sv, vt = np.linalg.svd(B_all, full_matrices=False)
    u_bn = vt[0]
    if float(np.mean(B_all @ u_bn)) < 0:
        u_bn = -u_bn
    bn_var_pct = float((sv[0] ** 2) / max(float(np.sum(sv ** 2)), 1e-12) * 100.0)

    half = max(1, rounds // 2 + 1)
    bn_methods: Dict[str, Any] = {}
    for s_key, _ in STRAT_LIST:
        tdir = part_dir / s_key / "trajectory_3d"
        s_bs = np.load(tdir / "srv_bs.npy").astype(np.float64)
        c_bs = np.load(tdir / "client_bs.npy").astype(np.float64)
        c_bs_post = np.load(tdir / "client_bs_post.npy").astype(np.float64)

        m_wd = snap["methods"][s_key]
        g_wd = np.array(m_wd["global"], dtype=np.float64)
        g3 = np.zeros((rounds + 1, 3), dtype=np.float64)
        g3[:, 0] = g_wd[: rounds + 1, 0]
        g3[:, 1] = g_wd[: rounds + 1, 1]
        g3[:, 2] = (s_bs[: rounds + 1] - b0) @ u_bn

        cs3_pre, cs3_post = {}, {}
        for cid in top4:
            c_wd = np.array(m_wd["clients"][cid], dtype=np.float64)
            arr_pre = np.zeros((rounds + 1, 3), dtype=np.float64)
            arr_post = np.zeros((rounds + 1, 3), dtype=np.float64)
            arr_pre[:, 0] = c_wd[: rounds + 1, 0]
            arr_pre[:, 1] = c_wd[: rounds + 1, 1]
            arr_pre[:, 2] = (c_bs[cid, : rounds + 1] - b0) @ u_bn
            arr_post[:, 0] = c_wd[: rounds + 1, 0]
            arr_post[:, 1] = c_wd[: rounds + 1, 1]
            arr_post[:, 2] = (c_bs_post[cid, : rounds + 1] - b0) @ u_bn
            cs3_pre[str(cid)] = arr_pre.tolist()
            cs3_post[str(cid)] = arr_post.tolist()

        stats_s = m_wd["round_stats"]
        st_e = stats_s[-1]
        top4_acc = float(np.mean([st_e["client_accs_pct"][c] for c in top4]))
        late_bn_shock = float(np.mean([st.get("bn_reset_shock", 0.0) for st in stats_s[half:]]))
        bn_methods[s_key] = {
            "global": g3.tolist(),
            "clients_pre": cs3_pre,
            "clients_post": cs3_post,
            "mean_local_acc_pct": float(st_e["mean_local_acc_pct"]),
            "mean_local_loss": float(st_e["mean_local_loss"]),
            "top4_local_acc_pct": top4_acc,
            "r_end_drift": float(st_e["mean_drift"]),
            "late_drift_all12": float(m_wd["late_drift_all12"]),
            "late_coherence": float(m_wd["late_coherence"]),
            "late_bn_shock": late_bn_shock,
        }

    bn_payload = {
        "dataset": wd_data["dataset"],
        "img_size": int(wd_data.get("img_size", 128)),
        "model": wd_data["model"],
        "partition_mode": wd_data["partition_mode"],
        "num_clients": n_clients,
        "rounds": rounds,
        "top4_client_ids": top4,
        "train_counts": train_counts,
        "has_ideal_goals": False,
        "bn_var_pct": bn_var_pct,
        "var_u2_pct": float(snap.get("var_u2_pct", 0.0)),
        "goals": {},
        "methods": bn_methods,
    }
    (out_dir / f"paths_bn_r{rounds}.json").write_text(json.dumps(bn_payload, indent=2), encoding="utf-8")
    print(f"[BN-3D] Built 3D BN-State trajectories (without Ideal Goals; u_BN captures {bn_var_pct:.1f}% BN energy).", flush=True)
    return bn_payload


def plot_3d_bn_traj(bn_raw: dict, elev: int, azim: int, desc: str, out_path: Path) -> None:
    top4 = [int(c) for c in bn_raw["top4_client_ids"]]
    train_counts = bn_raw["train_counts"]
    methods = bn_raw["methods"]
    rounds = int(bn_raw["rounds"])
    n_clients = int(bn_raw["num_clients"])
    ds_title = _dataset_title(bn_raw["dataset"], int(bn_raw.get("img_size", 128)))
    raw_goals = bn_raw.get("goals") or {}
    has_goals = bool(raw_goals)
    goals = {cid: np.array(raw_goals[str(cid)]) for cid in top4} if has_goals else {}

    all_pts = np.vstack(
        (list(goals.values()) if has_goals else [])
        + [np.vstack([m["global"]] + [m["clients_pre"][str(cid)] for cid in top4]) for m in methods.values()]
    )
    x_min = min(-0.45, float(np.min(all_pts[:, 0])) - 0.3)
    x_max = max(float(np.max(all_pts[:, 0])) * (1.24 if has_goals else 1.18), 1.0)
    y_abs = max(abs(float(np.min(all_pts[:, 1]))), abs(float(np.max(all_pts[:, 1]))), 0.5)
    y_lim = y_abs * 1.32
    y_min, y_max = -y_lim, y_lim
    z_data_max = max(float(np.max(all_pts[:, 2])), 1.0)
    z_min = min(-0.08 * z_data_max, float(np.min(all_pts[:, 2])) - 0.05 * z_data_max)
    z_max = z_data_max * 1.18
    z_span = max(z_max - z_min, 1e-4)

    az_rad = np.radians(azim)
    rx, ry = -np.sin(az_rad), np.cos(az_rad)
    gx_pole = float(goals[top4[0]][0]) if has_goals else float(np.max(all_pts[:, 0]))
    goal_label_pos = {}
    if has_goals:
        sorted_by_gz = sorted(top4, key=lambda c: float(goals[c][2]))
        z_lo_g = z_min + (0.35 if elev >= 38 else 0.25) * z_span
        z_slots_g = np.linspace(z_lo_g, z_max * 0.96, len(top4))
        goal_label_pos = {cid: (gx_pole + 0.85 * rx, 0.0 + 0.45 * ry, float(z_slots_g[i])) for i, cid in enumerate(sorted_by_gz)}

    favg_g = np.array(methods["fedavg"]["global"])
    favg_cs = {cid: np.array(methods["fedavg"]["clients_pre"][str(cid)]) for cid in top4}
    ideal_g = np.array(methods["ideal_iid"]["global"]) if "ideal_iid" in methods else None
    bn_var_pct = float(bn_raw.get("bn_var_pct", 0.0))
    var_u2_pct = float(bn_raw.get("var_u2_pct", 0.0))

    fig = plt.figure(figsize=(18.4, 15.6), dpi=220)
    fig.patch.set_facecolor("white")
    configs = [("fedavg", "1. FedAvg"), ("fedbn", "2. FedBN"), ("scaffold", "3. SCAFFOLD"), ("fedbns", "4. FedBNS")]
    mark_idxs = [i for i in (rounds // 5, (2 * rounds) // 5, (3 * rounds) // 5, (4 * rounds) // 5) if 0 < i < rounds]

    def plot_curve(ax, pts, color, marker="o", lw=2.1, zorder=12):
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=lw, alpha=0.88, solid_capstyle="round", zorder=zorder)
        if mark_idxs:
            ax.scatter(pts[mark_idxs, 0], pts[mark_idxs, 1], pts[mark_idxs, 2], color=color, edgecolors="white",
                       lw=0.6, s=18, alpha=0.84, zorder=zorder + 1, depthshade=False)
        end = pts[-1]
        ax.scatter([end[0]], [end[1]], [end[2]], color="white", marker=marker, edgecolors="#0F172A", lw=1.05, s=160, zorder=26, depthshade=False)
        ax.scatter([end[0]], [end[1]], [end[2]], color=color, marker=marker, edgecolors="white", lw=1.25, s=102, zorder=27, depthshade=False)

    for idx, (key, title) in enumerate(configs, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", computed_zorder=False)
        ax.set_facecolor("white")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        ax.set_box_aspect((1.55, 1.08, 1.12))
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)

        x_plane = max(gx_pole + 0.70, x_max * 0.85) if has_goals else x_max * 0.90
        y_plane = y_lim * 0.84
        px = [0.0, x_plane, x_plane, 0.0, 0.0]
        py = [-y_plane, -y_plane, y_plane, y_plane, -y_plane]
        ax.plot(px, py, [0.0] * 5, color="#CBD5E1", lw=1.05, zorder=1)
        for xt in np.linspace(x_plane * 0.25, x_plane * 0.90, 4):
            ax.plot([xt, xt], [-y_plane, y_plane], [0.0, 0.0], color="#E2E8F0", lw=0.75, ls=":", zorder=1)
        ax.plot([0.0, x_plane], [0.0, 0.0], [0.0, 0.0], color="#94A3B8", lw=1.2, ls="--", zorder=2)

        add_arrow3d(ax, [0.0, 0.0, 0.0], [x_plane + 0.04 * x_max, 0.0, 0.0], C_AXIS, lw=1.25, mut=10.0, alpha=0.88, zorder=3)
        add_arrow3d(ax, [0.0, 0.0, 0.0], [0.0, y_plane + 0.08 * y_lim, 0.0], C_AXIS, lw=1.25, mut=10.0, alpha=0.88, zorder=3)
        add_arrow3d(ax, [0.0, 0.0, 0.0], [0.0, -y_plane - 0.08 * y_lim, 0.0], C_AXIS, lw=1.25, mut=10.0, alpha=0.88, zorder=3)
        ax.plot([0.0, 0.0], [0.0, 0.0], [z_min + 0.02 * z_span, 0.0], color=C_AXIS, lw=1.05, alpha=0.65, zorder=3)
        add_arrow3d(ax, [0.0, 0.0, 0.0], [0.0, 0.0, z_max - 0.02 * z_span], C_AXIS, lw=1.25, mut=10.0, alpha=0.88, zorder=3)

        y_lbl = "$+y$ (Skew Drift)" if has_goals else (f"$+y$ (Top-4 Drift $u_2$, {var_u2_pct:.0f}%)" if var_u2_pct > 0 else "$+y$ (Client Drift $u_2$)")
        z_lbl = "$z$ (BN Layer State $u_{BN}$)" if (has_goals or bn_var_pct <= 0) else f"$z$ (BN Layer State $u_{{BN}}$, {bn_var_pct:.0f}%)"
        ax.text(x_plane + 0.05 * x_max, -0.08 * y_lim, -0.03 * z_span, "$x$ (Task Weight $u_1$)", fontsize=8.3, fontweight="bold", color="#334155", ha="left", va="top")
        ax.text(-0.02 * x_max, y_plane + 0.14 * y_lim, -0.04 * z_span, y_lbl, fontsize=7.9, fontweight="bold", color="#334155", ha="right", va="top")
        ax.text(0.02 * x_max, -y_plane - 0.12 * y_lim, -0.01 * z_span, "$-y$", fontsize=7.9, fontweight="bold", color="#475569", ha="center", va="top")
        ax.text(0.0, 0.0, z_max + 0.02 * z_span, z_lbl, fontsize=8.4, fontweight="bold", color="#334155", ha="center", va="bottom")

        if key != "fedavg":
            ax.plot(favg_g[:, 0], favg_g[:, 1], favg_g[:, 2], color="#94A3B8", lw=1.1, ls="--", alpha=0.40, zorder=5)
            for cid in top4:
                fc = favg_cs[cid]
                ax.plot(fc[:, 0], fc[:, 1], fc[:, 2], color="#94A3B8", lw=0.90, ls=":", alpha=0.32, zorder=5)
        if ideal_g is not None:
            ax.plot(ideal_g[:, 0], ideal_g[:, 1], ideal_g[:, 2], color=C_GOAL, lw=1.7, ls=":", alpha=0.80, zorder=14)
            ax.scatter([ideal_g[-1, 0]], [ideal_g[-1, 1]], [ideal_g[-1, 2]],
                       marker="P", s=90, color=C_GOAL, edgecolors="white", lw=0.9, zorder=22, depthshade=False)

        if has_goals:
            z_hi_g = max(float(g[2]) for g in goals.values())
            ax.plot([gx_pole, gx_pole], [0.0, 0.0], [0.0, z_hi_g], color=C_GOAL, lw=1.35, ls=":", alpha=0.72, zorder=20)
            ax.scatter([gx_pole], [0.0], [0.0], color=C_GOAL, s=24, alpha=0.60, zorder=20, depthshade=False)
            for slot, cid in enumerate(top4):
                g = goals[cid]
                col = C_TOP4[slot]
                ax.scatter([g[0]], [g[1]], [g[2]], marker="*", s=275, color=C_GOAL, edgecolors=col, lw=1.3, zorder=24 + slot * 0.1, depthshade=False)
                lx, ly, lz = goal_label_pos[cid]
                ax.plot([g[0], lx], [g[1], ly], [g[2], lz], color=col, ls="--", lw=0.9, alpha=0.78, zorder=23)
                ax.text(lx, ly, lz, f"Ideal $G_{cid}^*$ ({g[0]:.2f}, 0.00, {g[2]:+.2f})",
                        fontsize=7.2, fontweight="bold", color=C_GOAL, ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, lw=0.95, alpha=0.96), zorder=28)

        m = methods[key]
        g_pts = np.array(m["global"])
        ax.plot(g_pts[:, 0], g_pts[:, 1], np.zeros(len(g_pts)), color="#475569", lw=1.35, ls=":", alpha=0.58, zorder=4)
        plot_curve(ax, g_pts, C_GLOB, marker="s", lw=2.7, zorder=15)

        c_ends = {}
        for slot, cid in enumerate(top4):
            c_pts = np.array(m["clients_pre"][str(cid)])
            c_ends[cid] = c_pts[-1]
            plot_curve(ax, c_pts, C_TOP4[slot], marker=TOP4_MARKERS[slot], lw=2.0, zorder=11 + slot)
            ax.plot([c_pts[-1, 0], c_pts[-1, 0]], [c_pts[-1, 1], c_pts[-1, 1]], [0.0, c_pts[-1, 2]],
                    color=C_TOP4[slot], lw=0.80, ls=":", alpha=0.45, zorder=6)
            if has_goals:
                g = goals[cid]
                ax.plot([c_pts[-1, 0], g[0]], [c_pts[-1, 1], g[1]], [c_pts[-1, 2], g[2]], color=C_ERR, lw=1.3, ls="--", alpha=0.72, zorder=19)

        g_end = g_pts[-1]
        gx_p, gy_p, gz_p = g_end[0] + 0.04 * x_max, -y_plane * 1.12, z_min + 0.06 * z_span
        ax.plot([g_end[0], gx_p], [g_end[1], gy_p], [g_end[2], gz_p], color=C_GLOB, lw=0.85, ls=":", alpha=0.72, zorder=22)
        ax.text(gx_p, gy_p, gz_p, f"Global ({g_end[0]:.2f}, {g_end[1]:+.2f}, {g_end[2]:+.2f})",
                fontsize=7.0, fontweight="bold", color=C_GLOB, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#475569", lw=0.95, alpha=0.96), zorder=29)

        c_order_z = sorted(top4, key=lambda c: float(c_ends[c][2]))
        shelf_lo = 0.48 if (not has_goals and elev >= 28) else 0.38
        shelf_zs = np.linspace(z_min + shelf_lo * z_span, z_max * 0.96, len(top4))
        tx_left, ty_left = -0.06 * x_max * rx, -0.14 * y_lim * ry
        if not has_goals:
            # Place neat right-side or left-side callouts cleanly outside the trajectories
            tx_left, ty_left = -0.05 * x_max * rx, -0.12 * y_lim * ry
        for rank_z, cid in enumerate(c_order_z):
            slot = top4.index(cid)
            col = C_TOP4[slot]
            end_pt = c_ends[cid]
            tz = float(shelf_zs[rank_z])
            ax.plot([end_pt[0], tx_left], [end_pt[1], ty_left], [end_pt[2], tz], color=col, lw=0.78, ls=":", alpha=0.68, zorder=21)
            ax.text(tx_left, ty_left, tz, f"C{cid} ({end_pt[0]:.2f}, {end_pt[1]:+.2f}, {end_pt[2]:+.2f})",
                    fontsize=6.9, fontweight="bold", color=col, ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=col, lw=0.9, alpha=0.96), zorder=29)

        ax.scatter([0.0], [0.0], [0.0], color="#1E293B", edgecolors="white", lw=1.6, s=100, zorder=30, depthshade=False)
        ax.text(-0.04 * x_max * rx, -0.10 * y_lim * ry, -0.06 * z_span, "R0 Start", fontsize=7.8, fontweight="bold", color="#0F172A", ha="right", va="top", bbox=PILL, zorder=31)

        if has_goals:
            dists = [float(np.linalg.norm(c_ends[cid] - goals[cid])) for cid in top4]
            mean_d = float(np.mean(dists))
            line1 = f"All-{n_clients} Local Acc = {m['mean_local_acc_pct']:.2f}% (Loss = {m['mean_local_loss']:.3f})  |  Top-4 Acc = {m['top4_local_acc_pct']:.2f}%  |  Global = {m.get('global_acc_pct', 0.0):.2f}%"
            line2 = f"y (Skew) err = {m['y_err']:.2f}  |  BN err = {m['bn_err_pre']:.2f}  |  Mean Dist to Ideal Goals = {mean_d:.2f}  |  ||w - w*|| = {m['full_w_dist_to_ideal']:.2f}"
            line3 = (
                f"Dist to G*:  d(C{top4[0]},G{top4[0]}*)={dists[0]:.2f} | "
                f"d(C{top4[1]},G{top4[1]}*)={dists[1]:.2f} | "
                f"d(C{top4[2]},G{top4[2]}*)={dists[2]:.2f} | "
                f"d(C{top4[3]},G{top4[3]}*)={dists[3]:.2f}"
            )
        else:
            line1 = f"All-{n_clients} Local Acc = {m['mean_local_acc_pct']:.2f}% (Loss = {m['mean_local_loss']:.3f})  |  Top-4 Acc = {m['top4_local_acc_pct']:.2f}%  |  R{rounds} Drift = {m['r_end_drift']:.3f}"
            line2 = f"Late Drift = {m['late_drift_all12']:.3f}  |  BN Reset Shock = {m['late_bn_shock']:.2f}  |  Late Coherence = {m['late_coherence']:.3f}"
            line3 = (
                f"R{rounds} BN State z:  Global = {g_end[2]:+.2f} | "
                + " | ".join(f"C{cid} = {c_ends[cid][2]:+.2f}" for cid in top4)
            )
        ax.text2D(0.50, 0.968, title, transform=ax.transAxes, ha="center", va="top", fontsize=10.8, fontweight="bold", color="#0F172A")
        ax.text2D(0.50, 0.008, f"{line1}\n{line2}\n{line3}", transform=ax.transAxes, ha="center", va="bottom",
                  fontsize=7.4, fontweight="bold", color="#0F172A", linespacing=1.35, bbox=CARD)

    handles = [Line2D([0], [0], color=C_GLOB, lw=2.8, marker="s", markersize=8.0, markeredgecolor="white", label=f"Global: R0 → R{rounds}")]
    for slot, cid in enumerate(top4):
        handles.append(Line2D([0], [0], color=C_TOP4[slot], lw=2.2, marker=TOP4_MARKERS[slot], markersize=8.0,
                              markeredgecolor="white", label=f"C{cid} (n={train_counts[cid]:,}, {TOP4_SYMS[slot]})"))
    if has_goals:
        handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor=C_GOAL, markeredgecolor="#0F172A",
                              markersize=14, label=f"Ideal Goals ($G_{top4[0]}^*, G_{top4[1]}^*, G_{top4[2]}^*, G_{top4[3]}^*$)"))
        handles.append(Line2D([0], [0], color=C_ERR, lw=1.6, ls="--", label="Gap to Ideal Goals"))
    if ideal_g is not None:
        handles.append(Line2D([0], [0], color=C_GOAL, lw=1.9, ls=":", marker="P", markersize=7.5,
                              markeredgecolor="white", label="Ideal IID (FedAvg) Path"))
    handles.append(Line2D([0], [0], color="#94A3B8", lw=1.4, ls="--", alpha=0.75, label="FedAvg Ghost"))

    title_suffix = f" ({desc})" if desc else ""
    fig.suptitle(f"{ds_title} — 3D BN Trajectories (R{rounds}){title_suffix}", fontsize=12.4, fontweight="bold", color="#0F172A", y=0.992)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.966), ncol=len(handles) if not has_goals else (5 if ideal_g is not None else 4),
               frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.1)
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.020, top=0.900, wspace=0.02, hspace=0.12)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze FedMedAI 3D simulation metrics & render all 2D/3D plots.")
    p.add_argument("--config", type=Path, default=None, help="Simulation YAML config (resolves sim-dir, dataset, partition).")
    p.add_argument("--sim-dir", type=Path, default=None, help="Simulation output directory (e.g. results/simulation/<name>).")
    p.add_argument("--dataset", type=str, default=None, help="Dataset name (default: read from config or auto-detect).")
    p.add_argument("--partition", type=str, default=None, help="Non-IID partition mode (default: read from config or auto-detect).")
    p.add_argument("--pca-block-size", type=int, default=32, help="Block size for low-RAM PCA Gram matrix.")
    p.add_argument("--keep-cache", action="store_true", help="Keep raw float32 .dat weight memmaps after PCA.")
    p.add_argument("--plots-only", action="store_true", help="Skip PCA/calibration and re-render plots from saved JSON/CSV.")
    p.add_argument("--ideal-dir", type=Path, default=None, help="Optional separate folder containing an Ideal IID run.")
    p.add_argument("--merge-ideal", action="store_true", help="Merge --ideal-dir into existing plots_3d artifacts using saved pca_basis_r*.npz.")
    p.add_argument("--no-ideal-panel", action="store_true", help="Keep 2x2 layout (overlay Ideal Goal Direction ray without Panel 5).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = {}
    if args.config is not None and args.config.is_file():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    if args.sim_dir is not None:
        sim_dir = args.sim_dir
    else:
        base_out = Path(cfg.get("output_dir", "results/simulation"))
        name = cfg.get("name")
        sim_dir = (base_out / name) if name else base_out

    dataset = args.dataset
    if dataset is None:
        raw_ds = cfg.get("datasets", cfg.get("dataset"))
        if isinstance(raw_ds, list) and raw_ds:
            dataset = str(raw_ds[0])
        elif isinstance(raw_ds, str):
            dataset = raw_ds
        else:
            ds_cands = [d.name for d in sim_dir.iterdir() if d.is_dir()]
            dataset = ds_cands[0]

    ds_dir = sim_dir / dataset
    partition = args.partition
    if partition is None:
        raw_p = cfg.get("partitions", cfg.get("partition"))
        if isinstance(raw_p, list) and raw_p:
            partition = str(raw_p[0])
        elif isinstance(raw_p, str):
            partition = raw_p
        else:
            p_cands = [d.name for d in ds_dir.iterdir() if d.is_dir() and d.name not in ("ideal_iid", "plots_3d")]
            partition = p_cands[0]

    out_dir = ds_dir / "plots_3d"
    ang_dir = out_dir / "angle_variants"
    ang_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_ideal:
        res = merge_ideal_into_existing_artifacts(
            ds_dir=ds_dir,
            partition_mode=partition,
            out_dir=out_dir,
            ideal_dir=args.ideal_dir,
        )
        wd_data = res["wd_data"]
        bn_raw = res["bn_raw"]
        stage_order = res["stage_order"]
    elif args.plots_only:
        _backfill_round_metrics_csv_cv(ds_dir / partition, out_dir)
        wd_files = sorted(out_dir.glob("client_weight_directions_r*.json"))
        wd_data = json.loads(wd_files[-1].read_text(encoding="utf-8"))
        rounds = int(wd_data["rounds"])
        bn_path = out_dir / f"paths_bn_r{rounds}.json"
        bn_raw = json.loads(bn_path.read_text(encoding="utf-8")) if bn_path.exists() else build_bn_payload_without_ideal(ds_dir / partition, wd_data, out_dir)
        stage_order = list(wd_data.get("stage_order", ["Stem", "Early (B1-4)", "Mid (B5-8)", "Late (B9-12)", "Classifier"]))
    else:
        res = build_analysis_artifacts(
            ds_dir=ds_dir,
            partition_mode=partition,
            out_dir=out_dir,
            pca_block_size=args.pca_block_size,
            keep_cache=args.keep_cache,
            ideal_dir=args.ideal_dir,
        )
        wd_data = res["wd_data"]
        bn_raw = res["bn_raw"]
        stage_order = res["stage_order"]

    rounds = int(wd_data["rounds"])
    ds_title = _dataset_title(wd_data["dataset"], int(wd_data.get("img_size", 128)))
    show_ideal_panel = not args.no_ideal_panel

    plot_data_partitions(out_dir)
    plot_2d_convergence(out_dir, ds_title, rounds)
    plot_2d_bn_drift_analysis(out_dir, ds_title, rounds, stage_order)

    for target_r in wd_data.get("snapshot_rounds", [rounds]):
        tr = int(target_r)
        plot_3d_weight_directions(wd_data, out_dir, tr, elev=23, azim=-118, show_ideal_panel=show_ideal_panel)
        snap_tr = wd_data["snapshots"].get(f"r{tr}", {})
        if show_ideal_panel and ("ideal_iid" in snap_tr.get("methods", {}) or snap_tr.get("ideal_goal_end") is not None):
            plot_3d_weight_directions(
                wd_data, out_dir, tr, elev=23, azim=-118,
                out_override=out_dir / f"3d_client_weight_directions_r{tr}_2x2_goal.png",
                show_ideal_panel=False,
            )
    plot_3d_weight_directions(wd_data, out_dir, rounds, elev=34, azim=-108, out_override=ang_dir / f"wd_r{rounds}_elev34_azim-108.png", show_ideal_panel=show_ideal_panel)
    plot_3d_weight_directions(wd_data, out_dir, rounds, elev=24, azim=-92, out_override=ang_dir / f"wd_r{rounds}_elev24_azim-92.png", show_ideal_panel=show_ideal_panel)

    if bn_raw is not None:
        plot_3d_bn_traj(bn_raw, 30, -114, "", out_dir / f"3d_trajectories_bn_r{rounds}.png")
        for fname, el, az, desc in [
            (f"bn_r{rounds}_view1_elev30_azim-114.png", 30, -114, "View 1"),
            (f"bn_r{rounds}_view2_elev20_azim-126.png", 20, -126, "View 2"),
            (f"bn_r{rounds}_view3_elev42_azim-108.png", 42, -108, "View 3"),
            (f"bn_r{rounds}_view4_elev24_azim-92.png",  24,  -92, "View 4"),
        ]:
            plot_3d_bn_traj(bn_raw, el, az, desc, ang_dir / fname)

    print(f"\nAll 2D & 3D study outputs saved under: {out_dir}")


if __name__ == "__main__":
    main()
