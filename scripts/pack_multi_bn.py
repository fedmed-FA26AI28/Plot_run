"""Offline CLI tool to pack a shared FedBN/FedBNS backbone and per-client BN checkpoints
into a single self-contained Multi-BN Wrapper `.pth` checkpoint.

Examples:
    python scripts/pack_multi_bn.py --run_dir results/federated/my_fedbn_run
    python scripts/pack_multi_bn.py --run_dir results/federated/my_fedbn_run --which final --output packed.pth
    python scripts/pack_multi_bn.py --shared_ckpt best_model.pth --client_ckpts clients/ --output multi_bn.pth
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.medmnist_code import parse_image_size
from inference.engine import extract_state_dict_and_meta, inspect_checkpoint
from models.baseline_bn import BaselineBN
from models.factory import get_model
from models.multi_bn import (
    DEFAULT_ROUTING_MODE,
    ROUTING_MODES,
    build_multi_bn_checkpoint,
    extract_bn_state_dict,
    get_bn_keys,
    sort_client_ids,
)

_GENERIC_CONTAINER_NAMES = frozenset({"clients", "client", "models", "checkpoints"})
_CLIENT_ID_PATTERN = re.compile(r"client[_-](\w+)|client(\d+)", re.IGNORECASE)
_BASELINE_BN_ALIASES = frozenset(
    {"baseline_bn", "baselinecnn_bn", "baseline_cnn_bn", "classic_bn", "paper_bn"}
)
_STANDARD_CKPT_STEMS = frozenset({"best_model", "final_model", "latest_state"})


def _read_fl_results_json(run_dir: Path) -> Dict[str, Any]:
    results_file = run_dir / "fl_results.json"
    if not results_file.is_file():
        return {}
    try:
        with open(results_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        merged: Dict[str, Any] = {}
        meta = data.get("metadata")
        if isinstance(meta, dict):
            merged.update(meta)
        for key in ("model", "model_name", "dataset", "img_size", "image_size", "strategy", "best_round"):
            if key not in merged and key in data:
                merged[key] = data[key]
        if "best_round" not in merged:
            bta_report = (
                data.get("classification_evaluation", {}).get("bta_report", {})
                if isinstance(data.get("classification_evaluation"), dict)
                else {}
            )
            if isinstance(bta_report, dict) and bta_report.get("round") is not None:
                merged["best_round"] = bta_report["round"]
        return merged
    except Exception:
        return {}


def _preferred_filenames(which: str) -> List[str]:
    if str(which).lower().strip() == "final":
        return ["final_model.pth", "best_model.pth", "latest_state.pt"]
    return ["best_model.pth", "final_model.pth", "latest_state.pt"]


def _is_excluded_flat_filename(fname: str) -> bool:
    low = fname.lower()
    return (
        low in ("best_model.pth", "final_model.pth", "latest_state.pt")
        or low.startswith("multi_bn")
        or "_multi_bn." in low
    )


def _infer_client_id(ckpt_path: Path) -> str:
    stem = ckpt_path.stem
    parent_name = ckpt_path.parent.name

    # Check filename stem first (handles flat files inside clients/, e.g. clients/client_0.pth, clients/0.pth)
    match = _CLIENT_ID_PATTERN.search(stem)
    if match:
        return match.group(1) or match.group(2)
    if stem.isdigit():
        return stem

    # Then check parent directory name unless it is a generic container folder
    if parent_name.lower() not in _GENERIC_CONTAINER_NAMES:
        match = _CLIENT_ID_PATTERN.search(parent_name)
        if match:
            return match.group(1) or match.group(2)
        if parent_name.isdigit():
            return parent_name
        if stem.lower() in _STANDARD_CKPT_STEMS:
            return parent_name

    return stem


def _discover_client_ckpts_in_dir(
    search_dir: Path,
    which: str,
    exclude_path: Optional[Path] = None,
    allow_flat: bool = True,
) -> List[Tuple[str, Path]]:
    """Discover client checkpoints inside a directory (supports clients/client_*/ and optional flat *.pth)."""
    preferred = _preferred_filenames(which)
    found: Dict[str, Path] = {}

    # Check direct client_* subdirectories first (or nested clients/client_*)
    clients_subdir = search_dir / "clients"
    candidate_roots = [search_dir]
    if clients_subdir.is_dir():
        candidate_roots.insert(0, clients_subdir)

    for root in candidate_roots:
        client_dirs = [
            p for p in root.iterdir()
            if p.is_dir()
            and p.name.lower() not in _GENERIC_CONTAINER_NAMES
            and p.name.lower().startswith("client")
        ]
        for cdir in client_dirs:
            chosen: Optional[Path] = None
            for fname in preferred:
                cand = cdir / fname
                if cand.is_file():
                    chosen = cand.resolve()
                    break
            if chosen is not None and (exclude_path is None or chosen != exclude_path):
                cid = _infer_client_id(chosen)
                found.setdefault(cid, chosen)
        if found:
            break

    # If --client_ckpts passed an individual client directory (e.g. clients/client_0),
    # respect --which priority (best_model.pth vs final_model.pth) before flat scanning.
    if not found and allow_flat and search_dir.name.lower() not in _GENERIC_CONTAINER_NAMES:
        for fname in preferred:
            cand = search_dir / fname
            if cand.is_file():
                resolved = cand.resolve()
                if exclude_path is None or resolved != exclude_path:
                    cid = _infer_client_id(resolved)
                    found[cid] = resolved
                break

    # Flat .pth/.pt fallback: allowed on explicit --client_ckpts dir (or nested clients/ subdir),
    # never on a --run_dir root where server final_model.pth / multi_bn_*.pth live.
    if not found:
        flat_roots: List[Path] = []
        if clients_subdir.is_dir():
            flat_roots.append(clients_subdir)
        if allow_flat:
            flat_roots.append(search_dir)

        for flat_root in flat_roots:
            for p in sorted(flat_root.iterdir()):
                if not p.is_file():
                    continue
                low = p.name.lower()
                if not (low.endswith(".pth") or low.endswith(".pt")):
                    continue
                if _is_excluded_flat_filename(p.name):
                    continue
                resolved = p.resolve()
                if exclude_path is not None and resolved == exclude_path:
                    continue
                cid = _infer_client_id(resolved)
                found.setdefault(cid, resolved)
            if found:
                break

    ordered_ids = sort_client_ids(found.keys())
    return [(cid, found[cid]) for cid in ordered_ids]


def _resolve_inputs(
    run_dir: Optional[str],
    shared_ckpt: Optional[str],
    client_ckpts: Optional[Sequence[str]],
    output: Optional[str],
    which: str,
) -> Tuple[Path, List[Tuple[str, Path]], Path, Dict[str, Any]]:
    run_meta: Dict[str, Any] = {}
    resolved_shared: Optional[Path] = None
    discovered_clients: List[Tuple[str, Path]] = []

    if run_dir:
        rdir = Path(run_dir).expanduser().resolve()
        if not rdir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {rdir}")
        run_meta = _read_fl_results_json(rdir)

        if shared_ckpt:
            resolved_shared = Path(shared_ckpt).expanduser().resolve()
        else:
            for fname in _preferred_filenames(which)[:2]:
                cand = rdir / fname
                if cand.is_file():
                    resolved_shared = cand.resolve()
                    break
            if resolved_shared is None:
                raise FileNotFoundError(
                    f"Could not find best_model.pth or final_model.pth in {rdir}."
                )

        if not client_ckpts:
            discovered_clients = _discover_client_ckpts_in_dir(
                rdir, which=which, exclude_path=resolved_shared, allow_flat=False
            )

    if shared_ckpt and resolved_shared is None:
        resolved_shared = Path(shared_ckpt).expanduser().resolve()

    if resolved_shared is None or not resolved_shared.is_file():
        raise FileNotFoundError(
            f"Shared checkpoint not found: {resolved_shared}. "
            "Provide --run_dir or --shared_ckpt."
        )

    if client_ckpts:
        client_map: Dict[str, Path] = {}
        for item in client_ckpts:
            p = Path(item).expanduser().resolve()
            if p.is_dir():
                for cid, cp in _discover_client_ckpts_in_dir(
                    p, which=which, exclude_path=resolved_shared
                ):
                    client_map[cid] = cp
            elif p.is_file():
                cid = _infer_client_id(p)
                if cid in client_map:
                    cid = f"{cid}_{len(client_map)}"
                client_map[cid] = p
            else:
                raise FileNotFoundError(f"Client checkpoint path not found: {p}")
        discovered_clients = [(cid, client_map[cid]) for cid in sort_client_ids(client_map.keys())]

    if not discovered_clients:
        raise FileNotFoundError(
            "No client checkpoints found. Provide --client_ckpts or ensure "
            "<run_dir>/clients/client_*/best_model.pth exists."
        )

    if output:
        out_path = Path(output).expanduser().resolve()
    elif run_dir:
        out_path = (Path(run_dir).expanduser().resolve() / f"multi_bn_{which}_model.pth").resolve()
    else:
        out_path = (resolved_shared.parent / f"{resolved_shared.stem}_multi_bn.pth").resolve()

    return resolved_shared, discovered_clients, out_path, run_meta


def pack_multi_bn(
    run_dir: Optional[str] = None,
    shared_ckpt: Optional[str] = None,
    client_ckpts: Optional[Sequence[str]] = None,
    output: Optional[str] = None,
    which: str = "best",
    model: Optional[str] = None,
    dataset: Optional[str] = None,
    img_size: Optional[Any] = None,
    strategy: Optional[str] = None,
    routing_mode: str = DEFAULT_ROUTING_MODE,
) -> Dict[str, Any]:
    """Pack a shared model checkpoint and client BN states into a single Multi-BN `.pth` file."""
    shared_path, client_entries, out_path, run_meta = _resolve_inputs(
        run_dir=run_dir,
        shared_ckpt=shared_ckpt,
        client_ckpts=client_ckpts,
        output=output,
        which=which,
    )

    inspection = inspect_checkpoint(shared_path)
    raw_shared = torch.load(str(shared_path), map_location="cpu", weights_only=False)
    shared_sd, _, shared_extra_meta = extract_state_dict_and_meta(raw_shared)

    resolved_model = (
        str(model).lower().strip().replace("-", "_")
        if model
        else inspection.model_name
    )
    if resolved_model.startswith("mobilenet"):
        resolved_model = "mobilenet_v3_small"

    resolved_img_size = inspection.img_size
    if img_size is not None:
        resolved_img_size = parse_image_size(img_size)
    elif not inspection.img_size_fixed:
        for cand_sz in (run_meta.get("img_size"), run_meta.get("image_size")):
            if cand_sz is not None:
                try:
                    resolved_img_size = parse_image_size(cand_sz)
                    break
                except ValueError:
                    pass

    resolved_dataset = (
        str(dataset).lower().strip()
        if dataset
        else (
            inspection.inferred_dataset
            or (str(run_meta["dataset"]).lower().strip() if run_meta.get("dataset") else None)
        )
    )
    resolved_strategy = (
        strategy
        or shared_extra_meta.get("strategy")
        or run_meta.get("strategy")
    )
    resolved_best_round = (
        shared_extra_meta.get("best_round")
        or shared_extra_meta.get("best_eval_round")
        or run_meta.get("best_round")
    )

    # Instantiate skeleton model and verify shared_sd matches strictly
    if resolved_model in _BASELINE_BN_ALIASES and inspection.include_fc_bn:
        skeleton = BaselineBN(
            num_classes=inspection.num_classes,
            in_channels=inspection.in_channels,
            input_size=(resolved_img_size, resolved_img_size),
            include_fc_bn=True,
        )
    else:
        skeleton = get_model(
            model_name=resolved_model,
            num_classes=inspection.num_classes,
            in_channels=inspection.in_channels,
            input_size=(resolved_img_size, resolved_img_size),
        )
    skeleton.load_state_dict(shared_sd, strict=True)

    bn_keys = get_bn_keys(skeleton)
    if not bn_keys:
        raise ValueError(
            f"Model '{resolved_model}' contains no BatchNorm layers; cannot pack a Multi-BN Wrapper."
        )

    client_bn_states: Dict[str, Dict[str, torch.Tensor]] = {}
    for cid, cpath in client_entries:
        raw_client = torch.load(str(cpath), map_location="cpu", weights_only=False)
        client_sd, _, _ = extract_state_dict_and_meta(raw_client)
        bn_dict = extract_bn_state_dict(client_sd, bn_keys)
        for k in bn_keys:
            if bn_dict[k].shape != shared_sd[k].shape:
                raise ValueError(
                    f"BN tensor shape mismatch for client '{cid}' ({cpath.name}) key '{k}': "
                    f"shared={tuple(shared_sd[k].shape)}, client={tuple(bn_dict[k].shape)}."
                )
        client_bn_states[cid] = bn_dict

    payload = build_multi_bn_checkpoint(
        shared_state_dict=shared_sd,
        client_bn_states=client_bn_states,
        model_name=resolved_model,
        num_classes=inspection.num_classes,
        in_channels=inspection.in_channels,
        img_size=resolved_img_size,
        dataset=resolved_dataset,
        strategy=resolved_strategy,
        best_round=resolved_best_round,
        default_routing_mode=routing_mode,
    )

    shared_bytes = shared_path.stat().st_size
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))

    packed_bytes = out_path.stat().st_size
    overhead_kb = (packed_bytes - shared_bytes) / 1024.0
    overhead_pct = ((packed_bytes - shared_bytes) / max(1, shared_bytes)) * 100.0

    summary = {
        "output_path": str(out_path),
        "shared_ckpt": str(shared_path),
        "model_name": resolved_model,
        "dataset": resolved_dataset,
        "num_classes": inspection.num_classes,
        "img_size": resolved_img_size,
        "strategy": resolved_strategy,
        "num_clients": len(client_bn_states),
        "client_ids": list(client_bn_states.keys()),
        "num_bn_tensors_per_branch": len(bn_keys),
        "routing_mode": routing_mode,
        "shared_size_kb": round(shared_bytes / 1024.0, 2),
        "packed_size_kb": round(packed_bytes / 1024.0, 2),
        "overhead_kb": round(overhead_kb, 2),
        "overhead_pct": round(overhead_pct, 2),
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack a shared backbone checkpoint + client BN states into a single Multi-BN Wrapper .pth file."
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Federated run directory containing best_model.pth/final_model.pth, fl_results.json, and clients/client_*/.",
    )
    parser.add_argument(
        "--shared_ckpt",
        type=str,
        default=None,
        help="Explicit path to shared backbone checkpoint (.pth / .pt).",
    )
    parser.add_argument(
        "--client_ckpts",
        nargs="+",
        default=None,
        help="Explicit client checkpoint files or directories containing client_*/ checkpoints.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for packed Multi-BN Wrapper .pth checkpoint.",
    )
    parser.add_argument(
        "--which",
        choices=["best", "final"],
        default="best",
        help="Preferred checkpoint variant when auto-discovering (default: best).",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional model architecture override.")
    parser.add_argument("--dataset", type=str, default=None, help="Optional dataset name override.")
    parser.add_argument("--img_size", type=str, default=None, help="Optional image size override (28, 64, 128, 224).")
    parser.add_argument("--strategy", type=str, default=None, help="Optional FL strategy metadata override.")
    parser.add_argument(
        "--routing_mode",
        choices=list(ROUTING_MODES),
        default=DEFAULT_ROUTING_MODE,
        help=f"Default Multi-BN routing mode (default: {DEFAULT_ROUTING_MODE}).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.run_dir and not args.shared_ckpt:
        parser.error("Provide either --run_dir or --shared_ckpt (with --client_ckpts).")

    summary = pack_multi_bn(
        run_dir=args.run_dir,
        shared_ckpt=args.shared_ckpt,
        client_ckpts=args.client_ckpts,
        output=args.output,
        which=args.which,
        model=args.model,
        dataset=args.dataset,
        img_size=args.img_size,
        strategy=args.strategy,
        routing_mode=args.routing_mode,
    )

    print(
        f"[Multi-BN Packed] {summary['output_path']}\n"
        f"  Model: {summary['model_name']} | Dataset: {summary['dataset'] or 'unknown'} "
        f"| Classes: {summary['num_classes']} | Size: {summary['img_size']}x{summary['img_size']}\n"
        f"  Branches: K={summary['num_clients']} (clients={summary['client_ids']}) "
        f"| BN tensors/branch: {summary['num_bn_tensors_per_branch']}\n"
        f"  Routing default: {summary['routing_mode']}\n"
        f"  File size: {summary['packed_size_kb']:.1f} KB "
        f"(shared: {summary['shared_size_kb']:.1f} KB, overhead: +{summary['overhead_kb']:.1f} KB / {summary['overhead_pct']:+.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
