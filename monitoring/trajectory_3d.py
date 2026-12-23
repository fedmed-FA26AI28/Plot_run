"""Low-RAM 3D Weight-Direction, BN-State & Mechanistic Metrics Recorder for FedMedAI.

Attaches non-invasively to any Flower Strategy (`aggregate_fit` & `aggregate_evaluate`)
inside `server/server.py` without modifying any aggregation algorithm's math:
  - Streams per-round global & per-client non-BN weight vectors to disk-backed float32
    `np.memmap` files (`srv_ws.dat`, `client_ws.dat`) so even 1.53M-param models stay < 1 GB RAM.
  - Records exact full-D client drift (`||w_k - w_srv||_2`), mean update angle, update coherence,
    server step norm, per-stage non-BN drift (`Stem`, `Early (B1-4)`, `Mid (B5-8)`, `Late (B9-12)`,
    `Classifier`), BN reset shock (`||b_pre - b_post||_2`), and SCAFFOLD CV volatility & BN-affine CV norm.
  - Records per-round pre-sync and post-sync BN running statistics (`srv_bs.npy`, `client_bs.npy`,
    `client_bs_post.npy`) for 3D BN-State trajectory & calibrated Ideal Goals analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from flwr.common import Parameters, parameters_to_ndarrays

from models.utils import is_bn_key


STAGE_ORDER_MOBILENET = ["Stem", "Early (B1-4)", "Mid (B5-8)", "Late (B9-12)", "Classifier"]
STAGE_ORDER_BASELINE = ["Conv1", "Conv2", "Conv3", "Classifier"]


def stage_of_key(key: str, model_name: str = "") -> str:
    """Group model parameter keys into depth stages for per-stage drift diagnostics."""
    if key.startswith("classifier."):
        return "Classifier"
    if key.startswith("features."):
        parts = key.split(".")
        try:
            idx = int(parts[1])
        except (IndexError, ValueError):
            return "Mid (B5-8)"
        if idx == 0:
            return "Stem"
        if 1 <= idx <= 4:
            return "Early (B1-4)"
        if 5 <= idx <= 8:
            return "Mid (B5-8)"
        return "Late (B9-12)"
    # Fallback for BaselineBN / simple CNNs
    if key.startswith("conv1") or key.startswith("layer1"):
        return "Conv1"
    if key.startswith("conv2") or key.startswith("layer2"):
        return "Conv2"
    if key.startswith("conv3") or key.startswith("layer3"):
        return "Conv3"
    return "Classifier"


class Trajectory3DRecorder:
    """Server-side observer recording full 3D weight-direction & BN-state metrics per FL round."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        strategy_name: str,
        num_clients: int,
        total_rounds: int,
        out_dir: Path,
    ) -> None:
        self.model_name = str(model_name)
        self.strategy_name = str(strategy_name).lower().strip()
        self.is_fedbn = self.strategy_name in (
            "fedbn", "fedbns", "proposed", "fedbn_scaffold", "bn_scaffold", "scaffold_fedbn",
        )
        self.num_clients = int(num_clients)
        self.total_rounds = int(total_rounds)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        sd = model.state_dict()
        self.sd_keys = list(sd.keys())
        self.num_layers = len(self.sd_keys)
        named_trainable = {k for k, p in model.named_parameters() if p.requires_grad}

        self.non_bn_param_indices: List[int] = []
        self.non_bn_param_keys: List[str] = []
        self.bn_stat_indices: List[int] = []
        self.bn_stat_keys: List[str] = []

        for idx, k in enumerate(self.sd_keys):
            bn_k = is_bn_key(model, k)
            if (k in named_trainable) and (not bn_k):
                self.non_bn_param_indices.append(idx)
                self.non_bn_param_keys.append(k)
            if bn_k and (k.endswith("running_mean") or k.endswith("running_var")):
                self.bn_stat_indices.append(idx)
                self.bn_stat_keys.append(k)

        is_mobilenet = any(k.startswith("features.") for k in self.sd_keys)
        self.stage_order = STAGE_ORDER_MOBILENET if is_mobilenet else STAGE_ORDER_BASELINE
        self.stage_slices: Dict[str, List[Tuple[int, int]]] = {st: [] for st in self.stage_order}
        offset = 0
        for k in self.non_bn_param_keys:
            n_el = int(sd[k].numel())
            st = stage_of_key(k, self.model_name)
            if st not in self.stage_slices:
                self.stage_slices[st] = []
                self.stage_order.append(st)
            self.stage_slices[st].append((offset, offset + n_el))
            offset += n_el
        self.d_w = int(offset)
        self.d_b = int(sum(int(sd[k].numel()) for k in self.bn_stat_keys))

        # Initial vectors from model state_dict
        init_arrays = [sd[k].detach().cpu().numpy() for k in self.sd_keys]
        self.w0 = self._flatten_indices(init_arrays, self.non_bn_param_indices)
        self.b0 = self._flatten_indices(init_arrays, self.bn_stat_indices)
        self.w_srv_prev = self.w0.copy()

        # Disk-backed float32 memmaps (zero RAM growth across 80 rounds)
        self.srv_ws_mm = np.memmap(
            self.out_dir / "srv_ws.dat",
            dtype=np.float32,
            mode="w+",
            shape=(self.total_rounds + 1, self.d_w),
        )
        self.cli_ws_mm = np.memmap(
            self.out_dir / "client_ws.dat",
            dtype=np.float32,
            mode="w+",
            shape=(self.num_clients, self.total_rounds + 1, self.d_w),
        )
        self.srv_ws_mm[0] = self.w0
        for cid in range(self.num_clients):
            self.cli_ws_mm[cid, 0] = self.w0

        self.srv_bs = np.zeros((self.total_rounds + 1, self.d_b), dtype=np.float32)
        self.client_bs = np.zeros((self.num_clients, self.total_rounds + 1, self.d_b), dtype=np.float32)
        self.client_bs_post = np.zeros((self.num_clients, self.total_rounds + 1, self.d_b), dtype=np.float32)
        if self.d_b > 0:
            self.srv_bs[0] = self.b0
            self.client_bs[:, 0] = self.b0
            self.client_bs_post[:, 0] = self.b0

        self.round_records: Dict[int, Dict[str, Any]] = {
            0: {
                "round": 0,
                "mean_local_acc_pct": 0.0,
                "weighted_local_acc_pct": 0.0,
                "worst_client_acc_pct": 0.0,
                "mean_local_loss": 0.0,
                "client_accs_pct": [0.0] * self.num_clients,
                "client_losses": [0.0] * self.num_clients,
                "client_drifts": [0.0] * self.num_clients,
                "mean_drift": 0.0,
                "client_angles_deg": [0.0] * self.num_clients,
                "mean_angle_deg": 0.0,
                "update_coherence": 1.0,
                "client_step_norms": [0.0] * self.num_clients,
                "srv_step_norm": 0.0,
                "bn_reset_shock": 0.0,
                "cv_volatility": 0.0,
                "bn_affine_cv_norm": 0.0,
                "stage_drifts": {st: 0.0 for st in self.stage_order},
            }
        }
        self.max_round_seen = 0
        self._finalized = False

    def _flatten_indices(self, arrays: List[np.ndarray], indices: List[int]) -> np.ndarray:
        if not indices:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate([np.asarray(arrays[i], dtype=np.float32).reshape(-1) for i in indices])

    def _stage_l2_diff(self, diff_vec: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for st in self.stage_order:
            sq = 0.0
            for s, e in self.stage_slices.get(st, []):
                seg = diff_vec[s:e]
                sq += float(np.dot(seg, seg))
            out[st] = float(np.sqrt(max(sq, 0.0)))
        return out

    def on_aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[Any, Any]],
        aggregated_parameters: Optional[Parameters],
    ) -> None:
        if aggregated_parameters is None or server_round < 1 or server_round > self.total_rounds:
            return

        agg_arrays = parameters_to_ndarrays(aggregated_parameters)
        if len(agg_arrays) >= self.num_layers:
            agg_model_arrays = agg_arrays[: self.num_layers]
        else:
            return

        w_srv_now = self._flatten_indices(agg_model_arrays, self.non_bn_param_indices)
        b_srv_now = self._flatten_indices(agg_model_arrays, self.bn_stat_indices)
        self.srv_ws_mm[server_round] = w_srv_now
        if self.d_b > 0:
            self.srv_bs[server_round] = b_srv_now

        c_w_by_cid: Dict[int, np.ndarray] = {}
        c_n_by_cid: Dict[int, int] = {}
        cv_vols: List[float] = []
        bn_cv_norms: List[float] = []
        bn_shocks: List[float] = []

        for fallback_idx, (_, fit_res) in enumerate(results):
            cid_raw = fit_res.metrics.get("client_id", fallback_idx)
            cid = int(cid_raw)
            if not (0 <= cid < self.num_clients):
                continue
            c_arrays = parameters_to_ndarrays(fit_res.parameters)[: self.num_layers]
            w_c = self._flatten_indices(c_arrays, self.non_bn_param_indices)
            b_pre = self._flatten_indices(c_arrays, self.bn_stat_indices)

            self.cli_ws_mm[cid, server_round] = w_c
            c_w_by_cid[cid] = w_c
            c_n_by_cid[cid] = max(int(fit_res.num_examples), 1)

            if self.d_b > 0:
                self.client_bs[cid, server_round] = b_pre
                b_post = b_pre.copy() if self.is_fedbn else b_srv_now.copy()
                self.client_bs_post[cid, server_round] = b_post
                bn_shocks.append(float(np.linalg.norm((b_pre - b_post).astype(np.float64))))

            if "cv_volatility" in fit_res.metrics:
                cv_vols.append(float(fit_res.metrics["cv_volatility"]))
            if "bn_affine_cv_norm" in fit_res.metrics:
                bn_cv_norms.append(float(fit_res.metrics["bn_affine_cv_norm"]))

        # Fill any missing client slots with server weight so memmaps never contain uninitialized zeros
        for cid in range(self.num_clients):
            if cid not in c_w_by_cid:
                self.cli_ws_mm[cid, server_round] = w_srv_now
                if self.d_b > 0:
                    self.client_bs[cid, server_round] = b_srv_now
                    self.client_bs_post[cid, server_round] = b_srv_now

        dw_srv = (w_srv_now - self.w_srv_prev).astype(np.float64)
        srv_step = float(np.linalg.norm(dw_srv))
        total_n = float(max(sum(c_n_by_cid.values()), 1))

        c_drifts = [0.0] * self.num_clients
        c_angles = [0.0] * self.num_clients
        c_steps = [0.0] * self.num_clients
        stage_accum = {st: 0.0 for st in self.stage_order}
        weighted_step_sum = 0.0

        active_cids = sorted(c_w_by_cid.keys())
        n_active = float(max(len(active_cids), 1))
        for cid in active_cids:
            w_c = c_w_by_cid[cid]
            dw_c = (w_c - self.w_srv_prev).astype(np.float64)
            sn = float(np.linalg.norm(dw_c))
            c_steps[cid] = sn
            weighted_step_sum += (c_n_by_cid[cid] / total_n) * sn

            diff_srv = (w_c - w_srv_now).astype(np.float64)
            c_drifts[cid] = float(np.linalg.norm(diff_srv))

            sd_st = self._stage_l2_diff(diff_srv)
            for st in self.stage_order:
                stage_accum[st] += sd_st.get(st, 0.0) / n_active

            cos_val = float(np.clip(np.dot(dw_c, dw_srv) / max(sn * srv_step, 1e-12), -1.0, 1.0))
            c_angles[cid] = float(np.degrees(np.arccos(cos_val)))

        coh = float(srv_step / max(weighted_step_sum, 1e-12))
        self.w_srv_prev = w_srv_now
        self.max_round_seen = max(self.max_round_seen, server_round)

        rec = self.round_records.setdefault(server_round, {"round": server_round})
        rec.update(
            {
                "client_drifts": c_drifts,
                "mean_drift": float(np.mean([c_drifts[c] for c in active_cids])) if active_cids else 0.0,
                "client_angles_deg": c_angles,
                "mean_angle_deg": float(np.mean([c_angles[c] for c in active_cids])) if active_cids else 0.0,
                "update_coherence": coh,
                "client_step_norms": c_steps,
                "srv_step_norm": srv_step,
                "bn_reset_shock": float(np.mean(bn_shocks)) if bn_shocks else 0.0,
                "cv_volatility": float(np.mean(cv_vols)) if cv_vols else 0.0,
                "bn_affine_cv_norm": float(np.mean(bn_cv_norms)) if bn_cv_norms else 0.0,
                "stage_drifts": stage_accum,
            }
        )

    def on_aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[Any, Any]],
    ) -> None:
        if server_round < 0 or server_round > self.total_rounds or not results:
            return
        accs = [0.0] * self.num_clients
        losses = [0.0] * self.num_clients
        ns = [0] * self.num_clients
        active_cids: List[int] = []

        for fallback_idx, (_, eval_res) in enumerate(results):
            cid = int(eval_res.metrics.get("client_id", fallback_idx))
            if not (0 <= cid < self.num_clients):
                continue
            acc_val = float(eval_res.metrics.get("accuracy", 0.0))
            acc_pct = acc_val * 100.0 if acc_val <= 1.0 else acc_val
            accs[cid] = acc_pct
            losses[cid] = float(eval_res.loss)
            ns[cid] = max(int(eval_res.num_examples), 1)
            active_cids.append(cid)

        if not active_cids:
            return
        total_n = float(max(sum(ns[c] for c in active_cids), 1))
        rec = self.round_records.setdefault(server_round, {"round": server_round})
        rec.update(
            {
                "client_accs_pct": accs,
                "client_losses": losses,
                "mean_local_acc_pct": float(np.mean([accs[c] for c in active_cids])),
                "weighted_local_acc_pct": float(sum(accs[c] * ns[c] for c in active_cids) / total_n),
                "worst_client_acc_pct": float(np.min([accs[c] for c in active_cids])),
                "mean_local_loss": float(np.mean([losses[c] for c in active_cids])),
            }
        )

    def attach_to_strategy(self, strategy: Any) -> None:
        """Non-invasively wrap strategy.aggregate_fit and strategy.aggregate_evaluate."""
        orig_agg_fit = strategy.aggregate_fit
        orig_agg_eval = strategy.aggregate_evaluate

        def _wrapped_agg_fit(server_round, results, failures):
            out = orig_agg_fit(server_round, results, failures)
            if out is not None:
                agg_params, _ = out
                try:
                    self.on_aggregate_fit(server_round, results, agg_params)
                except Exception as exc:
                    print(f"[Trajectory3DRecorder] Warning in aggregate_fit R{server_round}: {exc}", flush=True)
            return out

        def _wrapped_agg_eval(server_round, results, failures):
            out = orig_agg_eval(server_round, results, failures)
            try:
                self.on_aggregate_evaluate(server_round, results)
            except Exception as exc:
                print(f"[Trajectory3DRecorder] Warning in aggregate_evaluate R{server_round}: {exc}", flush=True)
            return out

        strategy.aggregate_fit = _wrapped_agg_fit
        strategy.aggregate_evaluate = _wrapped_agg_eval

    def finalize(self, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        if self._finalized:
            return self.out_dir
        self._finalized = True
        self.srv_ws_mm.flush()
        self.cli_ws_mm.flush()
        del self.srv_ws_mm, self.cli_ws_mm

        np.save(self.out_dir / "w0.npy", self.w0)
        np.save(self.out_dir / "b0.npy", self.b0)
        np.save(self.out_dir / "srv_bs.npy", self.srv_bs)
        np.save(self.out_dir / "client_bs.npy", self.client_bs)
        np.save(self.out_dir / "client_bs_post.npy", self.client_bs_post)

        # Ensure round records are complete & sorted 0..max_round_seen
        ordered_stats = []
        for r in range(0, self.max_round_seen + 1):
            base = dict(self.round_records.get(0, {}))
            base["round"] = r
            base.update(self.round_records.get(r, {}))
            ordered_stats.append(base)

        payload = {
            "model": self.model_name,
            "strategy": self.strategy_name,
            "num_clients": self.num_clients,
            "total_rounds": self.total_rounds,
            "completed_rounds": self.max_round_seen,
            "d_w": self.d_w,
            "d_b": self.d_b,
            "stage_order": self.stage_order,
            "stats": ordered_stats,
        }
        if extra_meta:
            payload.update(extra_meta)
        (self.out_dir / "trajectory_round_metrics.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(f"  [Trajectory3D] Saved 3D trajectory & mechanistic metrics -> {self.out_dir}", flush=True)
        return self.out_dir
