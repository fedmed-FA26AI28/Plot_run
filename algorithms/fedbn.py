"""FedBN Strategy - Federated Learning with local Batch Normalization.

Reference:
    Li et al., "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization",
    ICLR 2021. https://arxiv.org/abs/2102.07623

In FedBN, Batch Normalization (BN) layers remain strictly local to each client
to mitigate feature shift across heterogeneous data distributions. Only non-BN
layers (such as Conv2d and Linear weights and biases) are communicated and
aggregated on the server.
"""

import json
from logging import INFO, WARNING
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import torch
import torch.nn as nn
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.server.client_proxy import ClientProxy

from algorithms.base import FedStrategyBase, _accumulate_eval_confusion_matrix
from models.utils import get_bn_mask, get_parameters
from monitoring.metrics import FLMetricsRecorder


def _default_fedbn_eval_metrics_aggregation(
    eval_metrics: List[Tuple[int, Dict[str, Scalar]]],
) -> Dict[str, Scalar]:
    """Fallback weighted average accuracy aggregator when caller omits evaluate_metrics_aggregation_fn."""
    total_examples = sum(n for n, _ in eval_metrics if n > 0)
    if total_examples <= 0:
        return {}
    weighted_acc = 0.0
    for n, m in eval_metrics:
        if n <= 0:
            continue
        if "accuracy" in m:
            acc = float(m["accuracy"])
        elif "confusion_matrix_json" in m:
            try:
                cm = np.asarray(json.loads(str(m["confusion_matrix_json"])), dtype=np.int64)
                s = int(cm.sum())
                acc = float(np.trace(cm) / s) if s > 0 else 0.0
            except Exception:
                acc = 0.0
        else:
            acc = 0.0
        weighted_acc += n * acc
    return {"accuracy": float(weighted_acc / total_examples)}


def _resolve_client_cid(proxy: ClientProxy, fit_res: FitRes) -> str:
    """Resolve canonical string client ID from fit metrics or Flower proxy."""
    raw_cid = (fit_res.metrics or {}).get("client_id", getattr(proxy, "cid", "unknown"))
    try:
        return str(int(raw_cid))
    except (TypeError, ValueError):
        return str(raw_cid)


def _cache_client_bn_states(
    results: List[Tuple[ClientProxy, FitRes]],
    bn_key_indices: List[Tuple[int, str]],
    num_layers: int,
    target_store: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    """Cache latest per-client local BN states on server when the model has BN layers."""
    if not bn_key_indices:
        return
    for proxy, fit_res in results:
        c_arrays = parameters_to_ndarrays(fit_res.parameters)
        if any(np.isnan(a).any() or np.isinf(a).any() for a in c_arrays):
            continue
        y_i = c_arrays[:num_layers]
        bn_state = {
            k: torch.as_tensor(np.copy(y_i[idx])).cpu()
            for idx, k in bn_key_indices
            if idx < len(y_i)
        }
        if bn_state:
            cid = _resolve_client_cid(proxy, fit_res)
            target_store[cid] = bn_state


def _fedbn_aggregate(
    results: List[Tuple[ClientProxy, FitRes]],
    global_parameters: List[np.ndarray],
    bn_mask: List[bool],
) -> List[np.ndarray]:
    """Aggregate model updates by averaging non-BN parameters and preserving server BN parameters."""
    valid_results = []
    for proxy, fit_res in results:
        client_params = parameters_to_ndarrays(fit_res.parameters)
        if any(np.isnan(a).any() or np.isinf(a).any() for a in client_params):
            cid = _resolve_client_cid(proxy, fit_res)
            log(WARNING, "[FedBN] Discarding update from Client %s due to NaN/Inf values!", cid)
            continue
        valid_results.append((proxy, fit_res, client_params))

    if not valid_results:
        log(WARNING, "[FedBN] All client updates were invalid (NaN/Inf). Retaining global parameters.")
        return global_parameters

    total_examples = sum(fit_res.num_examples for _, fit_res, _ in valid_results)
    if total_examples == 0:
        return global_parameters

    num_layers = len(global_parameters)
    aggregated_params = [np.zeros_like(g, dtype=np.float64) for g in global_parameters]

    client_params_list = []
    client_weights = []
    for _, fit_res, client_params in valid_results:
        client_params_list.append(client_params)
        client_weights.append(fit_res.num_examples / total_examples)

    for layer_idx in range(num_layers):
        if layer_idx < len(bn_mask) and bn_mask[layer_idx]:
            # Preserve server global BN parameter (do not aggregate from clients)
            aggregated_params[layer_idx] = np.copy(global_parameters[layer_idx])
        else:
            # Weighted average across clients for non-BN parameters
            for c_params, p_i in zip(client_params_list, client_weights):
                aggregated_params[layer_idx] += p_i * np.asarray(c_params[layer_idx], dtype=np.float64)
            if np.isnan(aggregated_params[layer_idx]).any() or np.isinf(aggregated_params[layer_idx]).any():
                aggregated_params[layer_idx] = np.copy(global_parameters[layer_idx])

    return [
        arr.astype(g.dtype)
        for arr, g in zip(aggregated_params, global_parameters)
    ]


class FedBNStrategy(FedStrategyBase):
    """FedBN Strategy with selective non-BN aggregation, extended metrics, and early stopping.

    Args:
        model: Required PyTorch model instance used to determine BatchNorm layer mask.
        early_stop_patience: Number of rounds without improvement before stopping (0 to disable).
        early_stop_metric: Target metric to track ('accuracy' or 'loss').
        metrics_recorder: Optional FLMetricsRecorder instance for logging and visualization.
        local_test: Whether local test partitions are enabled.
        All other kwargs are forwarded to flwr.server.strategy.FedAvg.
    """

    def __init__(
        self,
        *,
        model: Optional[nn.Module] = None,
        early_stop_patience: int = 10,
        early_stop_metric: str = "accuracy",
        metrics_recorder: Optional[FLMetricsRecorder] = None,
        local_test: bool = False,
        server_eval: bool = False,
        **kwargs,
    ):
        if model is None:
            raise ValueError(
                "FedBNStrategy requires 'model' (nn.Module) to identify BatchNorm layers "
                "so local BN statistics are not aggregated on the server. Please pass model=<model_instance>."
            )

        if "evaluate_metrics_aggregation_fn" not in kwargs or kwargs["evaluate_metrics_aggregation_fn"] is None:
            kwargs["evaluate_metrics_aggregation_fn"] = _default_fedbn_eval_metrics_aggregation

        super().__init__(
            early_stop_patience=early_stop_patience,
            early_stop_metric=early_stop_metric,
            metrics_recorder=metrics_recorder,
            model=model,
            local_test=local_test,
            server_eval=server_eval,
            strategy_name="FedBN",
            **kwargs,
        )

        self.multi_bn_enabled: bool = bool(server_eval)
        self.bn_mask = get_bn_mask(model)
        self.num_bn_layers = sum(self.bn_mask)
        self.num_non_bn_layers = len(self.bn_mask) - self.num_bn_layers
        self._current_global_params: Optional[List[np.ndarray]] = None

        self._sd_keys: List[str] = list(model.state_dict().keys())
        self._bn_key_indices: List[Tuple[int, str]] = [
            (idx, k) for idx, (k, is_bn) in enumerate(zip(self._sd_keys, self.bn_mask)) if is_bn
        ]
        self._latest_client_bn_states: Dict[str, Dict[str, torch.Tensor]] = {}
        self._best_client_bn_states: Dict[str, Dict[str, torch.Tensor]] = {}

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        """Record round start time, cache global parameters as ndarrays, or halt if early stopped."""
        ret = super().configure_fit(server_round, parameters, client_manager)
        if ret:
            self._current_global_params = parameters_to_ndarrays(parameters)
        return ret

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """FedBN aggregation: average non-BN parameters, keep global BN parameters."""
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}

        if self._current_global_params is None and self.model is not None:
            self._current_global_params = get_parameters(self.model)

        # Cache latest per-client local BN states on server only when Multi-BN server_eval is enabled
        if self.multi_bn_enabled:
            _cache_client_bn_states(
                results=results,
                bn_key_indices=self._bn_key_indices,
                num_layers=len(self._sd_keys),
                target_store=self._latest_client_bn_states,
            )

        if self._current_global_params is not None:
            aggregated_ndarrays = _fedbn_aggregate(
                results=results,
                global_parameters=self._current_global_params,
                bn_mask=self.bn_mask,
            )
        else:
            from flwr.server.strategy.aggregate import aggregate

            weights_results = [
                (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
                for _, fit_res in results
            ]
            aggregated_ndarrays = aggregate(weights_results)

        parameters_aggregated = ndarrays_to_parameters(aggregated_ndarrays)

        metrics_aggregated: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        metrics_aggregated["num_bn_layers_local"] = int(self.num_bn_layers)
        metrics_aggregated["num_non_bn_layers_aggregated"] = int(self.num_non_bn_layers)

        metrics_aggregated = self._finalize_fit_aggregation(
            server_round=server_round,
            parameters_aggregated=parameters_aggregated,
            metrics_aggregated=metrics_aggregated,
            results=results,
            failures=failures,
        )
        self._current_global_params = aggregated_ndarrays

        log(
            INFO,
            "[FedBN] Round %d | %.1fs | clients=%d | non_bn_layers=%d | local_bn_layers=%d",
            server_round,
            metrics_aggregated["round_time_seconds"],
            len(results),
            self.num_non_bn_layers,
            self.num_bn_layers,
        )

        return parameters_aggregated, metrics_aggregated

    def check_early_stopping(
        self,
        server_round: int,
        metrics: Dict[str, Any],
        loss: Optional[float] = None,
        parameters: Optional[Parameters] = None,
    ) -> bool:
        """Snapshot best client BN states whenever early stopping records a new best round."""
        prev_best_round = self._best_round
        stopped = super().check_early_stopping(
            server_round=server_round,
            metrics=metrics,
            loss=loss,
            parameters=parameters,
        )
        if (
            self.multi_bn_enabled
            and self._best_round == server_round
            and (server_round != prev_best_round or not self._best_client_bn_states)
            and self._latest_client_bn_states
        ):
            self._best_client_bn_states = {
                cid: {k: v.detach().cpu().clone() for k, v in bn_sd.items()}
                for cid, bn_sd in self._latest_client_bn_states.items()
            }
        return stopped

    def get_best_client_bn_states(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Return deep-cloned client BN states from the best round (fallback to latest)."""
        if not self.multi_bn_enabled:
            return {}
        source = (
            self._best_client_bn_states
            if self._best_client_bn_states
            else self._latest_client_bn_states
        )
        return {
            cid: {k: v.detach().cpu().clone() for k, v in bn_sd.items()}
            for cid, bn_sd in source.items()
        }

    def get_latest_client_bn_states(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Return deep-cloned client BN states from the most recent fit round."""
        if not self.multi_bn_enabled:
            return {}
        return {
            cid: {k: v.detach().cpu().clone() for k, v in bn_sd.items()}
            for cid, bn_sd in self._latest_client_bn_states.items()
        }

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ):
        """Configure client evaluation round, passing strategy='fedbn' to preserve local BN."""
        if self.should_stop:
            return []
        evaluate_ins_list = super().configure_evaluate(
            server_round, parameters, client_manager
        )
        for _, evaluate_ins in evaluate_ins_list:
            evaluate_ins.config["strategy"] = "fedbn"
            evaluate_ins.config["server_round"] = server_round
        return evaluate_ins_list

    def evaluate(
        self, server_round: int, parameters: Parameters
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """Run centralized Multi-BN global evaluation when server_eval is enabled; otherwise disabled."""
        if not self.multi_bn_enabled or self.evaluate_fn is None:
            return None
        return super().evaluate(server_round, parameters)

    def get_summary(self) -> Dict[str, Any]:
        """Return a dict summarising the entire FL run."""
        summary = super().get_summary()
        summary["num_bn_layers_local"] = self.num_bn_layers
        summary["num_non_bn_layers_aggregated"] = self.num_non_bn_layers
        summary["multi_bn_enabled"] = bool(self.multi_bn_enabled)
        return summary

    def save_artifacts(
        self, save_dir: str, extra_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Export CSVs, comparison plots, and rich fl_results.json."""
        if extra_metadata is None:
            extra_metadata = {}
        extra_metadata["num_bn_layers_local"] = self.num_bn_layers
        extra_metadata["num_non_bn_layers_aggregated"] = self.num_non_bn_layers
        return super().save_artifacts(save_dir=save_dir, extra_metadata=extra_metadata)
