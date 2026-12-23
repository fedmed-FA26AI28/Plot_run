"""Multi-BN Wrapper for FedBN / FedBNS inference-time client BatchNorm routing.

Packages one shared backbone state_dict alongside K lightweight client-specific
BatchNorm parameter/statistics dictionaries into a single self-contained `.pth`
checkpoint and routes test inputs at inference time via:
  - Mechanism A ("min_entropy"): Select the client BN branch with minimum predictive Shannon entropy.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from models.utils import is_bn_key

MULTI_BN_WRAPPER_TYPE = "multi_bn"
ROUTING_MODES: Tuple[str, ...] = ("min_entropy",)
DEFAULT_ROUTING_MODE = "min_entropy"


def sort_client_ids(client_ids: Iterable[Union[str, int]]) -> List[str]:
    """Sort client IDs numerically when digit strings, otherwise lexicographically."""
    normalized = [str(cid) for cid in client_ids]
    return sorted(
        normalized,
        key=lambda cid: (0, int(cid), cid) if cid.isdigit() else (1, 0, cid),
    )


def _clone_cpu_tensor(val: Any) -> torch.Tensor:
    if torch.is_tensor(val):
        return val.detach().cpu().clone()
    return torch.as_tensor(val).detach().cpu().clone()


def get_bn_keys(model: nn.Module) -> List[str]:
    """Return ordered state_dict keys belonging to BatchNorm layers of `model`."""
    return [k for k in model.state_dict().keys() if is_bn_key(model, k)]


def extract_bn_state_dict(
    state_dict: Dict[str, torch.Tensor],
    bn_keys: List[str],
) -> Dict[str, torch.Tensor]:
    """Extract CPU-cloned BatchNorm tensors for `bn_keys` from `state_dict`."""
    missing = [k for k in bn_keys if k not in state_dict]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
        raise KeyError(f"Missing BatchNorm keys in state_dict: {preview}{suffix}")
    return {k: _clone_cpu_tensor(state_dict[k]) for k in bn_keys}


def is_multi_bn_checkpoint(raw_obj: Any) -> bool:
    """Return True if `raw_obj` is a valid Multi-BN Wrapper checkpoint dictionary."""
    if not isinstance(raw_obj, dict):
        return False
    if raw_obj.get("wrapper_type") != MULTI_BN_WRAPPER_TYPE:
        return False
    if not isinstance(raw_obj.get("model_state_dict"), dict):
        return False
    client_bn = raw_obj.get("client_bn_states")
    if not isinstance(client_bn, dict) or len(client_bn) == 0:
        return False
    return True


def _validate_routing_mode(routing_mode: str) -> str:
    mode = str(routing_mode).lower().strip()
    if mode not in ROUTING_MODES:
        raise ValueError(
            f"Unsupported routing_mode '{routing_mode}'. Expected one of {ROUTING_MODES}."
        )
    return mode


def build_multi_bn_checkpoint(
    shared_state_dict: Dict[str, torch.Tensor],
    client_bn_states: Dict[Union[str, int], Dict[str, torch.Tensor]],
    model_name: str,
    num_classes: int,
    in_channels: int = 3,
    img_size: int = 28,
    dataset: Optional[str] = None,
    strategy: Optional[str] = None,
    best_round: Optional[int] = None,
    default_routing_mode: str = DEFAULT_ROUTING_MODE,
) -> Dict[str, Any]:
    """Build a self-contained Multi-BN Wrapper checkpoint payload ready for `torch.save`."""
    if not isinstance(shared_state_dict, dict) or len(shared_state_dict) == 0:
        raise ValueError("shared_state_dict must be a non-empty state_dict.")
    if not isinstance(client_bn_states, dict) or len(client_bn_states) == 0:
        raise ValueError("client_bn_states must be a non-empty mapping of client_id -> BN state_dict.")

    mode = _validate_routing_mode(default_routing_mode)

    cloned_shared: Dict[str, torch.Tensor] = {
        str(k): _clone_cpu_tensor(v) for k, v in shared_state_dict.items()
    }

    raw_by_str_id: Dict[str, Dict[str, Any]] = {
        str(cid): bn_dict for cid, bn_dict in client_bn_states.items()
    }
    sorted_ids = sort_client_ids(raw_by_str_id.keys())

    first_bn = raw_by_str_id[sorted_ids[0]]
    if not isinstance(first_bn, dict) or len(first_bn) == 0:
        raise ValueError(f"Client '{sorted_ids[0]}' has an empty BN state_dict.")

    # Preserve shared_state_dict key order for bn_keys when present
    first_keys_set = set(first_bn.keys())
    bn_keys = [k for k in cloned_shared.keys() if k in first_keys_set]
    for k in first_bn.keys():
        if k not in cloned_shared:
            bn_keys.append(str(k))

    normalized_clients: Dict[str, Dict[str, torch.Tensor]] = {}
    for cid in sorted_ids:
        bn_dict = raw_by_str_id[cid]
        if not isinstance(bn_dict, dict):
            raise ValueError(f"Client '{cid}' BN state must be a dict, got {type(bn_dict).__name__}.")
        missing = [k for k in bn_keys if k not in bn_dict]
        if missing:
            raise KeyError(f"Client '{cid}' is missing BN keys: {missing[:5]}")
        normalized_clients[cid] = {k: _clone_cpu_tensor(bn_dict[k]) for k in bn_keys}

    return {
        "wrapper_type": MULTI_BN_WRAPPER_TYPE,
        "schema_version": 1,
        "model_name": str(model_name),
        "num_classes": int(num_classes),
        "in_channels": int(in_channels),
        "img_size": int(img_size),
        "dataset": dataset,
        "strategy": strategy,
        "best_round": int(best_round) if best_round is not None else None,
        "default_routing_mode": mode,
        "num_clients": len(normalized_clients),
        "bn_keys": list(bn_keys),
        "model_state_dict": cloned_shared,
        "client_bn_states": normalized_clients,
    }


class MultiBNWrapper(nn.Module):
    """Wraps a shared backbone and K client-specific BN states for multi-branch inference."""

    def __init__(
        self,
        base_model: nn.Module,
        client_bn_states: Dict[Union[str, int], Dict[str, torch.Tensor]],
        routing_mode: str = DEFAULT_ROUTING_MODE,
    ) -> None:
        super().__init__()
        if not isinstance(client_bn_states, dict) or len(client_bn_states) == 0:
            raise ValueError("client_bn_states must contain at least one client BN dictionary.")

        self.model: nn.Module = base_model
        self.routing_mode: str = DEFAULT_ROUTING_MODE
        self.set_routing(routing_mode)

        raw_by_str: Dict[str, Dict[str, Any]] = {
            str(cid): bn_dict for cid, bn_dict in client_bn_states.items()
        }
        self.client_ids: List[str] = sort_client_ids(raw_by_str.keys())

        model_sd = self.model.state_dict()
        first_bn = raw_by_str[self.client_ids[0]]
        if not isinstance(first_bn, dict):
            raise ValueError(
                f"Client '{self.client_ids[0]}' BN state must be a dict, got {type(first_bn).__name__}."
            )
        if len(first_bn) == 0:
            raise ValueError(f"Client '{self.client_ids[0]}' has an empty BN state_dict.")

        first_key_set = set(first_bn.keys())
        self.bn_keys: List[str] = [k for k in model_sd.keys() if k in first_key_set]
        unknown = [k for k in first_bn.keys() if k not in model_sd]
        if unknown:
            raise KeyError(f"Client BN state contains keys absent from base_model: {unknown[:5]}")
        if not self.bn_keys:
            raise ValueError("No matching BatchNorm keys found between client_bn_states and base_model.")

        self._bn_targets: Dict[str, torch.Tensor] = {}
        self._first_float_bn_key: str = self.bn_keys[0]
        self._refresh_bn_targets()

        self.client_bn_states: Dict[str, Dict[str, torch.Tensor]] = {}
        for cid in self.client_ids:
            bn_dict = raw_by_str[cid]
            if not isinstance(bn_dict, dict):
                raise ValueError(
                    f"Client '{cid}' BN state must be a dict, got {type(bn_dict).__name__}."
                )
            missing = [k for k in self.bn_keys if k not in bn_dict]
            if missing:
                raise KeyError(f"Client '{cid}' is missing BN keys: {missing[:5]}")
            client_tensors: Dict[str, torch.Tensor] = {}
            for k in self.bn_keys:
                target = self._bn_targets[k]
                src = _clone_cpu_tensor(bn_dict[k])
                if src.shape != target.shape:
                    raise ValueError(
                        f"Shape mismatch for client '{cid}' BN key '{k}': "
                        f"expected {tuple(target.shape)}, got {tuple(src.shape)}."
                    )
                client_tensors[k] = src.to(device=target.device, dtype=target.dtype)
            self.client_bn_states[cid] = client_tensors

    def _refresh_bn_targets(self) -> None:
        model_sd = self.model.state_dict()
        self._bn_targets = {k: model_sd[k] for k in self.bn_keys}
        self._first_float_bn_key = next(
            (k for k in self.bn_keys if self._bn_targets[k].is_floating_point()),
            self.bn_keys[0],
        )

    def _sync_bn_states_to_model(self) -> None:
        if not hasattr(self, "client_bn_states") or not hasattr(self, "bn_keys"):
            return
        self._refresh_bn_targets()
        with torch.no_grad():
            for cid in self.client_ids:
                bn_dict = self.client_bn_states[cid]
                for k, target in self._bn_targets.items():
                    src = bn_dict[k]
                    if src.device != target.device or src.dtype != target.dtype:
                        bn_dict[k] = src.detach().to(device=target.device, dtype=target.dtype)

    def _apply(self, fn):
        super()._apply(fn)
        self._sync_bn_states_to_model()
        return self

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self._sync_bn_states_to_model()
        return self

    def set_routing(self, routing_mode: str) -> None:
        """Update default routing mechanism."""
        self.routing_mode = _validate_routing_mode(routing_mode)

    def predict_with_details(
        self,
        x: torch.Tensor,
        routing_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Run all K client BN branches on `x` and select the min-entropy branch.

        Returns:
            (probs, logits, routing_info)
        """
        mode = _validate_routing_mode(
            self.routing_mode if routing_mode is None else routing_mode
        )

        # Ensure target tensor references match current model state (e.g. if base_model was moved or cast directly)
        first_target = self._bn_targets[self._first_float_bn_key]
        if first_target.device != x.device or (
            first_target.is_floating_point() and x.is_floating_point() and first_target.dtype != x.dtype
        ):
            self._sync_bn_states_to_model()

        all_logits_list: List[torch.Tensor] = []
        all_probs_list: List[torch.Tensor] = []
        all_entropies_list: List[torch.Tensor] = []

        for cid in self.client_ids:
            bn_dict = self.client_bn_states[cid]
            with torch.no_grad():
                for k, target in self._bn_targets.items():
                    src = bn_dict[k]
                    if src.device != target.device or src.dtype != target.dtype:
                        src = src.detach().to(device=target.device, dtype=target.dtype)
                        bn_dict[k] = src
                    target.copy_(src)

            logits_k = self.model(x).float()
            probs_k = torch.softmax(logits_k, dim=1)
            ent_k = -(probs_k * torch.log(probs_k.clamp_min(1e-12))).sum(dim=1)

            all_logits_list.append(logits_k)
            all_probs_list.append(probs_k)
            all_entropies_list.append(ent_k)

        all_logits = torch.stack(all_logits_list, dim=0)        # [K, B, C]
        all_probs = torch.stack(all_probs_list, dim=0)          # [K, B, C]
        all_entropies = torch.stack(all_entropies_list, dim=0)  # [K, B]

        k_branches, batch_size, _ = all_probs.shape
        min_ent_indices = torch.argmin(all_entropies, dim=0)    # [B]

        batch_idx = torch.arange(batch_size, device=all_probs.device)
        probs = all_probs[min_ent_indices, batch_idx]
        logits = all_logits[min_ent_indices, batch_idx]
        weights = torch.zeros(
            (k_branches, batch_size),
            dtype=all_probs.dtype,
            device=all_probs.device,
        )
        weights[min_ent_indices, batch_idx] = 1.0

        if batch_size == 1:
            min_idx = int(min_ent_indices[0].item())
            min_client_id = self.client_ids[min_idx]
            branch_details: List[Dict[str, Any]] = []
            for k_idx, cid in enumerate(self.client_ids):
                p_k = all_probs[k_idx, 0]
                pred_k = int(torch.argmax(p_k).item())
                branch_details.append(
                    {
                        "client_id": cid,
                        "predicted_index": pred_k,
                        "confidence": float(p_k[pred_k].item()),
                        "entropy": float(all_entropies[k_idx, 0].item()),
                        "weight": float(weights[k_idx, 0].item()),
                    }
                )
            branch_details.sort(key=lambda item: item["entropy"])

            routing_info: Dict[str, Any] = {
                "routing_mode": mode,
                "num_branches": k_branches,
                "client_ids": list(self.client_ids),
                "selected_client_id": min_client_id,
                "min_entropy_client_id": min_client_id,
                "selected_entropy": float(all_entropies[min_idx, 0].item()),
                "mean_entropy": float(all_entropies[:, 0].mean().item()),
                "branch_details": branch_details,
            }
        else:
            routing_info = {
                "routing_mode": mode,
                "num_branches": k_branches,
                "client_ids": list(self.client_ids),
                "selected_client_indices": min_ent_indices.detach().cpu(),
                "mean_entropy": float(all_entropies.mean().item()),
            }

        return probs, logits, routing_info

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits, _ = self.predict_with_details(x)
        return logits
