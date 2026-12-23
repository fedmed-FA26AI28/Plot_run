"""FL Algorithm strategies for FedMedAI.

Usage:
    from algorithms import get_strategy

    strategy = get_strategy("fedavg")       # default
    strategy = get_strategy("fedprox", proximal_mu=0.1)
    strategy = get_strategy("fedbn")
    strategy = get_strategy("scaffold")
    strategy = get_strategy("fedbns")       # FedBN + SCAFFOLD (alias: "proposed")
    strategy = get_strategy("fedsld", partition_path=partition_path)  # FedSLD (ISBI 2022)
"""

from algorithms.base import FedStrategyBase
from algorithms.fedavg import FedAvgStrategy
from algorithms.fedprox import FedProxStrategy
from algorithms.fedbn import FedBNStrategy
from algorithms.scaffold import SCAFFOLDStrategy
from algorithms.fedbns import (
    FedBNSStrategy,
    FedProposedStrategy,
    ProposedStrategy,
    FedBNScaffoldStrategy,
    ScaffoldFedBNStrategy,
)
from algorithms.fedsld import FedSLDStrategy
from algorithms.fedsol import FedSOLStrategy
from algorithms.fedswitch import FedSwitchStrategy


STRATEGY_REGISTRY = {
    # Core Baselines
    "fedavg": FedAvgStrategy,
    "fedprox": FedProxStrategy,
    "fedbn": FedBNStrategy,
    "scaffold": SCAFFOLDStrategy,
    # FedBNS (Proposed FedBN + SCAFFOLD) & Aliases
    "fedbns": FedBNSStrategy,
    "proposed": ProposedStrategy,
    "fedbn_scaffold": FedBNScaffoldStrategy,
    "bn_scaffold": FedBNScaffoldStrategy,
    "scaffold_fedbn": ScaffoldFedBNStrategy,
    # FedSLD (Shared Label Distribution)
    "fedsld": FedSLDStrategy,
    "fed_sld": FedSLDStrategy,
    # FedSOL (Stabilized Orthogonal Learning - CVPR 2024)
    "fedsol": FedSOLStrategy,
    "fed_sol": FedSOLStrategy,
    # FedSwitch (Balanced Aggregation via Private DP Histogram - MICCAI 2026)
    "fedswitch": FedSwitchStrategy,
    "fed_switch": FedSwitchStrategy,
}


def get_strategy(name: str = "fedavg", **kwargs):
    """Factory function to create a strategy by name.

    Args:
        name: One of 'fedavg', 'fedprox', 'fedbn', 'scaffold', 'fedbns', 'proposed', 'fedsld', 'fedsol', 'fedswitch'.
        **kwargs: Forwarded to the strategy constructor.

    Returns:
        An instance of the selected strategy.

    Raises:
        ValueError: If the strategy name is not recognised.
    """
    key = name.strip().lower()
    if key not in STRATEGY_REGISTRY:
        available = ", ".join(sorted(STRATEGY_REGISTRY.keys()))
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {available}"
        )
    return STRATEGY_REGISTRY[key](**kwargs)


__all__ = [
    "FedStrategyBase",
    "FedAvgStrategy",
    "FedProxStrategy",
    "FedBNStrategy",
    "SCAFFOLDStrategy",
    "FedBNSStrategy",
    "FedProposedStrategy",
    "ProposedStrategy",
    "FedBNScaffoldStrategy",
    "ScaffoldFedBNStrategy",
    "FedSLDStrategy",
    "FedSOLStrategy",
    "FedSwitchStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
]
