"""Built-in recommendation strategies for TrustBench."""

from __future__ import annotations

from trustbench.recommendations.registry import (
    RECOMMENDATION_REGISTRY,
    RecommendationRegistry,
    RecommendationStrategy,
)
from trustbench.recommendations.strategies.calibration import (
    CalibrationRecommendationStrategy,
)
from trustbench.recommendations.strategies.imbalance import (
    ImbalanceRecommendationStrategy,
)
from trustbench.recommendations.strategies.overfitting import (
    OverfittingRecommendationStrategy,
)
from trustbench.recommendations.strategies.robustness import (
    RobustnessRecommendationStrategy,
)
from trustbench.recommendations.strategies.threshold import (
    DecisionThresholdRecommendationStrategy,
)

BUILTIN_STRATEGY_CLASSES: tuple[type[RecommendationStrategy], ...] = (
    CalibrationRecommendationStrategy,
    ImbalanceRecommendationStrategy,
    OverfittingRecommendationStrategy,
    RobustnessRecommendationStrategy,
    DecisionThresholdRecommendationStrategy,
)


def register_builtin_strategies(
    registry: RecommendationRegistry | None = None,
    *,
    overwrite: bool = False,
) -> list[str]:
    """Register all built-in recommendation strategies into *registry* (idempotent)."""
    target = registry if registry is not None else RECOMMENDATION_REGISTRY
    registered: list[str] = []
    for cls in BUILTIN_STRATEGY_CLASSES:
        strategy = cls()
        if overwrite or not target.is_registered(strategy.strategy_id):
            target.register(strategy, overwrite=overwrite)
            registered.append(strategy.strategy_id)
    return registered


register_builtin_strategies()

__all__ = [
    "BUILTIN_STRATEGY_CLASSES",
    "CalibrationRecommendationStrategy",
    "DecisionThresholdRecommendationStrategy",
    "ImbalanceRecommendationStrategy",
    "OverfittingRecommendationStrategy",
    "RobustnessRecommendationStrategy",
    "register_builtin_strategies",
]
