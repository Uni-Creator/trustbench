"""Built-in remediation strategies for TrustBench (Phase 4)."""

from __future__ import annotations

from trustbench.remediation.registry import (
    REMEDIATION_REGISTRY,
    RemediationRegistry,
    RemediationStrategy,
)
from trustbench.remediation.strategies.temperature_scaling import (
    TemperatureScaledModelAdapter,
    TemperatureScalingStrategy,
    build_temperature_fitting_data,
)
from trustbench.remediation.strategies.threshold_optimization import (
    SUPPORTED_THRESHOLD_OBJECTIVES,
    ThresholdAdjustedModelAdapter,
    ThresholdOptimizationStrategy,
)

BUILTIN_REMEDIATION_CLASSES: tuple[type[RemediationStrategy], ...] = (
    TemperatureScalingStrategy,
    ThresholdOptimizationStrategy,
)


def register_builtin_remediations(
    registry: RemediationRegistry | None = None,
    *,
    overwrite: bool = False,
) -> list[str]:
    """Register all built-in remediation strategies into *registry* (idempotent)."""
    target = registry if registry is not None else REMEDIATION_REGISTRY
    registered: list[str] = []
    for cls in BUILTIN_REMEDIATION_CLASSES:
        strategy = cls()
        if overwrite or not target.is_registered(strategy.remediation_id):
            target.register(strategy, overwrite=overwrite)
            registered.append(strategy.remediation_id)
    return registered


register_builtin_remediations()

__all__ = [
    "BUILTIN_REMEDIATION_CLASSES",
    "SUPPORTED_THRESHOLD_OBJECTIVES",
    "TemperatureScaledModelAdapter",
    "TemperatureScalingStrategy",
    "ThresholdAdjustedModelAdapter",
    "ThresholdOptimizationStrategy",
    "build_temperature_fitting_data",
    "register_builtin_remediations",
]
