"""Built-in diagnostic rules for TrustBench."""

from __future__ import annotations

from trustbench.diagnosis.registry import (
    DIAGNOSIS_RULE_REGISTRY,
    DiagnosticRule,
    RuleRegistry,
)
from trustbench.diagnosis.rules.calibration import CalibrationDiagnosisRule
from trustbench.diagnosis.rules.imbalance import ClassImbalanceDiagnosisRule
from trustbench.diagnosis.rules.overfitting import OverfittingDiagnosisRule
from trustbench.diagnosis.rules.robustness import RobustnessDiagnosisRule
from trustbench.diagnosis.rules.threshold import DecisionThresholdDiagnosisRule

BUILTIN_RULE_CLASSES: tuple[type[DiagnosticRule], ...] = (
    CalibrationDiagnosisRule,
    ClassImbalanceDiagnosisRule,
    OverfittingDiagnosisRule,
    RobustnessDiagnosisRule,
    DecisionThresholdDiagnosisRule,
)


def register_builtin_rules(
    registry: RuleRegistry | None = None,
    *,
    overwrite: bool = False,
) -> list[str]:
    """Register all built-in diagnostic rules into *registry* (idempotent by default)."""
    target = registry if registry is not None else DIAGNOSIS_RULE_REGISTRY
    registered_ids: list[str] = []
    for rule_cls in BUILTIN_RULE_CLASSES:
        rule = rule_cls()
        if overwrite or not target.is_registered(rule.rule_id):
            target.register(rule, overwrite=overwrite)
            registered_ids.append(rule.rule_id)
    return registered_ids


register_builtin_rules()

__all__ = [
    "BUILTIN_RULE_CLASSES",
    "CalibrationDiagnosisRule",
    "ClassImbalanceDiagnosisRule",
    "DecisionThresholdDiagnosisRule",
    "OverfittingDiagnosisRule",
    "RobustnessDiagnosisRule",
    "register_builtin_rules",
]
