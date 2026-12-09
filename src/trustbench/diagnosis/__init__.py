"""Framework-independent diagnosis foundation and built-in rules for TrustBench."""

from trustbench.diagnosis.engine import DiagnosisEngine
from trustbench.diagnosis.issue import (
    CertaintyLevel,
    DiagnosisReport,
    DiagnosticContext,
    Issue,
    IssueCategory,
    IssueSeverity,
)
from trustbench.diagnosis.registry import (
    DIAGNOSIS_RULE_REGISTRY,
    DiagnosticRule,
    FunctionDiagnosticRule,
    RuleMetadata,
    RuleRegistrationError,
    RuleRegistry,
    get_registered_rule,
    list_registered_rules,
    register_rule,
    unregister_rule,
)
from trustbench.diagnosis.rules import (
    CalibrationDiagnosisRule,
    ClassImbalanceDiagnosisRule,
    DecisionThresholdDiagnosisRule,
    OverfittingDiagnosisRule,
    RobustnessDiagnosisRule,
    register_builtin_rules,
)

__all__ = [
    "DIAGNOSIS_RULE_REGISTRY",
    "CalibrationDiagnosisRule",
    "CertaintyLevel",
    "ClassImbalanceDiagnosisRule",
    "DecisionThresholdDiagnosisRule",
    "DiagnosisEngine",
    "DiagnosisReport",
    "DiagnosticContext",
    "DiagnosticRule",
    "FunctionDiagnosticRule",
    "Issue",
    "IssueCategory",
    "IssueSeverity",
    "OverfittingDiagnosisRule",
    "RobustnessDiagnosisRule",
    "RuleMetadata",
    "RuleRegistrationError",
    "RuleRegistry",
    "get_registered_rule",
    "list_registered_rules",
    "register_builtin_rules",
    "register_rule",
    "unregister_rule",
]
