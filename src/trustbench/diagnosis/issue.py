"""Structured diagnostic issue, context, and report representations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult


class IssueSeverity(str, Enum):
    """Impact severity levels for diagnosed model issues.

    Severity captures potential operational impact and is strictly independent
    from diagnostic certainty.
    """

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"

    @property
    def rank(self) -> int:
        """Numeric priority rank for deterministic sorting (higher = more severe)."""
        return _SEVERITY_RANKS[self]


_SEVERITY_RANKS: dict[IssueSeverity, int] = {
    IssueSeverity.CRITICAL: 4,
    IssueSeverity.HIGH: 3,
    IssueSeverity.MEDIUM: 2,
    IssueSeverity.LOW: 1,
    IssueSeverity.INFORMATIONAL: 0,
}


class IssueCategory(str, Enum):
    """Diagnostic problem domains aligned with TrustBench evaluation metrics."""

    CALIBRATION = "calibration"
    OVERFITTING = "overfitting"
    CLASS_IMBALANCE = "class_imbalance"
    ROBUSTNESS = "robustness"
    DECISION_THRESHOLD = "decision_threshold"
    UNCERTAINTY = "uncertainty"
    ERROR_DETECTION = "error_detection"
    DATA_QUALITY = "data_quality"
    OTHER = "other"


class CertaintyLevel(str, Enum):
    """Qualitative diagnostic certainty derived from numeric certainty scores."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


def _coerce_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _coerce_string_list(values: Any, field_name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple of strings.")
    result: list[str] = []
    for item in values:
        result.append(_coerce_non_empty_str(item, f"{field_name} item"))
    return result


@dataclass
class Issue:
    """Structured representation of a diagnosed reliability or performance issue.

    ``severity`` measures the operational impact of the issue, while ``certainty``
    (in ``[0.0, 1.0]``) measures diagnostic confidence given the available evidence.
    ``possible_causes`` strictly represent plausible hypotheses, not confirmed root causes.
    """

    issue_id: str
    name: str
    category: IssueCategory | str
    severity: IssueSeverity | str
    certainty: float
    explanation: str
    triggering_rule: str
    evidence: dict[str, Any] = field(default_factory=dict)
    possible_causes: list[str] = field(default_factory=list)
    related_recommendations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    dedup_key: str | None = None

    def __post_init__(self) -> None:
        self.issue_id = _coerce_non_empty_str(self.issue_id, "issue_id")
        self.name = _coerce_non_empty_str(self.name, "name")
        self.explanation = _coerce_non_empty_str(self.explanation, "explanation")
        self.triggering_rule = _coerce_non_empty_str(self.triggering_rule, "triggering_rule")

        if isinstance(self.category, IssueCategory):
            pass
        elif isinstance(self.category, str):
            self.category = IssueCategory(self.category.strip().lower())
        else:
            raise TypeError(f"category must be an IssueCategory or str, got {type(self.category).__name__}.")

        if isinstance(self.severity, IssueSeverity):
            pass
        elif isinstance(self.severity, str):
            self.severity = IssueSeverity(self.severity.strip().lower())
        else:
            raise TypeError(f"severity must be an IssueSeverity or str, got {type(self.severity).__name__}.")

        if isinstance(self.certainty, bool) or not isinstance(self.certainty, (int, float)):
            raise TypeError(f"certainty must be a float in [0.0, 1.0], got {type(self.certainty).__name__}.")
        certainty_val = float(self.certainty)
        if not math.isfinite(certainty_val) or not (0.0 <= certainty_val <= 1.0):
            raise ValueError(f"certainty must be a finite float in [0.0, 1.0], got {self.certainty!r}.")
        self.certainty = certainty_val

        if not isinstance(self.evidence, dict):
            raise TypeError(f"evidence must be a dict, got {type(self.evidence).__name__}.")
        self.evidence = dict(self.evidence)

        if not isinstance(self.metadata, dict):
            raise TypeError(f"metadata must be a dict, got {type(self.metadata).__name__}.")
        self.metadata = dict(self.metadata)

        self.possible_causes = _coerce_string_list(self.possible_causes, "possible_causes")
        self.related_recommendations = _coerce_string_list(
            self.related_recommendations, "related_recommendations"
        )

        if self.dedup_key is not None:
            self.dedup_key = _coerce_non_empty_str(self.dedup_key, "dedup_key")

    @property
    def id(self) -> str:
        """Alias for ``issue_id``."""
        return self.issue_id

    @property
    def certainty_level(self) -> CertaintyLevel:
        """Qualitative certainty bucket derived from ``certainty``."""
        if self.certainty >= 0.8:
            return CertaintyLevel.HIGH
        if self.certainty >= 0.5:
            return CertaintyLevel.MEDIUM
        return CertaintyLevel.LOW

    @property
    def hypothesized_causes(self) -> list[str]:
        """Explicitly named alias emphasizing that causes are hypotheses."""
        return list(self.possible_causes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dictionary."""
        return {
            "issue_id": self.issue_id,
            "name": self.name,
            "category": self.category.value if isinstance(self.category, Enum) else str(self.category),
            "severity": self.severity.value if isinstance(self.severity, Enum) else str(self.severity),
            "certainty": self.certainty,
            "certainty_level": self.certainty_level.value,
            "explanation": self.explanation,
            "evidence": dict(self.evidence),
            "triggering_rule": self.triggering_rule,
            "possible_causes": list(self.possible_causes),
            "related_recommendations": list(self.related_recommendations),
            "metadata": dict(self.metadata),
            "dedup_key": self.dedup_key,
        }


@dataclass
class DiagnosticContext:
    """Optional supplementary evidence passed alongside an ``EvaluationResult``.

    Provides multi-split comparisons, class distribution counts, robustness results,
    and dataset metadata without altering ``EvaluationResult`` itself.
    """

    train_result: EvaluationResult | dict[str, Any] | None = None
    validation_result: EvaluationResult | dict[str, Any] | None = None
    training_history: dict[str, Any] | None = None
    class_distribution: dict[str | int, int | float] | None = None
    robustness_results: dict[str, Any] | None = None
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.training_history is not None:
            if not isinstance(self.training_history, dict):
                raise TypeError("training_history must be a dict or None.")
            self.training_history = dict(self.training_history)

        if self.class_distribution is not None:
            if not isinstance(self.class_distribution, dict):
                raise TypeError("class_distribution must be a dict or None.")
            validated_dist: dict[str | int, int | float] = {}
            for cls_key, count in self.class_distribution.items():
                if isinstance(count, bool) or not isinstance(count, (int, float)):
                    raise TypeError(
                        f"class_distribution value for {cls_key!r} must be numeric, got {type(count).__name__}."
                    )
                if not math.isfinite(float(count)) or count < 0:
                    raise ValueError(
                        f"class_distribution value for {cls_key!r} must be finite and non-negative, got {count!r}."
                    )
                validated_dist[cls_key] = count
            self.class_distribution = validated_dist

        if self.robustness_results is not None:
            if not isinstance(self.robustness_results, dict):
                raise TypeError("robustness_results must be a dict or None.")
            self.robustness_results = dict(self.robustness_results)

        if not isinstance(self.dataset_metadata, dict):
            raise TypeError("dataset_metadata must be a dict.")
        self.dataset_metadata = dict(self.dataset_metadata)

        if not isinstance(self.extra, dict):
            raise TypeError("extra must be a dict.")
        self.extra = dict(self.extra)

    def has_train_val_evidence(self) -> bool:
        """Whether training and validation comparison evidence is available."""
        return (self.train_result is not None and self.validation_result is not None) or (
            self.training_history is not None
        )

    def has_robustness_evidence(self) -> bool:
        """Whether robustness evaluation evidence is available."""
        return bool(self.robustness_results)

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic context summary to a dictionary."""
        return {
            "has_train_result": self.train_result is not None,
            "has_validation_result": self.validation_result is not None,
            "has_training_history": self.training_history is not None,
            "class_distribution": dict(self.class_distribution) if self.class_distribution is not None else None,
            "has_robustness_results": self.has_robustness_evidence(),
            "dataset_metadata": dict(self.dataset_metadata),
            "extra": dict(self.extra),
        }


@dataclass
class DiagnosisReport:
    """Structured output returned by :class:`~trustbench.diagnosis.engine.DiagnosisEngine`."""

    issues: list[Issue] = field(default_factory=list)
    executed_rules: list[str] = field(default_factory=list)
    skipped_rules: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_issues(self) -> bool:
        """Whether at least one issue was detected."""
        return len(self.issues) > 0

    @property
    def issue_count(self) -> int:
        """Total number of detected issues."""
        return len(self.issues)

    @property
    def issues_by_severity(self) -> dict[IssueSeverity, list[Issue]]:
        """Group issues by :class:`IssueSeverity`."""
        grouped: dict[IssueSeverity, list[Issue]] = {}
        for issue in self.issues:
            sev = issue.severity if isinstance(issue.severity, IssueSeverity) else IssueSeverity(issue.severity)
            grouped.setdefault(sev, []).append(issue)
        return grouped

    @property
    def issues_by_category(self) -> dict[IssueCategory, list[Issue]]:
        """Group issues by :class:`IssueCategory`."""
        grouped: dict[IssueCategory, list[Issue]] = {}
        for issue in self.issues:
            cat = issue.category if isinstance(issue.category, IssueCategory) else IssueCategory(issue.category)
            grouped.setdefault(cat, []).append(issue)
        return grouped

    @property
    def summary(self) -> dict[str, Any]:
        """Compact summary counts across severity, categories, rules, and warnings."""
        severity_counts = {sev.value: 0 for sev in IssueSeverity}
        category_counts: dict[str, int] = {}
        for issue in self.issues:
            sev_val = issue.severity.value if isinstance(issue.severity, Enum) else str(issue.severity)
            cat_val = issue.category.value if isinstance(issue.category, Enum) else str(issue.category)
            severity_counts[sev_val] = severity_counts.get(sev_val, 0) + 1
            category_counts[cat_val] = category_counts.get(cat_val, 0) + 1

        return {
            "total_issues": len(self.issues),
            "by_severity": severity_counts,
            "by_category": category_counts,
            "executed_rules": len(self.executed_rules),
            "skipped_rules": len(self.skipped_rules),
            "warnings": len(self.warnings),
        }

    def get_issues(
        self,
        *,
        category: IssueCategory | str | None = None,
        min_severity: IssueSeverity | str | None = None,
    ) -> list[Issue]:
        """Filter detected issues by category and/or minimum severity rank."""
        cat_filter = (
            category
            if isinstance(category, IssueCategory) or category is None
            else IssueCategory(category.strip().lower())
        )
        min_sev = (
            min_severity
            if isinstance(min_severity, IssueSeverity) or min_severity is None
            else IssueSeverity(min_severity.strip().lower())
        )
        filtered: list[Issue] = []
        for issue in self.issues:
            if cat_filter is not None and issue.category != cat_filter:
                continue
            if min_sev is not None:
                sev = issue.severity if isinstance(issue.severity, IssueSeverity) else IssueSeverity(issue.severity)
                if sev.rank < min_sev.rank:
                    continue
            filtered.append(issue)
        return filtered

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full diagnosis report to a JSON-compatible dictionary."""
        return {
            "summary": self.summary,
            "issues": [issue.to_dict() for issue in self.issues],
            "executed_rules": list(self.executed_rules),
            "skipped_rules": dict(self.skipped_rules),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }
