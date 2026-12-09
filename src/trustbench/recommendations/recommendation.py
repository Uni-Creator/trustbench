"""Structured recommendation, context, and report models (Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RecommendationPriority(str, Enum):
    """Priority tiers for recommended actions."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"

    @property
    def rank(self) -> int:
        """Numeric priority rank for deterministic sorting (higher = more urgent)."""
        return _PRIORITY_RANKS[self]


_PRIORITY_RANKS: dict[RecommendationPriority, int] = {
    RecommendationPriority.CRITICAL: 4,
    RecommendationPriority.HIGH: 3,
    RecommendationPriority.MEDIUM: 2,
    RecommendationPriority.LOW: 1,
    RecommendationPriority.INFORMATIONAL: 0,
}


class AutomationSupportLevel(str, Enum):
    """Indicates whether an action can be executed automatically or requires manual work."""

    FULLY_AUTOMATED = "fully_automated"
    PARTIALLY_AUTOMATED = "partially_automated"
    MANUAL = "manual"

    @property
    def is_automated(self) -> bool:
        """Return True if TrustBench can execute this action automatically (with approval)."""
        return self == AutomationSupportLevel.FULLY_AUTOMATED


class ImplementationComplexity(str, Enum):
    """Relative engineering/compute effort required to implement a recommendation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def rank(self) -> int:
        """Numeric complexity rank (lower = simpler to apply)."""
        return _COMPLEXITY_RANKS[self]


_COMPLEXITY_RANKS: dict[ImplementationComplexity, int] = {
    ImplementationComplexity.LOW: 0,
    ImplementationComplexity.MEDIUM: 1,
    ImplementationComplexity.HIGH: 2,
}


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _coerce_str_list(values: Any, field_name: str, *, allow_empty: bool = True) -> list[str]:
    if values is None:
        if not allow_empty:
            raise ValueError(f"{field_name} must contain at least one entry.")
        return []
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple of strings.")
    cleaned = [_require_non_empty_str(v, f"{field_name} item") for v in values]
    if not allow_empty and not cleaned:
        raise ValueError(f"{field_name} must contain at least one entry.")
    # Preserve order while removing exact duplicates
    return list(dict.fromkeys(cleaned))


@dataclass
class Recommendation:
    """Actionable recommendation explicitly linked to diagnosed issues and evidence."""

    recommendation_id: str
    title: str
    description: str
    related_issue_ids: list[str]
    priority: RecommendationPriority | str
    expected_benefit: str
    implementation_complexity: ImplementationComplexity | str
    automation_level: AutomationSupportLevel | str
    suggested_action: str
    rationale: str
    strategy_id: str
    required_inputs: list[str] = field(default_factory=list)
    potential_risks: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    supporting_evidence: list[dict[str, Any]] = field(default_factory=list)
    verification_procedure: str = ""
    remediation_id: str | None = None
    contradicts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.recommendation_id = _require_non_empty_str(self.recommendation_id, "recommendation_id")
        self.title = _require_non_empty_str(self.title, "title")
        self.description = _require_non_empty_str(self.description, "description")
        self.expected_benefit = _require_non_empty_str(self.expected_benefit, "expected_benefit")
        self.suggested_action = _require_non_empty_str(self.suggested_action, "suggested_action")
        self.rationale = _require_non_empty_str(self.rationale, "rationale")
        self.strategy_id = _require_non_empty_str(self.strategy_id, "strategy_id")

        self.related_issue_ids = _coerce_str_list(
            self.related_issue_ids, "related_issue_ids", allow_empty=False
        )
        self.required_inputs = _coerce_str_list(self.required_inputs, "required_inputs")
        self.potential_risks = _coerce_str_list(self.potential_risks, "potential_risks")
        self.limitations = _coerce_str_list(self.limitations, "limitations")
        self.contradicts = _coerce_str_list(self.contradicts, "contradicts")

        if isinstance(self.priority, str):
            self.priority = RecommendationPriority(self.priority.strip().lower())
        elif not isinstance(self.priority, RecommendationPriority):
            raise TypeError(
                f"priority must be RecommendationPriority or str, got {type(self.priority).__name__}."
            )

        if isinstance(self.implementation_complexity, str):
            self.implementation_complexity = ImplementationComplexity(
                self.implementation_complexity.strip().lower()
            )
        elif not isinstance(self.implementation_complexity, ImplementationComplexity):
            raise TypeError(
                "implementation_complexity must be ImplementationComplexity or str, "
                f"got {type(self.implementation_complexity).__name__}."
            )

        if isinstance(self.automation_level, str):
            self.automation_level = AutomationSupportLevel(self.automation_level.strip().lower())
        elif not isinstance(self.automation_level, AutomationSupportLevel):
            raise TypeError(
                "automation_level must be AutomationSupportLevel or str, "
                f"got {type(self.automation_level).__name__}."
            )

        if not isinstance(self.supporting_evidence, list) or not all(
            isinstance(item, dict) for item in self.supporting_evidence
        ):
            raise TypeError("supporting_evidence must be a list of dicts.")
        self.supporting_evidence = [dict(item) for item in self.supporting_evidence]

        if not isinstance(self.metadata, dict):
            raise TypeError(f"metadata must be a dict, got {type(self.metadata).__name__}.")
        self.metadata = dict(self.metadata)

        if self.remediation_id is not None:
            self.remediation_id = _require_non_empty_str(self.remediation_id, "remediation_id")

        if self.automation_level != AutomationSupportLevel.FULLY_AUTOMATED and self.remediation_id is not None:
            raise ValueError(
                "remediation_id may only be set when automation_level is 'fully_automated'."
            )

    @property
    def id(self) -> str:
        """Alias for ``recommendation_id``."""
        return self.recommendation_id

    @property
    def is_automatically_actionable(self) -> bool:
        """Whether this recommendation supports automated remediation (Phase 4)."""
        return self.automation_level == AutomationSupportLevel.FULLY_AUTOMATED

    @property
    def requires_manual_intervention(self) -> bool:
        """Whether human/engineering action is required."""
        return self.automation_level != AutomationSupportLevel.FULLY_AUTOMATED

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation to a JSON-compatible dictionary."""
        return {
            "recommendation_id": self.recommendation_id,
            "title": self.title,
            "description": self.description,
            "related_issue_ids": list(self.related_issue_ids),
            "priority": self.priority.value if isinstance(self.priority, Enum) else str(self.priority),
            "expected_benefit": self.expected_benefit,
            "implementation_complexity": (
                self.implementation_complexity.value
                if isinstance(self.implementation_complexity, Enum)
                else str(self.implementation_complexity)
            ),
            "automation_level": (
                self.automation_level.value
                if isinstance(self.automation_level, Enum)
                else str(self.automation_level)
            ),
            "is_automatically_actionable": self.is_automatically_actionable,
            "requires_manual_intervention": self.requires_manual_intervention,
            "suggested_action": self.suggested_action,
            "rationale": self.rationale,
            "supporting_evidence": [dict(item) for item in self.supporting_evidence],
            "required_inputs": list(self.required_inputs),
            "potential_risks": list(self.potential_risks),
            "limitations": list(self.limitations),
            "verification_procedure": self.verification_procedure,
            "strategy_id": self.strategy_id,
            "remediation_id": self.remediation_id,
            "contradicts": list(self.contradicts),
            "metadata": dict(self.metadata),
        }


@dataclass
class RecommendationContext:
    """Optional environment/data availability flags preventing unsafe recommendations.

    Helps recommendation strategies verify whether held-out calibration/validation
    splits, model logits, or retraining workflows are available before suggesting
    actions that could cause data leakage or fail without required inputs.
    """

    has_calibration_split: bool = False
    has_validation_split: bool = False
    has_training_access: bool = False
    has_logits: bool | None = None
    has_probabilities: bool | None = None
    evaluated_split: str | None = None
    available_inputs: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.evaluated_split is not None:
            self.evaluated_split = self.evaluated_split.strip().lower()
        if not isinstance(self.available_inputs, set):
            self.available_inputs = set(self.available_inputs)
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dict.")
        self.metadata = dict(self.metadata)

    @property
    def has_non_test_tuning_split(self) -> bool:
        """True when a held-out calibration or validation split is explicitly available."""
        return bool(self.has_calibration_split or self.has_validation_split)


@dataclass
class RecommendationReport:
    """Structured output returned by :class:`~trustbench.recommendations.engine.RecommendationEngine`."""

    recommendations: list[Recommendation] = field(default_factory=list)
    executed_strategies: list[str] = field(default_factory=list)
    skipped_strategies: dict[str, str] = field(default_factory=dict)
    suppressed_contradictions: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_recommendations(self) -> bool:
        """Whether at least one recommendation was produced."""
        return len(self.recommendations) > 0

    @property
    def count(self) -> int:
        """Total number of recommendations."""
        return len(self.recommendations)

    @property
    def automated_recommendations(self) -> list[Recommendation]:
        """Recommendations that support automated remediation."""
        return [r for r in self.recommendations if r.is_automatically_actionable]

    @property
    def manual_recommendations(self) -> list[Recommendation]:
        """Recommendations requiring manual or guided intervention."""
        return [r for r in self.recommendations if r.requires_manual_intervention]

    def get_by_id(self, recommendation_id: str) -> Recommendation | None:
        """Find a recommendation by ``recommendation_id``."""
        for rec in self.recommendations:
            if rec.recommendation_id == recommendation_id:
                return rec
        return None

    def get_for_issue(self, issue_id: str) -> list[Recommendation]:
        """Return all recommendations linked to *issue_id*."""
        return [r for r in self.recommendations if issue_id in r.related_issue_ids]

    @property
    def summary(self) -> dict[str, Any]:
        """Summary counts across priorities and automation levels."""
        by_priority = {p.value: 0 for p in RecommendationPriority}
        by_automation = {a.value: 0 for a in AutomationSupportLevel}
        for rec in self.recommendations:
            p_val = rec.priority.value if isinstance(rec.priority, Enum) else str(rec.priority)
            a_val = (
                rec.automation_level.value
                if isinstance(rec.automation_level, Enum)
                else str(rec.automation_level)
            )
            by_priority[p_val] = by_priority.get(p_val, 0) + 1
            by_automation[a_val] = by_automation.get(a_val, 0) + 1

        return {
            "total_recommendations": len(self.recommendations),
            "automated_count": len(self.automated_recommendations),
            "manual_count": len(self.manual_recommendations),
            "by_priority": by_priority,
            "by_automation_level": by_automation,
            "executed_strategies": len(self.executed_strategies),
            "skipped_strategies": len(self.skipped_strategies),
            "suppressed_contradictions": len(self.suppressed_contradictions),
            "warnings": len(self.warnings),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full recommendation report to a JSON-compatible dictionary."""
        return {
            "summary": self.summary,
            "recommendations": [rec.to_dict() for rec in self.recommendations],
            "executed_strategies": list(self.executed_strategies),
            "skipped_strategies": dict(self.skipped_strategies),
            "suppressed_contradictions": [dict(c) for c in self.suppressed_contradictions],
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }
