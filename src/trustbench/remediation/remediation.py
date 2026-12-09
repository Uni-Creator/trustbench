"""Remediation data models, statuses, provenance, and verification contracts (Phase 4)."""

from __future__ import annotations

import datetime
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from trustbench.reporting.artifacts import NpEncoder, _atomic_write_file

if TYPE_CHECKING:
    from trustbench.core.protocols import DatasetAdapter, ModelAdapter

_TEST_SPLIT_PATTERN = re.compile(r"(^|[_\-\s])test(ing|set)?($|[_\-\s])", re.IGNORECASE)


def validate_fitting_split_name(split_name: str) -> str:
    """Validate that *split_name* designates a non-test fitting split.

    Rejects empty names and any split identifier referring to test data
    to prevent leakage during post-hoc calibration or threshold fitting.
    """
    if not isinstance(split_name, str) or not split_name.strip():
        raise ValueError("split_name must be a non-empty string (e.g. 'calibration' or 'validation').")
    cleaned = split_name.strip().lower()
    if _TEST_SPLIT_PATTERN.search(cleaned) or cleaned in {"test", "testing", "final_test", "holdout_test"}:
        raise ValueError(
            f"Refusing to fit remediation parameters on split {split_name!r}: "
            "final test data must not be used for fitting calibration or thresholds."
        )
    return cleaned


class RemediationStatus(str, Enum):
    """Execution outcome status for a remediation operation."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class VerificationVerdict(str, Enum):
    """Holistic outcome verdict for before/after remediation verification."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    MIXED = "mixed"
    UNCHANGED = "unchanged"
    INCONCLUSIVE = "inconclusive"


class ComparisonOutcome(str, Enum):
    """Standardized Phase 5 outcome classifications for before/after evaluation."""

    IMPROVEMENT_VERIFIED = "improvement_verified"
    PARTIAL_IMPROVEMENT = "partial_improvement"
    NO_MEANINGFUL_IMPROVEMENT = "no_meaningful_improvement"
    REGRESSION_DETECTED = "regression_detected"
    INCONCLUSIVE = "inconclusive"


@dataclass
class AcceptanceCriteria:
    """Structured acceptance thresholds for verifying a remediated model."""

    required_improvements: list[str] = field(default_factory=list)
    min_improvements: dict[str, float] = field(default_factory=dict)
    no_regression_metrics: list[str] = field(default_factory=list)
    max_regressions: dict[str, float] = field(default_factory=dict)
    require_no_regressions: bool = False

    def __post_init__(self) -> None:
        self.required_improvements = _coerce_str_list(
            self.required_improvements, "required_improvements"
        )
        self.no_regression_metrics = _coerce_str_list(
            self.no_regression_metrics, "no_regression_metrics"
        )
        for mapping_name, mapping in (
            ("min_improvements", self.min_improvements),
            ("max_regressions", self.max_regressions),
        ):
            if not isinstance(mapping, dict):
                raise TypeError(f"{mapping_name} must be a dict.")
            for key, val in mapping.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(f"{mapping_name}[{key!r}] must be a finite number, got {val!r}.")
                if float(val) < 0.0:
                    raise ValueError(f"{mapping_name}[{key!r}] must be >= 0.0, got {val!r}.")

    @classmethod
    def from_input(
        cls,
        criteria: AcceptanceCriteria | Mapping[str, Any] | None,
    ) -> AcceptanceCriteria | None:
        """Coerce a dict or AcceptanceCriteria instance into AcceptanceCriteria."""
        if criteria is None:
            return None
        if isinstance(criteria, cls):
            return criteria
        if isinstance(criteria, Mapping):
            return cls(
                required_improvements=list(criteria.get("required_improvements", [])),
                min_improvements={
                    str(k): float(v) for k, v in dict(criteria.get("min_improvements", {})).items()
                },
                no_regression_metrics=list(criteria.get("no_regression_metrics", [])),
                max_regressions={
                    str(k): float(v) for k, v in dict(criteria.get("max_regressions", {})).items()
                },
                require_no_regressions=bool(criteria.get("require_no_regressions", False)),
            )
        raise TypeError(
            f"acceptance_criteria must be AcceptanceCriteria, Mapping, or None, got {type(criteria).__name__}."
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize acceptance criteria to a JSON-compatible dictionary."""
        return {
            "required_improvements": list(self.required_improvements),
            "min_improvements": dict(self.min_improvements),
            "no_regression_metrics": list(self.no_regression_metrics),
            "max_regressions": dict(self.max_regressions),
            "require_no_regressions": self.require_no_regressions,
        }


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _coerce_str_list(values: Any, field_name: str) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{field_name} must be a list or tuple of strings.")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} items must be non-empty strings.")
        cleaned = item.strip()
        if cleaned not in result:
            result.append(cleaned)
    return result


@dataclass
class RemediationData:
    """Explicitly labeled data container used for remediation parameter fitting.

    Enforces non-test split designation via ``validate_fitting_split_name`` and accepts
    either a :class:`~trustbench.core.protocols.DatasetAdapter` or precomputed prediction
    arrays (``logits`` or ``probabilities``) paired with ``labels``.
    """

    split_name: str
    dataset: DatasetAdapter | None = None
    logits: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    labels: np.ndarray | None = None
    sample_ids: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.split_name = validate_fitting_split_name(self.split_name)
        if not isinstance(self.metadata, dict):
            raise TypeError(f"metadata must be a dict, got {type(self.metadata).__name__}.")
        self.metadata = dict(self.metadata)
        if (
            self.dataset is None
            and self.logits is None
            and self.probabilities is None
        ):
            raise ValueError(
                "RemediationData requires at least one of 'dataset', 'logits', or 'probabilities'."
            )

    def resolved_sample_ids(self) -> np.ndarray | None:
        """Return sample IDs from explicit ``sample_ids`` or ``dataset`` if available."""
        if self.sample_ids is not None:
            return np.asarray(self.sample_ids)
        if self.dataset is not None and hasattr(self.dataset, "get_sample_ids"):
            return np.asarray(self.dataset.get_sample_ids())
        return None


@dataclass
class RemediationPreview:
    """Dry-run description of proposed changes before explicit user approval."""

    remediation_id: str
    strategy_id: str
    applicable: bool
    description: str
    proposed_changes: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    model_identity: dict[str, Any] = field(default_factory=dict)
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    related_recommendation_ids: list[str] = field(default_factory=list)
    related_issue_ids: list[str] = field(default_factory=list)
    skip_reason: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize preview to a JSON-compatible dictionary."""
        return {
            "remediation_id": self.remediation_id,
            "strategy_id": self.strategy_id,
            "applicable": self.applicable,
            "description": self.description,
            "proposed_changes": list(self.proposed_changes),
            "parameters": dict(self.parameters),
            "model_identity": dict(self.model_identity),
            "dataset_metadata": dict(self.dataset_metadata),
            "related_recommendation_ids": list(self.related_recommendation_ids),
            "related_issue_ids": list(self.related_issue_ids),
            "skip_reason": self.skip_reason,
            "warnings": list(self.warnings),
        }


@dataclass
class RemediationResult:
    """Auditable outcome of a remediation execution with provenance and non-mutating model wrapper."""

    remediation_id: str
    strategy_id: str
    status: RemediationStatus
    approved: bool
    original_model_preserved: bool = True
    remediated_model: ModelAdapter | None = None
    model_identity: dict[str, Any] = field(default_factory=dict)
    dataset_metadata: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    related_recommendation_ids: list[str] = field(default_factory=list)
    related_issue_ids: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=_utc_now_iso)
    before_metrics: dict[str, Any] = field(default_factory=dict)
    after_metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    skip_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            self.status = RemediationStatus(self.status.strip().lower())
        elif not isinstance(self.status, RemediationStatus):
            raise TypeError(f"status must be RemediationStatus, got {type(self.status).__name__}.")
        self.related_recommendation_ids = _coerce_str_list(
            self.related_recommendation_ids, "related_recommendation_ids"
        )
        self.related_issue_ids = _coerce_str_list(self.related_issue_ids, "related_issue_ids")
        if self.status == RemediationStatus.SUCCESS and self.remediated_model is None:
            raise ValueError("Successful RemediationResult must include 'remediated_model'.")
        if not self.original_model_preserved:
            raise ValueError("Remediation must preserve the original model without silent mutation.")

    @property
    def succeeded(self) -> bool:
        """Whether remediation applied cleanly and produced a remediated model."""
        return self.status == RemediationStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        """Serialize remediation result provenance (excluding live model instances)."""
        return {
            "remediation_id": self.remediation_id,
            "strategy_id": self.strategy_id,
            "status": self.status.value,
            "approved": self.approved,
            "original_model_preserved": self.original_model_preserved,
            "remediated_model_type": (
                f"{self.remediated_model.__class__.__module__}.{self.remediated_model.__class__.__qualname__}"
                if self.remediated_model is not None
                else None
            ),
            "model_identity": dict(self.model_identity),
            "dataset_metadata": dict(self.dataset_metadata),
            "parameters": dict(self.parameters),
            "related_recommendation_ids": list(self.related_recommendation_ids),
            "related_issue_ids": list(self.related_issue_ids),
            "timestamp": self.timestamp,
            "before_metrics": dict(self.before_metrics),
            "after_metrics": dict(self.after_metrics),
            "warnings": list(self.warnings),
            "error": self.error,
            "skip_reason": self.skip_reason,
            "metadata": dict(self.metadata),
        }


@dataclass
class MetricDelta:
    """Before/after numeric delta for a single verified metric."""

    metric_name: str
    before: float
    after: float
    absolute_change: float
    relative_percent_change: float | None
    higher_is_better: bool | None
    outcome: str  # "improved", "regressed", "unchanged", "changed"

    def to_dict(self) -> dict[str, Any]:
        """Serialize metric comparison to a dictionary."""
        return {
            "metric_name": self.metric_name,
            "before": self.before,
            "after": self.after,
            "absolute_change": self.absolute_change,
            "relative_percent_change": self.relative_percent_change,
            "higher_is_better": self.higher_is_better,
            "outcome": self.outcome,
        }


@dataclass
class VerificationReport:
    """Structured before/after comparison verifying remediation on a held-out split."""

    verdict: VerificationVerdict
    evaluation_split_name: str
    fitting_split_name: str | None
    original_metrics: dict[str, Any]
    remediated_metrics: dict[str, Any]
    outcome: ComparisonOutcome = ComparisonOutcome.INCONCLUSIVE
    metric_deltas: dict[str, MetricDelta] = field(default_factory=dict)
    improved_metrics: list[str] = field(default_factory=list)
    regressed_metrics: list[str] = field(default_factory=list)
    unchanged_metrics: list[str] = field(default_factory=list)
    unavailable_metrics: list[str] = field(default_factory=list)
    meets_acceptance_criteria: bool = True
    acceptance_failures: list[str] = field(default_factory=list)
    acceptance_criteria: dict[str, Any] | None = None
    fix_configuration: dict[str, Any] = field(default_factory=dict)
    remediation_summary: dict[str, Any] = field(default_factory=dict)
    reproducibility: dict[str, Any] = field(default_factory=dict)
    summary_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification report to a JSON-compatible dictionary."""
        return {
            "outcome": self.outcome.value,
            "verdict": self.verdict.value,
            "evaluation_split_name": self.evaluation_split_name,
            "fitting_split_name": self.fitting_split_name,
            "improved_metrics": list(self.improved_metrics),
            "regressed_metrics": list(self.regressed_metrics),
            "unchanged_metrics": list(self.unchanged_metrics),
            "unavailable_metrics": list(self.unavailable_metrics),
            "meets_acceptance_criteria": self.meets_acceptance_criteria,
            "acceptance_failures": list(self.acceptance_failures),
            "acceptance_criteria": dict(self.acceptance_criteria) if self.acceptance_criteria else None,
            "fix_configuration": dict(self.fix_configuration),
            "metric_deltas": {k: v.to_dict() for k, v in self.metric_deltas.items()},
            "original_metrics": dict(self.original_metrics),
            "remediated_metrics": dict(self.remediated_metrics),
            "remediation_summary": dict(self.remediation_summary),
            "reproducibility": dict(self.reproducibility),
            "summary_notes": list(self.summary_notes),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    def to_markdown(self) -> str:
        """Render a human-readable Markdown comparison report."""
        lines = [
            "# TrustBench Before/After Comparison Report",
            "",
            f"- **Outcome**: `{self.outcome.value}` (Verdict: `{self.verdict.value}`)",
            f"- **Evaluation Split**: `{self.evaluation_split_name}`",
            f"- **Fitting Split**: `{self.fitting_split_name or 'N/A'}`",
            f"- **Acceptance Criteria Met**: `{self.meets_acceptance_criteria}`",
        ]
        if self.fix_configuration:
            lines.append(
                f"- **Remediation**: `{self.fix_configuration.get('remediation_id', 'unknown')}` "
                f"(Parameters: `{json.dumps(self.fix_configuration.get('parameters', {}), cls=NpEncoder)}`)"
            )
        lines.extend(["", "## Metric Comparison", ""])
        if self.metric_deltas:
            lines.extend([
                "| Metric | Before | After | Abs Change | Rel Change | Outcome |",
                "|---|---:|---:|---:|---:|---|",
            ])
            for name in sorted(self.metric_deltas.keys()):
                d = self.metric_deltas[name]
                rel_str = f"{d.relative_percent_change:+.2f}%" if d.relative_percent_change is not None else "N/A"
                lines.append(
                    f"| `{name}` | `{d.before:.4f}` | `{d.after:.4f}` | "
                    f"`{d.absolute_change:+.4f}` | `{rel_str}` | `{d.outcome}` |"
                )
        else:
            lines.append("_No comparable metrics available._")

        if self.unavailable_metrics:
            lines.extend(["", f"**Unavailable metrics**: {', '.join(self.unavailable_metrics)}"])
        if self.acceptance_failures:
            lines.extend(["", "## Acceptance Criteria Failures", ""])
            lines.extend(f"- {failure}" for failure in self.acceptance_failures)
        if self.summary_notes:
            lines.extend(["", "## Notes", ""])
            lines.extend(f"- {note}" for note in self.summary_notes)
        if self.warnings:
            lines.extend(["", "## Warnings", ""])
            lines.extend(f"- {w}" for w in self.warnings)
        lines.append("")
        return "\n".join(lines)

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        """Atomically persist ``comparison_report.json`` and ``comparison_report.md``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "comparison_report.json"
        md_path = out / "comparison_report.md"

        payload = json.dumps(self.to_dict(), indent=2, cls=NpEncoder)
        _atomic_write_file(json_path, lambda p: p.write_text(payload, encoding="utf-8"))
        md_content = self.to_markdown()
        _atomic_write_file(md_path, lambda p: p.write_text(md_content, encoding="utf-8"))
        return {"json": json_path, "markdown": md_path}
