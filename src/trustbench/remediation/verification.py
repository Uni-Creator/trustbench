"""Before/after remediation evaluation, comparison, and verification (Phases 4 & 5)."""

from __future__ import annotations

import datetime
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

import trustbench
from trustbench.core.evaluator import evaluate
from trustbench.core.protocols import DatasetAdapter, ModelAdapter
from trustbench.core.reproducibility import get_environment_info
from trustbench.diagnosis.engine import DiagnosisEngine
from trustbench.diagnosis.issue import DiagnosisReport, DiagnosticContext
from trustbench.experiments.comparison import METRIC_DIRECTIONS
from trustbench.experiments.lineage import compute_dataset_fingerprint
from trustbench.recommendations.engine import RecommendationEngine
from trustbench.recommendations.recommendation import (
    RecommendationContext,
    RecommendationReport,
)
from trustbench.remediation.engine import RemediationEngine
from trustbench.remediation.remediation import (
    AcceptanceCriteria,
    ComparisonOutcome,
    MetricDelta,
    RemediationData,
    RemediationResult,
    VerificationReport,
    VerificationVerdict,
)

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult

_VERIFICATION_METRIC_DIRECTIONS: dict[str, bool] = {
    **METRIC_DIRECTIONS,
    "binary_precision": True,
    "binary_recall": True,
    "binary_f1": True,
    "specificity": True,
}

_DISALLOWED_VERIFICATION_SPLITS = frozenset(
    {"calibration", "cal", "validation", "val", "train", "training", "dev"}
)


@dataclass
class BeforeAfterWorkflowResult:
    """Complete end-to-end record for Original -> Diagnosis -> Recommendation -> Remediation -> Comparison."""

    original_evaluation: EvaluationResult
    diagnosis: DiagnosisReport
    recommendations: RecommendationReport
    remediation: RemediationResult | None
    modified_evaluation: EvaluationResult | None
    comparison: VerificationReport
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize workflow summary and comparison report to a dictionary."""
        return {
            "diagnosis": self.diagnosis.to_dict(),
            "recommendations": self.recommendations.to_dict(),
            "remediation": self.remediation.to_dict() if self.remediation is not None else None,
            "comparison": self.comparison.to_dict(),
            "metadata": dict(self.metadata),
        }


def _extract_comparable_metrics(
    eval_result: EvaluationResult,
    *,
    positive_class: int = 1,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, val in eval_result.summary.items():
        if key == "total_samples":
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            metrics[key] = float(val)

    cal_block = eval_result.metrics.get("calibration")
    if isinstance(cal_block, dict) and cal_block.get("skipped") is not True:
        for k in ("nll", "mce"):
            v = cal_block.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                metrics[k] = float(v)

    cls_block = eval_result.metrics.get("classification")
    if isinstance(cls_block, dict):
        cm = cls_block.get("confusion_matrix")
        if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2:
            pos = positive_class if positive_class in (0, 1) else 1
            neg = 1 - pos
            tp = int(cm[pos][pos])
            fp = int(cm[neg][pos])
            fn = int(cm[pos][neg])
            tn = int(cm[neg][neg])
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            metrics["binary_precision"] = prec
            metrics["binary_recall"] = rec
            metrics["binary_f1"] = f1
            metrics["specificity"] = spec

    return metrics


def _validate_evaluation_split_name(
    evaluation_split_name: str,
    fitting_split_name: str | None,
) -> str:
    if not isinstance(evaluation_split_name, str) or not evaluation_split_name.strip():
        raise ValueError("evaluation_split_name must be a non-empty string.")
    eval_split = evaluation_split_name.strip().lower()
    if eval_split in _DISALLOWED_VERIFICATION_SPLITS:
        raise ValueError(
            f"Refusing final verification on split {evaluation_split_name!r}: "
            "calibration, validation, and training splits must not be used as the unbiased verification set."
        )
    if fitting_split_name and eval_split == fitting_split_name.strip().lower():
        raise ValueError(
            f"Verification split {evaluation_split_name!r} matches fitting split {fitting_split_name!r}."
        )
    return eval_split


def _check_split_separation(
    evaluation_dataset: DatasetAdapter,
    *,
    evaluation_split_name: str,
    fitting_data: RemediationData | None,
    fitting_split_name: str | None,
) -> None:
    _validate_evaluation_split_name(evaluation_split_name, fitting_split_name)

    if fitting_data is None:
        return

    if fitting_data.dataset is not None and evaluation_dataset is fitting_data.dataset:
        raise ValueError(
            "Data leakage detected: evaluation_dataset is the same object as fitting_data.dataset."
        )

    fit_ids = fitting_data.resolved_sample_ids()
    if fit_ids is not None and len(fit_ids) > 0:
        eval_ids = np.asarray(evaluation_dataset.get_sample_ids())
        overlap = np.intersect1d(fit_ids, eval_ids)
        if len(overlap) > 0:
            raise ValueError(
                f"Data leakage detected: evaluation_dataset shares {len(overlap)} sample ID(s) "
                "with the remediation fitting split."
            )


def _check_result_leakage_and_alignment(
    original_result: EvaluationResult,
    modified_result: EvaluationResult,
    *,
    evaluation_split_name: str,
    fitting_data: RemediationData | None,
    fitting_split_name: str | None,
) -> None:
    _validate_evaluation_split_name(evaluation_split_name, fitting_split_name)

    if len(original_result.labels) != len(modified_result.labels):
        raise ValueError(
            f"Cannot compare mismatched evaluation results: original has {len(original_result.labels)} "
            f"samples while modified has {len(modified_result.labels)} samples."
        )
    if not np.array_equal(original_result.labels, modified_result.labels):
        raise ValueError(
            "Cannot compare evaluation results with different ground-truth labels."
        )
    if not np.array_equal(original_result.sample_ids, modified_result.sample_ids):
        raise ValueError(
            "Cannot compare evaluation results with different sample_ids."
        )

    if fitting_data is not None:
        fit_ids = fitting_data.resolved_sample_ids()
        if fit_ids is not None and len(fit_ids) > 0:
            overlap = np.intersect1d(fit_ids, original_result.sample_ids)
            if len(overlap) > 0:
                raise ValueError(
                    f"Data leakage detected: evaluated results share {len(overlap)} sample ID(s) "
                    "with the remediation fitting split."
                )


def _evaluate_acceptance_criteria(
    criteria: AcceptanceCriteria | None,
    *,
    deltas: dict[str, MetricDelta],
    improved: list[str],
    regressed: list[str],
) -> tuple[bool, list[str], bool]:
    """Return (meets_criteria, failures, has_forbidden_regression)."""
    if criteria is None:
        return True, [], False

    failures: list[str] = []
    forbidden_regression = False

    for metric_name in criteria.required_improvements:
        if metric_name not in deltas:
            failures.append(f"Required metric {metric_name!r} is unavailable for comparison.")
        elif metric_name not in improved:
            failures.append(f"Required metric {metric_name!r} did not improve.")

    for metric_name, min_gain in criteria.min_improvements.items():
        delta = deltas.get(metric_name)
        if delta is None:
            failures.append(f"Metric {metric_name!r} is unavailable for min_improvements check.")
            continue
        if delta.higher_is_better is None:
            failures.append(f"Metric {metric_name!r} has unknown optimization direction.")
            continue
        favorable_gain = delta.absolute_change if delta.higher_is_better else -delta.absolute_change
        if favorable_gain + 1e-12 < min_gain:
            failures.append(
                f"Metric {metric_name!r} favorable change ({favorable_gain:+.4f}) "
                f"did not meet minimum required improvement ({min_gain:+.4f})."
            )

    for metric_name in criteria.no_regression_metrics:
        if metric_name in regressed:
            failures.append(f"Protected metric {metric_name!r} regressed.")
            forbidden_regression = True

    for metric_name, max_drop in criteria.max_regressions.items():
        delta = deltas.get(metric_name)
        if delta is None or delta.higher_is_better is None:
            continue
        unfavorable_drop = -delta.absolute_change if delta.higher_is_better else delta.absolute_change
        if unfavorable_drop > max_drop + 1e-12:
            failures.append(
                f"Metric {metric_name!r} regressed by {unfavorable_drop:.4f}, "
                f"exceeding tolerance {max_drop:.4f}."
            )
            forbidden_regression = True

    if criteria.require_no_regressions and regressed:
        failures.append(f"Strict no-regression policy violated by: {regressed}.")
        forbidden_regression = True

    return len(failures) == 0, failures, forbidden_regression


def _classify_outcome_and_verdict(
    *,
    deltas: dict[str, MetricDelta],
    improved: list[str],
    regressed: list[str],
    meets_criteria: bool,
    forbidden_regression: bool,
) -> tuple[ComparisonOutcome, VerificationVerdict]:
    if not deltas:
        return ComparisonOutcome.INCONCLUSIVE, VerificationVerdict.INCONCLUSIVE

    if forbidden_regression or (regressed and not improved):
        return ComparisonOutcome.REGRESSION_DETECTED, VerificationVerdict.REGRESSED

    if improved and not regressed:
        if meets_criteria:
            return ComparisonOutcome.IMPROVEMENT_VERIFIED, VerificationVerdict.IMPROVED
        return ComparisonOutcome.PARTIAL_IMPROVEMENT, VerificationVerdict.MIXED

    if improved and regressed:
        return ComparisonOutcome.PARTIAL_IMPROVEMENT, VerificationVerdict.MIXED

    # Neither improved nor regressed
    if meets_criteria:
        return ComparisonOutcome.NO_MEANINGFUL_IMPROVEMENT, VerificationVerdict.UNCHANGED
    return ComparisonOutcome.NO_MEANINGFUL_IMPROVEMENT, VerificationVerdict.INCONCLUSIVE


def _build_fix_configuration(remediation: RemediationResult | None) -> dict[str, Any]:
    if remediation is None:
        return {}
    return {
        "remediation_id": remediation.remediation_id,
        "strategy_id": remediation.strategy_id,
        "status": remediation.status.value,
        "parameters": dict(remediation.parameters),
        "related_recommendation_ids": list(remediation.related_recommendation_ids),
        "related_issue_ids": list(remediation.related_issue_ids),
        "timestamp": remediation.timestamp,
    }


def compare_evaluation_results(
    original_result: EvaluationResult,
    modified_result: EvaluationResult,
    *,
    remediation_result: RemediationResult | None = None,
    fitting_data: RemediationData | None = None,
    fitting_split_name: str | None = None,
    evaluation_split_name: str = "test",
    min_delta: float = 1e-4,
    acceptance_criteria: AcceptanceCriteria | Mapping[str, Any] | None = None,
    seed: int | None = None,
    dataset_fingerprint: str | None = None,
) -> VerificationReport:
    """Compare two aligned :class:`EvaluationResult` objects and produce a Phase 5 verification report."""
    parsed_criteria = AcceptanceCriteria.from_input(acceptance_criteria)
    remediation_summary = remediation_result.to_dict() if remediation_result is not None else {}
    fix_config = _build_fix_configuration(remediation_result)

    inferred_fitting_split = fitting_split_name
    if inferred_fitting_split is None and remediation_result is not None:
        ds_meta = remediation_result.dataset_metadata
        if isinstance(ds_meta.get("split_name"), str):
            inferred_fitting_split = ds_meta["split_name"]
    if inferred_fitting_split is None and fitting_data is not None:
        inferred_fitting_split = fitting_data.split_name

    _check_result_leakage_and_alignment(
        original_result,
        modified_result,
        evaluation_split_name=evaluation_split_name,
        fitting_data=fitting_data,
        fitting_split_name=inferred_fitting_split,
    )

    positive_class = (
        int(remediation_result.parameters.get("positive_class", 1))
        if remediation_result is not None
        else 1
    )

    orig_scalars = _extract_comparable_metrics(original_result, positive_class=positive_class)
    rem_scalars = _extract_comparable_metrics(modified_result, positive_class=positive_class)

    all_keys = sorted(set(orig_scalars.keys()) | set(rem_scalars.keys()))
    deltas: dict[str, MetricDelta] = {}
    improved: list[str] = []
    regressed: list[str] = []
    unchanged: list[str] = []
    unavailable: list[str] = []

    for key in all_keys:
        b_val = orig_scalars.get(key)
        a_val = rem_scalars.get(key)
        if b_val is None or a_val is None:
            unavailable.append(key)
            continue

        diff = float(a_val - b_val)
        rel_pct = float(diff / abs(b_val) * 100.0) if abs(b_val) > 1e-12 else None
        higher_is_better = _VERIFICATION_METRIC_DIRECTIONS.get(key)

        if abs(diff) <= min_delta:
            outcome_label = "unchanged"
            unchanged.append(key)
        elif higher_is_better is None:
            outcome_label = "changed"
            unchanged.append(key)
        elif (diff > 0 and higher_is_better) or (diff < 0 and not higher_is_better):
            outcome_label = "improved"
            improved.append(key)
        else:
            outcome_label = "regressed"
            regressed.append(key)

        deltas[key] = MetricDelta(
            metric_name=key,
            before=b_val,
            after=a_val,
            absolute_change=diff,
            relative_percent_change=rel_pct,
            higher_is_better=higher_is_better,
            outcome=outcome_label,
        )

    meets_criteria, acceptance_failures, forbidden_regression = _evaluate_acceptance_criteria(
        parsed_criteria,
        deltas=deltas,
        improved=improved,
        regressed=regressed,
    )

    outcome, verdict = _classify_outcome_and_verdict(
        deltas=deltas,
        improved=improved,
        regressed=regressed,
        meets_criteria=meets_criteria,
        forbidden_regression=forbidden_regression,
    )

    warnings: list[str] = []
    if unavailable:
        warnings.append(
            f"Some metrics were unavailable on one or both models and excluded from delta scoring: {unavailable}."
        )

    cal_only = (
        ("ece" in improved or "nll" in improved or "brier_score" in improved)
        and "accuracy" in unchanged
        and "accuracy" not in improved
    )

    summary_notes: list[str] = []
    if cal_only:
        summary_notes.append(
            "Calibration improved without changing classification accuracy (calibration-only improvement)."
        )
    if outcome == ComparisonOutcome.PARTIAL_IMPROVEMENT:
        summary_notes.append(
            "Some target metrics improved while other metrics regressed or acceptance criteria were only partially met."
        )
    elif outcome == ComparisonOutcome.NO_MEANINGFUL_IMPROVEMENT:
        summary_notes.append(
            "No evaluated metrics changed beyond the configured significance threshold (min_delta)."
        )

    reproducibility = {
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "trustbench_version": trustbench.__version__,
        "seed": seed,
        "evaluation_split_name": evaluation_split_name,
        "fitting_split_name": inferred_fitting_split,
        "dataset_fingerprint": dataset_fingerprint,
        "total_samples": len(original_result.labels),
        "environment": get_environment_info(),
    }

    return VerificationReport(
        verdict=verdict,
        outcome=outcome,
        evaluation_split_name=evaluation_split_name,
        fitting_split_name=inferred_fitting_split,
        original_metrics=orig_scalars,
        remediated_metrics=rem_scalars,
        metric_deltas=deltas,
        improved_metrics=improved,
        regressed_metrics=regressed,
        unchanged_metrics=unchanged,
        unavailable_metrics=unavailable,
        meets_acceptance_criteria=meets_criteria,
        acceptance_failures=acceptance_failures,
        acceptance_criteria=parsed_criteria.to_dict() if parsed_criteria else None,
        fix_configuration=fix_config,
        remediation_summary=remediation_summary,
        reproducibility=reproducibility,
        summary_notes=summary_notes,
        warnings=warnings,
        metadata={
            "total_samples": len(original_result.labels),
            "calibration_only_improvement": cal_only,
            "min_delta": min_delta,
        },
    )


def verify_remediation(
    original_model: ModelAdapter,
    remediated: ModelAdapter | RemediationResult,
    evaluation_dataset: DatasetAdapter,
    *,
    fitting_data: RemediationData | None = None,
    fitting_split_name: str | None = None,
    evaluation_split_name: str = "test",
    metrics: tuple[str, ...] | list[str] | None = None,
    batch_size: int = 100,
    class_names: list[str] | tuple[str, ...] | None = None,
    seed: int | None = None,
    min_delta: float = 1e-4,
    acceptance_criteria: AcceptanceCriteria | Mapping[str, Any] | None = None,
) -> VerificationReport:
    """Evaluate original and remediated models on a held-out split and verify outcomes."""
    remediation_result: RemediationResult | None = None
    inferred_fitting_split = fitting_split_name

    if isinstance(remediated, RemediationResult):
        remediation_result = remediated
        if inferred_fitting_split is None:
            ds_meta = remediated.dataset_metadata
            if isinstance(ds_meta.get("split_name"), str):
                inferred_fitting_split = ds_meta["split_name"]
        if not remediated.succeeded or remediated.remediated_model is None:
            parsed_criteria = AcceptanceCriteria.from_input(acceptance_criteria)
            return VerificationReport(
                verdict=VerificationVerdict.INCONCLUSIVE,
                outcome=ComparisonOutcome.INCONCLUSIVE,
                evaluation_split_name=evaluation_split_name,
                fitting_split_name=inferred_fitting_split,
                original_metrics={},
                remediated_metrics={},
                meets_acceptance_criteria=False,
                acceptance_failures=[
                    f"Remediation did not succeed (status={remediated.status.value})."
                ],
                acceptance_criteria=parsed_criteria.to_dict() if parsed_criteria else None,
                fix_configuration=_build_fix_configuration(remediated),
                remediation_summary=remediated.to_dict(),
                reproducibility={
                    "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
                    "trustbench_version": trustbench.__version__,
                    "seed": seed,
                    "evaluation_split_name": evaluation_split_name,
                    "fitting_split_name": inferred_fitting_split,
                },
                summary_notes=["Verification inconclusive because remediation produced no modified model."],
                warnings=["Cannot verify remediation because no remediated model was produced."],
            )
        remediated_model = remediated.remediated_model
    else:
        remediated_model = remediated

    if fitting_data is not None and inferred_fitting_split is None:
        inferred_fitting_split = fitting_data.split_name

    _check_split_separation(
        evaluation_dataset,
        evaluation_split_name=evaluation_split_name,
        fitting_data=fitting_data,
        fitting_split_name=inferred_fitting_split,
    )

    orig_eval = evaluate(
        original_model,
        evaluation_dataset,
        metrics=metrics,
        batch_size=batch_size,
        class_names=class_names,
        seed=seed,
    )
    rem_eval = evaluate(
        remediated_model,
        evaluation_dataset,
        metrics=metrics,
        batch_size=batch_size,
        class_names=class_names,
        seed=seed,
    )

    return compare_evaluation_results(
        orig_eval,
        rem_eval,
        remediation_result=remediation_result,
        fitting_data=fitting_data,
        fitting_split_name=inferred_fitting_split,
        evaluation_split_name=evaluation_split_name,
        min_delta=min_delta,
        acceptance_criteria=acceptance_criteria,
        seed=seed,
        dataset_fingerprint=compute_dataset_fingerprint(evaluation_dataset),
    )


def run_before_after_comparison(
    original_model: ModelAdapter,
    evaluation_dataset: DatasetAdapter,
    *,
    remediation_id: str | None = None,
    fitting_data: RemediationData | None = None,
    approve: bool = False,
    evaluation_split_name: str = "test",
    metrics: tuple[str, ...] | list[str] | None = None,
    batch_size: int = 100,
    class_names: list[str] | tuple[str, ...] | None = None,
    seed: int | None = None,
    min_delta: float = 1e-4,
    acceptance_criteria: AcceptanceCriteria | Mapping[str, Any] | None = None,
    diagnostic_context: DiagnosticContext | None = None,
    recommendation_context: RecommendationContext | None = None,
    remediation_config: dict[str, Any] | None = None,
) -> BeforeAfterWorkflowResult:
    """Execute: Evaluate -> Diagnose -> Recommend -> Optional Remediation -> Re-evaluate -> Compare."""
    _check_split_separation(
        evaluation_dataset,
        evaluation_split_name=evaluation_split_name,
        fitting_data=fitting_data,
        fitting_split_name=fitting_data.split_name if fitting_data is not None else None,
    )

    orig_eval = evaluate(
        original_model,
        evaluation_dataset,
        metrics=metrics,
        batch_size=batch_size,
        class_names=class_names,
        seed=seed,
    )

    diagnosis = DiagnosisEngine().diagnose(orig_eval, context=diagnostic_context)

    inferred_rec_ctx = recommendation_context
    if inferred_rec_ctx is None and fitting_data is not None:
        inferred_rec_ctx = RecommendationContext(
            has_calibration_split=fitting_data.split_name in {"calibration", "cal", "validation", "val"},
            has_validation_split=fitting_data.split_name in {"validation", "val", "calibration", "cal"},
            has_logits=bool(getattr(original_model, "supports_predict_logits", False)),
            has_probabilities=bool(
                getattr(original_model, "supports_predict_proba", False)
                or getattr(original_model, "supports_predict_logits", False)
            ),
            evaluated_split=evaluation_split_name,
        )

    recommendations = RecommendationEngine().recommend(diagnosis, context=inferred_rec_ctx)

    remediation_result: RemediationResult | None = None
    modified_eval: EvaluationResult | None = None

    if remediation_id is not None and approve:
        matched_rec = next(
            (r for r in recommendations.recommendations if r.remediation_id == remediation_id),
            None,
        )
        remediation_result = RemediationEngine().apply(
            remediation_id,
            original_model,
            fitting_data,
            approve=True,
            recommendation=matched_rec,
            config=remediation_config,
        )
        if remediation_result.succeeded and remediation_result.remediated_model is not None:
            modified_eval = evaluate(
                remediation_result.remediated_model,
                evaluation_dataset,
                metrics=metrics,
                batch_size=batch_size,
                class_names=class_names,
                seed=seed,
            )
            comparison = compare_evaluation_results(
                orig_eval,
                modified_eval,
                remediation_result=remediation_result,
                fitting_data=fitting_data,
                evaluation_split_name=evaluation_split_name,
                min_delta=min_delta,
                acceptance_criteria=acceptance_criteria,
                seed=seed,
                dataset_fingerprint=compute_dataset_fingerprint(evaluation_dataset),
            )
        else:
            comparison = verify_remediation(
                original_model,
                remediation_result,
                evaluation_dataset,
                fitting_data=fitting_data,
                evaluation_split_name=evaluation_split_name,
                min_delta=min_delta,
                acceptance_criteria=acceptance_criteria,
                seed=seed,
            )
    else:
        parsed_criteria = AcceptanceCriteria.from_input(acceptance_criteria)
        note = (
            "No remediation was applied (approve=False or remediation_id=None)."
            if not approve
            else "No remediation_id specified."
        )
        comparison = VerificationReport(
            verdict=VerificationVerdict.INCONCLUSIVE,
            outcome=ComparisonOutcome.INCONCLUSIVE,
            evaluation_split_name=evaluation_split_name,
            fitting_split_name=fitting_data.split_name if fitting_data is not None else None,
            original_metrics=_extract_comparable_metrics(orig_eval),
            remediated_metrics={},
            meets_acceptance_criteria=False,
            acceptance_failures=[note],
            acceptance_criteria=parsed_criteria.to_dict() if parsed_criteria else None,
            reproducibility={
                "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "trustbench_version": trustbench.__version__,
                "seed": seed,
                "evaluation_split_name": evaluation_split_name,
                "dataset_fingerprint": compute_dataset_fingerprint(evaluation_dataset),
                "environment": get_environment_info(),
            },
            summary_notes=[note],
            warnings=[note],
        )

    return BeforeAfterWorkflowResult(
        original_evaluation=orig_eval,
        diagnosis=diagnosis,
        recommendations=recommendations,
        remediation=remediation_result,
        modified_evaluation=modified_eval,
        comparison=comparison,
        metadata={
            "remediation_requested": remediation_id,
            "approved": approve,
            "evaluation_split_name": evaluation_split_name,
        },
    )
