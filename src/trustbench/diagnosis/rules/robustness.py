"""Robustness and perturbation sensitivity diagnostic rule (Phase 2)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbench.diagnosis.issue import (
    DiagnosticContext,
    Issue,
    IssueCategory,
    IssueSeverity,
)
from trustbench.diagnosis.registry import DiagnosticRule
from trustbench.diagnosis.rules._utils import (
    as_float,
    estimate_evidence_certainty,
    validate_positive_float,
)

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult


def _extract_robustness_payload(
    result: EvaluationResult,
    context: DiagnosticContext | None,
) -> tuple[dict[str, Any] | None, str]:
    raw: Any = None
    source = ""
    if context is not None and isinstance(context.robustness_results, dict) and context.robustness_results:
        raw = context.robustness_results
        source = "context.robustness_results"
    elif isinstance(result.metrics, dict) and isinstance(result.metrics.get("robustness"), dict):
        rb = result.metrics["robustness"]
        if rb and rb.get("skipped") is not True:
            raw = rb
            source = "result.metrics['robustness']"

    if not isinstance(raw, dict) or not raw:
        return None, ""

    # Full RobustnessEvaluator suite payload wraps computed summary inside "aggregation"
    if isinstance(raw.get("aggregation"), dict) and raw["aggregation"]:
        return raw["aggregation"], f"{source}.aggregation"

    # evaluate_distribution_shift() payload stores degradation stats in "degradation"
    if isinstance(raw.get("degradation"), dict) and raw["degradation"]:
        deg = raw["degradation"]
        normalized = {
            "mean_accuracy_drop": deg.get("accuracy_drop"),
            "relative_accuracy_drop": deg.get("relative_accuracy_drop"),
            "mean_calibration_degradation": deg.get("delta_ece"),
            "clean_accuracy": deg.get("clean_accuracy"),
            "shifted_accuracy": deg.get("shifted_accuracy"),
            "shift_type": raw.get("shift_type"),
        }
        return normalized, f"{source}.degradation"

    return raw, source


class RobustnessDiagnosisRule(DiagnosticRule):
    """Diagnoses performance and calibration degradation under input corruptions or shifts.

    Reuses aggregated outputs from
    :func:`~trustbench.robustness.aggregation.compute_robustness_aggregation`,
    :class:`~trustbench.robustness.evaluator.RobustnessEvaluator`, or
    :func:`~trustbench.evaluation.distribution_shift.evaluate_distribution_shift`.

    Default configuration thresholds:
      - ``accuracy_drop_medium`` (0.10): Mean accuracy drop cutoff.
      - ``accuracy_drop_high`` (0.20): High-severity accuracy drop cutoff.
      - ``accuracy_drop_critical`` (0.35): Critical accuracy drop cutoff.
      - ``relative_drop_threshold`` (0.15): Relative accuracy drop ``(clean - corr) / clean`` cutoff.
      - ``ece_degradation_threshold`` (0.08): Increase in ECE under corruption/shift.
      - ``corruption_drop_threshold`` (0.25): Per-corruption accuracy drop identifying damaging shifts.
      - ``min_samples_reliable`` (100): Sample scaling factor for certainty.
    """

    rule_id = "robustness_diagnosis"
    name = "Robustness Diagnosis"
    category = IssueCategory.ROBUSTNESS
    description = (
        "Detects large accuracy drops, calibration instability, and high-impact "
        "corruption vulnerabilities from robustness or shift evaluations."
    )
    required_metrics = ()
    requires_context = False
    tags = ("robustness", "corruptions", "distribution_shift")

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "accuracy_drop_medium": 0.10,
            "accuracy_drop_high": 0.20,
            "accuracy_drop_critical": 0.35,
            "relative_drop_threshold": 0.15,
            "ece_degradation_threshold": 0.08,
            "corruption_drop_threshold": 0.25,
            "min_samples_reliable": 100,
        }

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        payload, _ = _extract_robustness_payload(result, context)
        if payload is None:
            return "Missing robustness or distribution-shift evaluation results."

        has_metric = any(
            as_float(payload.get(k)) is not None
            for k in (
                "mean_accuracy_drop",
                "relative_accuracy_drop",
                "mean_calibration_degradation",
                "accuracy_drop",
                "delta_ece",
            )
        )
        cw = payload.get("corruption_wise")
        has_cw = isinstance(cw, dict) and len(cw) > 0
        if not has_metric and not has_cw:
            return "Robustness payload contains no recognized degradation metrics or corruption breakdowns."
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        payload, source = _extract_robustness_payload(result, context)
        if payload is None:
            return []

        cfg = self.merge_config(config)
        drop_med = validate_positive_float(cfg["accuracy_drop_medium"], "accuracy_drop_medium")
        drop_high = validate_positive_float(cfg["accuracy_drop_high"], "accuracy_drop_high")
        drop_crit = validate_positive_float(cfg["accuracy_drop_critical"], "accuracy_drop_critical")
        rel_thresh = validate_positive_float(cfg["relative_drop_threshold"], "relative_drop_threshold")
        ece_deg_thresh = validate_positive_float(
            cfg["ece_degradation_threshold"], "ece_degradation_threshold"
        )
        corr_drop_thresh = validate_positive_float(
            cfg["corruption_drop_threshold"], "corruption_drop_threshold"
        )
        min_reliable = int(cfg["min_samples_reliable"])

        n_samples = len(result.labels) if result.labels is not None else 0
        if n_samples == 0 and context is not None:
            meta_n = as_float(context.dataset_metadata.get("num_samples"))
            if meta_n is not None:
                n_samples = int(meta_n)

        mean_drop = as_float(payload.get("mean_accuracy_drop"))
        if mean_drop is None:
            mean_drop = as_float(payload.get("accuracy_drop"))
        rel_drop = as_float(payload.get("relative_accuracy_drop"))
        delta_ece = as_float(payload.get("mean_calibration_degradation"))
        if delta_ece is None:
            delta_ece = as_float(payload.get("delta_ece"))
        mean_corr_acc = as_float(payload.get("mean_corruption_accuracy"))
        worst_case = payload.get("worst_case_condition")

        issues: list[Issue] = []

        # 1. Overall accuracy degradation under shift/corruption
        abs_triggered = mean_drop is not None and mean_drop > drop_med
        rel_triggered = rel_drop is not None and rel_drop > rel_thresh
        if abs_triggered or rel_triggered:
            eff_drop = mean_drop if mean_drop is not None else 0.0
            if eff_drop > drop_crit or (rel_drop is not None and rel_drop > 0.40):
                severity = IssueSeverity.CRITICAL
            elif eff_drop > drop_high or (rel_drop is not None and rel_drop > 0.25):
                severity = IssueSeverity.HIGH
            else:
                severity = IssueSeverity.MEDIUM

            excess_abs = ((mean_drop - drop_med) / max(drop_med, 1e-6)) if abs_triggered and mean_drop is not None else 0.0
            excess_rel = ((rel_drop - rel_thresh) / max(rel_thresh, 1e-6)) if rel_triggered and rel_drop is not None else 0.0
            certainty = estimate_evidence_certainty(
                max(n_samples, 50),
                excess_ratio=max(excess_abs, excess_rel),
                min_reliable_samples=min_reliable,
            )

            issues.append(
                self.build_issue(
                    name="Robustness Accuracy Degradation",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Observed substantial accuracy drop under perturbation/shift: "
                        f"mean_accuracy_drop={mean_drop if mean_drop is not None else 'N/A'}, "
                        f"relative_accuracy_drop={rel_drop if rel_drop is not None else 'N/A'}."
                    ),
                    evidence={
                        "triggered_metric": "mean_accuracy_drop" if abs_triggered else "relative_accuracy_drop",
                        "mean_accuracy_drop": mean_drop,
                        "accuracy_drop_threshold": drop_med,
                        "relative_accuracy_drop": rel_drop,
                        "relative_drop_threshold": rel_thresh,
                        "mean_corruption_accuracy": mean_corr_acc,
                        "worst_case_condition": worst_case if isinstance(worst_case, dict) else None,
                        "evidence_source": source,
                        "sample_count": n_samples,
                    },
                    possible_causes=[
                        "Model representations may rely on high-frequency or brittle clean-distribution features sensitive to perturbations (hypothesis).",
                        "Training augmentation policy may lack coverage of the evaluated corruption families (hypothesis).",
                    ],
                )
            )

        # 2. Calibration degradation under shift
        if delta_ece is not None and delta_ece > ece_deg_thresh:
            severity = IssueSeverity.HIGH if delta_ece > ece_deg_thresh * 2.0 else IssueSeverity.MEDIUM
            excess = (delta_ece - ece_deg_thresh) / max(ece_deg_thresh, 1e-6)
            certainty = estimate_evidence_certainty(
                max(n_samples, 50),
                excess_ratio=excess,
                min_reliable_samples=min_reliable,
            )
            issues.append(
                self.build_issue(
                    name="Calibration Instability Under Shift",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Expected Calibration Error increased by {delta_ece:+.4f} under shift/corruption, "
                        f"exceeding threshold {ece_deg_thresh:.4f}."
                    ),
                    evidence={
                        "triggered_metric": "mean_calibration_degradation",
                        "observed_delta_ece": delta_ece,
                        "threshold": ece_deg_thresh,
                        "mean_corruption_ece": as_float(payload.get("mean_corruption_ece")),
                        "evidence_source": source,
                        "sample_count": n_samples,
                    },
                    possible_causes=[
                        "Predicted probabilities remain high even as accuracy drops on corrupted inputs (hypothesis).",
                        "Uncalibrated feature norms or logit scaling break down outside the training manifold (hypothesis).",
                    ],
                )
            )

        # 3. Specific damaging corruptions
        cw = payload.get("corruption_wise")
        if isinstance(cw, dict) and cw:
            damaging: list[dict[str, Any]] = []
            for c_name in sorted(cw.keys()):
                entry = cw[c_name]
                if not isinstance(entry, dict):
                    continue
                c_drop = as_float(entry.get("accuracy_drop"))
                if c_drop is not None and c_drop > corr_drop_thresh:
                    damaging.append(
                        {
                            "corruption": str(c_name),
                            "accuracy_drop": c_drop,
                            "mean_accuracy": as_float(entry.get("mean_accuracy")),
                            "delta_ece": as_float(entry.get("delta_ece")),
                        }
                    )

            if damaging:
                damaging.sort(key=lambda d: (-d["accuracy_drop"], d["corruption"]))
                worst = damaging[0]
                max_drop = worst["accuracy_drop"]
                severity = (
                    IssueSeverity.CRITICAL
                    if max_drop > drop_crit
                    else (IssueSeverity.HIGH if max_drop > corr_drop_thresh * 1.3 else IssueSeverity.MEDIUM)
                )
                excess = (max_drop - corr_drop_thresh) / max(corr_drop_thresh, 1e-6)
                certainty = estimate_evidence_certainty(
                    max(n_samples, 50),
                    excess_ratio=excess,
                    min_reliable_samples=min_reliable,
                )
                top_names = ", ".join(f"{d['corruption']} (-{d['accuracy_drop']:.3f})" for d in damaging[:3])
                issues.append(
                    self.build_issue(
                        name="Severe Vulnerability to Specific Corruption",
                        severity=severity,
                        certainty=certainty,
                        explanation=(
                            f"{len(damaging)} corruption type(s) caused accuracy drops exceeding "
                            f"{corr_drop_thresh:.3f}: {top_names}."
                        ),
                        evidence={
                            "triggered_metric": "corruption_wise.accuracy_drop",
                            "threshold": corr_drop_thresh,
                            "worst_corruption": worst["corruption"],
                            "worst_accuracy_drop": max_drop,
                            "damaging_corruptions": damaging,
                            "worst_case_condition": worst_case if isinstance(worst_case, dict) else None,
                            "evidence_source": source,
                            "sample_count": n_samples,
                        },
                        possible_causes=[
                            "Model feature extractors may be disproportionately sensitive to specific spatial, spectral, or photometric distortions (hypothesis).",
                            "Preprocessing or normalization may amplify specific sensor/corruption artifacts (hypothesis).",
                        ],
                    )
                )

        return issues
