"""Calibration diagnostic rule (Phase 2)."""

from __future__ import annotations

import math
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


def _infer_num_classes(
    result: EvaluationResult,
    context: DiagnosticContext | None,
) -> tuple[int, str]:
    if result.probabilities is not None and result.probabilities.ndim == 2:
        return max(2, int(result.probabilities.shape[1])), "probabilities.shape"
    if context is not None:
        meta_nc = context.dataset_metadata.get("num_classes")
        if isinstance(meta_nc, int) and meta_nc >= 2:
            return meta_nc, "context.dataset_metadata"
    cls_block = result.metrics.get("classification") if isinstance(result.metrics, dict) else None
    if isinstance(cls_block, dict):
        per_class = cls_block.get("per_class")
        if isinstance(per_class, dict) and len(per_class) >= 2:
            return len(per_class), "classification.per_class"
    return 2, "binary_fallback"


def _analyze_reliability_bias(cal_block: dict[str, Any]) -> str | None:
    diagram = cal_block.get("reliability_diagram")
    if not isinstance(diagram, dict):
        return None
    confs = diagram.get("bin_confidences")
    accs = diagram.get("bin_accuracies")
    counts = diagram.get("bin_counts")
    if not (isinstance(confs, list) and isinstance(accs, list) and isinstance(counts, list)):
        return None
    total = sum(int(c) for c in counts if isinstance(c, (int, float)) and c > 0)
    if total <= 0:
        return None
    signed_gap = 0.0
    for conf, acc, cnt in zip(confs, accs, counts, strict=False):
        if isinstance(cnt, (int, float)) and cnt > 0:
            c_val = as_float(conf)
            a_val = as_float(acc)
            if c_val is not None and a_val is not None:
                signed_gap += (float(cnt) / total) * (c_val - a_val)
    if signed_gap > 0.01:
        return "overconfident"
    if signed_gap < -0.01:
        return "underconfident"
    return "mixed"


class CalibrationDiagnosisRule(DiagnosticRule):
    """Detects probability miscalibration using ECE, Adaptive ECE, Brier score, and NLL.

    Default configuration thresholds:
      - ``ece_medium_threshold`` (0.05): Moderate ECE warning cutoff.
      - ``ece_high_threshold`` (0.10): High-severity ECE cutoff.
      - ``ece_critical_threshold`` (0.20): Critical ECE cutoff.
      - ``adaptive_ece_threshold`` (0.08): Fallback/corroborating Adaptive ECE cutoff.
      - ``brier_chance_ratio_threshold`` (0.75): Ratio vs. uniform-chance Brier ``1 - 1/C``.
      - ``brier_score_threshold`` (None): Optional explicit absolute Brier threshold.
      - ``nll_chance_ratio_threshold`` (0.80): Ratio vs. uniform-chance NLL ``ln(C)``.
      - ``nll_threshold`` (None): Optional explicit absolute NLL threshold.
      - ``min_samples_reliable`` (100): Sample count scaling factor for diagnostic certainty.
    """

    rule_id = "calibration_diagnosis"
    name = "Calibration Diagnosis"
    category = IssueCategory.CALIBRATION
    description = (
        "Evaluates calibration quality using ECE, Adaptive ECE, Brier score, and NLL "
        "relative to dataset class baselines."
    )
    required_metrics = ("calibration",)
    requires_context = False
    tags = ("calibration", "probability", "uncertainty")

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "ece_medium_threshold": 0.05,
            "ece_high_threshold": 0.10,
            "ece_critical_threshold": 0.20,
            "adaptive_ece_threshold": 0.08,
            "brier_chance_ratio_threshold": 0.75,
            "brier_score_threshold": None,
            "nll_chance_ratio_threshold": 0.80,
            "nll_threshold": None,
            "min_samples_reliable": 100,
        }

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        del context
        cal = result.metrics.get("calibration")
        if not isinstance(cal, dict) or not cal:
            return "Calibration metric dictionary is missing or empty."
        has_any = any(
            as_float(cal.get(k)) is not None
            for k in ("ece", "adaptive_ece", "brier_score", "nll")
        )
        if not has_any:
            return "Calibration metrics contain no finite values."
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        cfg = self.merge_config(config)
        ece_med = validate_positive_float(cfg["ece_medium_threshold"], "ece_medium_threshold")
        ece_high = validate_positive_float(cfg["ece_high_threshold"], "ece_high_threshold")
        ece_crit = validate_positive_float(cfg["ece_critical_threshold"], "ece_critical_threshold")
        ada_thresh = validate_positive_float(cfg["adaptive_ece_threshold"], "adaptive_ece_threshold")
        brier_ratio = validate_positive_float(
            cfg["brier_chance_ratio_threshold"], "brier_chance_ratio_threshold"
        )
        nll_ratio = validate_positive_float(cfg["nll_chance_ratio_threshold"], "nll_chance_ratio_threshold")
        brier_explicit = (
            validate_positive_float(cfg["brier_score_threshold"], "brier_score_threshold")
            if cfg["brier_score_threshold"] is not None
            else None
        )
        nll_explicit = (
            validate_positive_float(cfg["nll_threshold"], "nll_threshold")
            if cfg["nll_threshold"] is not None
            else None
        )
        min_reliable = int(cfg["min_samples_reliable"])

        cal = result.metrics["calibration"]
        n_samples = len(result.labels) if result.labels is not None else 0
        num_classes, nc_source = _infer_num_classes(result, context)

        ece = as_float(cal.get("ece"))
        ada_ece = as_float(cal.get("adaptive_ece"))
        mce = as_float(cal.get("mce"))
        brier = as_float(cal.get("brier_score"))
        nll = as_float(cal.get("nll"))
        bias_direction = _analyze_reliability_bias(cal)

        issues: list[Issue] = []

        # 1. Expected Calibration Error (or Adaptive ECE fallback)
        primary_cal_metric = "ece" if ece is not None else ("adaptive_ece" if ada_ece is not None else None)
        primary_val = ece if ece is not None else ada_ece
        primary_thresh = ece_med if ece is not None else ada_thresh

        if primary_cal_metric is not None and primary_val is not None and primary_val > primary_thresh:
            if primary_val > ece_crit:
                severity = IssueSeverity.CRITICAL
            elif primary_val > ece_high:
                severity = IssueSeverity.HIGH
            else:
                severity = IssueSeverity.MEDIUM

            excess_ratio = (primary_val - primary_thresh) / max(primary_thresh, 1e-6)
            certainty = estimate_evidence_certainty(
                n_samples, excess_ratio=excess_ratio, min_reliable_samples=min_reliable
            )
            bias_clause = f" Reliability bins indicate {bias_direction} predictions." if bias_direction else ""
            issues.append(
                self.build_issue(
                    name="Poor Probability Calibration",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Observed {primary_cal_metric.upper()} is {primary_val:.4f}, exceeding "
                        f"the configured threshold of {primary_thresh:.4f} across {n_samples} samples."
                        f"{bias_clause}"
                    ),
                    evidence={
                        "triggered_metric": primary_cal_metric,
                        "observed_value": primary_val,
                        "threshold": primary_thresh,
                        "ece": ece,
                        "adaptive_ece": ada_ece,
                        "mce": mce,
                        "bias_direction": bias_direction,
                        "sample_count": n_samples,
                        "num_classes": num_classes,
                    },
                    possible_causes=[
                        "Model output logits may be poorly scaled (overconfident or underconfident) relative to empirical accuracy (hypothesis).",
                        "Evaluation split may differ from training distribution or calibration bin sample density may be uneven (hypothesis).",
                    ],
                    metadata={"num_classes_source": nc_source},
                )
            )

        # 2. Multi-class Brier Score relative to C-class uniform baseline
        uniform_brier = 1.0 - (1.0 / float(num_classes))
        brier_thresh = brier_explicit if brier_explicit is not None else (brier_ratio * uniform_brier)
        if brier is not None and brier > brier_thresh:
            severity = IssueSeverity.HIGH if brier > uniform_brier else IssueSeverity.MEDIUM
            excess_ratio = (brier - brier_thresh) / max(brier_thresh, 1e-6)
            certainty = estimate_evidence_certainty(
                n_samples, excess_ratio=excess_ratio, min_reliable_samples=min_reliable
            )
            issues.append(
                self.build_issue(
                    name="Elevated Brier Score",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Observed Brier score is {brier:.4f}, exceeding threshold {brier_thresh:.4f} "
                        f"(uniform {num_classes}-class baseline={uniform_brier:.4f})."
                    ),
                    evidence={
                        "triggered_metric": "brier_score",
                        "observed_value": brier,
                        "threshold": brier_thresh,
                        "uniform_chance_baseline": uniform_brier,
                        "num_classes": num_classes,
                        "sample_count": n_samples,
                    },
                    possible_causes=[
                        "High predictive error rate combined with uncalibrated probability magnitudes (hypothesis).",
                        "Sharp wrong-class confidence penalties increasing squared probability error (hypothesis).",
                    ],
                    metadata={"num_classes_source": nc_source},
                )
            )

        # 3. Negative Log-Likelihood (NLL) relative to C-class uniform baseline ln(C)
        uniform_nll = math.log(float(num_classes))
        nll_thresh = nll_explicit if nll_explicit is not None else (nll_ratio * uniform_nll)
        if nll is not None and nll > nll_thresh:
            severity = IssueSeverity.HIGH if nll > uniform_nll else IssueSeverity.MEDIUM
            excess_ratio = (nll - nll_thresh) / max(nll_thresh, 1e-6)
            certainty = estimate_evidence_certainty(
                n_samples, excess_ratio=excess_ratio, min_reliable_samples=min_reliable
            )
            issues.append(
                self.build_issue(
                    name="High Negative Log-Likelihood",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Observed NLL is {nll:.4f}, exceeding threshold {nll_thresh:.4f} "
                        f"(uniform {num_classes}-class baseline={uniform_nll:.4f})."
                    ),
                    evidence={
                        "triggered_metric": "nll",
                        "observed_value": nll,
                        "threshold": nll_thresh,
                        "uniform_chance_baseline": uniform_nll,
                        "num_classes": num_classes,
                        "sample_count": n_samples,
                    },
                    possible_causes=[
                        "Model assigns very low probability to true classes on misclassified or ambiguous samples (hypothesis).",
                        "Overconfident logit magnitudes amplifying log-loss under distribution mismatch (hypothesis).",
                    ],
                    metadata={"num_classes_source": nc_source},
                )
            )

        return issues
