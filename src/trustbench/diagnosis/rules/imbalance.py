"""Class imbalance and per-class performance disparity diagnostic rule (Phase 2)."""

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


class ClassImbalanceDiagnosisRule(DiagnosticRule):
    """Detects class frequency skew and per-class recall disparity.

    Carefully separates *observed class frequency skew* from *observed per-class
    recall disparity*, treating class imbalance as one plausible hypothesis rather
    than an assumed sole root cause when minority classes underperform.

    Default configuration thresholds:
      - ``imbalance_ratio_threshold`` (3.0): Max-to-min class support ratio cutoff.
      - ``imbalance_ratio_high_threshold`` (10.0): High-severity ratio cutoff.
      - ``min_class_support`` (20): Minimum samples per class for reliable estimates.
      - ``recall_disparity_threshold`` (0.25): Max-minus-min recall spread cutoff.
      - ``min_recall_threshold`` (0.40): Minimum acceptable per-class recall cutoff.
      - ``min_samples_reliable`` (100): Sample scaling factor for certainty.
    """

    rule_id = "class_imbalance_diagnosis"
    name = "Class Imbalance Diagnosis"
    category = IssueCategory.CLASS_IMBALANCE
    description = (
        "Inspects per-class support counts, optional class_distribution context, "
        "and per-class recall disparities without conflating symptom and cause."
    )
    required_metrics = ("classification",)
    requires_context = False
    tags = ("imbalance", "per_class", "recall")

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "imbalance_ratio_threshold": 3.0,
            "imbalance_ratio_high_threshold": 10.0,
            "min_class_support": 20,
            "recall_disparity_threshold": 0.25,
            "min_recall_threshold": 0.40,
            "min_samples_reliable": 100,
        }

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        cls_block = result.metrics.get("classification")
        per_class = cls_block.get("per_class") if isinstance(cls_block, dict) else None
        has_per_class = isinstance(per_class, dict) and len(per_class) >= 2
        has_ctx_dist = (
            context is not None
            and context.class_distribution is not None
            and len(context.class_distribution) >= 2
        )
        if not has_per_class and not has_ctx_dist:
            return "Requires per_class metrics or context.class_distribution for at least 2 classes."
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        cfg = self.merge_config(config)
        ratio_thresh = validate_positive_float(cfg["imbalance_ratio_threshold"], "imbalance_ratio_threshold")
        ratio_high = validate_positive_float(
            cfg["imbalance_ratio_high_threshold"], "imbalance_ratio_high_threshold"
        )
        min_support_thresh = int(validate_positive_float(cfg["min_class_support"], "min_class_support"))
        disparity_thresh = validate_positive_float(
            cfg["recall_disparity_threshold"], "recall_disparity_threshold"
        )
        min_recall_thresh = validate_positive_float(
            cfg["min_recall_threshold"], "min_recall_threshold", allow_zero=True
        )
        min_reliable = int(cfg["min_samples_reliable"])

        cls_block = result.metrics.get("classification", {})
        per_class = cls_block.get("per_class", {}) if isinstance(cls_block, dict) else {}

        # Extract support counts (prefer explicit context.class_distribution for training/dataset skew if given,
        # while always tracking evaluated per-class support).
        eval_supports: dict[str, int] = {}
        per_class_recalls: dict[str, float] = {}
        if isinstance(per_class, dict):
            for cls_name in sorted(per_class.keys()):
                entry = per_class[cls_name]
                if not isinstance(entry, dict):
                    continue
                sup = as_float(entry.get("support"))
                rec = as_float(entry.get("recall"))
                if sup is not None:
                    eval_supports[str(cls_name)] = int(sup)
                    if int(sup) > 0 and rec is not None:
                        per_class_recalls[str(cls_name)] = rec

        if context is not None and context.class_distribution:
            dist_supports = {str(k): float(v) for k, v in context.class_distribution.items()}
            support_source = "context.class_distribution"
        else:
            dist_supports = {k: float(v) for k, v in eval_supports.items()}
            support_source = "classification.per_class"

        n_samples = len(result.labels) if result.labels is not None else int(sum(eval_supports.values()))
        issues: list[Issue] = []

        # 1. Class frequency / representation check
        has_frequency_imbalance = False
        minority_classes: set[str] = set()
        if len(dist_supports) >= 2:
            positive_counts = {k: v for k, v in dist_supports.items() if v > 0}
            zero_classes = sorted(k for k, v in dist_supports.items() if v == 0)
            max_cls = max(dist_supports, key=lambda k: dist_supports[k])
            max_cnt = dist_supports[max_cls]

            if positive_counts:
                min_cls = min(positive_counts, key=lambda k: positive_counts[k])
                min_cnt = positive_counts[min_cls]
                imbalance_ratio = max_cnt / min_cnt if min_cnt > 0 else float("inf")
            else:
                min_cls = max_cls
                min_cnt = 0.0
                imbalance_ratio = float("inf")

            low_support_classes = sorted(k for k, v in dist_supports.items() if v < min_support_thresh)
            mean_cnt = sum(dist_supports.values()) / len(dist_supports)
            minority_classes = {k for k, v in dist_supports.items() if v < mean_cnt * 0.5}

            if zero_classes or imbalance_ratio > ratio_thresh or low_support_classes:
                has_frequency_imbalance = True
                if zero_classes or imbalance_ratio > ratio_high:
                    severity = IssueSeverity.HIGH
                else:
                    severity = IssueSeverity.MEDIUM

                total_support = int(sum(dist_supports.values()))
                excess = (
                    (imbalance_ratio - ratio_thresh) / max(ratio_thresh, 1.0)
                    if imbalance_ratio != float("inf")
                    else 1.0
                )
                certainty = estimate_evidence_certainty(
                    max(n_samples, total_support),
                    excess_ratio=excess,
                    min_reliable_samples=min_reliable,
                )

                trigger_parts = []
                if imbalance_ratio > ratio_thresh:
                    trigger_parts.append(
                        f"imbalance ratio {imbalance_ratio:.2f}x > {ratio_thresh:.2f}x"
                    )
                if low_support_classes:
                    trigger_parts.append(
                        f"{len(low_support_classes)} class(es) below min_class_support={min_support_thresh}"
                    )

                issues.append(
                    self.build_issue(
                        name="Class Frequency Imbalance",
                        severity=severity,
                        certainty=certainty,
                        explanation=(
                            f"Observed uneven class representation from {support_source}: "
                            f"{'; '.join(trigger_parts)}. Largest class {max_cls!r} has {max_cnt:g} samples, "
                            f"smallest non-zero class {min_cls!r} has {min_cnt:g} samples."
                        ),
                        evidence={
                            "triggered_condition": "; ".join(trigger_parts),
                            "imbalance_ratio": imbalance_ratio if imbalance_ratio != float("inf") else None,
                            "imbalance_ratio_threshold": ratio_thresh,
                            "min_class": min_cls,
                            "min_support": min_cnt,
                            "max_class": max_cls,
                            "max_support": max_cnt,
                            "min_class_support_threshold": min_support_thresh,
                            "low_support_classes": low_support_classes,
                            "zero_support_classes": zero_classes,
                            "support_source": support_source,
                            "sample_count": total_support,
                        },
                        possible_causes=[
                            "Underlying label prevalence in the domain or dataset split is naturally skewed (hypothesis).",
                            "Non-stratified sampling or small evaluation size leaves rare classes under-represented (hypothesis).",
                        ],
                    )
                )

        # 2. Per-class recall disparity (observed performance symptom, decoupled from assumed cause)
        if len(per_class_recalls) >= 2:
            worst_cls = min(per_class_recalls, key=lambda k: per_class_recalls[k])
            best_cls = max(per_class_recalls, key=lambda k: per_class_recalls[k])
            min_rec = per_class_recalls[worst_cls]
            max_rec = per_class_recalls[best_cls]
            disparity = max_rec - min_rec

            if disparity > disparity_thresh or min_rec < min_recall_thresh:
                if min_rec < 0.25 or disparity > 0.50:
                    severity = IssueSeverity.HIGH
                else:
                    severity = IssueSeverity.MEDIUM

                excess = max(
                    (disparity - disparity_thresh) / max(disparity_thresh, 1e-6),
                    (min_recall_thresh - min_rec) / max(min_recall_thresh, 1e-6),
                )
                worst_support = eval_supports.get(worst_cls, 0)
                # Certainty scales down if the worst class has very few evaluated samples
                certainty = estimate_evidence_certainty(
                    min(n_samples, max(worst_support * len(per_class_recalls), worst_support)),
                    excess_ratio=excess,
                    min_reliable_samples=min_reliable,
                )

                minority_cooccurs = has_frequency_imbalance and (
                    worst_cls in minority_classes or worst_support < min_support_thresh
                )
                hypotheses = [
                    "Low-performing classes may suffer from feature overlap with other classes, higher label noise, or greater intrinsic difficulty (hypothesis).",
                ]
                if minority_cooccurs:
                    hypotheses.insert(
                        0,
                        "Observed low recall co-occurs with lower sample support; class frequency imbalance may bias training loss or decision boundaries toward higher-support classes, though imbalance alone is not confirmed as the sole cause (hypothesis).",
                    )
                else:
                    hypotheses.append(
                        "Decision threshold or per-class boundary calibration may under-predict the affected class even without severe frequency skew (hypothesis)."
                    )

                trigger_metric = (
                    "recall_disparity" if disparity > disparity_thresh else "min_per_class_recall"
                )
                issues.append(
                    self.build_issue(
                        name="Per-Class Recall Disparity",
                        severity=severity,
                        certainty=certainty,
                        explanation=(
                            f"Observed substantial recall gap across classes: class {worst_cls!r} "
                            f"recall={min_rec:.3f} (support={worst_support}) vs class {best_cls!r} "
                            f"recall={max_rec:.3f} (disparity={disparity:.3f}, threshold={disparity_thresh:.3f}). "
                            "This reflects an observed performance disparity rather than proof of a single root cause."
                        ),
                        evidence={
                            "triggered_metric": trigger_metric,
                            "observed_recall_disparity": disparity,
                            "recall_disparity_threshold": disparity_thresh,
                            "min_recall_class": worst_cls,
                            "min_recall_value": min_rec,
                            "min_recall_threshold": min_recall_thresh,
                            "max_recall_class": best_cls,
                            "max_recall_value": max_rec,
                            "worst_class_support": worst_support,
                            "cooccurs_with_minority_support": minority_cooccurs,
                            "per_class_recalls": dict(per_class_recalls),
                            "sample_count": n_samples,
                        },
                        possible_causes=hypotheses,
                    )
                )

        return issues
