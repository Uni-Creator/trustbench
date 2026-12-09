"""Overfitting and train-validation generalization gap diagnostic rule (Phase 2)."""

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
    extract_metric_value,
    validate_positive_float,
)

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult


def _coerce_numeric_series(seq: Any) -> list[float]:
    if not isinstance(seq, (list, tuple)):
        return []
    out: list[float] = []
    for item in seq:
        val = as_float(item)
        if val is None:
            return []
        out.append(val)
    return out


class OverfittingDiagnosisRule(DiagnosticRule):
    """Detects train-validation generalization gaps and validation degradation trends.

    Strictly requires training and validation comparison evidence in
    :class:`~trustbench.diagnosis.issue.DiagnosticContext`. Missing evidence results
    in a skipped rule rather than a speculative diagnosis.

    Default configuration thresholds:
      - ``accuracy_gap_medium`` (0.08): ``train_acc - val_acc`` trigger cutoff.
      - ``accuracy_gap_high`` (0.15): High-severity accuracy gap cutoff.
      - ``accuracy_gap_critical`` (0.25): Critical accuracy gap cutoff.
      - ``loss_gap_threshold`` (0.30): ``val_loss - train_loss`` (or NLL gap) cutoff.
      - ``val_degradation_threshold`` (0.03): Epoch-level validation accuracy drop from peak.
      - ``val_loss_degradation_threshold`` (0.10): Epoch-level validation loss rise from minimum.
      - ``min_train_improvement`` (0.02): Minimum training improvement while validation degrades.
      - ``min_samples_reliable`` (100): Sample scaling factor for certainty.
    """

    rule_id = "overfitting_diagnosis"
    name = "Overfitting Diagnosis"
    category = IssueCategory.OVERFITTING
    description = (
        "Detects large train-validation performance gaps and divergence between "
        "improving training metrics and degrading validation metrics."
    )
    required_metrics = ()
    requires_context = True
    tags = ("overfitting", "generalization", "train_val_gap")

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "accuracy_gap_medium": 0.08,
            "accuracy_gap_high": 0.15,
            "accuracy_gap_critical": 0.25,
            "loss_gap_threshold": 0.30,
            "val_degradation_threshold": 0.03,
            "val_loss_degradation_threshold": 0.10,
            "min_train_improvement": 0.02,
            "min_samples_reliable": 100,
        }

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        del result
        if context is None:
            return "Missing DiagnosticContext with training and validation evidence."

        has_split_pair = False
        if context.train_result is not None and context.validation_result is not None:
            train_acc = extract_metric_value(context.train_result, "accuracy", "macro_f1")
            val_acc = extract_metric_value(context.validation_result, "accuracy", "macro_f1")
            train_loss = extract_metric_value(context.train_result, "loss", "nll")
            val_loss = extract_metric_value(context.validation_result, "loss", "nll")
            has_split_pair = (train_acc is not None and val_acc is not None) or (
                train_loss is not None and val_loss is not None
            )

        has_history = False
        if context.training_history:
            hist = context.training_history
            t_acc = _coerce_numeric_series(hist.get("train_accuracy"))
            v_acc = _coerce_numeric_series(hist.get("val_accuracy"))
            t_loss = _coerce_numeric_series(hist.get("train_loss"))
            v_loss = _coerce_numeric_series(hist.get("val_loss"))
            has_history = (len(t_acc) >= 2 and len(t_acc) == len(v_acc)) or (
                len(t_loss) >= 2 and len(t_loss) == len(v_loss)
            )

        if not has_split_pair and not has_history:
            return (
                "DiagnosticContext lacks comparable train/validation metrics "
                "or multi-epoch training_history."
            )
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        if context is None:
            return []

        cfg = self.merge_config(config)
        gap_med = validate_positive_float(cfg["accuracy_gap_medium"], "accuracy_gap_medium")
        gap_high = validate_positive_float(cfg["accuracy_gap_high"], "accuracy_gap_high")
        gap_crit = validate_positive_float(cfg["accuracy_gap_critical"], "accuracy_gap_critical")
        loss_gap_thresh = validate_positive_float(cfg["loss_gap_threshold"], "loss_gap_threshold")
        val_deg_thresh = validate_positive_float(cfg["val_degradation_threshold"], "val_degradation_threshold")
        val_loss_deg_thresh = validate_positive_float(
            cfg["val_loss_degradation_threshold"], "val_loss_degradation_threshold"
        )
        min_train_imp = validate_positive_float(cfg["min_train_improvement"], "min_train_improvement")
        min_reliable = int(cfg["min_samples_reliable"])

        issues: list[Issue] = []

        # Sample count from validation result or evaluation result
        val_labels = getattr(context.validation_result, "labels", None)
        n_samples = (
            len(val_labels)
            if val_labels is not None
            else (len(result.labels) if result.labels is not None else 0)
        )
        if n_samples == 0:
            n_samples = int(
                extract_metric_value(context.validation_result, "total_samples")
                or extract_metric_value(result, "total_samples")
                or 0
            )

        # 1. Static train-vs-validation performance gap
        if context.train_result is not None and context.validation_result is not None:
            train_acc = extract_metric_value(context.train_result, "accuracy")
            val_acc = extract_metric_value(context.validation_result, "accuracy")
            acc_gap = (train_acc - val_acc) if (train_acc is not None and val_acc is not None) else None

            train_f1 = extract_metric_value(context.train_result, "macro_f1")
            val_f1 = extract_metric_value(context.validation_result, "macro_f1")
            f1_gap = (train_f1 - val_f1) if (train_f1 is not None and val_f1 is not None) else None

            train_loss = extract_metric_value(context.train_result, "loss", "nll")
            val_loss = extract_metric_value(context.validation_result, "loss", "nll")
            loss_gap = (val_loss - train_loss) if (train_loss is not None and val_loss is not None) else None

            score_gap = acc_gap if acc_gap is not None else f1_gap
            score_name = "accuracy_gap" if acc_gap is not None else "macro_f1_gap"

            triggered_score = score_gap is not None and score_gap > gap_med
            triggered_loss = loss_gap is not None and loss_gap > loss_gap_thresh

            if triggered_score or triggered_loss:
                effective_gap = score_gap if score_gap is not None else 0.0
                if effective_gap > gap_crit:
                    severity = IssueSeverity.CRITICAL
                elif effective_gap > gap_high or (loss_gap is not None and loss_gap > loss_gap_thresh * 2.0):
                    severity = IssueSeverity.HIGH
                else:
                    severity = IssueSeverity.MEDIUM

                excess_score = ((score_gap - gap_med) / max(gap_med, 1e-6)) if triggered_score and score_gap is not None else 0.0
                excess_loss = ((loss_gap - loss_gap_thresh) / max(loss_gap_thresh, 1e-6)) if triggered_loss and loss_gap is not None else 0.0
                certainty = estimate_evidence_certainty(
                    n_samples,
                    excess_ratio=max(excess_score, excess_loss),
                    min_reliable_samples=min_reliable,
                )

                parts: list[str] = []
                if acc_gap is not None:
                    parts.append(
                        f"train accuracy={train_acc:.4f} vs validation accuracy={val_acc:.4f} (gap={acc_gap:+.4f})"
                    )
                if f1_gap is not None and acc_gap is None:
                    parts.append(
                        f"train macro_f1={train_f1:.4f} vs validation macro_f1={val_f1:.4f} (gap={f1_gap:+.4f})"
                    )
                if loss_gap is not None:
                    parts.append(
                        f"validation loss/NLL={val_loss:.4f} vs train loss/NLL={train_loss:.4f} (gap={loss_gap:+.4f})"
                    )

                issues.append(
                    self.build_issue(
                        name="Train-Validation Generalization Gap",
                        severity=severity,
                        certainty=certainty,
                        explanation=(
                            f"Observed substantial train-validation gap: {'; '.join(parts)}."
                        ),
                        evidence={
                            "triggered_metric": score_name if triggered_score else "loss_gap",
                            "train_accuracy": train_acc,
                            "validation_accuracy": val_acc,
                            "accuracy_gap": acc_gap,
                            "accuracy_gap_threshold": gap_med,
                            "train_macro_f1": train_f1,
                            "validation_macro_f1": val_f1,
                            "macro_f1_gap": f1_gap,
                            "train_loss": train_loss,
                            "validation_loss": val_loss,
                            "loss_gap": loss_gap,
                            "loss_gap_threshold": loss_gap_thresh,
                            "sample_count": n_samples,
                        },
                        possible_causes=[
                            "Model capacity may exceed effective training signal, memorizing training patterns (hypothesis).",
                            "Regularization or training data diversity may be insufficient relative to optimization budget (hypothesis).",
                            "Validation split may contain domain shift or distribution differences relative to training data (hypothesis).",
                        ],
                    )
                )

        # 2. Epoch-level divergence trend in training_history
        if context.training_history:
            hist = context.training_history
            t_acc = _coerce_numeric_series(hist.get("train_accuracy"))
            v_acc = _coerce_numeric_series(hist.get("val_accuracy"))
            t_loss = _coerce_numeric_series(hist.get("train_loss"))
            v_loss = _coerce_numeric_series(hist.get("val_loss"))

            acc_diverged = False
            loss_diverged = False
            trend_evidence: dict[str, Any] = {}

            if len(t_acc) >= 2 and len(t_acc) == len(v_acc):
                best_epoch = max(range(len(v_acc)), key=lambda idx: v_acc[idx])
                val_drop = v_acc[best_epoch] - v_acc[-1]
                train_gain = t_acc[-1] - t_acc[best_epoch]
                if best_epoch < len(v_acc) - 1 and train_gain >= min_train_imp and val_drop > val_deg_thresh:
                    acc_diverged = True
                    trend_evidence.update(
                        {
                            "best_val_accuracy_epoch": best_epoch,
                            "best_val_accuracy": v_acc[best_epoch],
                            "final_val_accuracy": v_acc[-1],
                            "val_accuracy_degradation": val_drop,
                            "train_accuracy_gain_since_peak": train_gain,
                            "val_degradation_threshold": val_deg_thresh,
                        }
                    )

            if len(t_loss) >= 2 and len(t_loss) == len(v_loss):
                best_loss_epoch = min(range(len(v_loss)), key=lambda idx: v_loss[idx])
                val_loss_rise = v_loss[-1] - v_loss[best_loss_epoch]
                train_loss_drop = t_loss[best_loss_epoch] - t_loss[-1]
                if (
                    best_loss_epoch < len(v_loss) - 1
                    and train_loss_drop >= min_train_imp
                    and val_loss_rise > val_loss_deg_thresh
                ):
                    loss_diverged = True
                    trend_evidence.update(
                        {
                            "best_val_loss_epoch": best_loss_epoch,
                            "best_val_loss": v_loss[best_loss_epoch],
                            "final_val_loss": v_loss[-1],
                            "val_loss_increase": val_loss_rise,
                            "train_loss_decrease_since_best": train_loss_drop,
                            "val_loss_degradation_threshold": val_loss_deg_thresh,
                        }
                    )

            if acc_diverged or loss_diverged:
                certainty = estimate_evidence_certainty(
                    max(n_samples, 50),
                    excess_ratio=0.7,
                    min_reliable_samples=min_reliable,
                )
                issues.append(
                    self.build_issue(
                        name="Validation Degradation During Training",
                        severity=IssueSeverity.HIGH if (acc_diverged and loss_diverged) else IssueSeverity.MEDIUM,
                        certainty=certainty,
                        explanation=(
                            "Training history shows training performance continuing to improve "
                            "after peak validation performance while validation metrics degraded."
                        ),
                        evidence={
                            "triggered_condition": "train_improving_while_val_degrading",
                            "epochs_observed": max(len(v_acc), len(v_loss)),
                            **trend_evidence,
                        },
                        possible_causes=[
                            "Training continued past the generalization optimum without effective early stopping or weight decay (hypothesis).",
                            "Model increasingly fit training-set noise or spurious correlations in later epochs (hypothesis).",
                        ],
                    )
                )

        return issues
