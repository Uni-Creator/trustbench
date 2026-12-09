"""Binary decision threshold and precision-recall trade-off diagnostic rule (Phase 2)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from trustbench.diagnosis.issue import (
    DiagnosticContext,
    Issue,
    IssueCategory,
    IssueSeverity,
)
from trustbench.diagnosis.registry import DiagnosticRule
from trustbench.diagnosis.rules._utils import (
    estimate_evidence_certainty,
    validate_positive_float,
)

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult


def _binary_metrics_at_preds(
    y_true_pos: np.ndarray,
    y_pred_pos: np.ndarray,
) -> dict[str, float | int]:
    tp = int(np.sum(y_true_pos & y_pred_pos))
    fp = int(np.sum((~y_true_pos) & y_pred_pos))
    tn = int(np.sum((~y_true_pos) & (~y_pred_pos)))
    fn = int(np.sum(y_true_pos & (~y_pred_pos)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    balanced_acc = 0.5 * (recall + specificity)
    n_total = len(y_true_pos)
    error_rate = float((fp + fn) / n_total) if n_total > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_acc,
        "error_rate": error_rate,
    }


class DecisionThresholdDiagnosisRule(DiagnosticRule):
    """Diagnoses suboptimal operating thresholds and precision-recall trade-off skew.

    Designed for binary classification probabilities without assuming ``0.5`` is
    the optimal threshold. Compares current prediction behavior against candidate
    operating thresholds purely as diagnostic evidence.

    Default configuration thresholds:
      - ``positive_class`` (1): Index of the positive class in binary classification (0 or 1).
      - ``min_f1_improvement`` (0.05): Trigger if a candidate threshold improves F1 by more than this.
      - ``min_balanced_acc_improvement`` (0.05): Trigger if a candidate threshold improves balanced accuracy by more than this.
      - ``precision_recall_gap_threshold`` (0.25): Trigger if ``|precision - recall|`` exceeds this.
      - ``fp_fn_ratio_threshold`` (3.0): Trigger if ``max(FP, FN) / max(1, min(FP, FN))`` exceeds this.
      - ``min_error_rate_for_asymmetry`` (0.05): Minimum overall error rate required before flagging FP/FN ratio asymmetry.
      - ``num_candidate_thresholds`` (99): Grid resolution in ``[0.01, 0.99]`` for threshold scan.
      - ``min_samples_reliable`` (100): Sample scaling factor for diagnostic certainty.
    """

    rule_id = "decision_threshold_diagnosis"
    name = "Decision Threshold Diagnosis"
    category = IssueCategory.DECISION_THRESHOLD
    description = (
        "Evaluates binary precision-recall balance, false positive/false negative asymmetry, "
        "and sensitivity to operating threshold choice."
    )
    required_metrics = ("classification",)
    requires_context = False
    tags = ("threshold", "precision_recall", "binary")

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "positive_class": 1,
            "min_f1_improvement": 0.05,
            "min_balanced_acc_improvement": 0.05,
            "precision_recall_gap_threshold": 0.25,
            "fp_fn_ratio_threshold": 3.0,
            "min_error_rate_for_asymmetry": 0.05,
            "num_candidate_thresholds": 99,
            "min_samples_reliable": 100,
        }

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        del context
        if result.probabilities is None:
            return "Probabilities are unavailable; decision threshold analysis requires predicted probabilities."
        probs = np.asarray(result.probabilities)
        if probs.ndim != 2 or probs.shape[1] != 2:
            return (
                "Decision threshold diagnosis applies to binary classification probabilities "
                f"(shape (N, 2)), got shape {tuple(probs.shape)}."
            )
        if result.labels is None or result.predictions is None:
            return "Labels or predictions are missing."
        labels = np.asarray(result.labels)
        preds = np.asarray(result.predictions)
        if len(labels) == 0 or len(labels) != len(probs) or len(preds) != len(probs):
            return "Empty or length-mismatched probabilities, predictions, and labels."
        if not np.all(np.isfinite(probs)):
            return "Probabilities contain non-finite (NaN or Inf) values."
        unique_labels = set(np.unique(labels).tolist())
        if not ({0, 1}.issubset(unique_labels)):
            return "Both binary classes (0 and 1) must be present in labels for trade-off diagnosis."
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        cfg = self.merge_config(config)
        pos_cls = int(cfg["positive_class"])
        if pos_cls not in (0, 1):
            raise ValueError(f"positive_class must be 0 or 1 for binary diagnosis, got {pos_cls!r}.")

        min_f1_gain = validate_positive_float(cfg["min_f1_improvement"], "min_f1_improvement")
        min_bacc_gain = validate_positive_float(
            cfg["min_balanced_acc_improvement"], "min_balanced_acc_improvement"
        )
        pr_gap_thresh = validate_positive_float(
            cfg["precision_recall_gap_threshold"], "precision_recall_gap_threshold"
        )
        fp_fn_thresh = validate_positive_float(cfg["fp_fn_ratio_threshold"], "fp_fn_ratio_threshold")
        min_err_asym = validate_positive_float(
            cfg["min_error_rate_for_asymmetry"], "min_error_rate_for_asymmetry", allow_zero=True
        )
        n_cand = max(5, int(cfg["num_candidate_thresholds"]))
        min_reliable = int(cfg["min_samples_reliable"])

        probs = np.asarray(result.probabilities, dtype=float)
        labels = np.asarray(result.labels)
        preds = np.asarray(result.predictions)
        n_samples = len(labels)

        pos_scores = probs[:, pos_cls]
        y_true_pos = labels == pos_cls
        y_pred_pos = preds == pos_cls
        current = _binary_metrics_at_preds(y_true_pos, y_pred_pos)

        # Vectorized deterministic scan across candidate thresholds without assuming 0.5
        grid = np.linspace(0.01, 0.99, n_cand)
        quantiles = np.quantile(pos_scores, np.linspace(0.05, 0.95, 19))
        candidates = np.unique(np.clip(np.concatenate([grid, quantiles]), 1e-6, 1.0 - 1e-6))

        pred_matrix = pos_scores[:, None] >= candidates[None, :]
        tp_arr = np.sum(y_true_pos[:, None] & pred_matrix, axis=0).astype(float)
        fp_arr = np.sum((~y_true_pos)[:, None] & pred_matrix, axis=0).astype(float)
        fn_arr = float(np.sum(y_true_pos)) - tp_arr
        tn_arr = float(np.sum(~y_true_pos)) - fp_arr

        prec_arr = np.divide(tp_arr, tp_arr + fp_arr, out=np.zeros_like(tp_arr), where=(tp_arr + fp_arr) > 0)
        rec_arr = np.divide(tp_arr, tp_arr + fn_arr, out=np.zeros_like(tp_arr), where=(tp_arr + fn_arr) > 0)
        f1_denom = prec_arr + rec_arr
        f1_arr = np.divide(2.0 * prec_arr * rec_arr, f1_denom, out=np.zeros_like(tp_arr), where=f1_denom > 0)
        spec_arr = np.divide(tn_arr, tn_arr + fp_arr, out=np.zeros_like(tn_arr), where=(tn_arr + fp_arr) > 0)
        bacc_arr = 0.5 * (rec_arr + spec_arr)

        best_f1_idx = int(np.argmax(f1_arr))
        best_bacc_idx = int(np.argmax(bacc_arr))

        best_f1 = float(f1_arr[best_f1_idx])
        best_f1_thresh = float(candidates[best_f1_idx])
        f1_gain = best_f1 - float(current["f1"])

        best_bacc = float(bacc_arr[best_bacc_idx])
        best_bacc_thresh = float(candidates[best_bacc_idx])
        bacc_gain = best_bacc - float(current["balanced_accuracy"])

        current_threshold_meta = (
            context.dataset_metadata.get("decision_threshold") if context is not None else None
        )
        issues: list[Issue] = []

        # 1. Suboptimal operating threshold
        f1_triggered = f1_gain > min_f1_gain
        bacc_triggered = bacc_gain > min_bacc_gain
        if f1_triggered or bacc_triggered:
            max_gain = max(f1_gain, bacc_gain)
            if max_gain > 0.20:
                severity = IssueSeverity.HIGH
            elif max_gain > 0.10:
                severity = IssueSeverity.MEDIUM
            else:
                severity = IssueSeverity.LOW

            excess = max(
                (f1_gain - min_f1_gain) / max(min_f1_gain, 1e-6) if f1_triggered else 0.0,
                (bacc_gain - min_bacc_gain) / max(min_bacc_gain, 1e-6) if bacc_triggered else 0.0,
            )
            certainty = estimate_evidence_certainty(
                n_samples, excess_ratio=excess, min_reliable_samples=min_reliable
            )

            issues.append(
                self.build_issue(
                    name="Suboptimal Decision Threshold",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Current operating predictions yield F1={current['f1']:.3f} and "
                        f"balanced_accuracy={current['balanced_accuracy']:.3f}; threshold scanning "
                        f"indicates F1={best_f1:.3f} at tau={best_f1_thresh:.3f} "
                        f"(gain={f1_gain:+.3f}) and balanced_accuracy={best_bacc:.3f} "
                        f"at tau={best_bacc_thresh:.3f} (gain={bacc_gain:+.3f})."
                    ),
                    evidence={
                        "triggered_metric": "f1_gain" if f1_triggered else "balanced_accuracy_gain",
                        "positive_class": pos_cls,
                        "current_f1": current["f1"],
                        "best_candidate_f1": best_f1,
                        "f1_gain": f1_gain,
                        "f1_gain_threshold": min_f1_gain,
                        "best_f1_candidate_threshold": best_f1_thresh,
                        "current_balanced_accuracy": current["balanced_accuracy"],
                        "best_candidate_balanced_accuracy": best_bacc,
                        "balanced_accuracy_gain": bacc_gain,
                        "balanced_accuracy_gain_threshold": min_bacc_gain,
                        "best_bacc_candidate_threshold": best_bacc_thresh,
                        "configured_operating_threshold": current_threshold_meta,
                        "sample_count": n_samples,
                        "leakage_note": "Candidate thresholds reflect evaluated scores only; final threshold selection requires a separate validation/calibration split.",
                    },
                    possible_causes=[
                        "Current classification cutoff does not align with class prior distribution or task trade-off objective (hypothesis).",
                        "Predicted probabilities may be shifted or uncalibrated around the current decision boundary (hypothesis).",
                    ],
                )
            )

        # 2. Precision-Recall trade-off / FP-vs-FN asymmetry
        precision = float(current["precision"])
        recall = float(current["recall"])
        fp = int(current["fp"])
        fn = int(current["fn"])
        error_rate = float(current["error_rate"])
        pr_gap = abs(precision - recall)
        asymmetry_ratio = float(max(fp, fn) / max(1, min(fp, fn))) if (fp + fn) > 0 else 1.0

        pr_triggered = error_rate > min_err_asym and pr_gap > pr_gap_thresh
        asym_triggered = error_rate > min_err_asym and (fp + fn) > 0 and asymmetry_ratio > fp_fn_thresh

        if pr_triggered or asym_triggered:
            dominant_error = "excess_false_negatives" if fn > fp else ("excess_false_positives" if fp > fn else "balanced_errors")
            severity = (
                IssueSeverity.HIGH
                if (pr_gap > 0.45 or error_rate > 0.30)
                else IssueSeverity.MEDIUM
            )
            excess = max(
                (pr_gap - pr_gap_thresh) / max(pr_gap_thresh, 1e-6) if pr_triggered else 0.0,
                (asymmetry_ratio - fp_fn_thresh) / max(fp_fn_thresh, 1e-6) if asym_triggered else 0.0,
            )
            certainty = estimate_evidence_certainty(
                n_samples, excess_ratio=excess, min_reliable_samples=min_reliable
            )
            issues.append(
                self.build_issue(
                    name="Precision-Recall Trade-off Imbalance",
                    severity=severity,
                    certainty=certainty,
                    explanation=(
                        f"Observed asymmetric positive-class trade-off (error_rate={error_rate:.3f}): "
                        f"precision={precision:.3f}, recall={recall:.3f}, FP={fp}, FN={fn} "
                        f"({dominant_error.replace('_', ' ')})."
                    ),
                    evidence={
                        "triggered_metric": "precision_recall_gap" if pr_triggered else "fp_fn_ratio",
                        "positive_class": pos_cls,
                        "precision": precision,
                        "recall": recall,
                        "precision_recall_gap": pr_gap,
                        "precision_recall_gap_threshold": pr_gap_thresh,
                        "false_positives": fp,
                        "false_negatives": fn,
                        "fp_fn_asymmetry_ratio": asymmetry_ratio,
                        "fp_fn_ratio_threshold": fp_fn_thresh,
                        "error_rate": error_rate,
                        "min_error_rate_for_asymmetry": min_err_asym,
                        "dominant_error_mode": dominant_error,
                        "sample_count": n_samples,
                    },
                    possible_causes=[
                        "Current operating threshold favors precision over recall (or vice versa) relative to equal cost (hypothesis).",
                        "Positive and negative probability distributions overlap asymmetrically (hypothesis).",
                    ],
                )
            )

        return issues
