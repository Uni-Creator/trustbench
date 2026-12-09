"""Non-mutating binary decision-threshold optimization strategy and wrapper (Phase 4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import softmax

from trustbench.core.exceptions import UnsupportedCapabilityError
from trustbench.core.protocols import ModelAdapter as ModelAdapterProtocol
from trustbench.models.base import ModelAdapter
from trustbench.remediation.registry import RemediationStrategy, extract_model_identity
from trustbench.remediation.remediation import (
    RemediationData,
    RemediationPreview,
    RemediationResult,
    RemediationStatus,
    validate_fitting_split_name,
)
from trustbench.remediation.strategies._validation import (
    collect_probabilities_and_labels,
)

SUPPORTED_THRESHOLD_OBJECTIVES = ("f1", "balanced_accuracy")


def _compute_binary_tradeoff_metrics(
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
    balanced_accuracy = 0.5 * (recall + specificity)
    accuracy = float((tp + tn) / max(1, len(y_true_pos)))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": accuracy,
    }


class ThresholdAdjustedModelAdapter(ModelAdapter):
    """Non-mutating ModelAdapter wrapper applying an optimized binary decision threshold.

    Integration note:
        TrustBench's ``run_adapter_inference`` (``trustbench.core.inference``) computes
        ``argmax`` over logits or probabilities whenever ``supports_predict_logits`` or
        ``supports_predict_proba`` is ``True``, ignoring ``predict()``. To preserve
        global inference behavior untouched in Phase 4 while ensuring ``evaluate()``
        accurately scores the thresholded class decisions, this wrapper marks
        ``supports_predict_proba = False`` and ``supports_predict_logits = False``,
        while exposing :meth:`predict_base_proba` for direct base-probability access.
    """

    def __init__(
        self,
        base_model: ModelAdapterProtocol,
        threshold: float,
        *,
        positive_class: int = 1,
        objective: str = "f1",
        optimization_provenance: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(base_model, ModelAdapterProtocol):
            raise TypeError(
                f"base_model must implement ModelAdapter, got {type(base_model).__name__}."
            )
        if int(base_model.num_classes) != 2:
            raise ValueError(
                f"ThresholdAdjustedModelAdapter only supports binary classification (num_classes == 2), "
                f"got {base_model.num_classes}."
            )
        has_proba = bool(getattr(base_model, "supports_predict_proba", False))
        has_logits = bool(getattr(base_model, "supports_predict_logits", False))
        if not has_proba and not has_logits:
            raise ValueError(
                f"{type(base_model).__name__} must support predict_proba() or predict_logits()."
            )
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError(f"threshold must be a float in (0.0, 1.0), got {type(threshold).__name__}.")
        tau = float(threshold)
        if not math.isfinite(tau) or not (0.0 < tau < 1.0):
            raise ValueError(f"threshold must be finite and strictly in (0.0, 1.0), got {threshold!r}.")
        if positive_class not in (0, 1):
            raise ValueError(f"positive_class must be 0 or 1, got {positive_class!r}.")

        self._base_model = base_model
        self._threshold = tau
        self._positive_class = int(positive_class)
        self._objective = str(objective)
        self._provenance = dict(optimization_provenance or {})

    @property
    def base_model(self) -> ModelAdapterProtocol:
        """Wrapped original model adapter (never mutated)."""
        return self._base_model

    @property
    def threshold(self) -> float:
        """Selected decision threshold applied to ``positive_class`` probability."""
        return self._threshold

    @property
    def positive_class(self) -> int:
        """Index of positive class (0 or 1)."""
        return self._positive_class

    @property
    def objective(self) -> str:
        """Optimization objective used to select ``threshold``."""
        return self._objective

    @property
    def optimization_provenance(self) -> dict[str, Any]:
        """Provenance metadata recorded during threshold optimization."""
        return dict(self._provenance)

    @property
    def num_classes(self) -> int:
        return 2

    @property
    def supports_predict_proba(self) -> bool:
        return False

    @property
    def supports_predict_logits(self) -> bool:
        return False

    def predict_base_proba(self, inputs: Any) -> np.ndarray:
        """Return underlying unthresholded class probabilities from ``base_model``."""
        if bool(getattr(self._base_model, "supports_predict_proba", False)):
            return np.asarray(self._base_model.predict_proba(inputs), dtype=float)
        logits = np.asarray(self._base_model.predict_logits(inputs), dtype=float)
        return np.asarray(softmax(logits, axis=1), dtype=float)

    def predict(self, inputs: Any) -> np.ndarray:
        """Predict binary class labels using ``P(class == positive_class) >= threshold``."""
        probs = self.predict_base_proba(inputs)
        if probs.ndim != 2 or probs.shape[1] != 2:
            raise ValueError(f"Expected binary probability matrix (N, 2), got shape {tuple(probs.shape)}.")
        neg_class = 1 - self._positive_class
        scores = probs[:, self._positive_class]
        return np.where(scores >= self._threshold, self._positive_class, neg_class).astype(int)

    def predict_proba(self, inputs: Any) -> np.ndarray:
        """Disabled in Phase 4 to prevent ``run_adapter_inference`` from overriding ``predict()``."""
        del inputs
        raise UnsupportedCapabilityError(
            "ThresholdAdjustedModelAdapter disables predict_proba() so TrustBench evaluation "
            "respects custom threshold decisions rather than applying argmax(0.5); "
            "call predict_base_proba() for underlying probabilities."
        )

    def predict_logits(self, inputs: Any) -> np.ndarray:
        """Disabled in Phase 4 to prevent ``run_adapter_inference`` from overriding ``predict()``."""
        del inputs
        raise UnsupportedCapabilityError(
            "ThresholdAdjustedModelAdapter disables predict_logits() so TrustBench evaluation "
            "respects custom threshold decisions rather than applying argmax(0.5)."
        )


def _optimize_threshold_from_scores(
    pos_scores: np.ndarray,
    labels: np.ndarray,
    *,
    positive_class: int,
    objective: str,
    num_candidate_thresholds: int,
    min_precision: float | None,
    min_recall: float | None,
) -> tuple[float, np.ndarray, dict[str, float | int], dict[str, float | int]]:
    y_true_pos = labels == positive_class
    n_pos = int(np.sum(y_true_pos))
    n_neg = int(np.sum(~y_true_pos))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "Threshold optimization requires both binary classes (0 and 1) to be present in fitting labels; "
            f"got positive={n_pos}, negative={n_neg}."
        )

    grid = np.linspace(0.01, 0.99, num_candidate_thresholds)
    quantiles = np.quantile(pos_scores, np.linspace(0.05, 0.95, 19))
    candidates = np.unique(
        np.round(np.clip(np.concatenate([grid, quantiles]), 1e-4, 1.0 - 1e-4), 8)
    )
    candidates.sort()

    pred_matrix = pos_scores[:, None] >= candidates[None, :]
    tp_arr = np.sum(y_true_pos[:, None] & pred_matrix, axis=0).astype(float)
    fp_arr = np.sum((~y_true_pos)[:, None] & pred_matrix, axis=0).astype(float)
    fn_arr = float(n_pos) - tp_arr
    tn_arr = float(n_neg) - fp_arr

    prec_arr = np.divide(tp_arr, tp_arr + fp_arr, out=np.zeros_like(tp_arr), where=(tp_arr + fp_arr) > 0)
    rec_arr = np.divide(tp_arr, tp_arr + fn_arr, out=np.zeros_like(tp_arr), where=(tp_arr + fn_arr) > 0)
    f1_denom = prec_arr + rec_arr
    f1_arr = np.divide(2.0 * prec_arr * rec_arr, f1_denom, out=np.zeros_like(tp_arr), where=f1_denom > 0)
    spec_arr = np.divide(tn_arr, tn_arr + fp_arr, out=np.zeros_like(tn_arr), where=(tn_arr + fp_arr) > 0)
    bacc_arr = 0.5 * (rec_arr + spec_arr)

    scores_arr = f1_arr if objective == "f1" else bacc_arr

    feasible = np.ones(len(candidates), dtype=bool)
    if min_precision is not None:
        feasible &= prec_arr >= min_precision
    if min_recall is not None:
        feasible &= rec_arr >= min_recall

    if not np.any(feasible):
        raise ValueError(
            "No candidate threshold satisfies the specified minimum constraints "
            f"(min_precision={min_precision}, min_recall={min_recall})."
        )

    feasible_scores = np.where(feasible, scores_arr, -np.inf)
    max_score = float(np.max(feasible_scores))
    tied_indices = np.where(np.abs(feasible_scores - max_score) <= 1e-12)[0]

    # Deterministic tie-breaking: closest to 0.5 first, then lowest threshold value
    best_idx = int(
        min(
            tied_indices,
            key=lambda idx: (round(abs(float(candidates[idx]) - 0.5), 12), float(candidates[idx])),
        )
    )
    selected_tau = float(candidates[best_idx])

    baseline_metrics = _compute_binary_tradeoff_metrics(y_true_pos, pos_scores >= 0.5)
    tuned_metrics = _compute_binary_tradeoff_metrics(y_true_pos, pos_scores >= selected_tau)

    return selected_tau, candidates, baseline_metrics, tuned_metrics


class ThresholdOptimizationStrategy(RemediationStrategy):
    """Binary decision-threshold optimization fit strictly on a non-test validation split."""

    remediation_id = "threshold_optimization"
    strategy_id = "threshold_optimization_strategy"
    name = "Binary Decision Threshold Optimization"
    description = (
        "Selects a binary classification threshold tau in (0, 1) optimizing F1 or balanced accuracy "
        "(with optional precision/recall constraints) on a held-out validation split."
    )
    supported_recommendations = ("threshold_tuning",)
    requires_approval = True

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "objective": "f1",
            "positive_class": 1,
            "num_candidate_thresholds": 99,
            "min_precision": None,
            "min_recall": None,
            "batch_size": 100,
            "min_samples": 10,
        }

    def check_applicability(
        self,
        model: ModelAdapterProtocol,
        data: RemediationData | None,
        *,
        config: dict[str, Any] | None = None,
    ) -> str | None:
        cfg = self.merge_config(config)
        objective = str(cfg["objective"]).strip().lower()
        if objective not in SUPPORTED_THRESHOLD_OBJECTIVES:
            return (
                f"Unsupported threshold optimization objective {cfg['objective']!r}. "
                f"Supported: {SUPPORTED_THRESHOLD_OBJECTIVES}."
            )
        if int(cfg["positive_class"]) not in (0, 1):
            return f"positive_class must be 0 or 1, got {cfg['positive_class']!r}."

        min_samples = max(2, int(cfg["min_samples"]))

        if not isinstance(model, ModelAdapterProtocol):
            return f"Model must implement ModelAdapter, got {type(model).__name__}."
        if int(getattr(model, "num_classes", 0)) != 2:
            return (
                "Threshold optimization only supports binary classification (num_classes == 2), "
                f"got {getattr(model, 'num_classes', None)}."
            )
        has_proba = bool(getattr(model, "supports_predict_proba", False))
        has_logits = bool(getattr(model, "supports_predict_logits", False))
        if not has_proba and not has_logits:
            return (
                f"{type(model).__name__} supports neither predict_proba() nor predict_logits(); "
                "continuous class scores are required for threshold optimization."
            )
        if data is None:
            return "Missing validation RemediationData."
        try:
            validate_fitting_split_name(data.split_name)
        except ValueError as exc:
            return str(exc)

        if data.probabilities is None and data.logits is None and data.dataset is None:
            return "Threshold optimization requires probabilities, logits, or a DatasetAdapter."
        if data.probabilities is not None and len(data.probabilities) < min_samples:
            return f"Insufficient validation samples ({len(data.probabilities)} < {min_samples})."
        if data.logits is not None and len(data.logits) < min_samples:
            return f"Insufficient validation samples ({len(data.logits)} < {min_samples})."
        if data.dataset is not None and len(data.dataset) < min_samples:
            return f"Insufficient validation dataset samples ({len(data.dataset)} < {min_samples})."
        return None

    def preview(
        self,
        model: ModelAdapterProtocol,
        data: RemediationData | None,
        *,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationPreview:
        cfg = self.merge_config(config)
        skip_reason = self.check_applicability(model, data, config=cfg)

        n_samples = None
        split_name = None
        if data is not None:
            split_name = data.split_name
            if data.probabilities is not None:
                n_samples = len(data.probabilities)
            elif data.logits is not None:
                n_samples = len(data.logits)
            elif data.dataset is not None:
                n_samples = len(data.dataset)

        return RemediationPreview(
            remediation_id=self.remediation_id,
            strategy_id=self.strategy_id,
            applicable=skip_reason is None,
            description=self.description,
            proposed_changes=[
                f"Scan candidate thresholds optimizing {cfg['objective']!r} on the non-test validation split.",
                "Return a non-mutating ThresholdAdjustedModelAdapter applying tau* inside predict().",
                "Leave original model weights and underlying probabilities unchanged.",
            ],
            parameters={
                "objective": str(cfg["objective"]).strip().lower(),
                "positive_class": int(cfg["positive_class"]),
                "num_candidate_thresholds": int(cfg["num_candidate_thresholds"]),
                "min_precision": cfg["min_precision"],
                "min_recall": cfg["min_recall"],
            },
            model_identity=extract_model_identity(model),
            dataset_metadata={"split_name": split_name, "n_samples": n_samples},
            related_recommendation_ids=list(related_recommendation_ids or []),
            related_issue_ids=list(related_issue_ids or []),
            skip_reason=skip_reason,
            warnings=(
                [
                    (
                        "Threshold optimization alters predicted labels (precision/recall trade-off) "
                        "without changing underlying probabilities or model calibration."
                    )
                ]
                if skip_reason is None
                else [f"Preview not applicable: {skip_reason}"]
            ),
        )

    def apply(
        self,
        model: ModelAdapterProtocol,
        data: RemediationData,
        *,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationResult:
        cfg = self.merge_config(config)
        objective = str(cfg["objective"]).strip().lower()
        if objective not in SUPPORTED_THRESHOLD_OBJECTIVES:
            raise ValueError(
                f"Unsupported objective {cfg['objective']!r}. Expected one of {SUPPORTED_THRESHOLD_OBJECTIVES}."
            )
        pos_cls = int(cfg["positive_class"])
        if pos_cls not in (0, 1):
            raise ValueError(f"positive_class must be 0 or 1, got {pos_cls!r}.")

        n_cand = max(5, int(cfg["num_candidate_thresholds"]))
        batch_size = max(1, int(cfg["batch_size"]))
        min_samples = max(2, int(cfg["min_samples"]))
        min_prec = float(cfg["min_precision"]) if cfg["min_precision"] is not None else None
        min_rec = float(cfg["min_recall"]) if cfg["min_recall"] is not None else None

        probs, labels = collect_probabilities_and_labels(
            model,
            data,
            batch_size=batch_size,
            min_samples=min_samples,
        )

        pos_scores = probs[:, pos_cls]
        selected_tau, candidates, baseline_metrics, tuned_metrics = _optimize_threshold_from_scores(
            pos_scores,
            labels,
            positive_class=pos_cls,
            objective=objective,
            num_candidate_thresholds=n_cand,
            min_precision=min_prec,
            min_recall=min_rec,
        )

        provenance = {
            "remediation_id": self.remediation_id,
            "objective": objective,
            "positive_class": pos_cls,
            "selected_threshold": selected_tau,
            "baseline_threshold": 0.5,
            "candidate_thresholds_evaluated": len(candidates),
            "fitting_split_name": data.split_name,
            "fitting_samples": len(labels),
        }

        wrapper = ThresholdAdjustedModelAdapter(
            model,
            selected_tau,
            positive_class=pos_cls,
            objective=objective,
            optimization_provenance=provenance,
        )

        return RemediationResult(
            remediation_id=self.remediation_id,
            strategy_id=self.strategy_id,
            status=RemediationStatus.SUCCESS,
            approved=True,
            original_model_preserved=True,
            remediated_model=wrapper,
            model_identity=extract_model_identity(model),
            dataset_metadata={
                "split_name": data.split_name,
                "n_samples": len(labels),
                **data.metadata,
            },
            parameters={
                "threshold": selected_tau,
                "baseline_threshold": 0.5,
                "objective": objective,
                "positive_class": pos_cls,
                "candidate_thresholds_count": len(candidates),
                "min_precision": min_prec,
                "min_recall": min_rec,
            },
            related_recommendation_ids=list(related_recommendation_ids or []),
            related_issue_ids=list(related_issue_ids or []),
            before_metrics=baseline_metrics,
            after_metrics=tuned_metrics,
            warnings=[
                (
                    "Reported before/after metrics reflect the validation fitting split only; "
                    "verify on a separate held-out test split before deployment."
                )
            ],
            metadata={
                "metrics_scope": "fitting_split_only",
                "optimization_provenance": provenance,
                "candidate_thresholds": candidates.tolist(),
                "inference_limitation_note": (
                    "ThresholdAdjustedModelAdapter sets supports_predict_proba=False so existing "
                    "run_adapter_inference uses predict() instead of argmax; underlying probabilities "
                    "remain accessible via predict_base_proba()."
                ),
            },
        )
