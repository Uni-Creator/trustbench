"""Non-mutating temperature scaling remediation strategy and wrapper (Phase 4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import softmax

from trustbench.core.protocols import ModelAdapter as ModelAdapterProtocol
from trustbench.evaluation.calibration import compute_calibration_metrics
from trustbench.evaluation.uncertainty import (
    apply_temperature_scaling,
    fit_temperature,
)
from trustbench.models.base import ModelAdapter
from trustbench.remediation.registry import RemediationStrategy, extract_model_identity
from trustbench.remediation.remediation import (
    RemediationData,
    RemediationPreview,
    RemediationResult,
    RemediationStatus,
    validate_fitting_split_name,
)
from trustbench.remediation.strategies._validation import collect_logits_and_labels


class TemperatureScaledModelAdapter(ModelAdapter):
    """Non-mutating ModelAdapter wrapper applying scalar temperature scaling to logits.

    Preserves the wrapped model without altering weights or attributes and ensures
    ``predict_logits()``, ``predict_proba()``, and ``predict()`` remain consistent.
    """

    def __init__(
        self,
        base_model: ModelAdapterProtocol,
        temperature: float,
        *,
        fitting_metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(base_model, ModelAdapterProtocol):
            raise TypeError(
                f"base_model must implement ModelAdapter, got {type(base_model).__name__}."
            )
        if not bool(getattr(base_model, "supports_predict_logits", False)):
            raise ValueError(
                f"{type(base_model).__name__} must support predict_logits() for temperature scaling."
            )
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"temperature must be a positive float, got {type(temperature).__name__}.")
        temp_f = float(temperature)
        if not math.isfinite(temp_f) or temp_f <= 0.0:
            raise ValueError(f"temperature must be finite and > 0.0, got {temperature!r}.")

        self._base_model = base_model
        self._temperature = temp_f
        self._fitting_metadata = dict(fitting_metadata or {})

    @property
    def base_model(self) -> ModelAdapterProtocol:
        """Wrapped original model adapter (never mutated)."""
        return self._base_model

    @property
    def temperature(self) -> float:
        """Fitted scalar temperature T > 0."""
        return self._temperature

    @property
    def calibration_provenance(self) -> dict[str, Any]:
        """Calibration metadata recorded during temperature fitting."""
        return dict(self._fitting_metadata)

    @property
    def num_classes(self) -> int:
        return int(self._base_model.num_classes)

    @property
    def supports_predict_logits(self) -> bool:
        return True

    @property
    def supports_predict_proba(self) -> bool:
        return True

    def predict_logits(self, inputs: Any) -> np.ndarray:
        """Return temperature-scaled logits ``z / T``."""
        raw_logits = np.asarray(self._base_model.predict_logits(inputs), dtype=float)
        return raw_logits / self._temperature

    def predict_proba(self, inputs: Any) -> np.ndarray:
        """Return calibrated class probabilities ``softmax(z / T)``."""
        scaled_logits = self.predict_logits(inputs)
        return np.asarray(softmax(scaled_logits, axis=1), dtype=float)

    def predict(self, inputs: Any) -> np.ndarray:
        """Return predicted class indices consistent with ``predict_logits`` and ``predict_proba``."""
        scaled_logits = self.predict_logits(inputs)
        return np.argmax(scaled_logits, axis=1)


class TemperatureScalingStrategy(RemediationStrategy):
    """Post-hoc scalar temperature scaling using a designated non-test calibration split."""

    remediation_id = "temperature_scaling"
    strategy_id = "temperature_scaling_strategy"
    name = "Temperature Scaling"
    description = (
        "Fits a scalar temperature T > 0 minimizing NLL on a held-out calibration/validation "
        "split and returns a non-mutating wrapper scaling logits without changing model weights."
    )
    supported_recommendations = ("temperature_scaling",)
    requires_approval = True

    @property
    def default_config(self) -> dict[str, Any]:
        return {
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
        min_samples = max(2, int(cfg["min_samples"]))

        if not isinstance(model, ModelAdapterProtocol):
            return f"Model must implement ModelAdapter, got {type(model).__name__}."
        if not bool(getattr(model, "supports_predict_logits", False)):
            return (
                f"{type(model).__name__} does not support predict_logits(); "
                "temperature scaling requires raw logits."
            )
        if int(getattr(model, "num_classes", 0)) < 2:
            return "Temperature scaling requires at least 2 output classes."
        if data is None:
            return "Missing calibration RemediationData."
        try:
            validate_fitting_split_name(data.split_name)
        except ValueError as exc:
            return str(exc)

        if data.logits is None and data.dataset is None:
            return "Temperature scaling requires logits or a DatasetAdapter in RemediationData."
        if data.logits is not None and len(data.logits) < min_samples:
            return f"Insufficient calibration samples ({len(data.logits)} < {min_samples})."
        if data.dataset is not None and len(data.dataset) < min_samples:
            return f"Insufficient calibration dataset samples ({len(data.dataset)} < {min_samples})."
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
            if data.logits is not None:
                n_samples = len(data.logits)
            elif data.dataset is not None:
                n_samples = len(data.dataset)

        return RemediationPreview(
            remediation_id=self.remediation_id,
            strategy_id=self.strategy_id,
            applicable=skip_reason is None,
            description=self.description,
            proposed_changes=[
                "Optimize scalar T > 0 via L-BFGS-B minimizing cross-entropy on the non-test fitting split.",
                "Return a non-mutating TemperatureScaledModelAdapter wrapping the original model.",
                "Leave original model weights, predictions argmax, and underlying adapter untouched.",
            ],
            parameters={"batch_size": int(cfg["batch_size"]), "min_samples": int(cfg["min_samples"])},
            model_identity=extract_model_identity(model),
            dataset_metadata={"split_name": split_name, "n_samples": n_samples},
            related_recommendation_ids=list(related_recommendation_ids or []),
            related_issue_ids=list(related_issue_ids or []),
            skip_reason=skip_reason,
            warnings=(
                ["Temperature scaling improves probability calibration (ECE/NLL) without improving accuracy."]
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
        batch_size = max(1, int(cfg["batch_size"]))
        min_samples = max(2, int(cfg["min_samples"]))

        logits, labels = collect_logits_and_labels(
            model,
            data,
            batch_size=batch_size,
            min_samples=min_samples,
        )

        # Reuse TrustBench calibration fitting & metric functions
        temperature = float(fit_temperature(logits, labels))
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"Fitted temperature is invalid: {temperature!r}.")

        before_probs = softmax(logits, axis=1)
        after_probs, _ = apply_temperature_scaling(logits, temperature)

        before_cal = compute_calibration_metrics(labels, before_probs)
        after_cal = compute_calibration_metrics(labels, after_probs)

        before_acc = float(np.mean(np.argmax(logits, axis=1) == labels))
        after_acc = float(np.mean(np.argmax(logits / temperature, axis=1) == labels))

        before_summary = {
            "ece": before_cal["ece"],
            "adaptive_ece": before_cal["adaptive_ece"],
            "brier_score": before_cal["brier_score"],
            "nll": before_cal["nll"],
            "accuracy": before_acc,
        }
        after_summary = {
            "ece": after_cal["ece"],
            "adaptive_ece": after_cal["adaptive_ece"],
            "brier_score": after_cal["brier_score"],
            "nll": after_cal["nll"],
            "accuracy": after_acc,
        }

        sample_ids = data.resolved_sample_ids()
        dataset_meta: dict[str, Any] = {
            "split_name": data.split_name,
            "n_samples": len(labels),
            **data.metadata,
        }
        if sample_ids is not None:
            dataset_meta["has_sample_ids"] = True

        provenance = {
            "remediation_id": self.remediation_id,
            "fitted_temperature": temperature,
            "fitting_split_name": data.split_name,
            "fitting_samples": len(labels),
            "before_fitting_nll": before_summary["nll"],
            "after_fitting_nll": after_summary["nll"],
        }

        wrapper = TemperatureScaledModelAdapter(
            model,
            temperature,
            fitting_metadata=provenance,
        )

        return RemediationResult(
            remediation_id=self.remediation_id,
            strategy_id=self.strategy_id,
            status=RemediationStatus.SUCCESS,
            approved=True,
            original_model_preserved=True,
            remediated_model=wrapper,
            model_identity=extract_model_identity(model),
            dataset_metadata=dataset_meta,
            parameters={"temperature": temperature},
            related_recommendation_ids=list(related_recommendation_ids or []),
            related_issue_ids=list(related_issue_ids or []),
            before_metrics=before_summary,
            after_metrics=after_summary,
            warnings=[
                (
                    "Reported before/after metrics reflect the calibration fitting split only; "
                    "run verification on a disjoint held-out test split before claiming improvement."
                )
            ],
            metadata={
                "metrics_scope": "fitting_split_only",
                "calibration_improvement_does_not_imply_accuracy_improvement": True,
                "calibration_provenance": provenance,
            },
        )


def build_temperature_fitting_data(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    split_name: str = "calibration",
    sample_ids: np.ndarray | None = None,
) -> RemediationData:
    """Convenience constructor wrapping array-based calibration logits/labels."""
    return RemediationData(
        split_name=split_name,
        logits=logits,
        labels=labels,
        sample_ids=sample_ids,
    )
