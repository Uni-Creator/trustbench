"""Unit tests for Phase 4: Remediation Foundation, Strategies, and Verification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trustbench.core.exceptions import ShapeError, UnsupportedCapabilityError
from trustbench.datasets.memory import InMemoryDatasetAdapter
from trustbench.models.base import ModelAdapter
from trustbench.recommendations.recommendation import (
    AutomationSupportLevel,
    ImplementationComplexity,
    Recommendation,
    RecommendationPriority,
)
from trustbench.remediation import (
    RemediationApprovalError,
    RemediationData,
    RemediationEngine,
    RemediationRegistrationError,
    RemediationRegistry,
    RemediationStatus,
    TemperatureScaledModelAdapter,
    TemperatureScalingStrategy,
    ThresholdAdjustedModelAdapter,
    VerificationVerdict,
    verify_remediation,
)


class _LogitsArrayModel(ModelAdapter):
    """Deterministic model indexing into a precomputed logits array."""

    def __init__(self, logits: np.ndarray) -> None:
        self._logits = np.array(logits, dtype=float, copy=True)

    @property
    def num_classes(self) -> int:
        return int(self._logits.shape[1])

    @property
    def supports_predict_logits(self) -> bool:
        return True

    @property
    def supports_predict_proba(self) -> bool:
        return True

    def predict(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return np.argmax(self._logits[idx], axis=1)

    def predict_logits(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return self._logits[idx]

    def predict_proba(self, inputs: Any) -> np.ndarray:
        logits = self.predict_logits(inputs)
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)


class _ProbaOnlyModel(ModelAdapter):
    """Binary model exposing probabilities only (no raw logits)."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.array(probs, dtype=float, copy=True)

    @property
    def num_classes(self) -> int:
        return int(self._probs.shape[1])

    @property
    def supports_predict_proba(self) -> bool:
        return True

    def predict(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return np.argmax(self._probs[idx], axis=1)

    def predict_proba(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return self._probs[idx]


class _PredictOnlyModel(ModelAdapter):
    def __init__(self, num_classes: int = 2) -> None:
        self._num_classes = num_classes

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def predict(self, inputs: Any) -> np.ndarray:
        return np.zeros(len(inputs), dtype=int)


def _make_overconfident_split(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.array([i % 2 for i in range(n)], dtype=int)
    logits = np.zeros((n, 2), dtype=float)
    for i, y in enumerate(labels):
        correct = rng.random() < 0.80
        pred_cls = y if correct else (1 - y)
        # Overconfident large logit gap (~6.0)
        logits[i, pred_cls] = 3.0
        logits[i, 1 - pred_cls] = -3.0
    return logits, labels


# 1. Explicit approval, preview, registry, and provenance


def test_explicit_approval_preview_and_registry() -> None:
    engine = RemediationEngine()
    available = engine.list_available()
    assert "temperature_scaling" in available
    assert "threshold_optimization" in available

    logits, labels = _make_overconfident_split(60, seed=1)
    model = _LogitsArrayModel(logits)
    data = RemediationData(
        split_name="calibration",
        dataset=InMemoryDatasetAdapter(np.arange(len(labels)), labels, sample_ids=np.arange(100, 100 + len(labels))),
    )

    rec = Recommendation(
        recommendation_id="temperature_scaling",
        title="Apply Temperature Scaling",
        description="Fit scalar temperature.",
        related_issue_ids=["issue_cal_1"],
        priority=RecommendationPriority.HIGH,
        expected_benefit="Reduces ECE.",
        implementation_complexity=ImplementationComplexity.LOW,
        automation_level=AutomationSupportLevel.FULLY_AUTOMATED,
        suggested_action="Fit T.",
        rationale="ECE elevated.",
        strategy_id="calibration_strategy",
        remediation_id="temperature_scaling",
    )

    preview = engine.preview("temperature_scaling", model, data, recommendation=rec)
    assert preview.applicable is True
    assert preview.related_recommendation_ids == ["temperature_scaling"]
    assert preview.related_issue_ids == ["issue_cal_1"]
    assert preview.to_dict()["dataset_metadata"]["split_name"] == "calibration"

    # Must refuse execution without explicit approve=True
    with pytest.raises(RemediationApprovalError, match="approve=True"):
        engine.apply("temperature_scaling", model, data, approve=False, recommendation=rec)

    result = engine.apply("temperature_scaling", model, data, approve=True, recommendation=rec)
    assert result.succeeded is True
    assert result.status == RemediationStatus.SUCCESS
    assert result.original_model_preserved is True
    assert result.related_recommendation_ids == ["temperature_scaling"]
    assert result.related_issue_ids == ["issue_cal_1"]
    assert result.timestamp
    assert "temperature" in result.parameters
    serialized = result.to_dict()
    assert serialized["status"] == "success"
    assert serialized["parameters"]["temperature"] > 1.0

    # Duplicate registration protection
    reg = RemediationRegistry()
    reg.register(TemperatureScalingStrategy())
    with pytest.raises(RemediationRegistrationError, match="already registered"):
        reg.register(TemperatureScalingStrategy())


# 2. Temperature scaling correctness, wrapper consistency, immutability, invalid inputs


def test_temperature_scaling_correctness_consistency_and_immutability() -> None:
    cal_logits, cal_labels = _make_overconfident_split(120, seed=7)
    test_logits, test_labels = _make_overconfident_split(120, seed=99)

    # Combine arrays so indices [0..119] = cal, [120..239] = test
    all_logits = np.vstack([cal_logits, test_logits])
    model = _LogitsArrayModel(all_logits)
    logits_snapshot = model._logits.copy()

    cal_data = RemediationData(
        split_name="calibration",
        dataset=InMemoryDatasetAdapter(
            np.arange(0, 120),
            cal_labels,
            sample_ids=np.array([f"cal_{i}" for i in range(120)]),
        ),
    )
    test_ds = InMemoryDatasetAdapter(
        np.arange(120, 240),
        test_labels,
        sample_ids=np.array([f"test_{i}" for i in range(120)]),
    )

    engine = RemediationEngine()
    res = engine.apply("temperature_scaling", model, cal_data, approve=True)
    assert res.succeeded is True
    wrapped = res.remediated_model
    assert isinstance(wrapped, TemperatureScaledModelAdapter)
    assert wrapped is not model

    # Original model untouched
    np.testing.assert_array_equal(model._logits, logits_snapshot)

    # Wrapper consistency across predict_logits, predict_proba, predict
    batch_idx = np.arange(120, 140)
    w_logits = wrapped.predict_logits(batch_idx)
    w_probs = wrapped.predict_proba(batch_idx)
    w_preds = wrapped.predict(batch_idx)
    np.testing.assert_allclose(w_logits, model.predict_logits(batch_idx) / wrapped.temperature)
    np.testing.assert_allclose(w_probs.sum(axis=1), np.ones(len(batch_idx)), atol=1e-6)
    np.testing.assert_array_equal(w_preds, np.argmax(w_logits, axis=1))
    np.testing.assert_array_equal(w_preds, np.argmax(w_probs, axis=1))

    # Held-out test verification: calibration improves while accuracy stays unchanged
    verification = verify_remediation(
        model,
        res,
        test_ds,
        fitting_data=cal_data,
        evaluation_split_name="test",
    )
    assert verification.verdict == VerificationVerdict.IMPROVED
    assert "ece" in verification.improved_metrics
    assert "accuracy" in verification.unchanged_metrics
    assert verification.metadata["calibration_only_improvement"] is True


def test_temperature_scaling_rejects_test_split_and_invalid_inputs() -> None:
    # Test split rejected at RemediationData construction
    for bad_split in ("test", "final_test", "testing", " "):
        with pytest.raises(ValueError):
            RemediationData(
                split_name=bad_split,
                logits=np.array([[1.0, 0.0], [0.0, 1.0]]),
                labels=np.array([0, 1]),
            )

    model = _LogitsArrayModel(np.array([[1.0, 0.0], [0.0, 1.0]]))
    engine = RemediationEngine()

    # Missing data -> SKIPPED
    res_missing = engine.apply("temperature_scaling", model, None, approve=True)
    assert res_missing.status == RemediationStatus.SKIPPED
    assert res_missing.remediated_model is None

    # NaN logits -> FAILED cleanly without raising by default
    bad_logits_data = RemediationData(
        split_name="calibration",
        logits=np.full((12, 2), np.nan),
        labels=np.array([0, 1] * 6),
    )
    res_nan = engine.apply("temperature_scaling", model, bad_logits_data, approve=True)
    assert res_nan.status == RemediationStatus.FAILED
    assert "non-finite" in (res_nan.error or "").lower()

    # Out-of-range labels -> FAILED cleanly
    bad_labels_data = RemediationData(
        split_name="calibration",
        logits=np.tile([2.0, -1.0], (12, 1)),
        labels=np.array([0, 5] * 6),
    )
    res_lbl = engine.apply("temperature_scaling", model, bad_labels_data, approve=True)
    assert res_lbl.status == RemediationStatus.FAILED
    assert "out-of-range" in (res_lbl.error or "").lower()

    # Predict-only model without logits -> SKIPPED
    res_no_logits = engine.apply(
        "temperature_scaling",
        _PredictOnlyModel(num_classes=2),
        RemediationData(
            split_name="calibration",
            dataset=InMemoryDatasetAdapter(np.arange(15), np.array([0, 1] * 7 + [0])),
        ),
        approve=True,
    )
    assert res_no_logits.status == RemediationStatus.SKIPPED


# 3. Decision-threshold optimization: objectives, tie-breaking, validation, wrapper


def test_threshold_optimization_objectives_and_verification() -> None:
    # Scores where tau=0.25 separates classes far better than 0.5
    val_probs = np.array(
        [[0.90, 0.10]] * 30 + [[0.65, 0.35]] * 25 + [[0.20, 0.80]] * 5
    )
    val_labels = np.array([0] * 30 + [1] * 30, dtype=int)
    test_probs = np.array(
        [[0.90, 0.10]] * 30 + [[0.65, 0.35]] * 25 + [[0.20, 0.80]] * 5
    )
    test_labels = np.array([0] * 30 + [1] * 30, dtype=int)

    all_probs = np.vstack([val_probs, test_probs])
    model = _ProbaOnlyModel(all_probs)
    probs_snapshot = model._probs.copy()

    val_data = RemediationData(
        split_name="validation",
        dataset=InMemoryDatasetAdapter(
            np.arange(0, 60),
            val_labels,
            sample_ids=np.array([f"val_{i}" for i in range(60)]),
        ),
    )
    test_ds = InMemoryDatasetAdapter(
        np.arange(60, 120),
        test_labels,
        sample_ids=np.array([f"test_{i}" for i in range(60)]),
    )

    engine = RemediationEngine()
    for obj in ("f1", "balanced_accuracy"):
        res = engine.apply(
            "threshold_optimization",
            model,
            val_data,
            approve=True,
            config={"objective": obj},
        )
        assert res.succeeded is True
        assert res.parameters["objective"] == obj
        assert 0.10 < res.parameters["threshold"] <= 0.35
        wrapper = res.remediated_model
        assert isinstance(wrapper, ThresholdAdjustedModelAdapter)
        # Wrapper intentionally keeps supports_predict_proba=False so evaluate() uses predict()
        assert wrapper.supports_predict_proba is False
        with pytest.raises(UnsupportedCapabilityError):
            wrapper.predict_proba(np.arange(5))
        np.testing.assert_allclose(wrapper.predict_base_proba(np.arange(5)), model.predict_proba(np.arange(5)))

        # Original model unmutated
        np.testing.assert_array_equal(model._probs, probs_snapshot)

        # Verification on test split reflects real F1 / recall / accuracy improvement
        ver = verify_remediation(
            model,
            res,
            test_ds,
            fitting_data=val_data,
            evaluation_split_name="test",
        )
        assert ver.verdict == VerificationVerdict.IMPROVED
        assert "accuracy" in ver.improved_metrics
        assert "binary_recall" in ver.improved_metrics
        assert "binary_f1" in ver.improved_metrics


def test_threshold_optimization_deterministic_tie_breaking_and_invalid_cases() -> None:
    # Perfectly separated scores: [0.20] for class 0, [0.80] for class 1 -> all thresholds in (0.20, 0.80] tie!
    # Deterministic tie-breaker should select 0.50 (closest to 0.5).
    probs = np.array([[0.80, 0.20]] * 15 + [[0.20, 0.80]] * 15)
    labels = np.array([0] * 15 + [1] * 15, dtype=int)
    model = _ProbaOnlyModel(probs)
    data = RemediationData(split_name="validation", probabilities=probs, labels=labels)

    engine = RemediationEngine()
    r1 = engine.apply("threshold_optimization", model, data, approve=True)
    r2 = engine.apply("threshold_optimization", model, data, approve=True)
    assert r1.succeeded and r2.succeeded
    assert r1.parameters["threshold"] == pytest.approx(0.5)
    assert r1.parameters["threshold"] == r2.parameters["threshold"]

    # Invalid probabilities (don't sum to 1) -> FAILED
    bad_prob_data = RemediationData(
        split_name="validation",
        probabilities=np.array([[0.8, 0.8]] * 12),
        labels=np.array([0, 1] * 6),
    )
    res_bad_p = engine.apply("threshold_optimization", model, bad_prob_data, approve=True)
    assert res_bad_p.status == RemediationStatus.FAILED
    assert "sum to 1.0" in (res_bad_p.error or "")

    # Single-class labels -> FAILED
    single_cls_data = RemediationData(
        split_name="validation",
        probabilities=np.array([[0.7, 0.3]] * 12),
        labels=np.zeros(12, dtype=int),
    )
    res_single = engine.apply("threshold_optimization", model, single_cls_data, approve=True)
    assert res_single.status == RemediationStatus.FAILED
    assert "both binary classes" in (res_single.error or "").lower()

    # Infeasible constraint -> FAILED
    infeasible_res = engine.apply(
        "threshold_optimization",
        model,
        data,
        approve=True,
        config={"min_precision": 1.5},
    )
    assert infeasible_res.status == RemediationStatus.FAILED


# 4. Verification safeguards, regressions, mixed verdicts, manual gating


def test_verification_leakage_guards_and_regression_detection() -> None:
    cal_probs = np.array([[0.8, 0.2]] * 10 + [[0.2, 0.8]] * 10)
    labels = np.array([0] * 10 + [1] * 10, dtype=int)
    cal_ds = InMemoryDatasetAdapter(np.arange(20), labels, sample_ids=np.arange(20))
    cal_data = RemediationData(split_name="calibration", dataset=cal_ds)

    model_good = _ProbaOnlyModel(cal_probs)
    # Worse model flips predictions on test set
    bad_probs = np.array([[0.2, 0.8]] * 10 + [[0.8, 0.2]] * 10)
    model_bad = _ProbaOnlyModel(bad_probs)

    # Leakage guard 1: refusing verification on validation/calibration split name
    test_ds = InMemoryDatasetAdapter(np.arange(20), labels, sample_ids=np.arange(1000, 1020))
    with pytest.raises(ValueError, match="unbiased verification"):
        verify_remediation(model_good, model_bad, test_ds, evaluation_split_name="validation")

    # Leakage guard 2: refusing verification when sample IDs overlap with fitting data
    overlapping_ds = InMemoryDatasetAdapter(np.arange(20), labels, sample_ids=np.arange(10, 30))
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_remediation(
            model_good,
            model_bad,
            overlapping_ds,
            fitting_data=cal_data,
            evaluation_split_name="test",
        )

    # Regression detection & acceptance criteria failure
    reg_report = verify_remediation(
        model_good,
        model_bad,
        test_ds,
        fitting_data=cal_data,
        evaluation_split_name="test",
        acceptance_criteria={"no_regression_metrics": ["accuracy"]},
    )
    assert reg_report.verdict == VerificationVerdict.REGRESSED
    assert "accuracy" in reg_report.regressed_metrics
    assert reg_report.meets_acceptance_criteria is False
    assert any("accuracy" in f for f in reg_report.acceptance_failures)


def test_manual_recommendation_and_failed_verification_inconclusive() -> None:
    engine = RemediationEngine()
    model = _LogitsArrayModel(np.array([[2.0, 0.0], [0.0, 2.0]] * 10))
    data = RemediationData(
        split_name="validation",
        logits=np.array([[2.0, 0.0], [0.0, 2.0]] * 10),
        labels=np.array([0, 1] * 10),
    )

    manual_rec = Recommendation(
        recommendation_id="regularization_tuning",
        title="Tune Regularization",
        description="Requires retraining.",
        related_issue_ids=["ov_1"],
        priority=RecommendationPriority.HIGH,
        expected_benefit="Reduces overfitting.",
        implementation_complexity=ImplementationComplexity.MEDIUM,
        automation_level=AutomationSupportLevel.MANUAL,
        suggested_action="Retrain with weight decay.",
        rationale="Gap detected.",
        strategy_id="overfitting_strategy",
    )

    skipped_manual = engine.apply(
        "temperature_scaling",
        model,
        data,
        approve=True,
        recommendation=manual_rec,
    )
    assert skipped_manual.status == RemediationStatus.SKIPPED
    assert "manual intervention" in (skipped_manual.skip_reason or "").lower()

    # Verifying a failed/skipped RemediationResult returns INCONCLUSIVE safely
    test_ds = InMemoryDatasetAdapter(np.arange(20), np.array([0, 1] * 10), sample_ids=np.arange(100, 120))
    ver = verify_remediation(model, skipped_manual, test_ds, evaluation_split_name="test")
    assert ver.verdict == VerificationVerdict.INCONCLUSIVE
    assert ver.meets_acceptance_criteria is False

    # ShapeError raised directly when strategy helper receives wrong class dims
    bad_shape_data = RemediationData(
        split_name="calibration",
        logits=np.ones((10, 3)),
        labels=np.zeros(10, dtype=int),
    )
    with pytest.raises(ShapeError):
        TemperatureScalingStrategy().apply(model, bad_shape_data)
