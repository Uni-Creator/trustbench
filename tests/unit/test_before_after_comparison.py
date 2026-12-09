"""Unit and integration tests for Phase 5: Before/After Evaluation & Comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trustbench.core.results import EvaluationResult
from trustbench.datasets.memory import InMemoryDatasetAdapter
from trustbench.models.base import ModelAdapter
from trustbench.remediation import (
    AcceptanceCriteria,
    ComparisonOutcome,
    RemediationData,
    VerificationVerdict,
    compare_evaluation_results,
    run_before_after_comparison,
    verify_remediation,
)


class _LogitsArrayModel(ModelAdapter):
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


def _eval_res(
    *,
    accuracy: float = 0.85,
    ece: float | None = 0.15,
    nll: float | None = 0.45,
    brier: float | None = 0.20,
    n: int = 20,
    labels: np.ndarray | None = None,
    sample_ids: np.ndarray | None = None,
) -> EvaluationResult:
    lbls = labels if labels is not None else np.array([i % 2 for i in range(n)], dtype=int)
    sids = sample_ids if sample_ids is not None else np.arange(len(lbls))
    summary: dict[str, Any] = {"accuracy": accuracy, "total_samples": len(lbls)}
    metrics: dict[str, Any] = {"classification": {"accuracy": accuracy}, "summary": summary}
    if ece is not None or brier is not None or nll is not None:
        cal: dict[str, Any] = {}
        if ece is not None:
            cal["ece"] = ece
            summary["ece"] = ece
        if brier is not None:
            cal["brier_score"] = brier
            summary["brier_score"] = brier
        if nll is not None:
            cal["nll"] = nll
        metrics["calibration"] = cal
    return EvaluationResult(
        metrics=metrics,
        predictions=lbls.copy(),
        labels=lbls,
        sample_ids=sids,
    )


# 1. All 5 ComparisonOutcome states & metric delta classifications


def test_comparison_outcomes_and_metric_classifications() -> None:
    # 1. improvement_verified (calibration improved, accuracy unchanged -> calibration_only_improvement)
    orig = _eval_res(accuracy=0.85, ece=0.20, nll=0.60, brier=0.22)
    improved = _eval_res(accuracy=0.85, ece=0.04, nll=0.35, brier=0.14)
    rep_imp = compare_evaluation_results(
        orig,
        improved,
        acceptance_criteria=AcceptanceCriteria(
            required_improvements=["ece"],
            min_improvements={"ece": 0.10},
            no_regression_metrics=["accuracy"],
        ),
    )
    assert rep_imp.outcome == ComparisonOutcome.IMPROVEMENT_VERIFIED
    assert rep_imp.verdict == VerificationVerdict.IMPROVED
    assert rep_imp.meets_acceptance_criteria is True
    assert "ece" in rep_imp.improved_metrics
    assert "accuracy" in rep_imp.unchanged_metrics
    assert rep_imp.metadata["calibration_only_improvement"] is True
    assert rep_imp.metric_deltas["ece"].absolute_change == pytest.approx(-0.16)
    assert rep_imp.metric_deltas["ece"].relative_percent_change == pytest.approx(-80.0)

    # 2. partial_improvement (ece improved, accuracy dipped slightly within tolerance)
    partial = _eval_res(accuracy=0.84, ece=0.05, nll=0.36, brier=0.15)
    rep_part = compare_evaluation_results(
        orig,
        partial,
        acceptance_criteria=AcceptanceCriteria(max_regressions={"accuracy": 0.02}),
    )
    assert rep_part.outcome == ComparisonOutcome.PARTIAL_IMPROVEMENT
    assert rep_part.verdict == VerificationVerdict.MIXED
    assert rep_part.meets_acceptance_criteria is True
    assert "ece" in rep_part.improved_metrics
    assert "accuracy" in rep_part.regressed_metrics

    # 3. no_meaningful_improvement (changes within min_delta)
    tiny_diff = _eval_res(accuracy=0.85001, ece=0.19999, nll=0.60001, brier=0.22)
    rep_none = compare_evaluation_results(orig, tiny_diff, min_delta=1e-4)
    assert rep_none.outcome == ComparisonOutcome.NO_MEANINGFUL_IMPROVEMENT
    assert rep_none.verdict == VerificationVerdict.UNCHANGED
    assert rep_none.improved_metrics == []
    assert rep_none.regressed_metrics == []

    # 4. regression_detected (protected metric regressed or net regression)
    regressed = _eval_res(accuracy=0.70, ece=0.25, nll=0.80, brier=0.35)
    rep_reg = compare_evaluation_results(
        orig,
        regressed,
        acceptance_criteria={"no_regression_metrics": ["accuracy"]},
    )
    assert rep_reg.outcome == ComparisonOutcome.REGRESSION_DETECTED
    assert rep_reg.verdict == VerificationVerdict.REGRESSED
    assert rep_reg.meets_acceptance_criteria is False

    # 5. inconclusive (no overlapping comparable scalar metrics)
    empty_a = EvaluationResult(
        metrics={"summary": {}},
        predictions=np.array([0, 1]),
        labels=np.array([0, 1]),
        sample_ids=np.array([0, 1]),
    )
    rep_inc = compare_evaluation_results(empty_a, empty_a)
    assert rep_inc.outcome == ComparisonOutcome.INCONCLUSIVE
    assert rep_inc.verdict == VerificationVerdict.INCONCLUSIVE


def test_unavailable_metrics_and_acceptance_criteria_validation() -> None:
    orig = _eval_res(accuracy=0.85, ece=0.20, nll=0.60, brier=0.22)
    # Modified result lacks calibration metrics (e.g., threshold wrapper)
    mod_no_cal = _eval_res(accuracy=0.90, ece=None, nll=None, brier=None)
    rep = compare_evaluation_results(orig, mod_no_cal)

    assert "accuracy" in rep.improved_metrics
    assert set(rep.unavailable_metrics) == {"brier_score", "ece", "nll"}
    assert rep.outcome == ComparisonOutcome.IMPROVEMENT_VERIFIED
    assert any("unavailable" in w.lower() for w in rep.warnings)

    # min_improvements failure when improvement magnitude is smaller than required
    small_gain = _eval_res(accuracy=0.85, ece=0.18, nll=0.58, brier=0.21)
    rep_fail = compare_evaluation_results(
        orig,
        small_gain,
        acceptance_criteria={"min_improvements": {"ece": 0.10}},
    )
    assert rep_fail.meets_acceptance_criteria is False
    assert rep_fail.outcome == ComparisonOutcome.PARTIAL_IMPROVEMENT

    # Negative acceptance thresholds rejected
    with pytest.raises(ValueError, match=">= 0.0"):
        AcceptanceCriteria(min_improvements={"ece": -0.05})


# 2. Leakage and alignment safeguards


def test_alignment_and_leakage_validation() -> None:
    r1 = _eval_res(n=10, labels=np.array([0, 1] * 5), sample_ids=np.arange(10))
    r_diff_len = _eval_res(n=12, labels=np.array([0, 1] * 6), sample_ids=np.arange(12))
    r_diff_ids = _eval_res(n=10, labels=np.array([0, 1] * 5), sample_ids=np.arange(100, 110))
    r_diff_labels = _eval_res(n=10, labels=np.array([1, 0] * 5), sample_ids=np.arange(10))

    with pytest.raises(ValueError, match="mismatched"):
        compare_evaluation_results(r1, r_diff_len)
    with pytest.raises(ValueError, match="sample_ids"):
        compare_evaluation_results(r1, r_diff_ids)
    with pytest.raises(ValueError, match="ground-truth labels"):
        compare_evaluation_results(r1, r_diff_labels)

    fit_data = RemediationData(
        split_name="calibration",
        logits=np.ones((10, 2)),
        labels=np.array([0, 1] * 5),
        sample_ids=np.arange(5, 15),
    )
    with pytest.raises(ValueError, match="Data leakage detected"):
        compare_evaluation_results(r1, r1, fitting_data=fit_data, evaluation_split_name="test")


# 3. End-to-end before/after workflow & report persistence


def test_end_to_end_before_after_workflow_and_report_saving(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_cal, n_test = 100, 100
    all_labels = np.array([i % 2 for i in range(n_cal + n_test)], dtype=int)
    all_logits = np.zeros((n_cal + n_test, 2), dtype=float)
    for i, y in enumerate(all_labels):
        correct = rng.random() < 0.80
        pred = y if correct else (1 - y)
        all_logits[i, pred] = 3.2
        all_logits[i, 1 - pred] = -3.2

    model = _LogitsArrayModel(all_logits)
    logits_before = model._logits.copy()

    cal_ds = InMemoryDatasetAdapter(
        np.arange(0, n_cal),
        all_labels[:n_cal],
        sample_ids=np.array([f"cal_{i}" for i in range(n_cal)]),
    )
    test_ds = InMemoryDatasetAdapter(
        np.arange(n_cal, n_cal + n_test),
        all_labels[n_cal:],
        sample_ids=np.array([f"test_{i}" for i in range(n_test)]),
    )
    fit_data = RemediationData(split_name="calibration", dataset=cal_ds)

    # Without approval: no remediation applied, comparison stays INCONCLUSIVE
    no_approve = run_before_after_comparison(
        model,
        test_ds,
        remediation_id="temperature_scaling",
        fitting_data=fit_data,
        approve=False,
        seed=42,
    )
    assert no_approve.diagnosis.has_issues is True
    assert no_approve.recommendations.get_by_id("temperature_scaling") is not None
    assert no_approve.remediation is None
    assert no_approve.comparison.outcome == ComparisonOutcome.INCONCLUSIVE

    # With explicit approval: Original -> Evaluate -> Diagnose -> Recommend -> Remediate -> Re-evaluate -> Compare
    workflow = run_before_after_comparison(
        model,
        test_ds,
        remediation_id="temperature_scaling",
        fitting_data=fit_data,
        approve=True,
        seed=42,
        acceptance_criteria={
            "required_improvements": ["ece"],
            "no_regression_metrics": ["accuracy"],
        },
    )
    assert workflow.remediation is not None and workflow.remediation.succeeded is True
    assert workflow.modified_evaluation is not None
    assert workflow.comparison.outcome == ComparisonOutcome.IMPROVEMENT_VERIFIED
    assert workflow.comparison.meets_acceptance_criteria is True
    assert workflow.comparison.fix_configuration["remediation_id"] == "temperature_scaling"
    assert workflow.comparison.reproducibility["seed"] == 42
    assert workflow.comparison.reproducibility["dataset_fingerprint"]

    # Original model untouched
    np.testing.assert_array_equal(model._logits, logits_before)

    # Save structured reproducible comparison report
    saved = workflow.comparison.save(tmp_path / "comparison_out")
    assert saved["json"].is_file()
    assert saved["markdown"].is_file()

    loaded_json = json.loads(saved["json"].read_text(encoding="utf-8"))
    assert loaded_json["outcome"] == "improvement_verified"
    assert "ece" in loaded_json["metric_deltas"]
    md_text = saved["markdown"].read_text(encoding="utf-8")
    assert "# TrustBench Before/After Comparison Report" in md_text
    assert "`ece`" in md_text

    # Also check verify_remediation directly preserves Phase 5 fields
    direct_ver = verify_remediation(
        model,
        workflow.remediation,
        test_ds,
        fitting_data=fit_data,
    )
    assert direct_ver.outcome == ComparisonOutcome.IMPROVEMENT_VERIFIED
    assert direct_ver.to_dict()["fix_configuration"]["remediation_id"] == "temperature_scaling"
