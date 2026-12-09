"""Unit tests for Phase 2: Initial Diagnostic Rule Families."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trustbench.core.results import EvaluationResult
from trustbench.diagnosis import (
    CalibrationDiagnosisRule,
    ClassImbalanceDiagnosisRule,
    DecisionThresholdDiagnosisRule,
    DiagnosisEngine,
    DiagnosticContext,
    IssueCategory,
    IssueSeverity,
    OverfittingDiagnosisRule,
    RobustnessDiagnosisRule,
    RuleRegistry,
)


def _make_result(
    *,
    n_samples: int = 200,
    num_classes: int = 2,
    metrics: dict[str, Any] | None = None,
    probabilities: np.ndarray | None = None,
    predictions: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> EvaluationResult:
    if labels is None:
        labels = np.array([i % num_classes for i in range(n_samples)], dtype=int)
    if predictions is None:
        predictions = labels.copy()
    if probabilities is None and n_samples > 0:
        probabilities = np.full((n_samples, num_classes), 0.1 / max(1, num_classes - 1))
        probabilities[np.arange(n_samples), predictions] = 0.9
    return EvaluationResult(
        metrics=metrics if metrics is not None else {},
        predictions=predictions,
        labels=labels,
        sample_ids=np.arange(len(labels)),
        probabilities=probabilities,
    )


def _run_single_rule(
    rule: Any,
    result: EvaluationResult,
    *,
    context: DiagnosticContext | None = None,
    rule_config: dict[str, Any] | None = None,
):
    reg = RuleRegistry()
    reg.register(rule)
    cfgs = {rule.rule_id: rule_config} if rule_config else None
    return DiagnosisEngine(registry=reg).diagnose(result, context=context, rule_configs=cfgs)


# 1. Calibration Diagnosis


def test_calibration_rule_positive_negative_boundary_and_missing() -> None:
    rule = CalibrationDiagnosisRule()

    # Positive case: high ECE, overconfident bins, elevated Brier and NLL (binary uniform Brier=0.5, NLL=0.693)
    pos_res = _make_result(
        n_samples=300,
        num_classes=2,
        metrics={
            "calibration": {
                "ece": 0.24,
                "adaptive_ece": 0.23,
                "mce": 0.40,
                "brier_score": 0.45,
                "nll": 0.85,
                "reliability_diagram": {
                    "bin_confidences": [0.85, 0.95],
                    "bin_accuracies": [0.60, 0.70],
                    "bin_counts": [150, 150],
                },
            }
        },
    )
    pos_report = _run_single_rule(rule, pos_res)
    assert pos_report.executed_rules == ["calibration_diagnosis"]
    assert pos_report.issue_count == 3
    ece_issue = next(i for i in pos_report.issues if i.name == "Poor Probability Calibration")
    assert ece_issue.severity == IssueSeverity.CRITICAL
    assert ece_issue.evidence["bias_direction"] == "overconfident"
    assert ece_issue.evidence["observed_value"] == pytest.approx(0.24)
    assert ece_issue.evidence["threshold"] == pytest.approx(0.05)
    assert ece_issue.related_recommendations == []  # No recommendations mixed in Phase 2

    # Negative case: well-calibrated binary model
    neg_res = _make_result(
        n_samples=300,
        num_classes=2,
        metrics={
            "calibration": {
                "ece": 0.02,
                "adaptive_ece": 0.02,
                "brier_score": 0.12,
                "nll": 0.25,
            }
        },
    )
    neg_report = _run_single_rule(rule, neg_res)
    assert neg_report.executed_rules == ["calibration_diagnosis"]
    assert neg_report.has_issues is False

    # Boundary case: ECE exactly at threshold (0.05) should NOT trigger; 0.0501 should trigger
    at_boundary = _make_result(
        n_samples=300,
        num_classes=2,
        metrics={"calibration": {"ece": 0.05, "brier_score": 0.10, "nll": 0.20}},
    )
    assert _run_single_rule(rule, at_boundary).has_issues is False

    just_above = _make_result(
        n_samples=300,
        num_classes=2,
        metrics={"calibration": {"ece": 0.0501, "brier_score": 0.10, "nll": 0.20}},
    )
    above_report = _run_single_rule(rule, just_above)
    assert above_report.issue_count == 1
    assert above_report.issues[0].severity == IssueSeverity.MEDIUM

    # Dataset-aware baseline check: NLL=1.20 is bad for 2 classes (ln(2)=0.693) but fine for 10 classes (ln(10)=2.302)
    ten_cls_res = _make_result(
        n_samples=300,
        num_classes=10,
        metrics={"calibration": {"ece": 0.03, "brier_score": 0.30, "nll": 1.20}},
    )
    assert _run_single_rule(rule, ten_cls_res).has_issues is False

    # Small sample size yields lower certainty than large sample size for identical ECE
    small_res = _make_result(n_samples=15, metrics={"calibration": {"ece": 0.15}})
    large_res = _make_result(n_samples=1000, metrics={"calibration": {"ece": 0.15}})
    small_cert = _run_single_rule(rule, small_res).issues[0].certainty
    large_cert = _run_single_rule(rule, large_res).issues[0].certainty
    assert small_cert < large_cert

    # Missing metrics / skipped case
    missing_res = _make_result(metrics={})
    missing_report = _run_single_rule(rule, missing_res)
    assert missing_report.executed_rules == []
    assert "calibration_diagnosis" in missing_report.skipped_rules

    nan_res = _make_result(metrics={"calibration": {"ece": float("nan")}})
    nan_report = _run_single_rule(rule, nan_res)
    assert nan_report.executed_rules == []
    assert "calibration_diagnosis" in nan_report.skipped_rules


# 2. Class Imbalance Diagnosis


def test_class_imbalance_rule_positive_negative_boundary_and_missing() -> None:
    rule = ClassImbalanceDiagnosisRule()

    # Positive case: skewed support + low minority recall; must NOT assert imbalance is proven root cause
    pos_res = _make_result(
        metrics={
            "classification": {
                "accuracy": 0.88,
                "per_class": {
                    "majority": {"precision": 0.89, "recall": 0.96, "f1": 0.92, "support": 180},
                    "minority": {"precision": 0.70, "recall": 0.30, "f1": 0.42, "support": 20},
                },
            }
        }
    )
    pos_report = _run_single_rule(rule, pos_res)
    assert pos_report.executed_rules == ["class_imbalance_diagnosis"]
    assert pos_report.issue_count == 2
    recall_issue = next(i for i in pos_report.issues if i.name == "Per-Class Recall Disparity")
    assert recall_issue.evidence["observed_recall_disparity"] == pytest.approx(0.66)
    assert recall_issue.evidence["cooccurs_with_minority_support"] is True
    assert "not proof of a single root cause" in recall_issue.explanation.lower() or "rather than proof" in recall_issue.explanation.lower()
    assert any("hypothesis" in c.lower() for c in recall_issue.possible_causes)
    assert all(i.related_recommendations == [] for i in pos_report.issues)

    # Balanced counts but majority/equal class has poor recall -> recall disparity WITHOUT frequency imbalance
    balanced_skewed_recall = _make_result(
        metrics={
            "classification": {
                "per_class": {
                    "class_0": {"precision": 0.90, "recall": 0.92, "f1": 0.91, "support": 100},
                    "class_1": {"precision": 0.65, "recall": 0.45, "f1": 0.53, "support": 100},
                }
            }
        }
    )
    bal_report = _run_single_rule(rule, balanced_skewed_recall)
    assert bal_report.issue_count == 1
    assert bal_report.issues[0].name == "Per-Class Recall Disparity"
    assert bal_report.issues[0].evidence["cooccurs_with_minority_support"] is False

    # Negative case: balanced classes with balanced recall
    neg_res = _make_result(
        metrics={
            "classification": {
                "per_class": {
                    "class_0": {"precision": 0.88, "recall": 0.85, "f1": 0.86, "support": 100},
                    "class_1": {"precision": 0.86, "recall": 0.89, "f1": 0.87, "support": 100},
                }
            }
        }
    )
    assert _run_single_rule(rule, neg_res).has_issues is False

    # Boundary case: exact ratio == 3.0 and disparity == 0.25 -> should NOT trigger
    boundary_res = _make_result(
        metrics={
            "classification": {
                "per_class": {
                    "class_0": {"precision": 0.90, "recall": 0.90, "f1": 0.90, "support": 90},
                    "class_1": {"precision": 0.70, "recall": 0.65, "f1": 0.67, "support": 30},
                }
            }
        }
    )
    assert _run_single_rule(rule, boundary_res).has_issues is False

    # Missing-data case: missing per_class or only 1 class
    single_cls_res = _make_result(
        metrics={"classification": {"per_class": {"only_cls": {"recall": 0.9, "support": 50}}}}
    )
    skip_report = _run_single_rule(rule, single_cls_res)
    assert skip_report.executed_rules == []
    assert "class_imbalance_diagnosis" in skip_report.skipped_rules


# 3. Overfitting Diagnosis


def test_overfitting_rule_positive_negative_boundary_and_missing() -> None:
    rule = OverfittingDiagnosisRule()
    eval_res = _make_result(n_samples=200, metrics={"classification": {"accuracy": 0.72}})

    # Positive case A: train vs validation gap + training history divergence
    train_res = _make_result(n_samples=500, metrics={"classification": {"accuracy": 0.98}, "calibration": {"nll": 0.08}})
    val_res = _make_result(n_samples=200, metrics={"classification": {"accuracy": 0.74}, "calibration": {"nll": 0.95}})
    pos_ctx = DiagnosticContext(
        train_result=train_res,
        validation_result=val_res,
        training_history={
            "train_accuracy": [0.70, 0.85, 0.94, 0.98],
            "val_accuracy": [0.68, 0.80, 0.76, 0.74],
            "train_loss": [0.80, 0.45, 0.20, 0.08],
            "val_loss": [0.82, 0.55, 0.78, 0.95],
        },
    )
    pos_report = _run_single_rule(rule, eval_res, context=pos_ctx)
    assert pos_report.executed_rules == ["overfitting_diagnosis"]
    assert pos_report.issue_count == 2
    names = {i.name for i in pos_report.issues}
    assert names == {"Train-Validation Generalization Gap", "Validation Degradation During Training"}
    gap_issue = next(i for i in pos_report.issues if i.name == "Train-Validation Generalization Gap")
    assert gap_issue.evidence["accuracy_gap"] == pytest.approx(0.24)
    assert gap_issue.related_recommendations == []

    # Negative case: tight generalization, monotonic validation improvement
    neg_ctx = DiagnosticContext(
        train_result={"accuracy": 0.90, "nll": 0.25},
        validation_result={"accuracy": 0.88, "nll": 0.30},
        training_history={
            "train_accuracy": [0.75, 0.84, 0.90],
            "val_accuracy": [0.74, 0.83, 0.88],
        },
    )
    neg_report = _run_single_rule(rule, eval_res, context=neg_ctx)
    assert neg_report.executed_rules == ["overfitting_diagnosis"]
    assert neg_report.has_issues is False

    # Boundary case: exact accuracy gap == 0.08 (default accuracy_gap_medium) should NOT trigger
    boundary_ctx = DiagnosticContext(
        train_result={"accuracy": 0.88},
        validation_result={"accuracy": 0.80},
    )
    assert _run_single_rule(rule, eval_res, context=boundary_ctx).has_issues is False

    just_over_ctx = DiagnosticContext(
        train_result={"accuracy": 0.881},
        validation_result={"accuracy": 0.80},
    )
    assert _run_single_rule(rule, eval_res, context=just_over_ctx).issue_count == 1

    # Missing-data case: no context OR context without train/val data -> skipped, never fabricated
    assert "overfitting_diagnosis" in _run_single_rule(rule, eval_res, context=None).skipped_rules
    empty_ctx = DiagnosticContext(class_distribution={0: 100, 1: 100})
    assert "overfitting_diagnosis" in _run_single_rule(rule, eval_res, context=empty_ctx).skipped_rules


# 4. Robustness Diagnosis


def test_robustness_rule_positive_negative_boundary_and_missing() -> None:
    rule = RobustnessDiagnosisRule()
    eval_res = _make_result(n_samples=500)

    # Positive case: full RobustnessEvaluator-style payload
    pos_ctx = DiagnosticContext(
        robustness_results={
            "aggregation": {
                "mean_corruption_accuracy": 0.62,
                "mean_accuracy_drop": 0.30,
                "relative_accuracy_drop": 0.326,
                "mean_calibration_degradation": 0.22,
                "corruption_wise": {
                    "gaussian_noise": {"mean_accuracy": 0.45, "accuracy_drop": 0.47, "delta_ece": 0.35},
                    "brightness": {"mean_accuracy": 0.88, "accuracy_drop": 0.04, "delta_ece": 0.01},
                },
                "worst_case_condition": {"corruption": "gaussian_noise", "severity": 3, "accuracy": 0.18},
            }
        }
    )
    pos_report = _run_single_rule(rule, eval_res, context=pos_ctx)
    assert pos_report.executed_rules == ["robustness_diagnosis"]
    assert pos_report.issue_count == 3
    corr_issue = next(i for i in pos_report.issues if i.name == "Severe Vulnerability to Specific Corruption")
    assert corr_issue.severity == IssueSeverity.CRITICAL
    assert corr_issue.evidence["worst_corruption"] == "gaussian_noise"
    assert all(i.related_recommendations == [] for i in pos_report.issues)

    # Negative case: robust across corruptions
    neg_ctx = DiagnosticContext(
        robustness_results={
            "mean_accuracy_drop": 0.03,
            "relative_accuracy_drop": 0.032,
            "mean_calibration_degradation": 0.01,
            "corruption_wise": {
                "brightness": {"mean_accuracy": 0.90, "accuracy_drop": 0.02},
            },
        }
    )
    neg_report = _run_single_rule(rule, eval_res, context=neg_ctx)
    assert neg_report.executed_rules == ["robustness_diagnosis"]
    assert neg_report.has_issues is False

    # Boundary case: exact mean_accuracy_drop == 0.10 should NOT trigger
    boundary_ctx = DiagnosticContext(
        robustness_results={
            "mean_accuracy_drop": 0.10,
            "relative_accuracy_drop": 0.15,
            "mean_calibration_degradation": 0.08,
        }
    )
    assert _run_single_rule(rule, eval_res, context=boundary_ctx).has_issues is False

    # Missing-data case: no robustness results -> skipped
    missing_report = _run_single_rule(rule, eval_res, context=None)
    assert missing_report.executed_rules == []
    assert "robustness_diagnosis" in missing_report.skipped_rules


# 5. Decision Threshold Diagnosis


def test_decision_threshold_rule_positive_negative_boundary_and_missing() -> None:
    rule = DecisionThresholdDiagnosisRule()

    # Positive case: probabilities are calibrated/informative around 0.25, NOT 0.5!
    # Predictions made at default 0.5 miss positives (high FN, low recall), while tau ~ 0.25 gives near-perfect F1.
    labels = np.array([0] * 100 + [1] * 100, dtype=int)
    pos_scores = np.concatenate(
        [np.full(100, 0.10), np.full(80, 0.35), np.full(20, 0.70)]
    )
    probs = np.column_stack([1.0 - pos_scores, pos_scores])
    preds = (pos_scores >= 0.5).astype(int)  # only 20 TP, 80 FN!

    pos_res = _make_result(
        n_samples=200,
        num_classes=2,
        labels=labels,
        predictions=preds,
        probabilities=probs,
        metrics={"classification": {"accuracy": 0.60}},
    )
    pos_report = _run_single_rule(rule, pos_res)
    assert pos_report.executed_rules == ["decision_threshold_diagnosis"]
    assert pos_report.issue_count == 2
    thresh_issue = next(i for i in pos_report.issues if i.name == "Suboptimal Decision Threshold")
    assert thresh_issue.evidence["best_candidate_f1"] > thresh_issue.evidence["current_f1"] + 0.30
    assert thresh_issue.evidence["best_f1_candidate_threshold"] < 0.35
    asym_issue = next(i for i in pos_report.issues if i.name == "Precision-Recall Trade-off Imbalance")
    assert asym_issue.evidence["dominant_error_mode"] == "excess_false_negatives"
    assert all(i.related_recommendations == [] for i in pos_report.issues)

    # Negative case: optimal threshold already ~0.5 with clean separation and balanced errors
    clean_scores = np.concatenate([np.full(98, 0.10), np.full(2, 0.60), np.full(2, 0.40), np.full(98, 0.90)])
    clean_probs = np.column_stack([1.0 - clean_scores, clean_scores])
    clean_preds = (clean_scores >= 0.5).astype(int)
    neg_res = _make_result(
        n_samples=200,
        num_classes=2,
        labels=labels,
        predictions=clean_preds,
        probabilities=clean_probs,
        metrics={"classification": {"accuracy": 0.98}},
    )
    neg_report = _run_single_rule(rule, neg_res)
    assert neg_report.executed_rules == ["decision_threshold_diagnosis"]
    assert neg_report.has_issues is False

    # Boundary check: high accuracy (error_rate=0.04 <= min_error_rate_for_asymmetry=0.05) with asymmetric small counts (FP=0, FN=4)
    # should NOT trigger FP/FN asymmetry spam
    low_err_scores = np.concatenate([np.full(100, 0.10), np.full(8, 0.495), np.full(92, 0.90)])
    low_err_probs = np.column_stack([1.0 - low_err_scores, low_err_scores])
    low_err_preds = (low_err_scores >= 0.5).astype(int)
    boundary_res = _make_result(
        n_samples=200,
        num_classes=2,
        labels=labels,
        predictions=low_err_preds,
        probabilities=low_err_probs,
        metrics={"classification": {"accuracy": 0.96}},
    )
    assert _run_single_rule(rule, boundary_res).has_issues is False

    # Missing-data & unsupported cases: no probabilities, or multiclass (num_classes=3)
    no_prob_res = _make_result(n_samples=100, num_classes=2, probabilities=None, metrics={"classification": {"accuracy": 0.8}})
    no_prob_res.probabilities = None
    assert "decision_threshold_diagnosis" in _run_single_rule(rule, no_prob_res).skipped_rules

    multiclass_res = _make_result(n_samples=90, num_classes=3, metrics={"classification": {"accuracy": 0.8}})
    multiclass_report = _run_single_rule(rule, multiclass_res)
    assert "decision_threshold_diagnosis" in multiclass_report.skipped_rules
    assert "binary" in multiclass_report.skipped_rules["decision_threshold_diagnosis"]


# Default registry & threshold validation


def test_default_engine_executes_builtin_rules_cleanly() -> None:
    engine = DiagnosisEngine()
    registered = set(engine.registry.list_rules().keys())
    assert {
        "calibration_diagnosis",
        "class_imbalance_diagnosis",
        "overfitting_diagnosis",
        "robustness_diagnosis",
        "decision_threshold_diagnosis",
    }.issubset(registered)

    res = _make_result(
        n_samples=100,
        num_classes=2,
        metrics={
            "classification": {
                "accuracy": 0.85,
                "per_class": {
                    "0": {"precision": 0.85, "recall": 0.85, "f1": 0.85, "support": 50},
                    "1": {"precision": 0.85, "recall": 0.85, "f1": 0.85, "support": 50},
                },
            },
            "calibration": {"ece": 0.14, "brier_score": 0.18, "nll": 0.30},
        },
    )
    report = engine.diagnose(res)
    assert "calibration_diagnosis" in report.executed_rules
    assert "class_imbalance_diagnosis" in report.executed_rules
    # Overfitting & robustness lack context -> skipped cleanly without crashing
    assert "overfitting_diagnosis" in report.skipped_rules
    assert "robustness_diagnosis" in report.skipped_rules
    assert report.get_issues(category=IssueCategory.CALIBRATION)


def test_invalid_threshold_config_fails_cleanly_in_engine() -> None:
    reg = RuleRegistry()
    reg.register(CalibrationDiagnosisRule())
    res = _make_result(metrics={"calibration": {"ece": 0.1}})
    report = DiagnosisEngine(registry=reg).diagnose(
        res, rule_configs={"calibration_diagnosis": {"ece_medium_threshold": -0.5}}
    )
    assert "calibration_diagnosis" in report.skipped_rules
    assert any("calibration_diagnosis" in w for w in report.warnings)
