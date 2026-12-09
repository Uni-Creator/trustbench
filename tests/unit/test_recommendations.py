"""Unit tests for Phase 3: Recommendation Engine and Strategies."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from trustbench.diagnosis.issue import (
    DiagnosisReport,
    Issue,
    IssueCategory,
    IssueSeverity,
)
from trustbench.recommendations import (
    AutomationSupportLevel,
    ImplementationComplexity,
    Recommendation,
    RecommendationContext,
    RecommendationEngine,
    RecommendationPriority,
    RecommendationRegistry,
    RecommendationStrategy,
    StrategyRegistrationError,
)


def _issue(
    issue_id: str,
    name: str,
    category: IssueCategory,
    severity: IssueSeverity = IssueSeverity.HIGH,
    certainty: float = 0.85,
    triggering_rule: str = "test_rule",
    evidence: dict[str, Any] | None = None,
) -> Issue:
    return Issue(
        issue_id=issue_id,
        name=name,
        category=category,
        severity=severity,
        certainty=certainty,
        explanation=f"Detected {name}.",
        triggering_rule=triggering_rule,
        evidence=evidence or {},
        possible_causes=["Hypothesized cause (hypothesis)."],
    )


# 1. Data model & registry validation


def test_recommendation_validation_and_registry() -> None:
    rec = Recommendation(
        recommendation_id="rec_1",
        title="Test Recommendation",
        description="Apply calibrated scaling.",
        related_issue_ids=["issue_1"],
        priority="high",
        expected_benefit="Lowers ECE.",
        implementation_complexity="low",
        automation_level="fully_automated",
        suggested_action="Fit temperature.",
        rationale="Observed ECE=0.18.",
        strategy_id="strat_1",
        remediation_id="temperature_scaling",
        limitations=["Requires held-out split."],
    )
    assert rec.id == "rec_1"
    assert rec.priority == RecommendationPriority.HIGH
    assert rec.implementation_complexity == ImplementationComplexity.LOW
    assert rec.automation_level == AutomationSupportLevel.FULLY_AUTOMATED
    assert rec.is_automatically_actionable is True
    assert rec.requires_manual_intervention is False
    assert rec.to_dict()["remediation_id"] == "temperature_scaling"

    # Must link to at least one issue
    with pytest.raises(ValueError, match="related_issue_ids"):
        Recommendation(
            recommendation_id="rec_bad",
            title="Unlinked",
            description="No issue link.",
            related_issue_ids=[],
            priority=RecommendationPriority.LOW,
            expected_benefit="None",
            implementation_complexity=ImplementationComplexity.LOW,
            automation_level=AutomationSupportLevel.MANUAL,
            suggested_action="Do something.",
            rationale="None.",
            strategy_id="s1",
        )

    # Manual recommendations cannot claim an automated remediation_id
    with pytest.raises(ValueError, match="remediation_id"):
        Recommendation(
            recommendation_id="rec_bad_auto",
            title="Mismatch",
            description="Manual with remediation_id.",
            related_issue_ids=["i1"],
            priority=RecommendationPriority.LOW,
            expected_benefit="None",
            implementation_complexity=ImplementationComplexity.LOW,
            automation_level=AutomationSupportLevel.MANUAL,
            suggested_action="Manual step.",
            rationale="Evidence.",
            strategy_id="s1",
            remediation_id="temperature_scaling",
        )

    reg = RecommendationRegistry()
    from trustbench.recommendations.strategies import CalibrationRecommendationStrategy

    strat = CalibrationRecommendationStrategy()
    reg.register(strat)
    assert reg.is_registered("calibration_strategy")
    with pytest.raises(StrategyRegistrationError, match="already registered"):
        reg.register(CalibrationRecommendationStrategy())
    reg.register(CalibrationRecommendationStrategy(), overwrite=True)
    assert reg.unregister("calibration_strategy") is True


# 2. Calibration family & unavailable data gating


def test_calibration_recommendations_and_data_gating() -> None:
    report = DiagnosisReport(
        issues=[
            _issue(
                "cal_ece",
                "Poor Probability Calibration",
                IssueCategory.CALIBRATION,
                severity=IssueSeverity.HIGH,
                evidence={"ece": 0.19, "sample_count": 500, "triggered_metric": "ece"},
            ),
            _issue(
                "cal_nll",
                "High Negative Log-Likelihood",
                IssueCategory.CALIBRATION,
                severity=IssueSeverity.MEDIUM,
                evidence={"observed_value": 1.10, "sample_count": 500, "triggered_metric": "nll"},
            ),
        ]
    )
    engine = RecommendationEngine()

    # Without calibration split: MUST NOT recommend temperature scaling; must emit data collection (manual)
    no_split_rec = engine.recommend(report, context=None)
    assert no_split_rec.get_by_id("temperature_scaling") is None
    cal_collect = no_split_rec.get_by_id("calibration_data_collection")
    assert cal_collect is not None
    assert cal_collect.requires_manual_intervention is True
    assert set(cal_collect.related_issue_ids) == {"cal_ece", "cal_nll"}
    assert any("temperature_scaling" in w for w in no_split_rec.warnings)

    # With calibration split BUT no logits: MUST STILL withhold temperature scaling
    no_logits_ctx = RecommendationContext(has_calibration_split=True, has_logits=False)
    no_logits_rec = engine.recommend(report, context=no_logits_ctx)
    assert no_logits_rec.get_by_id("temperature_scaling") is None

    # With calibration split AND logits: temperature scaling is emitted as fully_automated
    ready_ctx = RecommendationContext(has_calibration_split=True, has_logits=True)
    ready_rec = engine.recommend(report, context=ready_ctx)
    ts_rec = ready_rec.get_by_id("temperature_scaling")
    assert ts_rec is not None
    assert ts_rec.is_automatically_actionable is True
    assert ts_rec.remediation_id == "temperature_scaling"
    assert set(ts_rec.related_issue_ids) == {"cal_ece", "cal_nll"}
    assert len(ts_rec.supporting_evidence) == 2
    assert len(ts_rec.limitations) >= 1


# 3. Class imbalance family & no naive class weighting on recall disparity alone


def test_imbalance_recommendations_do_not_trigger_weighting_from_recall_alone() -> None:
    engine = RecommendationEngine()

    # Case A: ONLY Per-Class Recall Disparity (no Class Frequency Imbalance issue)
    recall_only_report = DiagnosisReport(
        issues=[
            _issue(
                "imb_recall",
                "Per-Class Recall Disparity",
                IssueCategory.CLASS_IMBALANCE,
                evidence={
                    "observed_recall_disparity": 0.45,
                    "min_recall_class": "cat",
                    "cooccurs_with_minority_support": False,
                },
            )
        ]
    )
    rec_recall_only = engine.recommend(recall_only_report)
    assert rec_recall_only.get_by_id("per_class_error_analysis") is not None
    assert rec_recall_only.get_by_id("class_weighting") is None
    assert rec_recall_only.get_by_id("resampling_strategy") is None
    assert any("class_weighting" in w for w in rec_recall_only.warnings)

    # Case B: Confirmed Class Frequency Imbalance + low support + recall disparity
    skewed_report = DiagnosisReport(
        issues=[
            _issue(
                "imb_freq",
                "Class Frequency Imbalance",
                IssueCategory.CLASS_IMBALANCE,
                severity=IssueSeverity.HIGH,
                evidence={
                    "imbalance_ratio": 12.0,
                    "low_support_classes": ["rare"],
                    "zero_support_classes": [],
                },
            ),
            _issue(
                "imb_recall",
                "Per-Class Recall Disparity",
                IssueCategory.CLASS_IMBALANCE,
                severity=IssueSeverity.HIGH,
                evidence={
                    "observed_recall_disparity": 0.55,
                    "min_recall_class": "rare",
                    "cooccurs_with_minority_support": True,
                },
            ),
        ]
    )
    rec_skewed = engine.recommend(skewed_report)
    for expected_id in (
        "per_class_error_analysis",
        "targeted_data_collection",
        "class_weighting",
        "resampling_strategy",
    ):
        item = rec_skewed.get_by_id(expected_id)
        assert item is not None
        assert item.requires_manual_intervention is True


# 4. Overfitting & Robustness families (manual vs partially automated)


def test_overfitting_and_robustness_recommendations() -> None:
    engine = RecommendationEngine()

    report = DiagnosisReport(
        issues=[
            _issue(
                "ov_gap",
                "Train-Validation Generalization Gap",
                IssueCategory.OVERFITTING,
                severity=IssueSeverity.HIGH,
                evidence={"accuracy_gap": 0.18},
            ),
            _issue(
                "ov_deg",
                "Validation Degradation During Training",
                IssueCategory.OVERFITTING,
                severity=IssueSeverity.MEDIUM,
                evidence={"val_accuracy_degradation": 0.05},
            ),
            _issue(
                "rob_drop",
                "Severe Vulnerability to Specific Corruption",
                IssueCategory.ROBUSTNESS,
                severity=IssueSeverity.CRITICAL,
                evidence={
                    "worst_corruption": "gaussian_noise",
                    "mean_accuracy_drop": 0.35,
                    "damaging_corruptions": [{"corruption": "gaussian_noise", "accuracy_drop": 0.45}],
                },
            ),
        ]
    )

    rec_report = engine.recommend(report)

    # Overfitting recommendations must be manual and aggregate both overfitting issues
    for ov_id in (
        "regularization_tuning",
        "early_stopping",
        "training_data_augmentation",
        "model_complexity_review",
    ):
        item = rec_report.get_by_id(ov_id)
        assert item is not None
        assert item.requires_manual_intervention is True
        assert set(item.related_issue_ids) == {"ov_gap", "ov_deg"}

    # Robustness recommendations reference damaging corruption in rationale/description
    aug = rec_report.get_by_id("targeted_data_augmentation")
    assert aug is not None
    assert "gaussian_noise" in aug.rationale
    assert aug.requires_manual_intervention is True

    sweep = rec_report.get_by_id("corruption_specific_evaluation")
    assert sweep is not None
    assert sweep.automation_level == AutomationSupportLevel.PARTIALLY_AUTOMATED

    dq = rec_report.get_by_id("data_quality_investigation")
    assert dq is not None
    assert dq.requires_manual_intervention is True


# 5. Decision threshold family & test-leakage safeguard


def test_decision_threshold_recommendations_guard_against_test_data_tuning() -> None:
    engine = RecommendationEngine()
    thresh_report = DiagnosisReport(
        issues=[
            _issue(
                "thr_sub",
                "Suboptimal Decision Threshold",
                IssueCategory.DECISION_THRESHOLD,
                severity=IssueSeverity.MEDIUM,
                evidence={"f1_gain": 0.14, "precision_recall_gap": 0.30},
            )
        ]
    )

    # Test-only context or missing context -> withhold automated threshold_tuning
    test_only = engine.recommend(
        thresh_report,
        context=RecommendationContext(has_validation_split=False, evaluated_split="test"),
    )
    assert test_only.get_by_id("threshold_tuning") is None
    assert test_only.get_by_id("precision_recall_tradeoff_analysis") is not None
    assert any("never test data" in w.lower() for w in test_only.warnings)

    # Validation split available -> automated threshold_tuning permitted
    val_ready = engine.recommend(
        thresh_report,
        context=RecommendationContext(has_validation_split=True, has_probabilities=True),
    )
    tune_rec = val_ready.get_by_id("threshold_tuning")
    assert tune_rec is not None
    assert tune_rec.is_automatically_actionable is True
    assert tune_rec.remediation_id == "threshold_optimization"


# 6. Duplicate suppression, multiple issues merging & contradiction resolution


class _DuplicateAndContradictoryStrategyA(RecommendationStrategy):
    strategy_id = "custom_a"
    name = "Custom A"
    target_categories = (IssueCategory.CALIBRATION,)

    def generate(self, issues, *, report, context=None, config=None):
        del report, context, config
        return [
            Recommendation(
                recommendation_id="shared_action",
                title="Shared Action",
                description="Action from A.",
                related_issue_ids=[issues[0].issue_id],
                priority=RecommendationPriority.LOW,
                expected_benefit="Improves A.",
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action="Do shared action.",
                rationale="Evidence A.",
                supporting_evidence=[{"from": "A"}],
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="action_high",
                title="High Priority Action",
                description="Prefers X.",
                related_issue_ids=[issues[0].issue_id],
                priority=RecommendationPriority.HIGH,
                expected_benefit="Benefit X.",
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action="Apply X.",
                rationale="Evidence X.",
                strategy_id=self.strategy_id,
                contradicts=["action_conflicting_low"],
            ),
        ]


class _DuplicateAndContradictoryStrategyB(RecommendationStrategy):
    strategy_id = "custom_b"
    name = "Custom B"
    target_categories = (IssueCategory.ROBUSTNESS,)

    def generate(self, issues, *, report, context=None, config=None):
        del report, context, config
        return [
            Recommendation(
                recommendation_id="shared_action",
                title="Shared Action",
                description="Action from B.",
                related_issue_ids=[issues[0].issue_id],
                priority=RecommendationPriority.HIGH,
                expected_benefit="Improves B.",
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action="Do shared action.",
                rationale="Evidence B.",
                supporting_evidence=[{"from": "B"}],
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="action_conflicting_low",
                title="Conflicting Low Action",
                description="Prefers not-X.",
                related_issue_ids=[issues[0].issue_id],
                priority=RecommendationPriority.LOW,
                expected_benefit="Benefit not-X.",
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action="Apply not-X.",
                rationale="Evidence not-X.",
                strategy_id=self.strategy_id,
            ),
        ]


def test_duplicate_merging_and_contradiction_resolution() -> None:
    reg = RecommendationRegistry()
    reg.register(_DuplicateAndContradictoryStrategyA())
    reg.register(_DuplicateAndContradictoryStrategyB())

    report = DiagnosisReport(
        issues=[
            _issue("i_cal", "Cal Issue", IssueCategory.CALIBRATION),
            _issue("i_rob", "Rob Issue", IssueCategory.ROBUSTNESS),
        ]
    )

    rec_report = RecommendationEngine(registry=reg).recommend(report)
    shared = rec_report.get_by_id("shared_action")
    assert shared is not None
    # Merged both issues, elevated priority to HIGH, preserved both evidence items
    assert set(shared.related_issue_ids) == {"i_cal", "i_rob"}
    assert shared.priority == RecommendationPriority.HIGH
    assert len(shared.supporting_evidence) == 2
    assert rec_report.metadata["merged_duplicates"] == 1

    # Contradictory lower-priority recommendation suppressed
    assert rec_report.get_by_id("action_high") is not None
    assert rec_report.get_by_id("action_conflicting_low") is None
    assert len(rec_report.suppressed_contradictions) == 1
    assert rec_report.suppressed_contradictions[0]["suppressed_id"] == "action_conflicting_low"


# 7. Deterministic ordering, priority overrides, no mutation, invalid configs, missing issues


def test_deterministic_ordering_priority_overrides_and_immutability() -> None:
    report = DiagnosisReport(
        issues=[
            _issue("i1", "Poor Probability Calibration", IssueCategory.CALIBRATION, IssueSeverity.HIGH, evidence={"ece": 0.15}),
            _issue("i2", "Train-Validation Generalization Gap", IssueCategory.OVERFITTING, IssueSeverity.LOW, evidence={"accuracy_gap": 0.09}),
        ]
    )
    snapshot = copy.deepcopy(report)
    ctx = RecommendationContext(has_calibration_split=True, has_logits=True)

    engine = RecommendationEngine(
        priority_overrides={"model_complexity_review": RecommendationPriority.CRITICAL}
    )
    r1 = engine.recommend(report, context=ctx)
    r2 = engine.recommend(report, context=ctx)

    # Deterministic order & exact match across invocations
    assert [r.recommendation_id for r in r1.recommendations] == [
        r.recommendation_id for r in r2.recommendations
    ]
    # Priority override elevates model_complexity_review to top rank
    assert r1.recommendations[0].recommendation_id == "model_complexity_review"
    assert r1.recommendations[0].priority == RecommendationPriority.CRITICAL

    # Original DiagnosisReport must remain completely unmutated
    assert report.to_dict() == snapshot.to_dict()


def test_missing_evidence_and_invalid_configurations() -> None:
    engine = RecommendationEngine()

    # Empty DiagnosisReport -> no recommendations, clean warning
    empty_rec = engine.recommend(DiagnosisReport(issues=[]))
    assert empty_rec.has_recommendations is False
    assert any("no issues" in w.lower() for w in empty_rec.warnings)

    # Invalid priority override raises ValueError
    with pytest.raises(ValueError):
        RecommendationEngine(priority_overrides={"temperature_scaling": "urgent"})

    with pytest.raises(TypeError):
        RecommendationEngine(strategy_configs={"calibration_strategy": "bad"})  # type: ignore[dict-item]

    # Invalid strategy config inside generate() is isolated cleanly into warnings/skipped_strategies
    report = DiagnosisReport(
        issues=[_issue("i1", "Poor Probability Calibration", IssueCategory.CALIBRATION)]
    )
    bad_cfg_rec = engine.recommend(
        report,
        strategy_configs={"calibration_strategy": {"min_calibration_samples": -5}},
        disabled_strategies=["nonexistent_strategy"],
    )
    assert "calibration_strategy" in bad_cfg_rec.skipped_strategies
    assert any("calibration_strategy" in w for w in bad_cfg_rec.warnings)
    assert any("nonexistent_strategy" in w for w in bad_cfg_rec.warnings)
