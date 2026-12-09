"""Unit tests for Phase 1: TrustBench Diagnosis Foundation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trustbench import GenericModelAdapter, InMemoryDatasetAdapter, evaluate
from trustbench.core.results import EvaluationResult
from trustbench.diagnosis import (
    CertaintyLevel,
    DiagnosisEngine,
    DiagnosisReport,
    DiagnosticContext,
    DiagnosticRule,
    Issue,
    IssueCategory,
    IssueSeverity,
    RuleRegistrationError,
    RuleRegistry,
)


def _make_eval_result(
    *,
    with_calibration: bool = True,
    with_classification: bool = True,
    n_samples: int = 20,
) -> EvaluationResult:
    metrics: dict[str, Any] = {}
    if with_classification:
        metrics["classification"] = {
            "accuracy": 0.85,
            "balanced_accuracy": 0.84,
            "macro_f1": 0.83,
            "per_class": {
                "0": {"precision": 0.85, "recall": 0.85, "f1": 0.85, "support": 10},
                "1": {"precision": 0.85, "recall": 0.85, "f1": 0.85, "support": 10},
            },
        }
    if with_calibration:
        metrics["calibration"] = {
            "ece": 0.12,
            "adaptive_ece": 0.11,
            "brier_score": 0.18,
            "nll": 0.45,
        }
    metrics["summary"] = {
        "accuracy": metrics.get("classification", {}).get("accuracy"),
        "ece": metrics.get("calibration", {}).get("ece"),
        "total_samples": n_samples,
    }

    preds = np.zeros(n_samples, dtype=int)
    labels = np.zeros(n_samples, dtype=int)
    sample_ids = np.arange(n_samples)
    return EvaluationResult(
        metrics=metrics,
        predictions=preds,
        labels=labels,
        sample_ids=sample_ids,
        probabilities=np.tile([0.8, 0.2], (n_samples, 1)) if n_samples > 0 else None,
        capabilities={"predict": True, "predict_proba": True, "predict_logits": False},
    )


class _SampleRule(DiagnosticRule):
    rule_id = "sample_rule"
    name = "Sample Diagnostic Rule"
    category = IssueCategory.CALIBRATION
    description = "Emits a configurable synthetic issue for testing."
    required_metrics = ("calibration",)

    @property
    def default_config(self) -> dict[str, Any]:
        return {"ece_threshold": 0.10, "severity": IssueSeverity.HIGH, "certainty": 0.9}

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        cfg = self.merge_config(config)
        ece = float(result.metrics["calibration"]["ece"])
        if ece <= cfg["ece_threshold"]:
            return []
        return [
            self.build_issue(
                name="Elevated ECE",
                severity=cfg["severity"],
                certainty=cfg["certainty"],
                explanation=f"ECE ({ece:.3f}) exceeded threshold ({cfg['ece_threshold']:.3f}).",
                evidence={"observed_ece": ece, "threshold": cfg["ece_threshold"]},
                possible_causes=["Model logits may be uncalibrated (hypothesis)."],
                related_recommendations=["temperature_scaling"],
                metadata={"has_context": context is not None},
            )
        ]


# 1. Issue construction and validation


def test_issue_construction_and_validation() -> None:
    issue = Issue(
        issue_id="cal_001",
        name="High Calibration Error",
        category="calibration",
        severity="high",
        certainty=0.87,
        explanation="Observed ECE exceeds reference threshold.",
        triggering_rule="calibration_rule",
        evidence={"observed_ece": 0.19, "threshold": 0.05},
        possible_causes=["Softmax logits are overconfident under shift."],
        related_recommendations=["temperature_scaling"],
        metadata={"split": "test"},
    )

    assert issue.id == "cal_001"
    assert issue.category == IssueCategory.CALIBRATION
    assert issue.severity == IssueSeverity.HIGH
    assert issue.certainty == pytest.approx(0.87)
    assert issue.certainty_level == CertaintyLevel.HIGH
    assert issue.hypothesized_causes == ["Softmax logits are overconfident under shift."]
    assert issue.related_recommendations == ["temperature_scaling"]

    serialized = issue.to_dict()
    assert serialized["issue_id"] == "cal_001"
    assert serialized["category"] == "calibration"
    assert serialized["severity"] == "high"
    assert serialized["certainty_level"] == "high"
    assert serialized["evidence"]["observed_ece"] == 0.19


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"issue_id": "   "}, ValueError),
        ({"name": ""}, ValueError),
        ({"explanation": ""}, ValueError),
        ({"triggering_rule": ""}, ValueError),
        ({"category": "unknown_category"}, ValueError),
        ({"severity": "extreme"}, ValueError),
        ({"certainty": -0.01}, ValueError),
        ({"certainty": 1.01}, ValueError),
        ({"certainty": float("nan")}, ValueError),
        ({"certainty": True}, TypeError),
        ({"evidence": ["not", "a", "dict"]}, TypeError),
        ({"possible_causes": "not a list"}, TypeError),
    ],
)
def test_issue_validation_rejects_invalid_fields(
    kwargs: dict[str, Any], exc_type: type[Exception]
) -> None:
    base: dict[str, Any] = {
        "issue_id": "id_1",
        "name": "Test Issue",
        "category": IssueCategory.OTHER,
        "severity": IssueSeverity.LOW,
        "certainty": 0.5,
        "explanation": "Explanation text.",
        "triggering_rule": "rule_a",
    }
    base.update(kwargs)
    with pytest.raises(exc_type):
        Issue(**base)


def test_diagnostic_context_validation() -> None:
    ctx = DiagnosticContext(
        class_distribution={"cat": 500, "dog": 50},
        dataset_metadata={"num_classes": 2},
    )
    assert ctx.has_train_val_evidence() is False
    assert ctx.has_robustness_evidence() is False
    assert ctx.to_dict()["class_distribution"] == {"cat": 500, "dog": 50}

    with pytest.raises(ValueError, match="non-negative"):
        DiagnosticContext(class_distribution={"cat": -1})

    with pytest.raises(TypeError, match="numeric"):
        DiagnosticContext(class_distribution={"cat": True})  # type: ignore[dict-item]


# 2. Severity and certainty independence


def test_severity_and_certainty_are_independent() -> None:
    critical_low_certainty = Issue(
        issue_id="crit_uncertain",
        name="Critical But Uncertain",
        category=IssueCategory.ROBUSTNESS,
        severity=IssueSeverity.CRITICAL,
        certainty=0.25,
        explanation="Severe potential failure with limited sample size.",
        triggering_rule="rule_a",
    )
    info_high_certainty = Issue(
        issue_id="info_certain",
        name="Informational High Certainty",
        category=IssueCategory.UNCERTAINTY,
        severity=IssueSeverity.INFORMATIONAL,
        certainty=0.98,
        explanation="Minor observation backed by abundant samples.",
        triggering_rule="rule_b",
    )

    assert critical_low_certainty.severity == IssueSeverity.CRITICAL
    assert critical_low_certainty.certainty_level == CertaintyLevel.LOW
    assert info_high_certainty.severity == IssueSeverity.INFORMATIONAL
    assert info_high_certainty.certainty_level == CertaintyLevel.HIGH
    assert critical_low_certainty.severity.rank > info_high_certainty.severity.rank


# 3. Rule registration and duplicate registration handling


def test_rule_registration_and_duplicate_handling() -> None:
    registry = RuleRegistry()
    rule_v1 = _SampleRule()

    registry.register(rule_v1)
    assert registry.is_registered("sample_rule")
    assert registry.get("sample_rule") is rule_v1
    assert "sample_rule" in registry.list_rules()

    with pytest.raises(RuleRegistrationError, match="already registered"):
        registry.register(_SampleRule())

    rule_v2 = _SampleRule()
    registry.register(rule_v2, overwrite=True)
    assert registry.get("sample_rule") is rule_v2

    @registry.register_function("fn_rule", category=IssueCategory.OTHER, overwrite=True)
    def fn_rule(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
        del res, ctx, cfg
        return []

    assert registry.is_registered("fn_rule")
    assert list(registry.list_rules().keys()) == ["fn_rule", "sample_rule"]

    assert registry.unregister("fn_rule") is True
    assert registry.unregister("fn_rule") is False

    with pytest.raises(RuleRegistrationError):
        registry.register("not_a_rule")  # type: ignore[arg-type]


# 4. Rule execution (including real EvaluationResult integration)


def test_rule_execution_with_real_evaluation_result() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 2))
    labels = np.array([0] * 20 + [1] * 20)
    probs = np.tile([0.95, 0.05], (40, 1))
    model = GenericModelAdapter(
        predict_fn=lambda arr: np.zeros(len(arr), dtype=int),
        predict_proba_fn=lambda arr: np.tile([0.95, 0.05], (len(arr), 1)),
        num_classes=2,
    )
    dataset = InMemoryDatasetAdapter(inputs=x, labels=labels)
    eval_result = evaluate(model, dataset)
    assert probs.shape == (40, 2)

    registry = RuleRegistry()
    registry.register(_SampleRule())
    engine = DiagnosisEngine(registry=registry)

    report = engine.diagnose(eval_result)
    assert isinstance(report, DiagnosisReport)
    assert report.executed_rules == ["sample_rule"]
    assert report.skipped_rules == {}
    assert report.has_issues is True
    assert report.issue_count == 1
    assert report.issues[0].triggering_rule == "sample_rule"
    assert report.summary["by_severity"]["high"] == 1
    assert report.summary["by_category"]["calibration"] == 1

    # Config override raises threshold above observed ECE (~0.45) -> no issues
    clean_report = engine.diagnose(eval_result, rule_configs={"sample_rule": {"ece_threshold": 0.90}})
    assert clean_report.executed_rules == ["sample_rule"]
    assert clean_report.has_issues is False


# 5. Disabled rules


def test_disabled_rules_are_skipped() -> None:
    registry = RuleRegistry()
    registry.register(_SampleRule())

    @registry.register_function("default_off_rule", enabled_by_default=False)
    def off_rule(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
        del res, ctx, cfg
        return [
            Issue(
                issue_id="off_1",
                name="Default Off",
                category=IssueCategory.OTHER,
                severity=IssueSeverity.LOW,
                certainty=0.8,
                explanation="Triggered only when explicitly enabled.",
                triggering_rule="default_off_rule",
            )
        ]

    res = _make_eval_result()
    engine = DiagnosisEngine(registry=registry, disabled_rules=["sample_rule"])

    report = engine.diagnose(res)
    assert report.executed_rules == []
    assert "sample_rule" in report.skipped_rules
    assert "default_off_rule" in report.skipped_rules

    # Re-enable sample_rule at runtime, and enable default_off_rule via allowlist
    engine.enable_rule("sample_rule")
    report_allow = engine.diagnose(res, enabled_rules=["default_off_rule"])
    assert report_allow.executed_rules == ["default_off_rule"]
    assert "sample_rule" in report_allow.skipped_rules
    assert report_allow.issue_count == 1


# 6. Missing evaluation metrics


def test_missing_and_skipped_evaluation_metrics_handled_gracefully() -> None:
    registry = RuleRegistry()
    registry.register(_SampleRule())
    engine = DiagnosisEngine(registry=registry)

    # Case A: calibration metric group completely absent
    missing_res = _make_eval_result(with_calibration=False)
    report_missing = engine.diagnose(missing_res)
    assert report_missing.executed_rules == []
    assert "sample_rule" in report_missing.skipped_rules
    assert "missing" in report_missing.skipped_rules["sample_rule"]
    assert any("sample_rule" in w for w in report_missing.warnings)

    # Case B: calibration metric group marked skipped
    skipped_res = _make_eval_result(with_calibration=False)
    skipped_res.metrics["calibration"] = {"skipped": True, "reason": "probabilities unavailable"}
    report_skipped = engine.diagnose(skipped_res)
    assert "sample_rule" in report_skipped.skipped_rules
    assert "skipped" in report_skipped.skipped_rules["sample_rule"]

    # Case C: empty metrics & zero samples
    empty_res = EvaluationResult(
        metrics={},
        predictions=np.empty((0,), dtype=int),
        labels=np.empty((0,), dtype=int),
        sample_ids=np.empty((0,), dtype=int),
    )
    report_empty = engine.diagnose(empty_res)
    assert any("empty" in w for w in report_empty.warnings)
    assert any("zero samples" in w for w in report_empty.warnings)


# 7. Missing diagnostic context


class _ContextRequiredRule(DiagnosticRule):
    rule_id = "context_required_rule"
    name = "Context Required Rule"
    category = IssueCategory.OVERFITTING
    requires_context = True

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        del result
        if context is None or not context.has_train_val_evidence():
            return "Training and validation comparison evidence not provided"
        return None

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        del result, context, config
        return [
            self.build_issue(
                name="Train-Val Gap",
                severity=IssueSeverity.MEDIUM,
                certainty=0.8,
                explanation="Observed gap between training and validation evidence.",
                evidence={"gap": 0.15},
            )
        ]


def test_missing_diagnostic_context_skips_rule_with_warning() -> None:
    registry = RuleRegistry()
    registry.register(_ContextRequiredRule())
    engine = DiagnosisEngine(registry=registry)
    res = _make_eval_result()

    report_no_ctx = engine.diagnose(res, context=None)
    assert report_no_ctx.executed_rules == []
    assert report_no_ctx.skipped_rules["context_required_rule"] == "Missing required DiagnosticContext"
    assert any("DiagnosticContext" in w for w in report_no_ctx.warnings)

    # Context provided without train/val data triggers check_applicability skip
    partial_ctx = DiagnosticContext(class_distribution={0: 10, 1: 10})
    report_partial = engine.diagnose(res, context=partial_ctx)
    assert report_partial.executed_rules == []
    assert "Training and validation" in report_partial.skipped_rules["context_required_rule"]

    # Complete context allows execution
    full_ctx = DiagnosticContext(train_result={"accuracy": 0.99}, validation_result={"accuracy": 0.84})
    report_full = engine.diagnose(res, context=full_ctx)
    assert report_full.executed_rules == ["context_required_rule"]
    assert report_full.issue_count == 1


# 8. Duplicate issue handling


def test_duplicate_issue_handling() -> None:
    registry = RuleRegistry()

    @registry.register_function("rule_alpha")
    def rule_alpha(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
        del res, ctx, cfg
        return [
            Issue(
                issue_id="dup_low",
                name="Overlapping Calibration Warning",
                category=IssueCategory.CALIBRATION,
                severity=IssueSeverity.MEDIUM,
                certainty=0.60,
                explanation="Medium severity duplicate.",
                triggering_rule="rule_alpha",
                dedup_key="cal_overlap",
            )
        ]

    @registry.register_function("rule_beta")
    def rule_beta(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
        del res, ctx, cfg
        return [
            Issue(
                issue_id="dup_high",
                name="Overlapping Calibration Warning",
                category=IssueCategory.CALIBRATION,
                severity=IssueSeverity.HIGH,
                certainty=0.90,
                explanation="High severity duplicate.",
                triggering_rule="rule_beta",
                dedup_key="cal_overlap",
            )
        ]

    res = _make_eval_result()
    engine = DiagnosisEngine(registry=registry, deduplicate=True)
    report = engine.diagnose(res)

    assert report.issue_count == 1
    assert report.issues[0].issue_id == "dup_high"
    assert report.metadata["deduplicated_count"] == 1
    assert report.issues[0].metadata["suppressed_duplicates"][0]["issue_id"] == "dup_low"

    engine_no_dedup = DiagnosisEngine(registry=registry, deduplicate=False)
    report_no_dedup = engine_no_dedup.diagnose(res)
    assert report_no_dedup.issue_count == 2


# 9. Deterministic issue ordering


def test_deterministic_issue_ordering() -> None:
    def _build_registry(reverse_order: bool) -> RuleRegistry:
        reg = RuleRegistry()
        specs = [
            ("r1", "id_info", IssueSeverity.INFORMATIONAL, 0.99),
            ("r2", "id_low", IssueSeverity.LOW, 0.85),
            ("r3", "id_med_lowcert", IssueSeverity.MEDIUM, 0.40),
            ("r4", "id_med_highcert", IssueSeverity.MEDIUM, 0.90),
            ("r5", "id_high", IssueSeverity.HIGH, 0.70),
            ("r6", "id_critical", IssueSeverity.CRITICAL, 0.50),
        ]
        if reverse_order:
            specs = list(reversed(specs))
        for rid, iid, sev, cert in specs:
            def _make_fn(issue_id: str, severity: IssueSeverity, certainty: float, rule_name: str):
                def _fn(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
                    del res, ctx, cfg
                    return [
                        Issue(
                            issue_id=issue_id,
                            name=f"Issue {issue_id}",
                            category=IssueCategory.OTHER,
                            severity=severity,
                            certainty=certainty,
                            explanation="Ordering check.",
                            triggering_rule=rule_name,
                        )
                    ]

                return _fn

            reg.register_function(rid, fn=_make_fn(iid, sev, cert, rid))
        return reg

    res = _make_eval_result()
    rep_fwd = DiagnosisEngine(registry=_build_registry(False)).diagnose(res)
    rep_rev = DiagnosisEngine(registry=_build_registry(True)).diagnose(res)

    expected_order = [
        "id_critical",
        "id_high",
        "id_med_highcert",
        "id_med_lowcert",
        "id_low",
        "id_info",
    ]
    assert [i.issue_id for i in rep_fwd.issues] == expected_order
    assert [i.issue_id for i in rep_rev.issues] == expected_order
    assert rep_fwd.executed_rules == rep_rev.executed_rules == ["r1", "r2", "r3", "r4", "r5", "r6"]


# 10. Rule execution failures and warning reporting


def test_rule_execution_failure_isolated_with_warnings() -> None:
    registry = RuleRegistry()
    registry.register(_SampleRule())

    @registry.register_function("broken_rule")
    def broken_rule(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> list[Issue]:
        del res, ctx, cfg
        raise RuntimeError("unexpected division failure")

    @registry.register_function("bad_return_rule")
    def bad_return_rule(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> Any:
        del res, ctx, cfg
        return "not-a-list"

    @registry.register_function("mixed_items_rule")
    def mixed_items_rule(res: EvaluationResult, ctx: DiagnosticContext | None, cfg: dict[str, Any]) -> Any:
        del res, ctx, cfg
        return ["invalid_item"]

    res = _make_eval_result()
    engine = DiagnosisEngine(registry=registry, disabled_rules=["nonexistent_rule"])
    report = engine.diagnose(res)

    # Healthy rule still succeeds and emits its issue
    assert "sample_rule" in report.executed_rules
    assert report.issue_count == 1

    # Broken and invalid rules are safely skipped with warnings
    assert "broken_rule" in report.skipped_rules
    assert "RuntimeError" in report.skipped_rules["broken_rule"]
    assert "bad_return_rule" in report.skipped_rules
    assert "mixed_items_rule" in report.executed_rules
    assert any("broken_rule" in w for w in report.warnings)
    assert any("bad_return_rule" in w for w in report.warnings)
    assert any("invalid non-Issue item" in w for w in report.warnings)
    assert any("nonexistent_rule" in w for w in report.warnings)
