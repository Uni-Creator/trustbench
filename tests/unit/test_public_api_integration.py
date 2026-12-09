"""Unit and integration tests for Phase 6: Public API Integration."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

import trustbench
from trustbench import (
    AcceptanceCriteria,
    ComparisonOutcome,
    InMemoryDatasetAdapter,
    RecommendationContext,
    RemediationApprovalError,
    RemediationData,
    TrustBench,
)


def _make_overconfident_pytorch_model_and_splits():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    net = nn.Linear(4, 2)
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[3.5, 0.0, 0.0, 0.0], [-3.5, 0.0, 0.0, 0.0]]))
        net.bias.zero_()
    net.eval()

    def _split(n: int, prefix: str) -> InMemoryDatasetAdapter:
        signs = rng.choice([-1.0, 1.0], size=n)
        x = rng.normal(0.0, 0.1, size=(n, 4)).astype(np.float32)
        x[:, 0] = signs.astype(np.float32)
        y = (signs < 0).astype(int)
        flip = rng.random(n) < 0.20
        y[flip] = 1 - y[flip]
        return InMemoryDatasetAdapter(
            inputs=x,
            labels=y,
            sample_ids=np.array([f"{prefix}_{i}" for i in range(n)]),
        )

    return net, _split(150, "cal"), _split(150, "test")


def test_top_level_public_exports_available() -> None:
    expected = (
        "AcceptanceCriteria",
        "AutomationSupportLevel",
        "ComparisonOutcome",
        "DiagnosisEngine",
        "DiagnosisReport",
        "DiagnosticContext",
        "Issue",
        "IssueCategory",
        "IssueSeverity",
        "Recommendation",
        "RecommendationContext",
        "RecommendationEngine",
        "RecommendationPriority",
        "RecommendationReport",
        "RemediationApprovalError",
        "RemediationData",
        "RemediationEngine",
        "RemediationPreview",
        "RemediationResult",
        "RemediationStatus",
        "TrustBench",
        "VerificationReport",
        "VerificationVerdict",
        "compare_evaluation_results",
        "run_before_after_comparison",
        "verify_remediation",
    )
    for symbol in expected:
        assert hasattr(trustbench, symbol), f"Missing public export: {symbol}"


def test_trustbench_end_to_end_pytorch_workflow() -> None:
    net, cal_ds, test_ds = _make_overconfident_pytorch_model_and_splits()
    orig_weight = net.weight.detach().clone()
    orig_bias = net.bias.detach().clone()

    bench = TrustBench(model=net, dataset=test_ds, num_classes=2, device="cpu", seed=42)

    # 1. Evaluate
    eval_res = bench.evaluate()
    assert eval_res.summary["total_samples"] == 150
    assert eval_res.summary["ece"] > 0.05

    # 2. Diagnose (explicit result and shorthand)
    diag = bench.diagnose(eval_res)
    assert diag.has_issues is True
    assert bench.diagnose().issue_count == diag.issue_count

    # 3. Recommend
    recs = bench.recommend(
        diag,
        context=RecommendationContext(has_calibration_split=True, has_logits=True),
    )
    ts_rec = recs.get_by_id("temperature_scaling")
    assert ts_rec is not None
    assert ts_rec.is_automatically_actionable is True

    # Default recommend() without context withholds temperature_scaling safely
    recs_no_ctx = bench.recommend(diag)
    assert recs_no_ctx.get_by_id("temperature_scaling") is None

    # 4. Preview & Approval Gate
    cal_data = RemediationData(split_name="calibration", dataset=cal_ds)
    preview = bench.preview_remediation("temperature_scaling", fitting_data=cal_data, recommendation=ts_rec)
    assert preview.applicable is True

    with pytest.raises(RemediationApprovalError):
        bench.remediate("temperature_scaling", fitting_data=cal_data, approve=False)

    remediation = bench.remediate(
        "temperature_scaling",
        fitting_data=cal_data,
        approve=True,
        recommendation=ts_rec,
    )
    assert remediation.succeeded is True
    assert remediation.related_recommendation_ids == ["temperature_scaling"]

    # Original PyTorch weights remain completely unchanged
    assert torch.equal(net.weight, orig_weight)
    assert torch.equal(net.bias, orig_bias)

    # 5. Compare original vs remediated
    comparison = bench.compare(
        modified=remediation,
        fitting_data=cal_data,
        acceptance_criteria=AcceptanceCriteria(
            required_improvements=["ece"],
            no_regression_metrics=["accuracy"],
        ),
    )
    assert comparison.outcome == ComparisonOutcome.IMPROVEMENT_VERIFIED
    assert comparison.meets_acceptance_criteria is True
    assert "ece" in comparison.improved_metrics
    assert "accuracy" in comparison.unchanged_metrics


def test_trustbench_sklearn_threshold_workflow_and_validation_errors() -> None:
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(100, 3))
    y_train = (x_train[:, 0] > 0.8).astype(int)  # Imbalanced positive class (~21%)
    clf = LogisticRegression().fit(x_train, y_train)

    x_val = rng.normal(size=(80, 3))
    y_val = (x_val[:, 0] > 0.8).astype(int)
    val_ds = InMemoryDatasetAdapter(x_val, y_val, sample_ids=np.array([f"val_{i}" for i in range(80)]))

    x_test = rng.normal(size=(80, 3))
    y_test = (x_test[:, 0] > 0.8).astype(int)
    test_ds = InMemoryDatasetAdapter(x_test, y_test, sample_ids=np.array([f"test_{i}" for i in range(80)]))

    bench = TrustBench(model=clf, dataset=test_ds, seed=7)

    # Passing raw DatasetAdapter requires explicit non-test split_name
    with pytest.raises(ValueError, match="split_name"):
        bench.remediate("threshold_optimization", fitting_data=val_ds, approve=True)

    # Missing remediation_id/recommendation raises clear ValueError
    with pytest.raises(ValueError, match="Provide either"):
        bench.remediate(fitting_data=val_ds, split_name="validation", approve=True)

    # Using recommendation_id="threshold_tuning" maps cleanly to threshold_optimization
    rem = bench.remediate(
        recommendation_id="threshold_tuning",
        fitting_data=val_ds,
        split_name="validation",
        approve=True,
        config={"objective": "f1"},
    )
    assert rem.succeeded is True
    assert rem.remediation_id == "threshold_optimization"

    # Compare passing raw remediated_model directly
    assert rem.remediated_model is not None
    comp = bench.compare(
        modified=rem.remediated_model,
        fitting_data=val_ds,
        fitting_split_name="validation",
    )
    assert comp.evaluation_split_name == "test"
    assert "accuracy" in comp.metric_deltas


def test_example_10_runs_cleanly() -> None:
    import importlib.util
    from pathlib import Path

    ex_path = Path(__file__).resolve().parents[2] / "examples" / "10_diagnose_remediate_compare.py"
    spec = importlib.util.spec_from_file_location("example_10", ex_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
