"""Example 10: Diagnose, Recommend, Remediate, and Compare with TrustBench.

Demonstrates the full Phase 6 TrustBench public API workflow using a PyTorch
model, disjoint calibration and test splits, temperature scaling remediation,
and before/after verification without mutating the original model.
"""

import numpy as np
import torch
from torch import nn

from trustbench import (
    AcceptanceCriteria,
    InMemoryDatasetAdapter,
    RecommendationContext,
    RemediationData,
    TrustBench,
)


def main() -> None:
    print("--- Example 10: Diagnose, Recommend, Remediate, and Compare ---")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. Create a deliberately overconfident linear classifier (large logit scale)
    model = nn.Linear(4, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[4.0, 0.0, 0.0, 0.0], [-4.0, 0.0, 0.0, 0.0]]))
        model.bias.zero_()
    model.eval()

    # 2. Construct disjoint calibration and test splits
    def _make_split(n: int, prefix: str):
        signs = rng.choice([-1.0, 1.0], size=n)
        x = rng.normal(loc=0.0, scale=0.1, size=(n, 4)).astype(np.float32)
        x[:, 0] = signs.astype(np.float32)
        y = (signs < 0).astype(int)
        # Flip 20% of labels so large logits become overconfident
        flip = rng.random(n) < 0.20
        y[flip] = 1 - y[flip]
        sids = np.array([f"{prefix}_{i}" for i in range(n)])
        return InMemoryDatasetAdapter(inputs=x, labels=y, sample_ids=sids)

    cal_ds = _make_split(120, "cal")
    test_ds = _make_split(150, "test")

    # 3. Initialize TrustBench on the held-out test split
    bench = TrustBench(model=model, dataset=test_ds, num_classes=2, device="cpu", seed=42)

    # 4. Evaluate -> Diagnose -> Recommend
    result = bench.evaluate()
    diagnosis = bench.diagnose(result)
    print(f"Detected {diagnosis.issue_count} issue(s):")
    for issue in diagnosis.issues:
        print(f"  - [{issue.severity.value}] {issue.name} (certainty={issue.certainty:.2f})")

    recommendations = bench.recommend(
        diagnosis,
        context=RecommendationContext(has_calibration_split=True, has_logits=True),
    )
    print(f"Generated {recommendations.count} recommendation(s):")
    for rec in recommendations.recommendations:
        print(f"  - {rec.recommendation_id} ({rec.automation_level.value})")

    # 5. Preview and apply approved temperature scaling on calibration split
    cal_data = RemediationData(split_name="calibration", dataset=cal_ds)
    preview = bench.preview_remediation("temperature_scaling", fitting_data=cal_data)
    print(f"Preview applicable={preview.applicable}: {preview.proposed_changes[0]}")

    remediation = bench.remediate(
        "temperature_scaling",
        fitting_data=cal_data,
        approve=True,
    )
    print(
        f"Remediation status={remediation.status.value}, "
        f"T*={remediation.parameters.get('temperature'):.4f}"
    )

    # 6. Compare original vs. remediated model on the held-out test split
    comparison = bench.compare(
        modified=remediation,
        fitting_data=cal_data,
        acceptance_criteria=AcceptanceCriteria(
            required_improvements=["ece"],
            no_regression_metrics=["accuracy"],
        ),
    )
    print(f"Comparison outcome: {comparison.outcome.value}")
    print(f"Improved metrics:   {comparison.improved_metrics}")
    print(f"Unchanged metrics:  {comparison.unchanged_metrics}")


if __name__ == "__main__":
    main()
