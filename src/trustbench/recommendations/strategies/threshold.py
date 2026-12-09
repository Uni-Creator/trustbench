"""Decision threshold recommendation strategy (Phase 3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from trustbench.diagnosis.issue import Issue, IssueCategory
from trustbench.recommendations.recommendation import (
    AutomationSupportLevel,
    ImplementationComplexity,
    Recommendation,
    RecommendationContext,
    RecommendationPriority,
)
from trustbench.recommendations.registry import RecommendationStrategy
from trustbench.recommendations.strategies._helpers import (
    collect_issue_evidence,
    highest_priority_from_issues,
    issue_ids_of,
)


class DecisionThresholdRecommendationStrategy(RecommendationStrategy):
    """Recommends threshold tuning and PR trade-off analysis with leakage safeguards.

    Automated threshold optimization is NEVER recommended using test data: it is
    strictly gated on an explicitly confirmed non-test validation/calibration split.
    """

    strategy_id = "threshold_strategy"
    name = "Decision Threshold Recommendation Strategy"
    target_categories = (IssueCategory.DECISION_THRESHOLD,)
    description = (
        "Generates binary threshold tuning recommendations (only when non-test validation "
        "data is available) alongside manual precision-recall cost analysis."
    )

    def generate(
        self,
        issues: Sequence[Issue],
        *,
        report: Any,
        context: RecommendationContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Recommendation]:
        del report, config

        issue_ids = issue_ids_of(issues)
        evidence_list = collect_issue_evidence(issues)
        base_prio = highest_priority_from_issues(issues)

        f1_gains = [
            float(i.evidence["f1_gain"])
            for i in issues
            if isinstance(i.evidence.get("f1_gain"), (int, float))
        ]
        pr_gaps = [
            float(i.evidence["precision_recall_gap"])
            for i in issues
            if isinstance(i.evidence.get("precision_recall_gap"), (int, float))
        ]
        ev_parts = []
        if f1_gains:
            ev_parts.append(f"potential F1 gain={max(f1_gains):+.3f}")
        if pr_gaps:
            ev_parts.append(f"precision-recall gap={max(pr_gaps):.3f}")
        ev_summary = ", ".join(ev_parts) or "operating point trade-off imbalance"

        has_non_test_split = context is not None and context.has_non_test_tuning_split
        has_probs = context is None or (context.has_probabilities is not False)

        recs: list[Recommendation] = []
        strategy_warnings: list[str] = []

        # 1. Automated threshold tuning ONLY when a non-test validation/calibration split is confirmed
        if has_non_test_split and has_probs:
            recs.append(
                Recommendation(
                    recommendation_id="threshold_tuning",
                    title="Optimize Binary Decision Threshold on Held-Out Validation Split",
                    description=(
                        "Select a task-aligned classification threshold tau on a dedicated validation or "
                        "calibration split optimizing F1, balanced accuracy, or constrained precision/recall."
                    ),
                    related_issue_ids=issue_ids,
                    priority=base_prio,
                    expected_benefit=(
                        "Aligns operating predictions with task objectives and false-positive/false-negative "
                        "costs without retraining or mutating base model weights."
                    ),
                    implementation_complexity=ImplementationComplexity.LOW,
                    automation_level=AutomationSupportLevel.FULLY_AUTOMATED,
                    suggested_action=(
                        "Fit decision threshold tau* strictly on the validation/calibration split and wrap "
                        "the model without touching final test labels."
                    ),
                    rationale=(
                        f"Triggered by {ev_summary}. A separate non-test validation/calibration split and "
                        "probability outputs are available for leak-free threshold optimization."
                    ),
                    supporting_evidence=evidence_list,
                    required_inputs=["heldout_validation_split", "binary_class_probabilities"],
                    potential_risks=[
                        "Improving recall generally increases false positives (lowering precision), and vice versa.",
                        "Tuning on an unrepresentative or tiny validation split can overfit the operating point.",
                    ],
                    limitations=[
                        "Threshold tuning only shifts the classification cutoff; it cannot improve ranking metrics (AUROC/AUPRC) or probability calibration.",
                    ],
                    verification_procedure=(
                        "Freeze tau* fit on validation data, evaluate on the untouched test split, and verify net F1/precision/recall against acceptance criteria."
                    ),
                    strategy_id=self.strategy_id,
                    remediation_id="threshold_optimization",
                )
            )
        else:
            if not has_non_test_split:
                msg = (
                    "Withheld automated threshold_tuning recommendation: threshold optimization "
                    "must use a separate validation or calibration split, never test data."
                )
            else:
                msg = (
                    "Withheld automated threshold_tuning recommendation: model probabilities are unavailable."
                )
            strategy_warnings.append(msg)

        # 2. Manual precision-recall trade-off & cost-matrix analysis (always informative & safe)
        pr_prio = (
            base_prio
            if not has_non_test_split
            else (
                RecommendationPriority.MEDIUM
                if base_prio.rank >= RecommendationPriority.HIGH.rank
                else RecommendationPriority.LOW
            )
        )
        recs.append(
            Recommendation(
                recommendation_id="precision_recall_tradeoff_analysis",
                title="Analyze Precision-Recall Trade-off and Domain Misclassification Costs",
                description=(
                    "Review precision-recall curves on a dedicated validation split and define explicit "
                    "false-positive vs. false-negative acceptance constraints before adjusting any threshold."
                ),
                related_issue_ids=issue_ids,
                priority=pr_prio,
                expected_benefit=(
                    "Prevents arbitrary threshold choices (such as assuming 0.5) and documents explicit "
                    "operational precision/recall targets."
                ),
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Prepare/verify a held-out validation split and quantify domain cost ratios between false positives and false negatives."
                ),
                rationale=(
                    f"Triggered by {ev_summary}. Optimal operating points depend on domain misclassification costs "
                    "and must never be selected on final test data."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["heldout_validation_split", "domain_cost_constraints"],
                potential_risks=[
                    "Selecting a threshold directly from test-set diagnostics causes optimistic test leakage.",
                ],
                limitations=[
                    "Cannot fix poor underlying probability ranking when positive and negative distributions overlap heavily.",
                ],
                verification_procedure=(
                    "Confirm cost constraints with stakeholders and evaluate chosen operating point on an independent test split."
                ),
                strategy_id=self.strategy_id,
                metadata={"strategy_warnings": strategy_warnings} if strategy_warnings else {},
            )
        )

        return recs
