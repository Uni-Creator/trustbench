"""Robustness and perturbation sensitivity recommendation strategy (Phase 3)."""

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


class RobustnessRecommendationStrategy(RecommendationStrategy):
    """Recommends targeted augmentation, corruption-specific evaluation, and data-quality audits."""

    strategy_id = "robustness_strategy"
    name = "Robustness Recommendation Strategy"
    target_categories = (IssueCategory.ROBUSTNESS,)
    description = (
        "Generates evidence-backed recommendations for accuracy and calibration "
        "degradation under corruptions and distribution shifts."
    )

    def generate(
        self,
        issues: Sequence[Issue],
        *,
        report: Any,
        context: RecommendationContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Recommendation]:
        del report, context, config

        issue_ids = issue_ids_of(issues)
        evidence_list = collect_issue_evidence(issues)
        base_prio = highest_priority_from_issues(issues)

        damaging_corruptions: list[str] = []
        mean_drops: list[float] = []
        delta_eces: list[float] = []

        for issue in issues:
            md = issue.evidence.get("mean_accuracy_drop")
            if isinstance(md, (int, float)):
                mean_drops.append(float(md))
            de = issue.evidence.get("observed_delta_ece")
            if isinstance(de, (int, float)):
                delta_eces.append(float(de))
            wc = issue.evidence.get("worst_corruption")
            if isinstance(wc, str) and wc not in damaging_corruptions:
                damaging_corruptions.append(wc)
            for item in issue.evidence.get("damaging_corruptions", []):
                if isinstance(item, dict) and isinstance(item.get("corruption"), str):
                    cname = item["corruption"]
                    if cname not in damaging_corruptions:
                        damaging_corruptions.append(cname)

        corruption_desc = (
            ", ".join(damaging_corruptions) if damaging_corruptions else "evaluated perturbations"
        )
        drop_desc = (
            f"mean accuracy drop={max(mean_drops):.3f}"
            if mean_drops
            else (
                f"ECE degradation under shift={max(delta_eces):+.3f}"
                if delta_eces
                else "distribution-shift degradation"
            )
        )

        recs: list[Recommendation] = [
            Recommendation(
                recommendation_id="targeted_data_augmentation",
                title="Apply Targeted Perturbation / Robustness Data Augmentation",
                description=(
                    f"Incorporate targeted corruptions and domain-realistic perturbations ({corruption_desc}) "
                    "or AugMix-style training augmentations to harden feature representations."
                ),
                related_issue_ids=issue_ids,
                priority=base_prio,
                expected_benefit=(
                    f"Improves accuracy and confidence stability under {corruption_desc} shifts."
                ),
                implementation_complexity=ImplementationComplexity.HIGH,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    f"Retrain or fine-tune with controlled perturbations covering {corruption_desc} on the training split."
                ),
                rationale=(
                    f"Triggered by {drop_desc} across {corruption_desc}. Expanding training invariance targets "
                    "the specific corruption modes where degradation occurred."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["training_pipeline", "perturbation_transforms"],
                potential_risks=[
                    "Over-augmenting with strong synthetic noise or blur can slightly reduce clean test accuracy.",
                    "Training on one corruption family does not guarantee generalization to unrelated unseen shifts.",
                ],
                limitations=[
                    "Requires model retraining; synthetic corruptions only approximate real-world sensor or environmental shift.",
                ],
                verification_procedure=(
                    "Re-run full clean + corruption severity sweeps and compare clean accuracy, mean_corruption_accuracy, and delta_ece."
                ),
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="corruption_specific_evaluation",
                title="Run Corruption-Specific Severity Sweep & Selective Rejection Analysis",
                description=(
                    f"Isolate failure thresholds across severities for {corruption_desc} and measure "
                    "risk-coverage / error-detection metrics (AURC, AUROC) under shift."
                ),
                related_issue_ids=issue_ids,
                priority=RecommendationPriority.MEDIUM
                if base_prio.rank < RecommendationPriority.CRITICAL.rank
                else RecommendationPriority.HIGH,
                expected_benefit=(
                    "Establishes safe operational severity bounds and evaluates whether uncertainty scores "
                    "can reliably abstain on severely corrupted inputs."
                ),
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.PARTIALLY_AUTOMATED,
                suggested_action=(
                    f"Use TrustBench RobustnessEvaluator across severities 1-5 for {corruption_desc} and track ECE/AURC."
                ),
                rationale=(
                    f"Triggered by {drop_desc}. Knowing the exact severity knee where accuracy or calibration "
                    "collapses guides deployment gating even before retraining."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["model_checkpoint", "corruption_test_pipeline"],
                potential_risks=[
                    "Measurement alone does not harden the model; relies on accurate severity modeling.",
                ],
                limitations=[
                    "Cannot fix robustness directly; informative for setting deployment abstention policies.",
                ],
                verification_procedure=(
                    "Verify per-severity accuracy, ECE, and error detection AUROC curves for every targeted corruption."
                ),
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="data_quality_investigation",
                title="Investigate Input Data Quality and Preprocessing Alignment",
                description=(
                    "Audit input normalization, resizing/interpolation, color-channel ordering, and upstream "
                    "sensor/pipeline artifacts contributing to shift sensitivity or shift overconfidence."
                ),
                related_issue_ids=issue_ids,
                priority=RecommendationPriority.MEDIUM,
                expected_benefit=(
                    "Uncovers avoidable preprocessing mismatches or noise amplification before expensive retraining."
                ),
                implementation_complexity=ImplementationComplexity.MEDIUM,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Verify train vs. inference preprocessing parity and inspect corrupted input statistics / failure cases."
                ),
                rationale=(
                    f"Triggered by {drop_desc}. Shift degradation and OOD overconfidence frequently stem from "
                    "preprocessing mismatches or clean-tuned logit temperatures amplifying shift errors."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["preprocessing_pipeline", "raw_and_corrupted_samples"],
                potential_risks=[
                    "Changing preprocessing without retraining invalidates learned feature statistics.",
                ],
                limitations=[
                    "Manual investigation is required to separate true domain shift from pipeline bugs.",
                ],
                verification_procedure=(
                    "Validate preprocessing consistency on held-out clean and shifted samples and re-run robustness benchmark."
                ),
                strategy_id=self.strategy_id,
            ),
        ]

        return recs
