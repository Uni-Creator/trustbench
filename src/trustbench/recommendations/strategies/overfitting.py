"""Overfitting and generalization gap recommendation strategy (Phase 3)."""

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


class OverfittingRecommendationStrategy(RecommendationStrategy):
    """Recommends regularization, early stopping, augmentation, and complexity review."""

    strategy_id = "overfitting_strategy"
    name = "Overfitting Recommendation Strategy"
    target_categories = (IssueCategory.OVERFITTING,)
    description = (
        "Generates retraining-oriented generalization recommendations linked to "
        "train-validation gap and validation degradation issues."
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

        has_val_degradation = any(
            i.name == "Validation Degradation During Training" for i in issues
        )
        acc_gaps = [
            float(i.evidence["accuracy_gap"])
            for i in issues
            if isinstance(i.evidence.get("accuracy_gap"), (int, float))
        ]
        gap_desc = (
            f"train-validation accuracy gap={max(acc_gaps):+.4f}"
            if acc_gaps
            else "validation degradation relative to training progress"
        )

        recs: list[Recommendation] = [
            Recommendation(
                recommendation_id="regularization_tuning",
                title="Increase Model Regularization (Weight Decay / Dropout / Label Smoothing)",
                description=(
                    "Apply or strengthen explicit regularization penalties during training to constrain "
                    "effective model complexity and reduce memorization."
                ),
                related_issue_ids=issue_ids,
                priority=base_prio,
                expected_benefit="Narrows the train-validation generalization gap and improves out-of-sample NLL.",
                implementation_complexity=ImplementationComplexity.MEDIUM,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Sweep weight decay, dropout rate, or label smoothing on the training pipeline using validation metrics."
                ),
                rationale=(
                    f"Triggered by {gap_desc}. Constraining parameter norms or activation co-adaptation "
                    "reduces variance when training fit outpaces validation generalization."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["training_pipeline", "validation_split"],
                potential_risks=[
                    "Excessive regularization can cause underfitting and degrade both training and validation accuracy.",
                ],
                limitations=[
                    "Requires retraining; cannot address generalization gaps caused primarily by train/validation domain shift.",
                ],
                verification_procedure=(
                    "Re-evaluate train vs. validation accuracy/loss gaps and test performance after retraining."
                ),
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="early_stopping",
                title="Enforce Early Stopping and Best-Checkpoint Selection",
                description=(
                    "Monitor validation loss or validation accuracy each epoch and restore the checkpoint "
                    "achieving the best validation metric before divergence occurs."
                ),
                related_issue_ids=issue_ids,
                priority=base_prio if has_val_degradation else RecommendationPriority.MEDIUM,
                expected_benefit="Prevents late-epoch memorization and preserves peak validation generalization.",
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Add validation-loss/accuracy early stopping with patience and save best-validation checkpoints."
                ),
                rationale=(
                    "Triggered by observed training-validation divergence."
                    if has_val_degradation
                    else f"Triggered by {gap_desc}; checkpointing at peak validation performance bounds overfitting."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["epoch_training_loop", "validation_split"],
                potential_risks=[
                    "Too small a patience window may terminate training prematurely on noisy validation curves.",
                ],
                limitations=[
                    "Requires retraining or restoring earlier saved checkpoints; does not help if overfitting occurs from epoch 1.",
                ],
                verification_procedure=(
                    "Compare validation and test accuracy/NLL between best-validation checkpoint and final-epoch checkpoint."
                ),
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="training_data_augmentation",
                title="Expand Label-Preserving Training Data Augmentation",
                description=(
                    "Introduce domain-appropriate random perturbations during training to increase effective "
                    "sample diversity and discourage memorization of training-set artifacts."
                ),
                related_issue_ids=issue_ids,
                priority=RecommendationPriority.MEDIUM,
                expected_benefit="Improves invariance and generalization without requiring additional labeled data.",
                implementation_complexity=ImplementationComplexity.MEDIUM,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Add validated label-preserving augmentations (e.g., crop, flip, jitter) strictly to the training transform."
                ),
                rationale=(
                    f"Triggered by {gap_desc}. Increasing training input diversity reduces reliance on spurious sample-specific cues."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["training_data_pipeline", "domain_invariance_knowledge"],
                potential_risks=[
                    "Label-corrupting augmentations (e.g., inappropriate flips) can harm validation accuracy.",
                ],
                limitations=[
                    "Requires retraining and careful validation; synthetic augmentations do not replace truly new rare examples.",
                ],
                verification_procedure=(
                    "Compare train-validation gap and held-out test accuracy before and after augmentation retraining."
                ),
                strategy_id=self.strategy_id,
            ),
            Recommendation(
                recommendation_id="model_complexity_review",
                title="Review Model Capacity and Architectural Complexity",
                description=(
                    "Assess whether parameter count, depth, or feature dimensionality is disproportionately "
                    "large relative to training dataset size, and benchmark a simpler baseline."
                ),
                related_issue_ids=issue_ids,
                priority=RecommendationPriority.LOW
                if base_prio.rank < RecommendationPriority.HIGH.rank
                else RecommendationPriority.MEDIUM,
                expected_benefit="Reduces hypothesis-space variance and often improves calibration and latency simultaneously.",
                implementation_complexity=ImplementationComplexity.HIGH,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Compare the current model against a smaller/pruned architecture or reduced feature set on validation data."
                ),
                rationale=(
                    f"Triggered by {gap_desc}. Over-parameterized architectures can memorize limited training sets."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["training_pipeline", "model_architecture_configs"],
                potential_risks=[
                    "Overly aggressive capacity reduction can underfit complex class boundaries.",
                ],
                limitations=[
                    "Requires architectural experimentation and retraining.",
                ],
                verification_procedure=(
                    "Verify reduced train-validation gap alongside comparable or improved validation/test metrics."
                ),
                strategy_id=self.strategy_id,
            ),
        ]

        return recs
