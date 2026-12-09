"""Class imbalance and per-class disparity recommendation strategy (Phase 3)."""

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


class ImbalanceRecommendationStrategy(RecommendationStrategy):
    """Recommends per-class error analysis, data collection, weighting, or resampling.

    Crucially, class weighting and resampling are ONLY recommended when actual
    class frequency skew is observed — never solely because a class has low recall.
    """

    strategy_id = "imbalance_strategy"
    name = "Class Imbalance Recommendation Strategy"
    target_categories = (IssueCategory.CLASS_IMBALANCE,)
    description = (
        "Generates evidence-gated recommendations for class frequency imbalance "
        "and per-class recall disparity."
    )

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "enable_undersampling_option": False,
        }

    def generate(
        self,
        issues: Sequence[Issue],
        *,
        report: Any,
        context: RecommendationContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Recommendation]:
        del report, context
        cfg = self.merge_config(config)

        all_ids = issue_ids_of(issues)
        all_evidence = collect_issue_evidence(issues)
        base_prio = highest_priority_from_issues(issues)

        freq_issues = [i for i in issues if i.name == "Class Frequency Imbalance"]
        recall_issues = [i for i in issues if i.name == "Per-Class Recall Disparity"]

        has_freq_evidence = len(freq_issues) > 0
        low_support_classes: list[str] = []
        max_ratio: float | None = None
        for fi in freq_issues:
            ratio = fi.evidence.get("imbalance_ratio")
            if isinstance(ratio, (int, float)):
                max_ratio = float(ratio) if max_ratio is None else max(max_ratio, float(ratio))
            for cls_name in fi.evidence.get("low_support_classes", []):
                if str(cls_name) not in low_support_classes:
                    low_support_classes.append(str(cls_name))
            for cls_name in fi.evidence.get("zero_support_classes", []):
                if str(cls_name) not in low_support_classes:
                    low_support_classes.append(str(cls_name))

        strategy_warnings: list[str] = []
        recs: list[Recommendation] = []

        # 1. Per-class error & separability analysis (always appropriate when disparity or skew observed)
        analysis_issues = recall_issues or list(issues)
        worst_classes = [
            str(i.evidence["min_recall_class"])
            for i in recall_issues
            if i.evidence.get("min_recall_class") is not None
        ]
        disparities = [
            float(i.evidence["observed_recall_disparity"])
            for i in recall_issues
            if isinstance(i.evidence.get("observed_recall_disparity"), (int, float))
        ]
        analysis_summary = (
            f"per-class recall disparity up to {max(disparities):.3f} affecting {worst_classes}"
            if disparities
            else "class representation imbalance"
        )

        if not has_freq_evidence:
            strategy_warnings.append(
                "Withheld class_weighting and resampling_strategy: observed recall disparity "
                "lacks accompanying class frequency imbalance evidence."
            )

        recs.append(
            Recommendation(
                recommendation_id="per_class_error_analysis",
                title="Conduct Per-Class Error and Confusion Analysis",
                description=(
                    "Inspect confusion matrices, misclassified examples, feature separability, "
                    "and label consistency for underperforming classes before modifying training weights."
                ),
                related_issue_ids=issue_ids_of(analysis_issues),
                priority=base_prio,
                expected_benefit=(
                    "Distinguishes whether poor per-class recall is driven by class frequency skew, "
                    "inter-class feature overlap, label noise, or insufficient intra-class diversity."
                ),
                implementation_complexity=ImplementationComplexity.LOW,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Audit precision/recall and top confusion pairs for low-performing classes on validation data."
                ),
                rationale=(
                    f"Triggered by {analysis_summary}. Poor recall alone does not prove sample-count bias; "
                    "qualitative and confusion-matrix inspection avoids misdiagnosing feature ambiguity as imbalance."
                ),
                supporting_evidence=collect_issue_evidence(analysis_issues),
                required_inputs=["validation_confusion_matrix", "per_class_metrics"],
                potential_risks=[
                    "Diagnostic inspection alone does not alter model predictions until follow-up changes are validated.",
                ],
                limitations=[
                    "Requires manual review of domain examples and cannot be verified solely from aggregate accuracy.",
                ],
                verification_procedure=(
                    "Document error modes across affected classes and verify targeted interventions on a stratified validation split."
                ),
                strategy_id=self.strategy_id,
                metadata={"strategy_warnings": strategy_warnings} if not has_freq_evidence else {},
            )
        )

        # Gate weighting & resampling strictly on actual Class Frequency Imbalance evidence
        if not has_freq_evidence:
            return recs

        freq_ids = issue_ids_of(freq_issues)
        freq_evidence = collect_issue_evidence(freq_issues)
        ratio_desc = f"imbalance ratio {max_ratio:.2f}x" if max_ratio is not None else "zero/low class support"

        # 2. Targeted data collection when support is low
        if low_support_classes:
            recs.append(
                Recommendation(
                    recommendation_id="targeted_data_collection",
                    title="Collect Additional Samples for Under-Represented Classes",
                    description=(
                        f"Acquire additional labeled examples for low-support classes ({', '.join(low_support_classes)}) "
                        "and verify stratified evaluation splits."
                    ),
                    related_issue_ids=freq_ids,
                    priority=base_prio,
                    expected_benefit=(
                        "Improves statistical reliability of evaluation estimates and provides richer "
                        "minority-class feature coverage during training."
                    ),
                    implementation_complexity=ImplementationComplexity.HIGH,
                    automation_level=AutomationSupportLevel.MANUAL,
                    suggested_action=(
                        f"Collect and label additional representative examples for {', '.join(low_support_classes)} using stratified splits."
                    ),
                    rationale=(
                        f"Triggered by {ratio_desc} and insufficient support in {low_support_classes}."
                    ),
                    supporting_evidence=freq_evidence,
                    required_inputs=["labeled_domain_data_pipeline"],
                    potential_risks=[
                        "Naive data scraping can introduce domain shift or label noise into minority classes.",
                    ],
                    limitations=[
                        "May be constrained by natural rarity in real-world populations.",
                    ],
                    verification_procedure=(
                        "Re-evaluate per-class support, macro-F1, and worst-class recall on a stratified held-out test set."
                    ),
                    strategy_id=self.strategy_id,
                )
            )

        # 3. Cost-sensitive class weighting (manual retraining)
        if max_ratio is not None:
            recs.append(
                Recommendation(
                    recommendation_id="class_weighting",
                    title="Evaluate Inverse-Frequency Class Weighting During Training",
                    description=(
                        "Re-weight the training loss inversely (or smoothed-inversely) to class frequencies "
                        "so minority-class errors carry proportional gradient signal."
                    ),
                    related_issue_ids=all_ids,
                    priority=RecommendationPriority.MEDIUM
                    if base_prio == RecommendationPriority.MEDIUM
                    else base_prio,
                    expected_benefit=(
                        "Reduces majority-prior bias in learned decision boundaries when skew drives missed detections."
                    ),
                    implementation_complexity=ImplementationComplexity.MEDIUM,
                    automation_level=AutomationSupportLevel.MANUAL,
                    suggested_action=(
                        "Retrain with smoothed class weights (e.g. inverse square-root frequency) and tune on validation data."
                    ),
                    rationale=(
                        f"Triggered by confirmed {ratio_desc} in class support counts; frequency weighting is "
                        "plausibly helpful but remains a hypothesis pending validation verification."
                    ),
                    supporting_evidence=all_evidence,
                    required_inputs=["training_pipeline", "training_class_counts"],
                    potential_risks=[
                        "Distorts output probability calibration (shifts predicted priors upward for minority classes).",
                        "Can increase false positives and reduce minority precision.",
                    ],
                    limitations=[
                        "Requires full model retraining and often requires post-hoc recalibration afterward.",
                    ],
                    verification_procedure=(
                        "Retrain on validation-monitored split and check balanced_accuracy, per-class recall/precision, and ECE."
                    ),
                    strategy_id=self.strategy_id,
                    contradicts=["majority_undersampling"],
                )
            )

        # 4. Resampling strategy (oversampling vs optional undersampling)
        recs.append(
            Recommendation(
                recommendation_id="resampling_strategy",
                title="Apply Stratified Resampling (Oversampling / Balanced Batching)",
                description=(
                    "Balance mini-batch or dataset class proportions during training via stratified "
                    "oversampling of minority classes."
                ),
                related_issue_ids=freq_ids,
                priority=RecommendationPriority.MEDIUM,
                expected_benefit=(
                    "Stabilizes gradient updates for minority classes without discarding majority-class examples."
                ),
                implementation_complexity=ImplementationComplexity.MEDIUM,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Use class-balanced batch sampling or cautious minority oversampling strictly inside the training split."
                ),
                rationale=(
                    f"Triggered by observed class frequency skew ({ratio_desc}). Stratified training resampling "
                    "addresses uneven gradient exposure while keeping validation/test splits unmodified."
                ),
                supporting_evidence=freq_evidence,
                required_inputs=["training_dataloader_or_split"],
                potential_risks=[
                    "Oversampling exact duplicates increases overfitting risk on minority samples.",
                    "Applying resampling before train/test splitting causes severe data leakage.",
                ],
                limitations=[
                    "Requires retraining and careful validation monitoring for minority memorization.",
                ],
                verification_procedure=(
                    "Compare validation generalization gap, macro-F1, and per-class F1 against un-resampled baseline."
                ),
                strategy_id=self.strategy_id,
                contradicts=["majority_undersampling"],
            )
        )

        if bool(cfg.get("enable_undersampling_option", False)):
            recs.append(
                Recommendation(
                    recommendation_id="majority_undersampling",
                    title="Apply Majority-Class Undersampling",
                    description="Subsample abundant majority classes during training to match minority prevalence.",
                    related_issue_ids=freq_ids,
                    priority=RecommendationPriority.LOW,
                    expected_benefit="Reduces training time and majority dominance in highly skewed datasets.",
                    implementation_complexity=ImplementationComplexity.MEDIUM,
                    automation_level=AutomationSupportLevel.MANUAL,
                    suggested_action="Downsample majority classes inside the training split only.",
                    rationale=f"Alternative resampling option triggered by {ratio_desc}.",
                    supporting_evidence=freq_evidence,
                    required_inputs=["training_split"],
                    potential_risks=["Discards potentially informative majority-class variation."],
                    limitations=["Can hurt overall accuracy and boundary precision when majority diversity matters."],
                    verification_procedure="Benchmark balanced accuracy and calibration on untouched validation split.",
                    strategy_id=self.strategy_id,
                    contradicts=["resampling_strategy", "class_weighting"],
                )
            )

        return recs
