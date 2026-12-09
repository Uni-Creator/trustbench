"""Calibration recommendation strategy (Phase 3)."""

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


class CalibrationRecommendationStrategy(RecommendationStrategy):
    """Recommends calibration remedies strictly gated by data/logit availability."""

    strategy_id = "calibration_strategy"
    name = "Calibration Recommendation Strategy"
    target_categories = (IssueCategory.CALIBRATION,)
    description = (
        "Generates calibration recommendations (temperature scaling when held-out "
        "calibration data and logits exist, calibration data collection, and calibrator evaluation)."
    )

    @property
    def default_config(self) -> dict[str, Any]:
        return {
            "min_calibration_samples": 30,
        }

    def generate(
        self,
        issues: Sequence[Issue],
        *,
        report: Any,
        context: RecommendationContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Recommendation]:
        del report
        cfg = self.merge_config(config)
        min_cal_samples = int(cfg["min_calibration_samples"])
        if min_cal_samples < 1:
            raise ValueError(f"min_calibration_samples must be >= 1, got {min_cal_samples}.")

        issue_ids = issue_ids_of(issues)
        evidence_list = collect_issue_evidence(issues)
        base_prio = highest_priority_from_issues(issues)

        ece_vals = [
            float(i.evidence["ece"])
            for i in issues
            if isinstance(i.evidence.get("ece"), (int, float))
        ]
        nll_vals = [
            float(i.evidence["observed_value"])
            for i in issues
            if i.evidence.get("triggered_metric") == "nll" and isinstance(i.evidence.get("observed_value"), (int, float))
        ]
        brier_vals = [
            float(i.evidence["observed_value"])
            for i in issues
            if i.evidence.get("triggered_metric") == "brier_score" and isinstance(i.evidence.get("observed_value"), (int, float))
        ]
        sample_counts = [
            int(i.evidence["sample_count"])
            for i in issues
            if isinstance(i.evidence.get("sample_count"), (int, float))
        ]
        observed_n = max(sample_counts) if sample_counts else None

        has_non_test_split = context is not None and context.has_non_test_tuning_split
        has_logits = context is not None and (context.has_logits is not False)
        enough_samples = observed_n is None or observed_n >= min_cal_samples

        evidence_summary_parts = []
        if ece_vals:
            evidence_summary_parts.append(f"max observed ECE={max(ece_vals):.4f}")
        if brier_vals:
            evidence_summary_parts.append(f"observed Brier={max(brier_vals):.4f}")
        if nll_vals:
            evidence_summary_parts.append(f"observed NLL={max(nll_vals):.4f}")
        evidence_summary = ", ".join(evidence_summary_parts) or "calibration metric degradation"

        recs: list[Recommendation] = []
        strategy_warnings: list[str] = []

        # 1. Temperature scaling ONLY when suitable non-test calibration data & logits exist
        if has_non_test_split and has_logits and enough_samples:
            recs.append(
                Recommendation(
                    recommendation_id="temperature_scaling",
                    title="Apply Post-Hoc Temperature Scaling",
                    description=(
                        "Fit a single scalar temperature parameter T > 0 on a held-out calibration "
                        "or validation split to minimize Negative Log-Likelihood without altering "
                        "class predictions."
                    ),
                    related_issue_ids=issue_ids,
                    priority=base_prio,
                    expected_benefit=(
                        "Reduces Expected Calibration Error (ECE) and NLL on in-distribution "
                        "predictions while preserving model weights and top-1 accuracy."
                    ),
                    implementation_complexity=ImplementationComplexity.LOW,
                    automation_level=AutomationSupportLevel.FULLY_AUTOMATED,
                    suggested_action=(
                        "Fit temperature T* on the dedicated calibration/validation split and wrap "
                        "the model without mutating original weights."
                    ),
                    rationale=(
                        f"Triggered by {evidence_summary}. A held-out non-test split and logit outputs "
                        "are confirmed available, making post-hoc temperature scaling safe and directly actionable."
                    ),
                    supporting_evidence=evidence_list,
                    required_inputs=["heldout_calibration_split", "model_logits"],
                    potential_risks=[
                        "Does not improve top-1 accuracy or underlying feature separability.",
                        "When T* < 1.0 sharpens probabilities on clean data, calibration under distribution shift can worsen.",
                    ],
                    limitations=[
                        "Assumes miscalibration is primarily a global logit temperature scale issue rather than class-conditional bias or covariate shift.",
                    ],
                    verification_procedure=(
                        "Re-evaluate the temperature-scaled wrapper on an untouched test split, verifying ECE/NLL improvement with unchanged accuracy."
                    ),
                    strategy_id=self.strategy_id,
                    remediation_id="temperature_scaling",
                )
            )
        else:
            missing_reasons = []
            if not has_non_test_split:
                missing_reasons.append("no held-out calibration/validation split confirmed")
            if context is not None and context.has_logits is False:
                missing_reasons.append("model does not expose raw logits")
            if not enough_samples:
                missing_reasons.append(f"sample_count ({observed_n}) < min_calibration_samples ({min_cal_samples})")
            reason_str = "; ".join(missing_reasons) if missing_reasons else "calibration prerequisites unavailable"
            strategy_warnings.append(
                f"Withheld automated temperature_scaling recommendation: {reason_str}."
            )

        # 2. Calibration data collection whenever held-out calibration split is absent or small
        if not has_non_test_split or not enough_samples:
            recs.append(
                Recommendation(
                    recommendation_id="calibration_data_collection",
                    title="Collect or Designate a Held-Out Calibration Split",
                    description=(
                        "Reserve or collect a stratified calibration/validation split strictly disjoint "
                        "from both training and final test sets before applying post-hoc calibration."
                    ),
                    related_issue_ids=issue_ids,
                    priority=base_prio,
                    expected_benefit=(
                        "Enables leak-free fitting and verification of post-hoc calibrators such as temperature scaling."
                    ),
                    implementation_complexity=ImplementationComplexity.MEDIUM,
                    automation_level=AutomationSupportLevel.MANUAL,
                    suggested_action=(
                        "Partition a representative validation/calibration split (>= 30 samples per bin/class where feasible) separate from the test set."
                    ),
                    rationale=(
                        f"Triggered by {evidence_summary}, while suitable calibration data could not be verified "
                        "(preventing safe temperature scaling without risking test-set leakage)."
                    ),
                    supporting_evidence=evidence_list,
                    required_inputs=["stratified_labeled_samples"],
                    potential_risks=[
                        "Reducing training data to carve out a calibration split may slightly affect base model accuracy.",
                    ],
                    limitations=[
                        "Collecting a clean calibration split alone does not mitigate miscalibration caused by distribution shifts.",
                    ],
                    verification_procedure=(
                        "Confirm disjoint sample IDs between training, calibration, and test splits prior to fitting calibration."
                    ),
                    strategy_id=self.strategy_id,
                    metadata={"strategy_warnings": strategy_warnings},
                )
            )

        # 3. Calibration method evaluation (non-parametric / multi-parameter alternatives)
        eval_prio = (
            RecommendationPriority.MEDIUM
            if base_prio.rank >= RecommendationPriority.HIGH.rank
            else RecommendationPriority.LOW
        )
        recs.append(
            Recommendation(
                recommendation_id="calibration_method_evaluation",
                title="Evaluate Alternative Post-Hoc Calibration Methods",
                description=(
                    "Benchmark multi-class calibrators (temperature scaling vs. vector scaling, "
                    "isotonic regression, or deep ensembles) using reliability diagrams and NLL/Brier."
                ),
                related_issue_ids=issue_ids,
                priority=eval_prio,
                expected_benefit=(
                    "Identifies whether miscalibration stems from global confidence scaling or "
                    "class-specific / non-monotonic distortions."
                ),
                implementation_complexity=ImplementationComplexity.MEDIUM,
                automation_level=AutomationSupportLevel.MANUAL,
                suggested_action=(
                    "Compare ECE, Adaptive ECE, Brier score, and NLL across candidate calibration methods on a validation split."
                ),
                rationale=(
                    f"Triggered by {evidence_summary}. Evaluating multiple calibrators helps determine whether "
                    "single-scalar scaling is sufficient or per-class/ensemble calibration is needed."
                ),
                supporting_evidence=evidence_list,
                required_inputs=["validation_probabilities_or_logits", "validation_labels"],
                potential_risks=[
                    "Expressive calibrators (e.g., matrix scaling, unregularized isotonic) can overfit small validation sets.",
                ],
                limitations=[
                    "Post-hoc recalibration cannot recover lost discriminative signal when Brier/NLL elevation is driven by low accuracy.",
                ],
                verification_procedure=(
                    "Evaluate each candidate calibrator on an independent held-out test split and compare ECE, NLL, and Brier score."
                ),
                strategy_id=self.strategy_id,
                metadata={"strategy_warnings": strategy_warnings} if not recs else {},
            )
        )

        return recs
