"""Approval-gated, non-mutating remediation execution engine (Phase 4)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trustbench.recommendations.recommendation import (
    AutomationSupportLevel,
    Recommendation,
)
from trustbench.remediation.registry import (
    REMEDIATION_REGISTRY,
    RemediationRegistry,
    RemediationStrategyMetadata,
    extract_model_identity,
)
from trustbench.remediation.remediation import (
    RemediationData,
    RemediationPreview,
    RemediationResult,
    RemediationStatus,
    validate_fitting_split_name,
)

if TYPE_CHECKING:
    from trustbench.core.protocols import ModelAdapter


class RemediationApprovalError(PermissionError):
    """Raised when remediation execution is attempted without explicit user approval."""


def _link_metadata(
    recommendation: Recommendation | None,
    related_recommendation_ids: list[str] | None,
    related_issue_ids: list[str] | None,
) -> tuple[list[str], list[str]]:
    rec_ids = list(related_recommendation_ids or [])
    issue_ids = list(related_issue_ids or [])
    if recommendation is not None:
        if recommendation.recommendation_id not in rec_ids:
            rec_ids.append(recommendation.recommendation_id)
        for iid in recommendation.related_issue_ids:
            if iid not in issue_ids:
                issue_ids.append(iid)
    return rec_ids, issue_ids


class RemediationEngine:
    """Orchestrates discovery, applicability checking, previewing, and approved execution."""

    def __init__(self, registry: RemediationRegistry | None = None) -> None:
        self._registry = registry if registry is not None else REMEDIATION_REGISTRY

    @property
    def registry(self) -> RemediationRegistry:
        """Registry inspected by this engine."""
        return self._registry

    def list_available(self) -> dict[str, RemediationStrategyMetadata]:
        """List all registered remediation strategies."""
        return self._registry.list_remediations()

    def is_applicable(
        self,
        remediation_id: str,
        model: ModelAdapter,
        data: RemediationData | None,
        *,
        config: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        """Check whether *remediation_id* can safely apply to *model* and *data*."""
        strategy = self._registry.get(remediation_id)
        if strategy is None:
            return False, f"Unknown remediation {remediation_id!r}."
        try:
            reason = strategy.check_applicability(model, data, config=config)
        except Exception as exc:  # noqa: BLE001
            return False, f"Applicability check error ({type(exc).__name__}: {exc})"
        return (reason is None), reason

    def preview(
        self,
        remediation_id: str,
        model: ModelAdapter,
        data: RemediationData | None = None,
        *,
        recommendation: Recommendation | None = None,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationPreview:
        """Generate a dry-run preview without modifying *model* or fitting parameters."""
        rec_ids, issue_ids = _link_metadata(
            recommendation, related_recommendation_ids, related_issue_ids
        )
        strategy = self._registry.get(remediation_id)
        if strategy is None:
            return RemediationPreview(
                remediation_id=remediation_id,
                strategy_id="unregistered",
                applicable=False,
                description=f"Remediation {remediation_id!r} is not registered.",
                model_identity=extract_model_identity(model),
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                skip_reason=f"Unknown remediation {remediation_id!r}.",
                warnings=[f"Remediation {remediation_id!r} is not registered."],
            )
        return strategy.preview(
            model,
            data,
            related_recommendation_ids=rec_ids,
            related_issue_ids=issue_ids,
            config=config,
        )

    def apply(
        self,
        remediation_id: str,
        model: ModelAdapter,
        data: RemediationData | None,
        *,
        approve: bool = False,
        recommendation: Recommendation | None = None,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> RemediationResult:
        """Apply *remediation_id* strictly with explicit ``approve=True`` without mutating *model*."""
        if approve is not True:
            raise RemediationApprovalError(
                f"Remediation {remediation_id!r} requires explicit user approval (approve=True)."
            )

        rec_ids, issue_ids = _link_metadata(
            recommendation, related_recommendation_ids, related_issue_ids
        )
        model_id = extract_model_identity(model)

        if recommendation is not None and recommendation.automation_level != AutomationSupportLevel.FULLY_AUTOMATED:
            auto_val = getattr(recommendation.automation_level, "value", recommendation.automation_level)
            err = (
                f"Recommendation {recommendation.recommendation_id!r} has automation_level="
                f"{auto_val!r} and requires manual intervention."
            )
            if raise_on_error:
                raise ValueError(err)
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id="manual_only",
                status=RemediationStatus.SKIPPED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                skip_reason=err,
                warnings=[err],
            )

        strategy = self._registry.get(remediation_id)
        if strategy is None:
            err = f"Unknown remediation {remediation_id!r}."
            if raise_on_error:
                raise KeyError(err)
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id="unregistered",
                status=RemediationStatus.FAILED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                error=err,
                warnings=[err],
            )

        if data is None:
            skip_msg = f"Missing RemediationData required for {remediation_id!r}."
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id=strategy.strategy_id,
                status=RemediationStatus.SKIPPED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                skip_reason=skip_msg,
                warnings=[skip_msg],
            )

        if not isinstance(data, RemediationData):
            err = f"data must be a RemediationData instance, got {type(data).__name__}."
            if raise_on_error:
                raise TypeError(err)
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id=strategy.strategy_id,
                status=RemediationStatus.FAILED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                error=err,
                warnings=[err],
            )

        # Re-validate fitting split even if an existing object was mutated
        try:
            validate_fitting_split_name(data.split_name)
        except ValueError as exc:
            if raise_on_error:
                raise
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id=strategy.strategy_id,
                status=RemediationStatus.FAILED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                dataset_metadata={"split_name": data.split_name},
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                error=str(exc),
                warnings=[str(exc)],
            )

        # Applicability check
        skip_reason = strategy.check_applicability(model, data, config=config)
        if skip_reason is not None:
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id=strategy.strategy_id,
                status=RemediationStatus.SKIPPED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                dataset_metadata={"split_name": data.split_name, **data.metadata},
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                skip_reason=skip_reason,
                warnings=[f"Skipped remediation {remediation_id!r}: {skip_reason}"],
            )

        # Execute fix with failure isolation
        try:
            return strategy.apply(
                model,
                data,
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                config=config,
            )
        except Exception as exc:
            if raise_on_error:
                raise
            return RemediationResult(
                remediation_id=remediation_id,
                strategy_id=strategy.strategy_id,
                status=RemediationStatus.FAILED,
                approved=True,
                original_model_preserved=True,
                model_identity=model_id,
                dataset_metadata={"split_name": data.split_name, **data.metadata},
                related_recommendation_ids=rec_ids,
                related_issue_ids=issue_ids,
                error=f"{type(exc).__name__}: {exc}",
                warnings=[f"Remediation {remediation_id!r} failed safely: {exc}"],
            )
