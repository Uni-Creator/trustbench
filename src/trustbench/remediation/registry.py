"""Remediation strategy contracts and deterministic registry (Phase 4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from trustbench.remediation.remediation import (
    RemediationData,
    RemediationPreview,
    RemediationResult,
)

if TYPE_CHECKING:
    from trustbench.core.protocols import ModelAdapter


class RemediationRegistrationError(ValueError):
    """Raised when remediation registration fails or violates contracts."""


@dataclass(frozen=True)
class RemediationStrategyMetadata:
    """Metadata describing a registered remediation strategy."""

    remediation_id: str
    strategy_id: str
    name: str
    description: str = ""
    supported_recommendations: tuple[str, ...] = ()
    requires_approval: bool = True
    default_config: dict[str, Any] = field(default_factory=dict)


def extract_model_identity(model: Any) -> dict[str, Any]:
    """Capture immutable identifying metadata for an input model or adapter."""
    identity: dict[str, Any] = {
        "model_class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
        "instance_id": id(model),
        "num_classes": getattr(model, "num_classes", None),
        "supports_predict_proba": bool(getattr(model, "supports_predict_proba", False)),
        "supports_predict_logits": bool(getattr(model, "supports_predict_logits", False)),
    }
    name = getattr(model, "model_name", None)
    if isinstance(name, str) and name.strip():
        identity["model_name"] = name.strip()
    return identity


class RemediationStrategy(ABC):
    """Abstract base class for previewable, non-mutating model remediations."""

    remediation_id: str
    strategy_id: str
    name: str
    description: str = ""
    supported_recommendations: tuple[str, ...] = ()
    requires_approval: bool = True

    @property
    def default_config(self) -> dict[str, Any]:
        """Default strategy hyperparameters."""
        return {}

    @property
    def metadata(self) -> RemediationStrategyMetadata:
        """Structured metadata snapshot for inspection."""
        return RemediationStrategyMetadata(
            remediation_id=self.remediation_id,
            strategy_id=self.strategy_id,
            name=self.name,
            description=self.description,
            supported_recommendations=tuple(self.supported_recommendations),
            requires_approval=bool(self.requires_approval),
            default_config=dict(self.default_config),
        )

    def merge_config(self, config: dict[str, Any] | None) -> dict[str, Any]:
        """Merge caller overrides onto ``default_config`` without mutation."""
        merged = dict(self.default_config)
        if config:
            merged.update(config)
        return merged

    @abstractmethod
    def check_applicability(
        self,
        model: ModelAdapter,
        data: RemediationData | None,
        *,
        config: dict[str, Any] | None = None,
    ) -> str | None:
        """Return None if applicable, else a human-readable skip reason."""

    @abstractmethod
    def preview(
        self,
        model: ModelAdapter,
        data: RemediationData | None,
        *,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationPreview:
        """Return a dry-run preview of proposed changes without executing fitting."""

    @abstractmethod
    def apply(
        self,
        model: ModelAdapter,
        data: RemediationData,
        *,
        related_recommendation_ids: list[str] | None = None,
        related_issue_ids: list[str] | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationResult:
        """Fit remediation on *data* and return a separate wrapped model without mutating *model*."""


class RemediationRegistry:
    """Registry managing available automated remediation strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, RemediationStrategy] = {}

    def register(
        self,
        strategy: RemediationStrategy,
        *,
        overwrite: bool = False,
    ) -> RemediationStrategy:
        """Register a :class:`RemediationStrategy` instance keyed by ``remediation_id``."""
        if not isinstance(strategy, RemediationStrategy):
            raise RemediationRegistrationError(
                f"Expected RemediationStrategy instance, got {type(strategy).__name__}."
            )
        rid = getattr(strategy, "remediation_id", None)
        if not isinstance(rid, str) or not rid.strip():
            raise RemediationRegistrationError("remediation_id must be a non-empty string.")
        rid = rid.strip()
        sid = getattr(strategy, "strategy_id", None)
        if not isinstance(sid, str) or not sid.strip():
            raise RemediationRegistrationError(f"Remediation {rid!r} must define a non-empty strategy_id.")

        if rid in self._strategies and not overwrite:
            raise RemediationRegistrationError(
                f"Remediation {rid!r} is already registered. Set overwrite=True to replace it."
            )
        self._strategies[rid] = strategy
        return strategy

    def unregister(self, remediation_id: str) -> bool:
        """Remove a remediation strategy by ID."""
        if remediation_id in self._strategies:
            del self._strategies[remediation_id]
            return True
        return False

    def get(self, remediation_id: str) -> RemediationStrategy | None:
        """Retrieve a registered strategy by ID, or None if missing."""
        return self._strategies.get(remediation_id)

    def is_registered(self, remediation_id: str) -> bool:
        """Return True if *remediation_id* is registered."""
        return remediation_id in self._strategies

    def get_all(self) -> list[RemediationStrategy]:
        """Return all strategies sorted deterministically by ``remediation_id``."""
        return [self._strategies[k] for k in sorted(self._strategies)]

    def list_remediations(self) -> dict[str, RemediationStrategyMetadata]:
        """Return sorted mapping of ``remediation_id`` to metadata."""
        return {k: self._strategies[k].metadata for k in sorted(self._strategies)}

    def clear(self) -> None:
        """Clear all registered remediations."""
        self._strategies.clear()


REMEDIATION_REGISTRY = RemediationRegistry()


def register_remediation(
    strategy: RemediationStrategy,
    *,
    overwrite: bool = False,
) -> RemediationStrategy:
    """Register a remediation strategy in the global registry."""
    return REMEDIATION_REGISTRY.register(strategy, overwrite=overwrite)


def unregister_remediation(remediation_id: str) -> bool:
    """Unregister a remediation strategy from the global registry."""
    return REMEDIATION_REGISTRY.unregister(remediation_id)


def get_registered_remediation(remediation_id: str) -> RemediationStrategy | None:
    """Retrieve a registered remediation strategy by ID."""
    return REMEDIATION_REGISTRY.get(remediation_id)


def list_registered_remediations() -> dict[str, RemediationStrategyMetadata]:
    """List all registered remediation strategies."""
    return REMEDIATION_REGISTRY.list_remediations()
