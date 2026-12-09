"""Recommendation strategy contracts and deterministic registry (Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from trustbench.diagnosis.issue import DiagnosisReport, Issue, IssueCategory
from trustbench.recommendations.recommendation import (
    Recommendation,
    RecommendationContext,
    RecommendationPriority,
)


class StrategyRegistrationError(ValueError):
    """Raised when recommendation strategy registration fails."""


@dataclass(frozen=True)
class StrategyMetadata:
    """Metadata describing a registered recommendation strategy."""

    strategy_id: str
    name: str
    target_categories: tuple[IssueCategory, ...]
    description: str = ""
    enabled_by_default: bool = True
    default_config: dict[str, Any] = field(default_factory=dict)


def issue_severity_to_priority(severity_value: str) -> RecommendationPriority:
    """Map an IssueSeverity string deterministically to a baseline RecommendationPriority."""
    normalized = severity_value.strip().lower()
    mapping = {
        "critical": RecommendationPriority.CRITICAL,
        "high": RecommendationPriority.HIGH,
        "medium": RecommendationPriority.MEDIUM,
        "low": RecommendationPriority.LOW,
        "informational": RecommendationPriority.INFORMATIONAL,
    }
    return mapping.get(normalized, RecommendationPriority.MEDIUM)


class RecommendationStrategy(ABC):
    """Abstract base class mapping diagnosed issues to actionable recommendations."""

    strategy_id: str
    name: str
    target_categories: tuple[IssueCategory, ...] = ()
    description: str = ""
    enabled_by_default: bool = True

    @property
    def default_config(self) -> dict[str, Any]:
        """Default strategy configuration."""
        return {}

    @property
    def metadata(self) -> StrategyMetadata:
        """Structured metadata snapshot for inspection."""
        return StrategyMetadata(
            strategy_id=self.strategy_id,
            name=self.name,
            target_categories=tuple(self.target_categories),
            description=self.description,
            enabled_by_default=bool(self.enabled_by_default),
            default_config=dict(self.default_config),
        )

    def matching_issues(self, report: DiagnosisReport) -> list[Issue]:
        """Select issues from *report* matching ``target_categories``."""
        if not self.target_categories:
            return list(report.issues)
        targets = set(self.target_categories)
        return [issue for issue in report.issues if issue.category in targets]

    def check_applicability(
        self,
        issues: Sequence[Issue],
        *,
        report: DiagnosisReport,
        context: RecommendationContext | None = None,
    ) -> str | None:
        """Return None if strategy can run, else human-readable skip reason."""
        del report, context
        if not issues:
            return "No matching diagnosed issues."
        return None

    def merge_config(self, config: dict[str, Any] | None) -> dict[str, Any]:
        """Merge caller overrides onto ``default_config`` without mutation."""
        merged = dict(self.default_config)
        if config:
            merged.update(config)
        return merged

    @abstractmethod
    def generate(
        self,
        issues: Sequence[Issue],
        *,
        report: DiagnosisReport,
        context: RecommendationContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Recommendation]:
        """Generate recommendations for the matched diagnostic issues."""


class RecommendationRegistry:
    """Registry storing recommendation strategies with deterministic lookup."""

    def __init__(self) -> None:
        self._strategies: dict[str, RecommendationStrategy] = {}

    def register(
        self,
        strategy: RecommendationStrategy,
        *,
        overwrite: bool = False,
    ) -> RecommendationStrategy:
        """Register a :class:`RecommendationStrategy` instance."""
        if not isinstance(strategy, RecommendationStrategy):
            raise StrategyRegistrationError(
                f"Expected RecommendationStrategy instance, got {type(strategy).__name__}."
            )
        sid = getattr(strategy, "strategy_id", None)
        if not isinstance(sid, str) or not sid.strip():
            raise StrategyRegistrationError("strategy_id must be a non-empty string.")
        sid = sid.strip()
        name = getattr(strategy, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise StrategyRegistrationError(f"Strategy {sid!r} must define a non-empty name.")

        if sid in self._strategies and not overwrite:
            raise StrategyRegistrationError(
                f"Recommendation strategy {sid!r} is already registered. "
                "Set overwrite=True to replace it."
            )
        self._strategies[sid] = strategy
        return strategy

    def unregister(self, strategy_id: str) -> bool:
        """Remove a registered strategy by ID."""
        if strategy_id in self._strategies:
            del self._strategies[strategy_id]
            return True
        return False

    def get(self, strategy_id: str) -> RecommendationStrategy | None:
        """Return strategy by ID, or None if not registered."""
        return self._strategies.get(strategy_id)

    def is_registered(self, strategy_id: str) -> bool:
        """Return True if *strategy_id* is registered."""
        return strategy_id in self._strategies

    def get_all(self) -> list[RecommendationStrategy]:
        """Return all strategies sorted deterministically by ``strategy_id``."""
        return [self._strategies[k] for k in sorted(self._strategies)]

    def list_strategies(self) -> dict[str, StrategyMetadata]:
        """Return sorted mapping of ``strategy_id`` to :class:`StrategyMetadata`."""
        return {k: self._strategies[k].metadata for k in sorted(self._strategies)}

    def clear(self) -> None:
        """Clear all registered strategies."""
        self._strategies.clear()


RECOMMENDATION_REGISTRY = RecommendationRegistry()


def register_strategy(
    strategy: RecommendationStrategy,
    *,
    overwrite: bool = False,
) -> RecommendationStrategy:
    """Register a strategy in the global recommendation registry."""
    return RECOMMENDATION_REGISTRY.register(strategy, overwrite=overwrite)


def unregister_strategy(strategy_id: str) -> bool:
    """Unregister a strategy from the global recommendation registry."""
    return RECOMMENDATION_REGISTRY.unregister(strategy_id)


def get_registered_strategy(strategy_id: str) -> RecommendationStrategy | None:
    """Retrieve a registered recommendation strategy by ID."""
    return RECOMMENDATION_REGISTRY.get(strategy_id)


def list_registered_strategies() -> dict[str, StrategyMetadata]:
    """List all registered recommendation strategies."""
    return RECOMMENDATION_REGISTRY.list_strategies()
