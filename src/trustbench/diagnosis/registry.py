"""Diagnostic rule contracts and deterministic rule registry."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from trustbench.diagnosis.issue import (
    DiagnosticContext,
    Issue,
    IssueCategory,
    IssueSeverity,
)

if TYPE_CHECKING:
    from trustbench.core.results import EvaluationResult


class RuleRegistrationError(ValueError):
    """Raised when diagnostic rule registration fails or violates contracts."""


@dataclass(frozen=True)
class RuleMetadata:
    """Metadata describing a registered diagnostic rule."""

    rule_id: str
    name: str
    category: IssueCategory
    description: str = ""
    required_metrics: tuple[str, ...] = ()
    requires_context: bool = False
    enabled_by_default: bool = True
    tags: tuple[str, ...] = ()
    default_config: dict[str, Any] = field(default_factory=dict)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "issue"


class DiagnosticRule(ABC):
    """Abstract base class for framework-independent diagnostic rules.

    Subclasses inspect ``EvaluationResult`` and optional ``DiagnosticContext``
    without mutating models or datasets, returning structured :class:`Issue`
    instances backed by quantitative evidence.
    """

    rule_id: str
    name: str
    category: IssueCategory = IssueCategory.OTHER
    description: str = ""
    required_metrics: tuple[str, ...] = ()
    requires_context: bool = False
    enabled_by_default: bool = True
    tags: tuple[str, ...] = ()

    @property
    def default_config(self) -> dict[str, Any]:
        """Default threshold/behavior configuration for this rule."""
        return {}

    @property
    def metadata(self) -> RuleMetadata:
        """Structured metadata snapshot for registry inspection."""
        category = (
            self.category
            if isinstance(self.category, IssueCategory)
            else IssueCategory(str(self.category).strip().lower())
        )
        return RuleMetadata(
            rule_id=self.rule_id,
            name=self.name,
            category=category,
            description=self.description,
            required_metrics=tuple(self.required_metrics),
            requires_context=bool(self.requires_context),
            enabled_by_default=bool(self.enabled_by_default),
            tags=tuple(self.tags),
            default_config=dict(self.default_config),
        )

    def check_applicability(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
    ) -> str | None:
        """Return ``None`` if the rule can run, or a human-readable skip reason."""
        del result, context
        return None

    @abstractmethod
    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        """Execute diagnostic checks and return zero or more :class:`Issue` items."""

    def merge_config(self, config: dict[str, Any] | None) -> dict[str, Any]:
        """Merge caller overrides onto ``default_config`` without mutating either."""
        merged = dict(self.default_config)
        if config:
            merged.update(config)
        return merged

    def build_issue(
        self,
        *,
        name: str,
        severity: IssueSeverity | str,
        certainty: float,
        explanation: str,
        evidence: dict[str, Any],
        possible_causes: list[str] | None = None,
        related_recommendations: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        issue_id: str | None = None,
        category: IssueCategory | str | None = None,
        dedup_key: str | None = None,
    ) -> Issue:
        """Construct a validated :class:`Issue` stamped with this rule's ID."""
        resolved_id = issue_id or f"{self.rule_id}:{_slugify(name)}"
        return Issue(
            issue_id=resolved_id,
            name=name,
            category=category if category is not None else self.category,
            severity=severity,
            certainty=certainty,
            explanation=explanation,
            evidence=evidence,
            triggering_rule=self.rule_id,
            possible_causes=possible_causes or [],
            related_recommendations=related_recommendations or [],
            metadata=metadata or {},
            dedup_key=dedup_key,
        )


class FunctionDiagnosticRule(DiagnosticRule):
    """Adapter wrapping a diagnostic callable into a :class:`DiagnosticRule`."""

    def __init__(
        self,
        *,
        rule_id: str,
        name: str,
        fn: Callable[[EvaluationResult, DiagnosticContext | None, dict[str, Any]], list[Issue]],
        category: IssueCategory | str = IssueCategory.OTHER,
        description: str = "",
        required_metrics: tuple[str, ...] = (),
        requires_context: bool = False,
        enabled_by_default: bool = True,
        default_config: dict[str, Any] | None = None,
        tags: tuple[str, ...] = (),
    ) -> None:
        if not callable(fn):
            raise RuleRegistrationError(f"Rule function for {rule_id!r} must be callable.")
        self.rule_id = rule_id
        self.name = name
        self._fn = fn
        self.category = (
            category
            if isinstance(category, IssueCategory)
            else IssueCategory(str(category).strip().lower())
        )
        self.description = description
        self.required_metrics = tuple(required_metrics)
        self.requires_context = requires_context
        self.enabled_by_default = enabled_by_default
        self._default_config = dict(default_config or {})
        self.tags = tuple(tags)

    @property
    def default_config(self) -> dict[str, Any]:
        return dict(self._default_config)

    def evaluate(
        self,
        result: EvaluationResult,
        context: DiagnosticContext | None = None,
        config: dict[str, Any] | None = None,
    ) -> list[Issue]:
        merged = self.merge_config(config)
        return self._fn(result, context, merged)


def _validate_rule_instance(rule: Any) -> DiagnosticRule:
    if not isinstance(rule, DiagnosticRule):
        raise RuleRegistrationError(
            f"Expected a DiagnosticRule instance, got {type(rule).__name__}."
        )
    rule_id = getattr(rule, "rule_id", None)
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise RuleRegistrationError("DiagnosticRule.rule_id must be a non-empty string.")
    name = getattr(rule, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise RuleRegistrationError(f"DiagnosticRule {rule_id!r} must have a non-empty 'name'.")
    return rule


class RuleRegistry:
    """Registry managing diagnostic rules with duplicate protection and deterministic lookup."""

    def __init__(self) -> None:
        self._rules: dict[str, DiagnosticRule] = {}

    def register(
        self,
        rule: DiagnosticRule,
        *,
        overwrite: bool = False,
    ) -> DiagnosticRule:
        """Register a :class:`DiagnosticRule` instance."""
        validated = _validate_rule_instance(rule)
        rule_id = validated.rule_id.strip()

        if rule_id in self._rules and not overwrite:
            raise RuleRegistrationError(
                f"Diagnostic rule {rule_id!r} is already registered. "
                "Set overwrite=True to replace it."
            )

        self._rules[rule_id] = validated
        return validated

    def register_function(
        self,
        rule_id: str,
        fn: Callable[[EvaluationResult, DiagnosticContext | None, dict[str, Any]], list[Issue]] | None = None,
        *,
        name: str | None = None,
        category: IssueCategory | str = IssueCategory.OTHER,
        description: str = "",
        required_metrics: tuple[str, ...] = (),
        requires_context: bool = False,
        enabled_by_default: bool = True,
        default_config: dict[str, Any] | None = None,
        tags: tuple[str, ...] = (),
        overwrite: bool = False,
    ) -> Any:
        """Register a standalone diagnostic callable as a :class:`DiagnosticRule`."""
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise RuleRegistrationError("rule_id must be a non-empty string.")
        clean_id = rule_id.strip()

        def decorator(
            func: Callable[[EvaluationResult, DiagnosticContext | None, dict[str, Any]], list[Issue]],
        ) -> Callable[[EvaluationResult, DiagnosticContext | None, dict[str, Any]], list[Issue]]:
            rule = FunctionDiagnosticRule(
                rule_id=clean_id,
                name=name or clean_id,
                fn=func,
                category=category,
                description=description or getattr(func, "__doc__", "") or "",
                required_metrics=required_metrics,
                requires_context=requires_context,
                enabled_by_default=enabled_by_default,
                default_config=default_config,
                tags=tags,
            )
            self.register(rule, overwrite=overwrite)
            return func

        if fn is not None:
            return decorator(fn)
        return decorator

    def unregister(self, rule_id: str) -> bool:
        """Remove a registered rule by ID. Returns ``True`` if removed."""
        if rule_id in self._rules:
            del self._rules[rule_id]
            return True
        return False

    def get(self, rule_id: str) -> DiagnosticRule | None:
        """Return registered rule by ID, or ``None`` if missing."""
        return self._rules.get(rule_id)

    def is_registered(self, rule_id: str) -> bool:
        """Return ``True`` if *rule_id* is registered."""
        return rule_id in self._rules

    def get_all(self) -> list[DiagnosticRule]:
        """Return all registered rules sorted deterministically by ``rule_id``."""
        return [self._rules[key] for key in sorted(self._rules)]

    def list_rules(self) -> dict[str, RuleMetadata]:
        """Return sorted mapping of ``rule_id`` to :class:`RuleMetadata`."""
        return {key: self._rules[key].metadata for key in sorted(self._rules)}

    def clear(self) -> None:
        """Remove all rules from the registry."""
        self._rules.clear()


DIAGNOSIS_RULE_REGISTRY = RuleRegistry()


def register_rule(
    rule: DiagnosticRule,
    *,
    overwrite: bool = False,
) -> DiagnosticRule:
    """Register a :class:`DiagnosticRule` in the global diagnosis registry."""
    return DIAGNOSIS_RULE_REGISTRY.register(rule, overwrite=overwrite)


def unregister_rule(rule_id: str) -> bool:
    """Unregister a diagnostic rule from the global registry."""
    return DIAGNOSIS_RULE_REGISTRY.unregister(rule_id)


def get_registered_rule(rule_id: str) -> DiagnosticRule | None:
    """Retrieve a registered diagnostic rule by ID."""
    return DIAGNOSIS_RULE_REGISTRY.get(rule_id)


def list_registered_rules() -> dict[str, RuleMetadata]:
    """List all registered diagnostic rules and their metadata."""
    return DIAGNOSIS_RULE_REGISTRY.list_rules()
