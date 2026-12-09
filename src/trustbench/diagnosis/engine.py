"""Deterministic diagnosis orchestration engine."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Any

from trustbench.core.results import EvaluationResult
from trustbench.diagnosis.issue import (
    DiagnosisReport,
    DiagnosticContext,
    Issue,
    IssueSeverity,
)
from trustbench.diagnosis.registry import (
    DIAGNOSIS_RULE_REGISTRY,
    DiagnosticRule,
    RuleRegistry,
)


def _metric_unavailable_reason(metrics: dict[str, Any], metric_name: str) -> str | None:
    if metric_name not in metrics or metrics[metric_name] is None:
        return "missing"
    block = metrics[metric_name]
    if isinstance(block, dict):
        if block.get("skipped") is True:
            reason = block.get("reason")
            return f"skipped ({reason})" if reason else "skipped"
        if block.get("status") == "failed":
            return "failed during evaluation"
    return None


def _issue_sort_key(issue: Issue) -> tuple[int, float, str, str, str]:
    sev = issue.severity if isinstance(issue.severity, IssueSeverity) else IssueSeverity(issue.severity)
    cat = issue.category.value if isinstance(issue.category, Enum) else str(issue.category)
    return (-sev.rank, -issue.certainty, cat, issue.name.lower(), issue.issue_id)


def _deduplication_key(issue: Issue) -> str:
    if issue.dedup_key:
        return f"key:{issue.dedup_key}"
    cat = issue.category.value if isinstance(issue.category, Enum) else str(issue.category)
    return f"cat_name:{cat}:{issue.name.strip().lower()}"


def _deduplicate_issues(issues: list[Issue]) -> tuple[list[Issue], int]:
    """Merge duplicate or overlapping issues deterministically.

    Preserves the highest-priority issue (by severity rank, then certainty) for
    each duplicate group defined by ``issue_id`` or deduplication key.
    """
    if not issues:
        return [], 0

    ordered = sorted(issues, key=_issue_sort_key)
    kept: list[Issue] = []
    seen_ids: set[str] = set()
    by_dedup_key: dict[str, Issue] = {}
    suppressed_count = 0

    for issue in ordered:
        dkey = _deduplication_key(issue)
        duplicate_target: Issue | None = None

        if issue.issue_id in seen_ids:
            for existing in kept:
                if existing.issue_id == issue.issue_id:
                    duplicate_target = existing
                    break
        elif dkey in by_dedup_key:
            duplicate_target = by_dedup_key[dkey]

        if duplicate_target is not None:
            suppressed_count += 1
            suppressed = list(duplicate_target.metadata.get("suppressed_duplicates", []))
            suppressed.append(
                {
                    "issue_id": issue.issue_id,
                    "triggering_rule": issue.triggering_rule,
                    "certainty": issue.certainty,
                }
            )
            duplicate_target.metadata["suppressed_duplicates"] = suppressed
            continue

        seen_ids.add(issue.issue_id)
        by_dedup_key[dkey] = issue
        kept.append(issue)

    return kept, suppressed_count


class DiagnosisEngine:
    """Executes registered diagnostic rules against evaluation outputs.

    The engine is strictly read-only with respect to models, datasets, and
    ``EvaluationResult`` instances, and guarantees deterministic ordering,
    missing-metric resilience, and isolated rule execution.
    """

    def __init__(
        self,
        registry: RuleRegistry | None = None,
        *,
        enabled_rules: Sequence[str] | None = None,
        disabled_rules: Sequence[str] | None = None,
        rule_configs: dict[str, dict[str, Any]] | None = None,
        deduplicate: bool = True,
    ) -> None:
        self._registry = registry if registry is not None else DIAGNOSIS_RULE_REGISTRY
        self._enabled_rules: set[str] | None = set(enabled_rules) if enabled_rules is not None else None
        self._disabled_rules: set[str] = set(disabled_rules) if disabled_rules is not None else set()
        self._rule_configs: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (rule_configs or {}).items()
        }
        self._deduplicate = bool(deduplicate)

    @property
    def registry(self) -> RuleRegistry:
        """Rule registry inspected by this engine."""
        return self._registry

    def enable_rule(self, rule_id: str) -> None:
        """Enable *rule_id* on this engine instance."""
        self._disabled_rules.discard(rule_id)
        if self._enabled_rules is not None:
            self._enabled_rules.add(rule_id)

    def disable_rule(self, rule_id: str) -> None:
        """Disable *rule_id* on this engine instance."""
        self._disabled_rules.add(rule_id)
        if self._enabled_rules is not None:
            self._enabled_rules.discard(rule_id)

    def set_rule_config(self, rule_id: str, config: dict[str, Any]) -> None:
        """Set or replace configuration overrides for *rule_id*."""
        if not isinstance(config, dict):
            raise TypeError("config must be a dict.")
        self._rule_configs[rule_id] = dict(config)

    def get_rule_config(self, rule_id: str) -> dict[str, Any]:
        """Return a copy of configured overrides for *rule_id*."""
        return dict(self._rule_configs.get(rule_id, {}))

    def _is_rule_enabled(
        self,
        rule: DiagnosticRule,
        *,
        enabled_set: set[str] | None,
        disabled_set: set[str],
    ) -> tuple[bool, str | None]:
        if rule.rule_id in disabled_set:
            return False, "Rule disabled by configuration"
        if enabled_set is not None:
            if rule.rule_id not in enabled_set:
                return False, "Rule excluded by enabled_rules allowlist"
            return True, None
        if not rule.enabled_by_default:
            return False, "Rule disabled by default"
        return True, None

    def diagnose(
        self,
        result: EvaluationResult,
        *,
        context: DiagnosticContext | None = None,
        enabled_rules: Sequence[str] | None = None,
        disabled_rules: Sequence[str] | None = None,
        rule_configs: dict[str, dict[str, Any]] | None = None,
    ) -> DiagnosisReport:
        """Run applicable diagnostic rules and return a sorted :class:`DiagnosisReport`."""
        if not isinstance(result, EvaluationResult):
            raise TypeError(
                f"result must be an EvaluationResult, got {type(result).__name__}."
            )
        if context is not None and not isinstance(context, DiagnosticContext):
            raise TypeError(
                f"context must be a DiagnosticContext or None, got {type(context).__name__}."
            )

        warnings: list[str] = []
        executed_rules: list[str] = []
        skipped_rules: dict[str, str] = {}
        collected_issues: list[Issue] = []

        metrics = result.metrics if isinstance(result.metrics, dict) else {}
        if not isinstance(result.metrics, dict):
            warnings.append("EvaluationResult.metrics is not a dictionary; treating metrics as empty.")
        elif not metrics:
            warnings.append("EvaluationResult.metrics is empty; rules requiring metrics will be skipped.")

        total_samples = len(result.labels) if result.labels is not None else 0
        if total_samples == 0:
            warnings.append("EvaluationResult contains zero samples; diagnostic evidence may be insufficient.")

        effective_enabled = set(enabled_rules) if enabled_rules is not None else (
            set(self._enabled_rules) if self._enabled_rules is not None else None
        )
        effective_disabled = set(self._disabled_rules)
        if disabled_rules is not None:
            effective_disabled.update(disabled_rules)

        merged_configs: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in self._rule_configs.items()
        }
        if rule_configs:
            for rule_id, cfg in rule_configs.items():
                merged_configs.setdefault(rule_id, {}).update(cfg)

        rules = self._registry.get_all()
        registered_ids = {rule.rule_id for rule in rules}

        # Warn on unknown rule IDs specified by caller/configuration
        unknown_ids = sorted(
            (set(effective_enabled or ()) | effective_disabled | set(merged_configs.keys()))
            - registered_ids
        )
        for unknown_id in unknown_ids:
            warnings.append(f"Configured rule {unknown_id!r} is not registered.")

        if not rules:
            warnings.append("No diagnostic rules are registered in RuleRegistry.")

        for rule in rules:
            enabled, disable_reason = self._is_rule_enabled(
                rule,
                enabled_set=effective_enabled,
                disabled_set=effective_disabled,
            )
            if not enabled:
                skipped_rules[rule.rule_id] = disable_reason or "Rule is disabled"
                continue

            # Check required metric groups
            missing_details: list[str] = []
            for req_metric in rule.required_metrics:
                unavailable = _metric_unavailable_reason(metrics, req_metric)
                if unavailable is not None:
                    missing_details.append(f"{req_metric} ({unavailable})")
            if missing_details:
                reason = f"Missing or unavailable required metric(s): {', '.join(missing_details)}"
                skipped_rules[rule.rule_id] = reason
                warnings.append(f"Skipped rule {rule.rule_id!r}: {reason}")
                continue

            # Check required context
            if rule.requires_context and context is None:
                reason = "Missing required DiagnosticContext"
                skipped_rules[rule.rule_id] = reason
                warnings.append(f"Skipped rule {rule.rule_id!r}: {reason}")
                continue

            # Rule-level applicability check
            try:
                skip_reason = rule.check_applicability(result, context)
            except Exception as exc:  # noqa: BLE001
                reason = f"Applicability check failed ({type(exc).__name__}: {exc})"
                skipped_rules[rule.rule_id] = reason
                warnings.append(f"Rule {rule.rule_id!r} failed during applicability check: {exc}")
                continue

            if skip_reason is not None:
                skipped_rules[rule.rule_id] = skip_reason
                warnings.append(f"Skipped rule {rule.rule_id!r}: {skip_reason}")
                continue

            # Execute rule in isolation
            rule_cfg = merged_configs.get(rule.rule_id)
            try:
                raw_issues = rule.evaluate(result, context=context, config=rule_cfg)
            except Exception as exc:  # noqa: BLE001
                reason = f"Execution failed ({type(exc).__name__}: {exc})"
                skipped_rules[rule.rule_id] = reason
                warnings.append(f"Rule {rule.rule_id!r} failed during execution: {exc}")
                continue

            if raw_issues is None:
                raw_issues = []
            if not isinstance(raw_issues, (list, tuple)):
                reason = f"Invalid return type {type(raw_issues).__name__}; expected list of Issue"
                skipped_rules[rule.rule_id] = reason
                warnings.append(f"Rule {rule.rule_id!r} returned non-list result: {type(raw_issues).__name__}")
                continue

            valid_issues: list[Issue] = []
            invalid_items = 0
            for item in raw_issues:
                if isinstance(item, Issue):
                    valid_issues.append(item)
                else:
                    invalid_items += 1

            if invalid_items > 0:
                warnings.append(
                    f"Rule {rule.rule_id!r} emitted {invalid_items} invalid non-Issue item(s) which were ignored."
                )

            executed_rules.append(rule.rule_id)
            collected_issues.extend(valid_issues)

        deduplicated_count = 0
        if self._deduplicate:
            final_issues, deduplicated_count = _deduplicate_issues(collected_issues)
        else:
            final_issues = list(collected_issues)

        final_issues.sort(key=_issue_sort_key)

        return DiagnosisReport(
            issues=final_issues,
            executed_rules=executed_rules,
            skipped_rules=skipped_rules,
            warnings=warnings,
            metadata={
                "total_samples": total_samples,
                "rules_registered": len(rules),
                "rules_executed": len(executed_rules),
                "rules_skipped": len(skipped_rules),
                "deduplicated_count": deduplicated_count,
                "has_context": context is not None,
            },
        )
