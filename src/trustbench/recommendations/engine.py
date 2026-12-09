"""Deterministic recommendation orchestration engine (Phase 3)."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from trustbench.diagnosis.issue import DiagnosisReport
from trustbench.recommendations.recommendation import (
    ImplementationComplexity,
    Recommendation,
    RecommendationContext,
    RecommendationPriority,
    RecommendationReport,
)
from trustbench.recommendations.registry import (
    RECOMMENDATION_REGISTRY,
    RecommendationRegistry,
    RecommendationStrategy,
)


def _coerce_priority(val: RecommendationPriority | str) -> RecommendationPriority:
    if isinstance(val, RecommendationPriority):
        return val
    if isinstance(val, str):
        return RecommendationPriority(val.strip().lower())
    raise TypeError(f"priority must be RecommendationPriority or str, got {type(val).__name__}.")


def _recommendation_sort_key(rec: Recommendation) -> tuple[int, int, int, int, str]:
    prio = _coerce_priority(rec.priority)
    comp = (
        rec.implementation_complexity
        if isinstance(rec.implementation_complexity, ImplementationComplexity)
        else ImplementationComplexity(str(rec.implementation_complexity))
    )
    return (
        -prio.rank,
        -int(rec.is_automatically_actionable),
        -len(rec.related_issue_ids),
        comp.rank,
        rec.recommendation_id,
    )


def _merge_recommendations(items: list[Recommendation]) -> tuple[list[Recommendation], int]:
    """Merge recommendations sharing ``recommendation_id`` without mutating inputs."""
    grouped: dict[str, list[Recommendation]] = {}
    for rec in items:
        grouped.setdefault(rec.recommendation_id, []).append(rec)

    merged: list[Recommendation] = []
    merged_count = 0

    for rec_id in sorted(grouped.keys()):
        group = sorted(grouped[rec_id], key=_recommendation_sort_key)
        if len(group) == 1:
            merged.append(copy.deepcopy(group[0]))
            continue

        merged_count += len(group) - 1
        primary = copy.deepcopy(group[0])
        seen_issues = list(primary.related_issue_ids)
        seen_evidence = [dict(e) for e in primary.supporting_evidence]
        seen_inputs = list(primary.required_inputs)
        seen_risks = list(primary.potential_risks)
        seen_limitations = list(primary.limitations)
        seen_contradicts = list(primary.contradicts)
        rationale_parts = [primary.rationale]
        best_prio = _coerce_priority(primary.priority)

        for other in group[1:]:
            other_prio = _coerce_priority(other.priority)
            if other_prio.rank > best_prio.rank:
                best_prio = other_prio

            for iid in other.related_issue_ids:
                if iid not in seen_issues:
                    seen_issues.append(iid)
            for ev in other.supporting_evidence:
                if ev not in seen_evidence:
                    seen_evidence.append(dict(ev))
            for inp in other.required_inputs:
                if inp not in seen_inputs:
                    seen_inputs.append(inp)
            for rsk in other.potential_risks:
                if rsk not in seen_risks:
                    seen_risks.append(rsk)
            for lim in other.limitations:
                if lim not in seen_limitations:
                    seen_limitations.append(lim)
            for c_id in other.contradicts:
                if c_id not in seen_contradicts:
                    seen_contradicts.append(c_id)
            if other.rationale not in rationale_parts:
                rationale_parts.append(other.rationale)

        primary.priority = best_prio
        primary.related_issue_ids = seen_issues
        primary.supporting_evidence = seen_evidence
        primary.required_inputs = seen_inputs
        primary.potential_risks = seen_risks
        primary.limitations = seen_limitations
        primary.contradicts = seen_contradicts
        primary.rationale = " ".join(rationale_parts)
        primary.metadata["merged_occurrences"] = len(group)
        merged.append(primary)

    return merged, merged_count


def _resolve_contradictions(
    items: list[Recommendation],
) -> tuple[list[Recommendation], list[dict[str, Any]]]:
    """Suppress lower-priority recommendations that contradict higher-priority ones."""
    ordered = sorted(items, key=_recommendation_sort_key)
    kept: list[Recommendation] = []
    suppressed: list[dict[str, Any]] = []

    for candidate in ordered:
        conflict_with: Recommendation | None = None
        for existing in kept:
            if (
                candidate.recommendation_id in existing.contradicts
                or existing.recommendation_id in candidate.contradicts
            ):
                conflict_with = existing
                break

        if conflict_with is not None:
            suppressed.append(
                {
                    "suppressed_id": candidate.recommendation_id,
                    "kept_id": conflict_with.recommendation_id,
                    "reason": (
                        f"{candidate.recommendation_id!r} contradicts higher-priority "
                        f"recommendation {conflict_with.recommendation_id!r}."
                    ),
                }
            )
            continue

        kept.append(candidate)

    return kept, suppressed


class RecommendationEngine:
    """Deterministic engine mapping a :class:`DiagnosisReport` to recommendations."""

    def __init__(
        self,
        registry: RecommendationRegistry | None = None,
        *,
        enabled_strategies: Sequence[str] | None = None,
        disabled_strategies: Sequence[str] | None = None,
        strategy_configs: dict[str, dict[str, Any]] | None = None,
        priority_overrides: dict[str, RecommendationPriority | str] | None = None,
        deduplicate: bool = True,
        resolve_contradictions: bool = True,
    ) -> None:
        self._registry = registry if registry is not None else RECOMMENDATION_REGISTRY
        self._enabled_strategies: set[str] | None = (
            set(enabled_strategies) if enabled_strategies is not None else None
        )
        self._disabled_strategies: set[str] = (
            set(disabled_strategies) if disabled_strategies is not None else set()
        )
        if strategy_configs is not None and not isinstance(strategy_configs, dict):
            raise TypeError("strategy_configs must be a dict or None.")
        self._strategy_configs: dict[str, dict[str, Any]] = {}
        for k, v in (strategy_configs or {}).items():
            if not isinstance(v, dict):
                raise TypeError(f"strategy_configs[{k!r}] must be a dict, got {type(v).__name__}.")
            self._strategy_configs[k] = dict(v)

        self._priority_overrides: dict[str, RecommendationPriority] = {}
        if priority_overrides is not None:
            if not isinstance(priority_overrides, dict):
                raise TypeError("priority_overrides must be a dict or None.")
            for rec_id, prio in priority_overrides.items():
                self._priority_overrides[rec_id] = _coerce_priority(prio)

        self._deduplicate = bool(deduplicate)
        self._resolve_contradictions = bool(resolve_contradictions)

    @property
    def registry(self) -> RecommendationRegistry:
        """Registry inspected by this engine."""
        return self._registry

    def _is_enabled(
        self,
        strategy: RecommendationStrategy,
        *,
        enabled_set: set[str] | None,
        disabled_set: set[str],
    ) -> tuple[bool, str | None]:
        if strategy.strategy_id in disabled_set:
            return False, "Strategy disabled by configuration"
        if enabled_set is not None:
            if strategy.strategy_id not in enabled_set:
                return False, "Strategy excluded by enabled_strategies allowlist"
            return True, None
        if not strategy.enabled_by_default:
            return False, "Strategy disabled by default"
        return True, None

    def recommend(
        self,
        report: DiagnosisReport,
        *,
        context: RecommendationContext | None = None,
        enabled_strategies: Sequence[str] | None = None,
        disabled_strategies: Sequence[str] | None = None,
        strategy_configs: dict[str, dict[str, Any]] | None = None,
        priority_overrides: dict[str, RecommendationPriority | str] | None = None,
    ) -> RecommendationReport:
        """Generate prioritized, evidence-linked recommendations from *report* without mutating it."""
        if not isinstance(report, DiagnosisReport):
            raise TypeError(f"report must be a DiagnosisReport, got {type(report).__name__}.")
        if context is not None and not isinstance(context, RecommendationContext):
            raise TypeError(
                f"context must be a RecommendationContext or None, got {type(context).__name__}."
            )

        warnings: list[str] = []
        executed_strategies: list[str] = []
        skipped_strategies: dict[str, str] = {}
        collected: list[Recommendation] = []

        if not report.issues:
            warnings.append("DiagnosisReport contains no issues; no recommendations are required.")
            return RecommendationReport(
                recommendations=[],
                executed_strategies=[],
                skipped_strategies={},
                suppressed_contradictions=[],
                warnings=warnings,
                metadata={"total_input_issues": 0, "has_context": context is not None},
            )

        effective_enabled = (
            set(enabled_strategies)
            if enabled_strategies is not None
            else (set(self._enabled_strategies) if self._enabled_strategies is not None else None)
        )
        effective_disabled = set(self._disabled_strategies)
        if disabled_strategies is not None:
            effective_disabled.update(disabled_strategies)

        merged_configs: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in self._strategy_configs.items()
        }
        if strategy_configs is not None:
            if not isinstance(strategy_configs, dict):
                raise TypeError("strategy_configs must be a dict or None.")
            for sid, cfg in strategy_configs.items():
                if not isinstance(cfg, dict):
                    raise TypeError(f"strategy_configs[{sid!r}] must be a dict.")
                merged_configs.setdefault(sid, {}).update(cfg)

        effective_priorities = dict(self._priority_overrides)
        if priority_overrides is not None:
            if not isinstance(priority_overrides, dict):
                raise TypeError("priority_overrides must be a dict or None.")
            for rec_id, prio in priority_overrides.items():
                effective_priorities[rec_id] = _coerce_priority(prio)

        strategies = self._registry.get_all()
        registered_ids = {s.strategy_id for s in strategies}
        unknown_ids = sorted(
            (set(effective_enabled or ()) | effective_disabled | set(merged_configs.keys()))
            - registered_ids
        )
        for uid in unknown_ids:
            warnings.append(f"Configured strategy {uid!r} is not registered.")

        valid_issue_ids = {issue.issue_id for issue in report.issues}

        for strategy in strategies:
            enabled, disable_reason = self._is_enabled(
                strategy, enabled_set=effective_enabled, disabled_set=effective_disabled
            )
            if not enabled:
                skipped_strategies[strategy.strategy_id] = disable_reason or "Strategy disabled"
                continue

            matched = strategy.matching_issues(report)
            try:
                skip_reason = strategy.check_applicability(matched, report=report, context=context)
            except Exception as exc:  # noqa: BLE001
                reason = f"Applicability check failed ({type(exc).__name__}: {exc})"
                skipped_strategies[strategy.strategy_id] = reason
                warnings.append(f"Strategy {strategy.strategy_id!r} failed applicability check: {exc}")
                continue

            if skip_reason is not None:
                skipped_strategies[strategy.strategy_id] = skip_reason
                continue

            strat_cfg: dict[str, Any] | None = merged_configs.get(strategy.strategy_id)
            try:
                produced = strategy.generate(matched, report=report, context=context, config=strat_cfg)
            except Exception as exc:  # noqa: BLE001
                reason = f"Execution failed ({type(exc).__name__}: {exc})"
                skipped_strategies[strategy.strategy_id] = reason
                warnings.append(f"Strategy {strategy.strategy_id!r} failed: {exc}")
                continue

            if produced is None:
                produced = []
            if not isinstance(produced, (list, tuple)):
                reason = f"Invalid return type {type(produced).__name__}; expected list of Recommendation"
                skipped_strategies[strategy.strategy_id] = reason
                warnings.append(f"Strategy {strategy.strategy_id!r} returned invalid output type.")
                continue

            executed_strategies.append(strategy.strategy_id)
            for item in produced:
                if not isinstance(item, Recommendation):
                    warnings.append(
                        f"Strategy {strategy.strategy_id!r} emitted non-Recommendation item which was ignored."
                    )
                    continue
                if not any(iid in valid_issue_ids for iid in item.related_issue_ids):
                    warnings.append(
                        f"Ignored recommendation {item.recommendation_id!r} with no valid linked issue IDs."
                    )
                    continue
                strat_warns = item.metadata.get("strategy_warnings")
                if isinstance(strat_warns, list):
                    for w in strat_warns:
                        if isinstance(w, str) and w not in warnings:
                            warnings.append(w)
                collected.append(item)

        merged_count = 0
        if self._deduplicate:
            working, merged_count = _merge_recommendations(collected)
        else:
            working = [copy.deepcopy(r) for r in collected]

        # Apply explicit priority overrides after merging
        for rec in working:
            if rec.recommendation_id in effective_priorities:
                rec.priority = effective_priorities[rec.recommendation_id]
                rec.metadata["priority_overridden"] = True

        suppressed_contradictions: list[dict[str, Any]] = []
        if self._resolve_contradictions:
            working, suppressed_contradictions = _resolve_contradictions(working)
            for conflict in suppressed_contradictions:
                warnings.append(conflict["reason"])

        working.sort(key=_recommendation_sort_key)

        return RecommendationReport(
            recommendations=working,
            executed_strategies=executed_strategies,
            skipped_strategies=skipped_strategies,
            suppressed_contradictions=suppressed_contradictions,
            warnings=warnings,
            metadata={
                "total_input_issues": len(report.issues),
                "merged_duplicates": merged_count,
                "suppressed_contradictions_count": len(suppressed_contradictions),
                "has_context": context is not None,
            },
        )
