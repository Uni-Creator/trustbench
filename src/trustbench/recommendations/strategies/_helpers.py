"""Shared utilities for recommendation strategies (Phase 3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from trustbench.diagnosis.issue import Issue
from trustbench.recommendations.recommendation import RecommendationPriority
from trustbench.recommendations.registry import issue_severity_to_priority


def highest_priority_from_issues(issues: Sequence[Issue]) -> RecommendationPriority:
    """Return the highest RecommendationPriority corresponding to matched issues."""
    best = RecommendationPriority.INFORMATIONAL
    for issue in issues:
        sev_str = issue.severity.value if hasattr(issue.severity, "value") else str(issue.severity)
        prio = issue_severity_to_priority(sev_str)
        if prio.rank > best.rank:
            best = prio
    return best


def collect_issue_evidence(issues: Sequence[Issue]) -> list[dict[str, Any]]:
    """Build immutable evidence summaries referencing the contributing issues."""
    snapshots: list[dict[str, Any]] = []
    for issue in issues:
        snapshots.append(
            {
                "issue_id": issue.issue_id,
                "issue_name": issue.name,
                "severity": issue.severity.value if hasattr(issue.severity, "value") else str(issue.severity),
                "certainty": issue.certainty,
                "triggering_rule": issue.triggering_rule,
                "evidence": dict(issue.evidence),
            }
        )
    return snapshots


def issue_ids_of(issues: Sequence[Issue]) -> list[str]:
    """Return unique ordered issue IDs from a sequence of issues."""
    return list(dict.fromkeys(issue.issue_id for issue in issues))
