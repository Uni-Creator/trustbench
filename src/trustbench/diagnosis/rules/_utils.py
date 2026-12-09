"""Shared evidence-extraction and certainty helpers for built-in diagnostic rules."""

from __future__ import annotations

import math
from typing import Any


def is_finite_number(value: Any) -> bool:
    """Return True if *value* is a real finite int/float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def as_float(value: Any) -> float | None:
    """Convert *value* to float if it is a finite number, else None."""
    if is_finite_number(value):
        return float(value)
    return None


def validate_positive_float(value: Any, name: str, *, allow_zero: bool = False) -> float:
    """Validate threshold configuration value is a finite non-negative/positive float."""
    if not is_finite_number(value):
        raise ValueError(f"Threshold {name!r} must be a finite number, got {value!r}.")
    fval = float(value)
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"Threshold {name!r} must be >= 0.0, got {fval!r}.")
    elif fval <= 0.0:
        raise ValueError(f"Threshold {name!r} must be > 0.0, got {fval!r}.")
    return fval


def estimate_evidence_certainty(
    n_samples: int,
    *,
    excess_ratio: float = 0.5,
    min_reliable_samples: int = 100,
) -> float:
    """Compute diagnostic certainty in [0.25, 0.99] from sample size and effect strength.

    Separates statistical confidence (sample support + margin above threshold)
    from issue impact severity.
    """
    n = max(0, int(n_samples))
    sample_factor = n / (n + max(1, min_reliable_samples)) if n > 0 else 0.0
    clamped_excess = max(0.0, min(1.0, float(excess_ratio)))
    certainty = 0.25 + 0.59 * sample_factor + 0.15 * clamped_excess
    return round(min(0.99, max(0.25, certainty)), 4)


def extract_metric_value(container: Any, *keys: str) -> float | None:
    """Safely extract a numeric metric from an EvaluationResult or nested dict."""
    if container is None:
        return None
    metrics = getattr(container, "metrics", container)
    if not isinstance(metrics, dict):
        return None

    # First check direct keys
    for key in keys:
        val = as_float(metrics.get(key))
        if val is not None:
            return val

    # Check common TrustBench nested blocks
    for section_key in ("summary", "classification", "calibration", "uncertainty"):
        section = metrics.get(section_key)
        if isinstance(section, dict) and section.get("skipped") is not True:
            for key in keys:
                val = as_float(section.get(key))
                if val is not None:
                    return val

    return None
