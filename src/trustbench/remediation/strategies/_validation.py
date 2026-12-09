"""Shared array/dataset extraction and validation helpers for remediation strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import softmax

from trustbench.core.exceptions import ShapeError
from trustbench.remediation.remediation import (
    RemediationData,
    validate_fitting_split_name,
)

if TYPE_CHECKING:
    from trustbench.core.protocols import ModelAdapter


def _resolve_labels(data: RemediationData, expected_len: int) -> np.ndarray:
    raw_labels = data.labels
    if raw_labels is None and data.dataset is not None:
        raw_labels = data.dataset.get_labels()
    if raw_labels is None:
        raise ValueError("Labels are required for remediation fitting.")

    labels = np.asarray(raw_labels)
    if labels.ndim != 1 or len(labels) != expected_len:
        raise ShapeError(
            f"labels must be 1D of length {expected_len}; got shape {tuple(labels.shape)}."
        )
    if np.issubdtype(labels.dtype, np.bool_) or not np.issubdtype(labels.dtype, np.integer):
        # Allow float integers cleanly if exact, else reject
        if np.issubdtype(labels.dtype, np.floating):
            if not np.all(np.isfinite(labels)) or not np.all(labels == np.floor(labels)):
                raise ValueError("labels must be integer class indices.")
            labels = labels.astype(int)
        else:
            raise ValueError(f"labels must have integer dtype, got {labels.dtype}.")
    return labels.astype(int)


def collect_logits_and_labels(
    model: ModelAdapter,
    data: RemediationData,
    *,
    batch_size: int = 100,
    min_samples: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and strictly validate 2D finite logits and 1D integer class labels."""
    validate_fitting_split_name(data.split_name)
    num_classes = int(getattr(model, "num_classes", 0))
    if num_classes < 2:
        raise ValueError(f"Model must have num_classes >= 2, got {num_classes}.")

    if data.logits is not None:
        logits = np.asarray(data.logits, dtype=float)
    elif data.dataset is not None:
        if not bool(getattr(model, "supports_predict_logits", False)):
            raise ValueError(
                f"{type(model).__name__} does not support predict_logits(), and no precomputed logits were supplied."
            )
        n = len(data.dataset)
        if n == 0:
            raise ValueError("Fitting dataset is empty (0 samples).")
        batches: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_x = data.dataset.get_batch(list(range(start, end)))
            batches.append(np.asarray(model.predict_logits(batch_x), dtype=float))
        logits = np.concatenate(batches, axis=0)
    else:
        raise ValueError("Logits or a DatasetAdapter with predict_logits() support are required.")

    if logits.ndim != 2 or logits.shape[1] != num_classes:
        raise ShapeError(
            f"logits must have shape (N, {num_classes}); got {tuple(logits.shape)}."
        )
    if len(logits) < min_samples:
        raise ValueError(
            f"Insufficient samples for fitting ({len(logits)} < {min_samples})."
        )
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits contain non-finite (NaN or Inf) values.")

    labels = _resolve_labels(data, len(logits))
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(
            f"labels contain out-of-range class indices outside [0, {num_classes - 1}]."
        )
    return logits, labels


def collect_probabilities_and_labels(
    model: ModelAdapter,
    data: RemediationData,
    *,
    batch_size: int = 100,
    min_samples: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and strictly validate 2D finite probability matrix and 1D integer labels."""
    validate_fitting_split_name(data.split_name)
    num_classes = int(getattr(model, "num_classes", 0))
    if num_classes < 2:
        raise ValueError(f"Model must have num_classes >= 2, got {num_classes}.")

    if data.probabilities is not None:
        probs = np.asarray(data.probabilities, dtype=float)
    elif data.logits is not None:
        raw_logits = np.asarray(data.logits, dtype=float)
        if not np.all(np.isfinite(raw_logits)):
            raise ValueError("logits contain non-finite (NaN or Inf) values.")
        probs = softmax(raw_logits, axis=1)
    elif data.dataset is not None:
        n = len(data.dataset)
        if n == 0:
            raise ValueError("Fitting dataset is empty (0 samples).")
        has_proba = bool(getattr(model, "supports_predict_proba", False))
        has_logits = bool(getattr(model, "supports_predict_logits", False))
        if not has_proba and not has_logits:
            raise ValueError(
                f"{type(model).__name__} supports neither predict_proba() nor predict_logits()."
            )
        batches: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_x = data.dataset.get_batch(list(range(start, end)))
            if has_proba:
                p_batch = np.asarray(model.predict_proba(batch_x), dtype=float)
            else:
                l_batch = np.asarray(model.predict_logits(batch_x), dtype=float)
                p_batch = softmax(l_batch, axis=1)
            batches.append(p_batch)
        probs = np.concatenate(batches, axis=0)
    else:
        raise ValueError(
            "Probabilities, logits, or a DatasetAdapter with probability/logit support are required."
        )

    if probs.ndim != 2 or probs.shape[1] != num_classes:
        raise ShapeError(
            f"probabilities must have shape (N, {num_classes}); got {tuple(probs.shape)}."
        )
    if len(probs) < min_samples:
        raise ValueError(
            f"Insufficient samples for fitting ({len(probs)} < {min_samples})."
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities contain non-finite (NaN or Inf) values.")
    if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
        raise ValueError("probabilities must lie within [0.0, 1.0].")
    row_sums = np.sum(probs, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        raise ValueError("probability rows must sum to 1.0.")

    labels = _resolve_labels(data, len(probs))
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(
            f"labels contain out-of-range class indices outside [0, {num_classes - 1}]."
        )
    return probs, labels
