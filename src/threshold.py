"""Threshold selection and cost evaluation for CreditGuard AI.

This module evaluates binary credit-default predictions under asymmetric
false-negative and false-positive costs and finds a cost-minimizing
probability threshold on a validation set.
"""

from __future__ import annotations

import operator
import warnings
from typing import Any

import numpy as np

from src.config import DEFAULT_COST_FN, DEFAULT_COST_FP

__all__ = ["compute_expected_cost", "find_optimal_threshold"]

_DEFAULT_MIN_THRESHOLD = 0.05
_DEFAULT_MAX_THRESHOLD = 0.95
_DEFAULT_NUM_STEPS = 181

# Upper bound on temporary boolean cells created per broadcast block.
# This keeps memory bounded for large validation sets and fine grids while
# still evaluating all candidate thresholds with vectorized NumPy operations.
_MAX_BROADCAST_CELLS = 4_000_000


def _validate_costs(cost_fn: float, cost_fp: float) -> tuple[float, float]:
    """Return validated non-negative, finite costs as floats."""
    try:
        fn_cost = float(cost_fn)
        fp_cost = float(cost_fp)
    except (TypeError, ValueError) as exc:
        raise ValueError("cost_fn and cost_fp must be finite non-negative numbers.") from exc

    if not np.isfinite(fn_cost) or fn_cost < 0.0:
        raise ValueError(f"cost_fn must be finite and >= 0, got {cost_fn!r}.")
    if not np.isfinite(fp_cost) or fp_cost < 0.0:
        raise ValueError(f"cost_fp must be finite and >= 0, got {cost_fp!r}.")
    return fn_cost, fp_cost


def _validate_threshold(threshold: float) -> float:
    """Return a validated probability threshold in ``[0.0, 1.0]``."""
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a finite number in [0.0, 1.0].") from exc
    if not np.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"threshold must be a finite number in [0.0, 1.0], got {threshold!r}.")
    return value


def _validate_threshold_grid(
    min_threshold: float,
    max_threshold: float,
    num_steps: int,
) -> tuple[float, float, int]:
    """Return validated threshold grid bounds and step count."""
    try:
        low = float(min_threshold)
        high = float(max_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_threshold and max_threshold must be finite numbers.") from exc

    if not (np.isfinite(low) and np.isfinite(high) and 0.0 <= low < high <= 1.0):
        raise ValueError(
            "Threshold bounds must satisfy "
            "0.0 <= min_threshold < max_threshold <= 1.0, "
            f"got {min_threshold!r} and {max_threshold!r}."
        )

    if isinstance(num_steps, bool):
        raise ValueError(f"num_steps must be an integer >= 2, got {num_steps!r}.")
    try:
        steps = operator.index(num_steps)
    except TypeError as exc:
        raise ValueError(f"num_steps must be an integer >= 2, got {num_steps!r}.") from exc
    if steps < 2:
        raise ValueError(f"num_steps must be an integer >= 2, got {num_steps!r}.")
    return low, high, steps


def _validate_inputs(
    y_true: Any,
    y_proba: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize labels and predicted probabilities.

    Rows with a ``NaN`` probability are excluded with a warning because their
    predictions cannot be evaluated reliably. Infinite probabilities and
    non-binary labels raise ``ValueError``.
    """
    try:
        true_values = np.asarray(y_true, dtype=float)
        proba_values = np.asarray(y_proba, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true and y_proba must be numeric 1D array-like inputs.") from exc

    if true_values.ndim != 1 or proba_values.ndim != 1:
        raise ValueError(
            "y_true and y_proba must be 1D arrays, got shapes "
            f"{true_values.shape} and {proba_values.shape}."
        )
    if true_values.size == 0 or proba_values.size == 0:
        raise ValueError("y_true and y_proba must be non-empty.")
    if true_values.size != proba_values.size:
        raise ValueError(
            "y_true and y_proba must have the same length, got "
            f"{true_values.size} and {proba_values.size}."
        )

    if not np.all(np.isfinite(true_values)):
        raise ValueError("y_true must contain only finite binary values (0 or 1).")
    if not np.all((true_values == 0.0) | (true_values == 1.0)):
        raise ValueError("y_true must contain only binary values: 0 or 1.")

    if np.any(np.isinf(proba_values)):
        raise ValueError("y_proba must not contain infinite values.")

    nan_mask = np.isnan(proba_values)
    if np.any(nan_mask):
        dropped = int(np.count_nonzero(nan_mask))
        warnings.warn(
            f"y_proba contains {dropped} NaN value(s); excluding those rows from evaluation.",
            RuntimeWarning,
            stacklevel=2,
        )
        keep_mask = ~nan_mask
        true_values = true_values[keep_mask]
        proba_values = proba_values[keep_mask]
        if true_values.size == 0:
            raise ValueError("No valid rows remain after excluding NaN probabilities.")

    true_labels = true_values.astype(np.int64)
    proba_values = np.clip(proba_values, 0.0, 1.0).astype(float, copy=False)
    return true_labels, proba_values


def _confusion_counts(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> tuple[int, int, int, int]:
    """Return ``(tp, fp, tn, fn)`` for validated arrays at one threshold."""
    predicted_positive = y_proba >= threshold
    actual_positive = y_true == 1

    tp = int(np.count_nonzero(predicted_positive & actual_positive))
    fp = int(np.count_nonzero(predicted_positive & ~actual_positive))
    fn = int(np.count_nonzero(~predicted_positive & actual_positive))
    tn = int(np.count_nonzero(~predicted_positive & ~actual_positive))
    return tp, fp, tn, fn


def compute_expected_cost(
    y_true: Any,
    y_proba: Any,
    threshold: float,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
) -> float:
    """Compute the expected cost of a binary threshold on validation data.

    A sample is predicted as default (``1``) when ``y_proba >= threshold``.
    False negatives are defaulters predicted as non-default; false positives
    are non-defaulters predicted as default.
    """
    true_labels, probabilities = _validate_inputs(y_true, y_proba)
    threshold_value = _validate_threshold(threshold)
    fn_cost, fp_cost = _validate_costs(cost_fn, cost_fp)

    predicted = (probabilities >= threshold_value).astype(np.int64)
    fn = int(np.count_nonzero((true_labels == 1) & (predicted == 0)))
    fp = int(np.count_nonzero((true_labels == 0) & (predicted == 1)))
    return float(fn * fn_cost + fp * fp_cost)


def find_optimal_threshold(
    y_true: Any,
    y_proba: Any,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
    min_threshold: float = _DEFAULT_MIN_THRESHOLD,
    max_threshold: float = _DEFAULT_MAX_THRESHOLD,
    num_steps: int = _DEFAULT_NUM_STEPS,
) -> dict[str, float | int]:
    """Find the threshold in a uniform grid that minimizes expected cost."""
    true_labels, probabilities = _validate_inputs(y_true, y_proba)
    fn_cost, fp_cost = _validate_costs(cost_fn, cost_fp)
    low, high, steps = _validate_threshold_grid(
        min_threshold,
        max_threshold,
        num_steps,
    )

    thresholds = np.linspace(low, high, num=steps, dtype=float)
    positive_mask = true_labels == 1
    negative_mask = ~positive_mask
    positive_count = int(np.count_nonzero(positive_mask))

    fn_counts = np.empty(steps, dtype=np.int64)
    fp_counts = np.empty(steps, dtype=np.int64)

    chunk_size = max(1, min(steps, _MAX_BROADCAST_CELLS // max(true_labels.size, 1)))
    for start in range(0, steps, chunk_size):
        stop = min(start + chunk_size, steps)
        threshold_block = thresholds[start:stop]

        predicted_positive = probabilities[:, None] >= threshold_block[None, :]
        true_positive_block = np.count_nonzero(
            predicted_positive & positive_mask[:, None],
            axis=0,
        )
        false_positive_block = np.count_nonzero(
            predicted_positive & negative_mask[:, None],
            axis=0,
        )

        fn_counts[start:stop] = positive_count - true_positive_block
        fp_counts[start:stop] = false_positive_block

    costs = (
        fn_counts.astype(float) * fn_cost
        + fp_counts.astype(float) * fp_cost
    )

    best_index = int(np.argmin(costs))
    optimal_threshold = round(float(thresholds[best_index]), 6)

    tp, fp, tn, fn = _confusion_counts(
        true_labels,
        probabilities,
        optimal_threshold,
    )
    optimal_cost = float(fn * fn_cost + fp * fp_cost)

    _, default_fp, _, default_fn = _confusion_counts(
        true_labels,
        probabilities,
        0.5,
    )
    default_cost = float(default_fn * fn_cost + default_fp * fp_cost)

    return {
        "optimal_threshold": optimal_threshold,
        "optimal_cost": optimal_cost,
        "default_threshold_0_5_cost": default_cost,
        "cost_savings": float(default_cost - optimal_cost),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }