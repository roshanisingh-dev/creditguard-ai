"""Model evaluation utilities for CreditGuard AI.

This module computes discrimination, calibration, classification, and
optional business-cost metrics for binary credit-default predictions.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DEFAULT_COST_FN, DEFAULT_COST_FP
from src.threshold import compute_expected_cost

__all__ = ["evaluate_predictions", "compare_models", "to_json_safe_metrics"]

_LOG_LOSS_EPSILON = 1e-7


def _validate_inputs(
    y_true: Any,
    y_proba: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate labels and probabilities, excluding rows with NaN probability."""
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
    probabilities = np.clip(proba_values, 0.0, 1.0).astype(float, copy=False)
    return true_labels, probabilities


def _validate_threshold(threshold: float) -> float:
    """Return a validated, finite probability threshold in ``[0.0, 1.0]``."""
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError(f"threshold must be a finite number in [0.0, 1.0], got {threshold!r}.")
    try:
        value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "threshold must be a finite number in [0.0, 1.0]."
        ) from exc
    if not np.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(
            f"threshold must be a finite number in [0.0, 1.0], got {threshold!r}."
        )
    return value


def _ranking_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> tuple[float, float]:
    """Return ROC AUC and PR AUC, or NaNs when ranking is undefined."""
    if np.unique(y_true).size < 2:
        warnings.warn(
            "y_true contains only one class; roc_auc and pr_auc are undefined "
            "and set to NaN.",
            RuntimeWarning,
            stacklevel=3,
        )
        return float("nan"), float("nan")

    try:
        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))
    except ValueError as exc:
        warnings.warn(
            f"Could not compute ranking metrics ({exc}); roc_auc and pr_auc "
            "are set to NaN.",
            RuntimeWarning,
            stacklevel=3,
        )
        return float("nan"), float("nan")
    return roc_auc, pr_auc


def to_json_safe_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Convert NumPy scalars and non-finite floats into JSON-safe values."""
    sanitized: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            sanitized[str(key)] = None
        else:
            sanitized[str(key)] = value
    return sanitized


def evaluate_predictions(
    y_true: Any,
    y_proba: Any,
    threshold: float = 0.5,
    include_cost: bool = False,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
) -> dict[str, float | int]:
    """Evaluate binary default predictions at a probability threshold.

    Probabilities are clipped to ``[0.0, 1.0]`` for thresholding and ranking
    metrics. For ``log_loss`` stability they are clipped to
    ``[1e-7, 1.0 - 1e-7]``. Rows with a ``NaN`` probability are excluded with
    a ``RuntimeWarning``. If only one class is present, ``roc_auc`` and
    ``pr_auc`` are returned as ``NaN`` with a warning.

    Args:
        y_true: 1D array-like of binary labels (``0`` or ``1``).
        y_proba: 1D array-like of predicted default probabilities.
        threshold: Probability cutoff in ``[0.0, 1.0]``; must not be boolean.
        include_cost: If true, also compute ``expected_cost`` with
            ``compute_expected_cost``.
        cost_fn: Non-negative cost of one false negative.
        cost_fp: Non-negative cost of one false positive.

    Returns:
        A dictionary with ``roc_auc``, ``pr_auc``, ``brier_score``,
        ``log_loss``, ``precision``, ``recall``, ``f1``, ``threshold``,
        ``tp``, ``fp``, ``tn``, ``fn``, and optionally ``expected_cost``.

    Raises:
        ValueError: If inputs, labels, threshold, or costs are invalid.
    """
    true_labels, probabilities = _validate_inputs(y_true, y_proba)
    threshold_value = _validate_threshold(threshold)

    predicted = (probabilities >= threshold_value).astype(np.int64)
    probabilities_for_log_loss = np.clip(
        probabilities,
        _LOG_LOSS_EPSILON,
        1.0 - _LOG_LOSS_EPSILON,
    )

    roc_auc, pr_auc = _ranking_metrics(true_labels, probabilities)

    brier = float(brier_score_loss(true_labels, probabilities))
    logloss = float(
        log_loss(
            true_labels,
            probabilities_for_log_loss,
            labels=[0, 1],
        )
    )
    precision = float(
        precision_score(
            true_labels,
            predicted,
            pos_label=1,
            zero_division=0,
        )
    )
    recall = float(
        recall_score(
            true_labels,
            predicted,
            pos_label=1,
            zero_division=0,
        )
    )
    f1 = float(
        f1_score(
            true_labels,
            predicted,
            pos_label=1,
            zero_division=0,
        )
    )

    tn, fp, fn, tp = confusion_matrix(
        true_labels,
        predicted,
        labels=[0, 1],
    ).ravel()

    results: dict[str, float | int] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": logloss,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": float(threshold_value),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    if include_cost:
        results["expected_cost"] = float(
            compute_expected_cost(
                true_labels,
                probabilities,
                threshold_value,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )
        )

    return results


def compare_models(
    model_evaluations: Mapping[str, Mapping[str, float | int]],
    sort_by: str = "roc_auc",
    ascending: bool | None = None,
) -> list[dict[str, Any]]:
    """Build a sorted comparison list from model evaluation dictionaries.

    The default sort is by ``roc_auc`` descending. For ``expected_cost`` the
    default direction is ascending because a lower cost is better. Models
    with a missing or non-finite sort metric are placed at the end in their
    original order. Ties preserve the input order.

    Args:
        model_evaluations: Mapping from model name to its evaluation metrics.
        sort_by: Metric key to sort by, such as ``"roc_auc"``, ``"pr_auc"``,
            or ``"expected_cost"``.
        ascending: Sort direction. If ``None``, use ascending only for
            ``"expected_cost"`` and descending for other metrics.

    Returns:
        A list of dictionaries, each containing the model's metrics plus a
        ``"model"`` key with the model name.

    Raises:
        ValueError: If inputs are not mappings or ``sort_by`` is invalid.
    """
    if not isinstance(model_evaluations, Mapping):
        raise ValueError(
            "model_evaluations must be a mapping of model names to metric dictionaries."
        )
    if not isinstance(sort_by, str) or not sort_by:
        raise ValueError("sort_by must be a non-empty metric name.")

    use_ascending = (sort_by == "expected_cost") if ascending is None else bool(ascending)

    entries: list[tuple[dict[str, Any], float]] = []
    for model_name, metrics in model_evaluations.items():
        if not isinstance(metrics, Mapping):
            raise ValueError(
                f"Evaluation metrics for model {model_name!r} must be a mapping."
            )

        entry: dict[str, Any] = {
            str(key): (value.item() if isinstance(value, np.generic) else value)
            for key, value in metrics.items()
        }
        entry["model"] = str(model_name)

        raw_score = metrics.get(sort_by, float("nan"))
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = float("nan")
        entries.append((entry, score))

    finite_entries = [
        (entry, score)
        for entry, score in entries
        if np.isfinite(score)
    ]
    non_finite_entries = [
        entry
        for entry, score in entries
        if not np.isfinite(score)
    ]

    finite_entries.sort(
        key=lambda item: item[1],
        reverse=not use_ascending,
    )
    ranked = [entry for entry, _ in finite_entries]
    ranked.extend(non_finite_entries)
    return ranked