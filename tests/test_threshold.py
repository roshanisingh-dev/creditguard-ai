"""Tests for cost-sensitive threshold tuning in ``src.threshold``."""

from __future__ import annotations

import numpy as np
import pytest

from src.threshold import compute_expected_cost, find_optimal_threshold

COST_FN = 50_000.0
COST_FP = 5_000.0


def test_asymmetric_costs_false_negative_and_false_positive() -> None:
    # One false negative (defaulter predicted as non-default).
    assert compute_expected_cost(
        np.array([1]),
        np.array([0.2]),
        threshold=0.5,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
    ) == pytest.approx(COST_FN)

    # One false positive (non-defaulter predicted as default).
    assert compute_expected_cost(
        np.array([0]),
        np.array([0.8]),
        threshold=0.5,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
    ) == pytest.approx(COST_FP)


def test_asymmetric_costs_mixed_confusion_matrix() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_proba = np.array([0.2, 0.8, 0.7, 0.1, 0.4, 0.6])
    # At threshold 0.5: tp=1, fn=2, fp=2, tn=1.
    expected = 2 * COST_FN + 2 * COST_FP

    cost = compute_expected_cost(
        y_true, y_proba, threshold=0.5, cost_fn=COST_FN, cost_fp=COST_FP
    )

    assert cost == pytest.approx(expected)


def test_true_positives_and_true_negatives_incur_zero_cost() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_proba = np.array([0.9, 0.7, 0.2, 0.1])

    cost = compute_expected_cost(
        y_true, y_proba, threshold=0.5, cost_fn=COST_FN, cost_fp=COST_FP
    )

    assert cost == pytest.approx(0.0)


def test_zero_costs_always_give_zero_cost() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_proba = np.array([0.2, 0.8, 0.7, 0.1])

    cost = compute_expected_cost(y_true, y_proba, threshold=0.5, cost_fn=0.0, cost_fp=0.0)

    assert cost == pytest.approx(0.0)


def test_optimal_threshold_search_on_imbalanced_data() -> None:
    rng = np.random.default_rng(42)
    y_true = np.concatenate([np.ones(10, dtype=int), np.zeros(90, dtype=int)])
    # Defaulters score mostly lower than non-defaulters, but classes overlap.
    positive_proba = np.concatenate([rng.uniform(0.15, 0.45, 3), rng.uniform(0.40, 0.85, 7)])
    negative_proba = np.concatenate([rng.uniform(0.01, 0.35, 85), rng.uniform(0.30, 0.65, 5)])
    y_proba = np.concatenate([positive_proba, negative_proba])

    result = find_optimal_threshold(
        y_true,
        y_proba,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
    )

    optimal_threshold = result["optimal_threshold"]
    optimal_cost = result["optimal_cost"]
    default_cost = result["default_threshold_0_5_cost"]

    assert 0.0 < optimal_threshold < 1.0
    assert optimal_cost <= default_cost
    assert result["cost_savings"] == pytest.approx(default_cost - optimal_cost)
    assert result["cost_savings"] >= 0.0

    recomputed_optimal = compute_expected_cost(
        y_true, y_proba, threshold=optimal_threshold, cost_fn=COST_FN, cost_fp=COST_FP
    )
    recomputed_default = compute_expected_cost(
        y_true, y_proba, threshold=0.5, cost_fn=COST_FN, cost_fp=COST_FP
    )
    assert optimal_cost == pytest.approx(recomputed_optimal)
    assert default_cost == pytest.approx(recomputed_default)
    assert optimal_cost <= recomputed_default

    total = result["tp"] + result["fp"] + result["tn"] + result["fn"]
    assert total == y_true.size
    assert result["fn"] * COST_FN + result["fp"] * COST_FP == pytest.approx(optimal_cost)


def test_all_zero_probabilities_boundary_behavior() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.zeros(4)

    # At threshold 0.0 every sample is predicted positive: 2 false positives.
    assert compute_expected_cost(
        y_true, y_proba, threshold=0.0, cost_fn=COST_FN, cost_fp=COST_FP
    ) == pytest.approx(2 * COST_FP)
    # At threshold 1.0 every sample is predicted negative: 2 false negatives.
    assert compute_expected_cost(
        y_true, y_proba, threshold=1.0, cost_fn=COST_FN, cost_fp=COST_FP
    ) == pytest.approx(2 * COST_FN)

    # With the grid [0.0, 0.5, 1.0], threshold 0.0 has the lowest cost.
    result = find_optimal_threshold(
        y_true,
        y_proba,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
        min_threshold=0.0,
        max_threshold=1.0,
        num_steps=3,
    )

    assert result["optimal_threshold"] == pytest.approx(0.0)
    assert result["optimal_cost"] == pytest.approx(2 * COST_FP)
    assert result["default_threshold_0_5_cost"] == pytest.approx(2 * COST_FN)
    assert result["cost_savings"] == pytest.approx(2 * COST_FN - 2 * COST_FP)


def test_all_one_probabilities_boundary_behavior() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.ones(4)

    # Probabilities equal to 1.0 are predicted positive at both bounds.
    for threshold in (0.0, 0.5, 1.0):
        assert compute_expected_cost(
            y_true, y_proba, threshold=threshold, cost_fn=COST_FN, cost_fp=COST_FP
        ) == pytest.approx(2 * COST_FP)

    # Every candidate has equal cost, so the lowest threshold wins (tie-break).
    result = find_optimal_threshold(
        y_true,
        y_proba,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
        min_threshold=0.0,
        max_threshold=1.0,
        num_steps=3,
    )

    assert result["optimal_threshold"] == pytest.approx(0.0)
    assert result["optimal_cost"] == pytest.approx(2 * COST_FP)
    assert result["default_threshold_0_5_cost"] == pytest.approx(2 * COST_FP)
    assert result["cost_savings"] == pytest.approx(0.0)
    assert result["tp"] == 2
    assert result["fp"] == 2
    assert result["tn"] == 0
    assert result["fn"] == 0


def test_all_zero_probabilities_default_grid_tie_breaks_to_lowest() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.zeros(4)

    result = find_optimal_threshold(
        y_true,
        y_proba,
        cost_fn=COST_FN,
        cost_fp=COST_FP,
    )

    # All default-grid thresholds are positive, so all give 2 false negatives.
    assert result["optimal_threshold"] == pytest.approx(0.05)
    assert result["optimal_cost"] == pytest.approx(2 * COST_FN)
    assert result["cost_savings"] == pytest.approx(0.0)
    assert result["fn"] == 2
    assert result["tp"] == 0
    assert result["fp"] == 0
    assert result["tn"] == 2


def test_mismatched_lengths_raise_value_error() -> None:
    with pytest.raises(ValueError):
        compute_expected_cost(
            np.array([0, 1]),
            np.array([0.5]),
            threshold=0.5,
            cost_fn=COST_FN,
            cost_fp=COST_FP,
        )