"""SHAP-based explainability utilities for CreditGuard AI.

This module explains binary credit-default tree models with
``shap.TreeExplainer``. It returns JSON-serializable global feature
importance and per-applicant risk drivers for use by the API and UI.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
import pandas as pd
import shap

__all__ = ["compute_shap_summary", "explain_single_row"]

_DEFAULT_MAX_SAMPLES = 500
_DEFAULT_SUMMARY_TOP_K = 15
_DEFAULT_ROW_TOP_K = 5
_MAX_UNWRAP_DEPTH = 10


def _to_dense_array(data: Any, name: str) -> np.ndarray:
    """Convert a dense or sparse array-like input to a finite float ndarray."""
    if isinstance(data, pd.DataFrame):
        try:
            dense: Any = data.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain only numeric values.") from exc
    elif hasattr(data, "toarray") and callable(data.toarray):
        try:
            dense = data.toarray()
        except Exception as exc:
            raise ValueError(f"Could not convert sparse {name} to a dense array.") from exc
    else:
        dense = data

    try:
        array = np.asarray(dense, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric 2D array-like input.") from exc
    return np.asarray(array, dtype=float, copy=False)


def _validate_matrix(
    X_transformed: Any,
    feature_names: Any,
    name: str = "X_transformed",
) -> tuple[np.ndarray, list[str]]:
    """Validate a transformed feature matrix and its feature names."""
    array = _to_dense_array(X_transformed, name)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array-like, got an array with shape {array.shape}."
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(
            f"{name} must not be empty and must have at least one feature, "
            f"got shape {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    names = _validate_feature_names(feature_names, array.shape[1])
    return array, names


def _validate_feature_names(feature_names: Any, n_features: int) -> list[str]:
    """Validate feature names and return them as a list of strings."""
    if isinstance(feature_names, (str, bytes)):
        raise ValueError(
            "feature_names must be a sequence of strings, not a single string."
        )
    try:
        names = list(feature_names)
    except TypeError as exc:
        raise ValueError("feature_names must be a sequence of strings.") from exc

    if len(names) != n_features:
        raise ValueError(
            "feature_names must match the number of features: "
            f"expected {n_features}, got {len(names)}."
        )
    for index, feature_name in enumerate(names):
        if not isinstance(feature_name, str):
            raise ValueError(
                "feature_names must contain only strings; "
                f"item {index} is {type(feature_name).__name__}."
            )
    return names


def _validate_positive_int(value: Any, name: str) -> int:
    """Return a validated integer >= 1, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    try:
        integer_value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.") from exc
    if integer_value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return integer_value


def _make_rng(random_state: Any) -> np.random.Generator:
    """Create a NumPy random generator with a clear validation error."""
    try:
        return np.random.default_rng(random_state)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "random_state must be a valid seed for numpy.random.default_rng, "
            f"got {random_state!r}."
        ) from exc


def _unwrap_estimator(model: Any) -> Any:
    """Unwrap common sklearn wrappers to find the underlying tree estimator."""
    estimator = model
    seen: set[int] = set()

    for _ in range(_MAX_UNWRAP_DEPTH):
        if estimator is None:
            raise ValueError(
                "Could not unwrap model: the underlying estimator is None."
            )
        identity = id(estimator)
        if identity in seen:
            raise ValueError("Could not unwrap model: wrapper cycle detected.")
        seen.add(identity)

        class_name = type(estimator).__name__

        if class_name == "Pipeline" or (
            hasattr(estimator, "steps") and class_name.endswith("Pipeline")
        ):
            steps = getattr(estimator, "steps", None)
            if not isinstance(steps, (list, tuple)) or not steps:
                raise ValueError(
                    "Could not unwrap Pipeline: it has no fitted steps."
                )
            next_estimator = None
            for step in reversed(steps):
                if isinstance(step, (tuple, list)) and len(step) >= 2:
                    candidate = step[1]
                else:
                    candidate = step
                if candidate is None or (
                    isinstance(candidate, str) and candidate == "passthrough"
                ):
                    continue
                next_estimator = candidate
                break
            if next_estimator is None:
                raise ValueError(
                    "Could not unwrap Pipeline: no fitted final estimator found."
                )
            estimator = next_estimator
            continue

        if class_name == "CalibratedClassifierCV" or hasattr(
            estimator, "calibrated_classifiers_"
        ):
            calibrated = getattr(estimator, "calibrated_classifiers_", None)
            base_estimator = None
            if calibrated:
                first_calibrated = calibrated[0]
                for attribute in (
                    "estimator",
                    "base_estimator",
                    "calibrated_classifier",
                ):
                    candidate = getattr(first_calibrated, attribute, None)
                    if candidate is not None:
                        base_estimator = candidate
                        break
            if base_estimator is None:
                for attribute in ("estimator", "base_estimator"):
                    candidate = getattr(estimator, attribute, None)
                    if candidate is not None:
                        base_estimator = candidate
                        break
            if base_estimator is None:
                raise ValueError(
                    "Could not unwrap CalibratedClassifierCV: no underlying "
                    "estimator found. Fit the calibrated model first."
                )
            estimator = base_estimator
            continue

        if class_name == "FrozenEstimator":
            next_estimator = getattr(estimator, "estimator", None)
            if next_estimator is None:
                raise ValueError(
                    "Could not unwrap FrozenEstimator: no underlying estimator found."
                )
            estimator = next_estimator
            continue

        return estimator

    raise ValueError(
        "Could not unwrap model: wrapper nesting is too deep."
    )


def _build_tree_explainer(model: Any) -> Any:
    """Create a ``TreeExplainer`` for a supported tree-based model."""
    estimator = _unwrap_estimator(model)
    try:
        return shap.TreeExplainer(estimator)
    except Exception as exc:
        raise ValueError(
            "Model is not supported by shap.TreeExplainer. Pass a fitted "
            "tree-based estimator, or a Pipeline/CalibratedClassifierCV "
            "wrapper around one."
        ) from exc


def _normalize_shap_values(
    raw_values: Any,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Normalize SHAP outputs across shap, sklearn, and LightGBM versions.

    Accepted formats are a per-class list of arrays, a 3D array shaped
    ``(n_samples, n_features, n_classes)``, or a 2D array shaped
    ``(n_samples, n_features)``. For binary outputs the positive-class
    (default) contribution is selected.
    """
    values = raw_values
    if hasattr(values, "values") and not isinstance(
        values, (np.ndarray, list, tuple)
    ):
        values = values.values

    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            raise ValueError("SHAP returned an empty list of class values.")
        arrays = [np.asarray(item, dtype=float) for item in values]
        if len(arrays) == 1:
            values = arrays[0]
        elif len(arrays) == 2:
            values = arrays[1]
        else:
            values = arrays[-1]

    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("SHAP values could not be converted to a numeric array.") from exc

    if array.ndim == 3:
        n_outputs = array.shape[2]
        if n_outputs >= 2:
            array = array[:, :, 1]
        elif n_outputs == 1:
            array = array[:, :, 0]
        else:
            raise ValueError(
                "SHAP returned a 3D array with no output/class axis values."
            )

    if array.ndim == 1 and n_samples == 1 and array.size == n_features:
        array = array.reshape(1, n_features)

    expected_shape = (n_samples, n_features)
    if array.ndim != 2 or array.shape != expected_shape:
        raise ValueError(
            "SHAP values have an incompatible shape: expected "
            f"{expected_shape}, got {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("SHAP values contain non-finite values.")
    return array.astype(float, copy=False)


def _compute_shap_values(
    model: Any,
    X_transformed: np.ndarray,
    n_features: int,
) -> np.ndarray:
    """Compute normalized positive-class SHAP values for a validated matrix."""
    explainer = _build_tree_explainer(model)
    try:
        raw_values = explainer.shap_values(X_transformed)
    except Exception as exc:
        raise ValueError(
            "Could not compute SHAP values for the supplied model and data: "
            f"{exc}"
        ) from exc
    return _normalize_shap_values(
        raw_values,
        n_samples=X_transformed.shape[0],
        n_features=n_features,
    )


def compute_shap_summary(
    model: Any,
    X_transformed: Any,
    feature_names: Any,
    max_samples: int = _DEFAULT_MAX_SAMPLES,
    top_k: int = _DEFAULT_SUMMARY_TOP_K,
    random_state: Any = 42,
) -> list[dict[str, float | str]]:
    """Compute global mean absolute SHAP feature importance.

    If the matrix has more rows than ``max_samples``, a deterministic sample
    without replacement is drawn with ``np.random.default_rng(random_state)``.
    """
    values, names = _validate_matrix(X_transformed, feature_names)
    max_sample_count = _validate_positive_int(max_samples, "max_samples")
    top_feature_count = _validate_positive_int(top_k, "top_k")
    rng = _make_rng(random_state)

    if values.shape[0] > max_sample_count:
        indices = rng.choice(values.shape[0], size=max_sample_count, replace=False)
        indices.sort()
        values = values[indices]

    shap_values = _compute_shap_values(model, values, len(names))
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    feature_count = min(top_feature_count, len(names))
    order = sorted(
        range(len(names)),
        key=lambda index: (-float(mean_abs_shap[index]), index),
    )[:feature_count]

    return [
        {
            "feature": names[index],
            "mean_abs_shap": float(mean_abs_shap[index]),
        }
        for index in order
    ]


def explain_single_row(
    model: Any,
    row_transformed: Any,
    feature_names: Any,
    top_k: int = _DEFAULT_ROW_TOP_K,
) -> list[dict[str, Any]]:
    """Explain one preprocessed applicant row with local SHAP values.

    Positive SHAP values increase default risk (class ``1``); negative values
    decrease it. Features are sorted by absolute SHAP value descending, and
    ties keep the original feature order.
    """
    array = _to_dense_array(row_transformed, "row_transformed")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(
            "row_transformed must be a 1D or 2D array-like with one row, "
            f"got an array with shape {array.shape}."
        )
    if array.shape[0] != 1:
        raise ValueError(
            "row_transformed must contain exactly one row, "
            f"got {array.shape[0]} rows."
        )
    if array.shape[1] == 0:
        raise ValueError(
            "row_transformed must contain at least one feature, got shape "
            f"{array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("row_transformed must contain only finite values.")

    names = _validate_feature_names(feature_names, array.shape[1])
    top_feature_count = _validate_positive_int(top_k, "top_k")

    shap_values = _compute_shap_values(model, array, len(names))[0]
    feature_count = min(top_feature_count, len(names))
    order = sorted(
        range(len(names)),
        key=lambda index: (-abs(float(shap_values[index])), index),
    )[:feature_count]

    explanations: list[dict[str, Any]] = []
    for index in order:
        shap_value = float(shap_values[index])
        explanations.append(
            {
                "feature": names[index],
                "shap_value": shap_value,
                "direction": (
                    "increases_risk"
                    if shap_value > 0.0
                    else "decreases_risk"
                ),
            }
        )
    return explanations