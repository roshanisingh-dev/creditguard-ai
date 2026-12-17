"""Training pipeline for CreditGuard AI.

This module trains candidate binary credit-default models, selects the best
model by validation ROC AUC, calibrates probabilities on the validation
split, tunes the cost-minimizing threshold, and saves the model bundle and
strict JSON metrics report.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import operator
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_COST_FN,
    DEFAULT_COST_FP,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data_loader import load_and_clean_lending_club, split_train_val_test
from src.evaluate import (
    compare_models,
    evaluate_predictions,
    to_json_safe_metrics,
)
from src.features import build_preprocessor
from src.threshold import find_optimal_threshold

try:
    from src.explainability import compute_shap_summary

    _SHAP_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on optional shap install
    compute_shap_summary = None  # type: ignore[assignment]
    _SHAP_IMPORT_ERROR = exc

__all__ = ["get_candidate_models", "run_training", "main"]

_DEFAULT_MAX_SAMPLES = 500
_DEFAULT_SUMMARY_TOP_K = 15
_TREE_MODEL_NAMES = {"lightgbm", "random_forest"}


def get_candidate_models() -> dict[str, Any]:
    """Return fresh, deterministically configured candidate models.

    Returns:
        Mapping with ``logistic_regression``, ``random_forest``, and
        ``lightgbm`` estimator instances, all configured with
        ``RANDOM_STATE``.
    """
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        ),
    }


def _sanitize_json_tree(value: Any) -> Any:
    """Recursively sanitize nested mappings, sequences, and scalars for JSON."""
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_tree(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_json_tree(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _validate_positive_sample_size(sample_size: Any) -> int | None:
    """Validate an optional sample size, rejecting booleans and values < 1."""
    if sample_size is None:
        return None
    if isinstance(sample_size, (bool, np.bool_)):
        raise ValueError(f"sample_size must be an integer >= 1, got {sample_size!r}.")
    try:
        value = operator.index(sample_size)
    except TypeError as exc:
        raise ValueError(
            f"sample_size must be an integer >= 1, got {sample_size!r}."
        ) from exc
    if value < 1:
        raise ValueError(f"sample_size must be an integer >= 1, got {sample_size!r}.")
    return value


def _resolve_csv_path(csv_path: str | Path | None) -> Path | None:
    """Resolve an explicit CSV path or find the default data file."""
    if csv_path is not None:
        return Path(csv_path)

    data_dir = Path(DATA_DIR)
    for filename in ("loan.csv", "loan_data.csv"):
        candidate = data_dir / filename
        if candidate.exists():
            return candidate
    try:
        csv_files = sorted(
            path for path in data_dir.glob("*.csv") if path.is_file()
        )
    except OSError:
        csv_files = []
    if len(csv_files) == 1:
        return csv_files[0]
    return None


def _call_loader(
    csv_path: Path | None,
    sample_size: int | None,
) -> Any:
    """Call the data loader while tolerating small signature differences."""
    loader = load_and_clean_lending_club
    try:
        parameters = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return loader(csv_path=csv_path, sample_size=sample_size)

    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return loader(csv_path=csv_path, sample_size=sample_size)

    kwargs: dict[str, Any] = {}
    for name in ("csv_path", "path", "data_path", "file_path"):
        if name in parameters:
            kwargs[name] = csv_path
            break
    for name in ("sample_size", "nrows"):
        if name in parameters:
            kwargs[name] = sample_size
            break
    return loader(**kwargs)


def _call_splitter(data: Any) -> tuple[Any, Any, Any]:
    """Call the splitter with supported keyword arguments and unpack splits."""
    splitter = split_train_val_test
    kwargs: dict[str, Any] = {}
    try:
        parameters = inspect.signature(splitter).parameters
    except (TypeError, ValueError):
        parameters = {}

    has_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if has_var_kwargs or "target_col" in parameters:
        kwargs["target_col"] = TARGET_COL
    elif "target_column" in parameters:
        kwargs["target_column"] = TARGET_COL
    if has_var_kwargs or "random_state" in parameters:
        kwargs["random_state"] = RANDOM_STATE

    splits = splitter(data, **kwargs)
    if not isinstance(splits, (tuple, list)) or len(splits) != 3:
        raise ValueError(
            "split_train_val_test must return three splits: "
            "(train_df, val_df, test_df)."
        )
    return splits[0], splits[1], splits[2]


def _unpack_preprocessor(
    built: Any,
    X_train: Any,
) -> tuple[Any, list[str], list[str]]:
    """Unpack build_preprocessor output cleanly across tuple or direct return."""
    default_num = [
        str(column)
        for column in X_train.select_dtypes(include=["number"]).columns.tolist()
    ]
    default_num_set = set(default_num)
    default_cat = [
        str(column)
        for column in X_train.columns
        if str(column) not in default_num_set
    ]

    if isinstance(built, (tuple, list)):
        if len(built) == 0:
            raise ValueError("build_preprocessor returned an empty sequence.")
        preprocessor = built[0]
        num_cols = (
            [str(col) for col in built[1]]
            if len(built) > 1 and built[1] is not None
            else default_num
        )
        cat_cols = (
            [str(col) for col in built[2]]
            if len(built) > 2 and built[2] is not None
            else default_cat
        )
        return preprocessor, num_cols, cat_cols

    return built, default_num, default_cat


def _validate_target_frame(frame: Any, split_name: str) -> None:
    """Validate that a split is non-empty and has a non-empty target column."""
    if frame is None:
        raise ValueError(f"{split_name} must be a non-empty DataFrame, got None.")
    if not hasattr(frame, "columns"):
        raise ValueError(f"{split_name} must be a pandas DataFrame with columns.")
    try:
        row_count = len(frame)
    except TypeError as exc:
        raise ValueError(f"{split_name} must be a DataFrame-like object.") from exc
    if row_count == 0:
        raise ValueError(f"{split_name} is empty; at least one row is required.")
    if TARGET_COL not in frame.columns:
        raise ValueError(
            f"Target column {TARGET_COL!r} is missing from {split_name}."
        )

    target = frame[TARGET_COL]
    if hasattr(target, "empty") and target.empty:
        raise ValueError(
            f"Target column {TARGET_COL!r} is empty in {split_name}."
        )
    if hasattr(target, "isna") and bool(target.isna().any()):
        raise ValueError(
            f"Target column {TARGET_COL!r} contains missing values in "
            f"{split_name}."
        )


def _split_features_target(
    frame: Any,
    split_name: str,
) -> tuple[Any, np.ndarray]:
    """Validate a split frame, then return features X and binary labels y."""
    _validate_target_frame(frame, split_name)

    features = frame.drop(columns=[TARGET_COL])
    if features.shape[1] == 0:
        raise ValueError(
            f"{split_name} has no feature columns after removing "
            f"{TARGET_COL!r}."
        )

    target = frame[TARGET_COL]
    try:
        target_values = np.asarray(target.to_numpy(dtype=float), dtype=float)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(
            f"Target column {TARGET_COL!r} in {split_name} must contain "
            "numeric binary values (0 or 1)."
        ) from exc

    if target_values.ndim != 1 or target_values.size == 0:
        raise ValueError(
            f"Target column {TARGET_COL!r} in {split_name} must be non-empty "
            "and one-dimensional."
        )
    if not np.all(np.isfinite(target_values)):
        raise ValueError(
            f"Target column {TARGET_COL!r} in {split_name} must contain only "
            "finite binary values (0 or 1)."
        )
    if not np.all((target_values == 0.0) | (target_values == 1.0)):
        raise ValueError(
            f"Target column {TARGET_COL!r} in {split_name} must contain only "
            "binary values: 0 or 1."
        )

    return features, target_values.astype(np.int64)


def _positive_class_probabilities(model: Any, X_transformed: Any) -> np.ndarray:
    """Return predicted probabilities for the positive class (default = 1)."""
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            f"Model {type(model).__name__} does not provide predict_proba()."
        )
    try:
        probabilities = np.asarray(model.predict_proba(X_transformed), dtype=float)
    except Exception as exc:
        raise ValueError(
            f"Could not compute calibrated probabilities with "
            f"{type(model).__name__}: {exc}"
        ) from exc

    if probabilities.ndim != 2 or probabilities.shape[0] == 0:
        raise ValueError(
            "predict_proba() must return a non-empty 2D array, got shape "
            f"{probabilities.shape}."
        )

    classes = getattr(model, "classes_", None)
    positive_index = probabilities.shape[1] - 1
    if classes is not None:
        class_list = list(classes)
        for index, class_value in enumerate(class_list):
            if class_value == 1 or str(class_value) == "1":
                positive_index = index
                break
        else:
            positive_index = min(
                probabilities.shape[1] - 1,
                max(len(class_list) - 1, 0),
            )
    if positive_index >= probabilities.shape[1]:
        positive_index = probabilities.shape[1] - 1

    return probabilities[:, positive_index].astype(float, copy=False)


def _calibrate_on_validation(
    raw_model: Any,
    X_val_transformed: Any,
    y_val: np.ndarray,
) -> Any:
    """Calibrate a fitted model on validation data across sklearn versions.

    Modern scikit-learn versions use ``FrozenEstimator`` with prefit
    calibration. Older versions use ``cv="prefit"`` with either the
    ``estimator`` or ``base_estimator`` constructor keyword. If calibration
    cannot be fitted, the raw model is returned with a warning.
    """
    attempts: list[Any] = []

    frozen_estimator: Any = None
    try:
        from sklearn.frozen import FrozenEstimator

        frozen_estimator = FrozenEstimator
    except Exception:
        frozen_estimator = None

    if frozen_estimator is not None:
        def _make_frozen_calibrator() -> Any:
            return CalibratedClassifierCV(
                estimator=frozen_estimator(raw_model),
                method="sigmoid",
            )

        attempts.append(_make_frozen_calibrator)

    def _make_prefit_estimator_calibrator() -> Any:
        return CalibratedClassifierCV(
            estimator=raw_model,
            method="sigmoid",
            cv="prefit",
        )

    def _make_prefit_base_calibrator() -> Any:
        return CalibratedClassifierCV(
            base_estimator=raw_model,
            method="sigmoid",
            cv="prefit",
        )

    attempts.append(_make_prefit_estimator_calibrator)
    attempts.append(_make_prefit_base_calibrator)

    last_error: Exception | None = None
    for make_calibrator in attempts:
        try:
            calibrated = make_calibrator()
            calibrated.fit(X_val_transformed, y_val)
            _positive_class_probabilities(calibrated, X_val_transformed[:1])
            return calibrated
        except Exception as exc:
            last_error = exc
            continue

    warnings.warn(
        "Probability calibration failed; using the selected raw model "
        f"without calibration. Last error: {last_error}",
        RuntimeWarning,
        stacklevel=2,
    )
    return raw_model


def _select_best_model(
    val_evaluations: Mapping[str, Mapping[str, float | int]],
    fitted_models: Mapping[str, Any],
) -> str:
    """Select the best model by validation ROC AUC with a safe fallback."""
    ranked: Any = []
    try:
        ranked = compare_models(val_evaluations, sort_by="roc_auc")
    except Exception as exc:
        warnings.warn(
            f"Could not rank candidate models by ROC AUC ({exc}); "
            "falling back to the first trained model.",
            RuntimeWarning,
            stacklevel=2,
        )

    if isinstance(ranked, list):
        for entry in ranked:
            if isinstance(entry, Mapping):
                model_name = entry.get("model")
                if model_name in fitted_models:
                    return str(model_name)

    if fitted_models:
        return str(next(iter(fitted_models)))
    raise ValueError("No candidate models were trained successfully.")


def _tree_shap_summary(
    best_name: str,
    best_raw_model: Any,
    X_test_transformed: Any,
    feature_names: list[str],
) -> list[dict[str, float | str]]:
    """Compute SHAP top features for tree models, with a clean fallback."""
    if best_name not in _TREE_MODEL_NAMES:
        return []

    if compute_shap_summary is None:
        reason = _SHAP_IMPORT_ERROR or "shap is unavailable"
        warnings.warn(
            f"SHAP summary skipped because shaplib could not be imported: "
            f"{reason}",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    try:
        summary = compute_shap_summary(
            best_raw_model,
            X_test_transformed,
            feature_names,
            max_samples=_DEFAULT_MAX_SAMPLES,
            top_k=_DEFAULT_SUMMARY_TOP_K,
            random_state=RANDOM_STATE,
        )
        return list(summary) if summary is not None else []
    except Exception as exc:
        warnings.warn(
            "SHAP summary could not be computed for the selected model; "
            f"continuing without it. Reason: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return []


def run_training(
    csv_path: str | Path | None = None,
    sample_size: int | None = None,
) -> dict[str, Any]:
    """Run the full training, evaluation, calibration, and saving pipeline.

    Args:
        csv_path: Optional path to the raw CSV data. If omitted, the data
            loader's default data location is used when available.
        sample_size: Optional maximum number of raw rows to load; must be an
            integer >= 1 when provided.

    Returns:
        A dictionary with the selected model name, optimal threshold, output
        paths, and the JSON-safe metrics report.

    Raises:
        ValueError: If data splits, target columns, sample size, or model
            predictions are invalid.
    """
    validated_sample_size = _validate_positive_sample_size(sample_size)
    resolved_csv_path = _resolve_csv_path(csv_path)

    raw_data = _call_loader(resolved_csv_path, validated_sample_size)
    train_df, val_df, test_df = _call_splitter(raw_data)

    # Validate all target columns before splitting X and y.
    X_train, y_train = _split_features_target(train_df, "train_df")
    X_val, y_val = _split_features_target(val_df, "val_df")
    X_test, y_test = _split_features_target(test_df, "test_df")

    # Fit the preprocessor strictly on the training split.
    preprocessor, numeric_cols, categorical_cols = _unpack_preprocessor(
        build_preprocessor(X_train),
        X_train,
    )
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    try:
        feature_names_raw = preprocessor.get_feature_names_out()
    except Exception as exc:
        raise ValueError(
            "The fitted preprocessor must provide get_feature_names_out()."
        ) from exc
    feature_names = [str(name) for name in list(feature_names_raw)]
    if len(feature_names) != X_train_t.shape[1]:
        raise ValueError(
            "Preprocessor feature names do not match the transformed matrix: "
            f"{len(feature_names)} names versus {X_train_t.shape[1]} columns."
        )

    candidate_models = get_candidate_models()
    val_evaluations: dict[str, dict[str, float | int]] = {}
    fitted_models: dict[str, Any] = {}

    for model_name, model in candidate_models.items():
        model.fit(X_train_t, y_train)
        val_proba = _positive_class_probabilities(model, X_val_t)
        val_evaluations[model_name] = evaluate_predictions(
            y_val,
            val_proba,
            threshold=0.5,
            include_cost=True,
            cost_fn=DEFAULT_COST_FN,
            cost_fp=DEFAULT_COST_FP,
        )
        fitted_models[model_name] = model

    best_name = _select_best_model(val_evaluations, fitted_models)
    best_raw_model = fitted_models[best_name]

    calibrated_model = _calibrate_on_validation(
        best_raw_model,
        X_val_t,
        y_val,
    )
    val_proba_cal = _positive_class_probabilities(calibrated_model, X_val_t)

    threshold_result = find_optimal_threshold(
        y_val,
        val_proba_cal,
        cost_fn=DEFAULT_COST_FN,
        cost_fp=DEFAULT_COST_FP,
    )
    optimal_threshold = float(threshold_result["optimal_threshold"])

    test_proba_cal = _positive_class_probabilities(calibrated_model, X_test_t)
    test_metrics_0_5 = evaluate_predictions(
        y_test,
        test_proba_cal,
        threshold=0.5,
        include_cost=True,
        cost_fn=DEFAULT_COST_FN,
        cost_fp=DEFAULT_COST_FP,
    )
    test_metrics_optimal = evaluate_predictions(
        y_test,
        test_proba_cal,
        threshold=optimal_threshold,
        include_cost=True,
        cost_fn=DEFAULT_COST_FN,
        cost_fp=DEFAULT_COST_FP,
    )

    shap_top_features = _tree_shap_summary(
        best_name,
        best_raw_model,
        X_test_t,
        feature_names,
    )

    report: dict[str, Any] = {
        "best_model_name": best_name,
        "validation_metrics": val_evaluations,
        "selected_validation_metrics": val_evaluations[best_name],
        "threshold_tuning": threshold_result,
        "optimal_threshold": optimal_threshold,
        "test_metrics": {
            "threshold_0_5": test_metrics_0_5,
            "optimal_threshold": test_metrics_optimal,
        },
        "shap_top_features": shap_top_features,
        "feature_names": feature_names,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }
    safe_report = _sanitize_json_tree(to_json_safe_metrics(report))

    artifacts_dir = Path(ARTIFACTS_DIR)
    reports_dir = Path(REPORTS_DIR)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = artifacts_dir / "model_bundle.joblib"
    metrics_path = reports_dir / "metrics.json"

    model_bundle = {
        "best_model_name": best_name,
        "preprocessor": preprocessor,
        "calibrated_model": calibrated_model,
        "raw_model": best_raw_model,
        "feature_names": feature_names,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "optimal_threshold": optimal_threshold,
    }
    joblib.dump(model_bundle, artifact_path)

    metrics_json = json.dumps(safe_report, indent=2, allow_nan=False)
    metrics_path.write_text(metrics_json + "\n", encoding="utf-8")

    return {
        "best_model_name": best_name,
        "optimal_threshold": optimal_threshold,
        "artifact_path": str(artifact_path),
        "metrics_path": str(metrics_path),
        "metrics": safe_report,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser for training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate CreditGuard AI credit-default models.",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Optional path to the Lending Club CSV data file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional maximum number of raw rows to load.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse CLI arguments and run the training pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_training(
        csv_path=args.csv_path,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()