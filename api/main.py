"""FastAPI service for CreditGuard AI credit-default risk assessment.

The service scores one loan applicant at a time with the calibrated model
saved by the training pipeline. Class ``1`` marks a default or charged-off
loan; class ``0`` marks a non-default or paid loan.

Run the service from the project root with::

    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR, REPORTS_DIR
from src.explainability import explain_single_row

__all__ = ["app", "RiskDriver", "HealthResponse", "PredictRequest", "PredictResponse"]

logger = logging.getLogger(__name__)

_BUNDLE_PATH = Path(ARTIFACTS_DIR) / "model_bundle.joblib"
_METRICS_PATH = Path(REPORTS_DIR) / "metrics.json"
_REQUIRED_BUNDLE_KEYS = (
    "best_model_name",
    "preprocessor",
    "calibrated_model",
    "raw_model",
    "feature_names",
    "numeric_cols",
    "categorical_cols",
    "optimal_threshold",
)
_TREE_MODEL_NAMES = {"lightgbm", "random_forest"}
_TREE_MODEL_CLASS_NAMES = {"LGBMClassifier", "RandomForestClassifier"}
_DEFAULT_THRESHOLD = 0.09

_BUNDLE_LOCK = threading.Lock()
_MODEL_BUNDLE: dict[str, Any] | None = None

app = FastAPI(
    title="CreditGuard AI API",
    description="Binary credit-default risk assessment (1 = default, 0 = non-default).",
    version="1.0.0",
)


class RiskDriver(BaseModel):
    """Single SHAP feature contribution for an applicant."""

    feature: str
    shap_value: float
    direction: str


class PredictRequest(BaseModel):
    """Applicant payload for a single default-risk prediction."""

    features: dict[str, Any] = Field(
        ...,
        description="Raw applicant features keyed by the bundle's column names.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of SHAP risk drivers to return.",
    )


class PredictResponse(BaseModel):
    """Prediction result for one applicant."""

    model_name: str
    default_probability: float
    threshold: float
    prediction: int
    decision: str
    top_risk_drivers: list[RiskDriver]


class HealthResponse(BaseModel):
    """Service health and model metadata."""

    status: str
    model_name: str
    optimal_threshold: float
    num_features_transformed: int


def _load_model_bundle() -> dict[str, Any]:
    """Load and validate the model bundle from disk.

    Raises:
        HTTPException: 503 if the bundle file is missing, cannot be read, or
            does not have the expected structure.
    """
    if not _BUNDLE_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model bundle not found at {_BUNDLE_PATH}. "
                "Run the training pipeline first to create it."
            ),
        )

    try:
        bundle = joblib.load(_BUNDLE_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load model bundle from {_BUNDLE_PATH}: {exc}",
        ) from exc

    if not isinstance(bundle, dict):
        raise HTTPException(
            status_code=503,
            detail="Model bundle is invalid: expected a dictionary.",
        )

    missing = [key for key in _REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model bundle is invalid: missing keys "
                + ", ".join(missing)
                + "."
            ),
        )
    return bundle


def get_model_bundle() -> dict[str, Any]:
    """Return the cached model bundle, loading it lazily on first use.

    Raises:
        HTTPException: 503 if the bundle is not available.
    """
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is not None:
        return _MODEL_BUNDLE

    with _BUNDLE_LOCK:
        if _MODEL_BUNDLE is None:
            _MODEL_BUNDLE = _load_model_bundle()
    return _MODEL_BUNDLE


def _expected_raw_columns(bundle: dict[str, Any]) -> list[str]:
    """Return bundled raw columns, deduplicated in numeric-then-categorical order."""
    columns: list[str] = []
    seen: set[str] = set()
    for key in ("numeric_cols", "categorical_cols"):
        raw_columns = bundle.get(key) or []
        if not isinstance(raw_columns, (list, tuple)):
            raise HTTPException(
                status_code=503,
                detail=f"Model bundle is invalid: {key} must be a list of column names.",
            )
        for column in raw_columns:
            name = str(column)
            if name not in seen:
                seen.add(name)
                columns.append(name)
    if not columns:
        raise HTTPException(
            status_code=503,
            detail="Model bundle is invalid: it defines no input columns.",
        )
    return columns


def _is_missing(value: Any) -> bool:
    """Return True when a single feature value is None, NaN, or NA."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _build_feature_frame(
    features: dict[str, Any],
    columns: list[str],
    numeric_cols: set[str],
) -> pd.DataFrame:
    """Align incoming applicant features with the bundle's raw columns.

    Extra keys are ignored. Missing numeric fields default to ``NaN`` and
    missing categorical fields default to ``None`` so the fitted preprocessor
    can impute them.
    """
    row: dict[str, Any] = {}
    for column in columns:
        value = features.get(column)
        if _is_missing(value):
            row[column] = float("nan") if column in numeric_cols else None
        else:
            row[column] = value

    try:
        return pd.DataFrame([row], columns=columns)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not build applicant features: {exc}",
        ) from exc


def _is_tree_model(bundle: dict[str, Any]) -> bool:
    """Return True when the bundle's raw model is a supported tree model."""
    model_name = str(bundle.get("best_model_name", "")).strip().lower()
    if model_name in _TREE_MODEL_NAMES:
        return True
    raw_model = bundle.get("raw_model")
    return type(raw_model).__name__ in _TREE_MODEL_CLASS_NAMES


def _compute_top_risk_drivers(
    bundle: dict[str, Any],
    X_transformed: Any,
    top_k: int,
) -> list[RiskDriver]:
    """Return local SHAP risk drivers for a tree model, or an empty list.

    Explainability errors are logged and never stop a prediction response.
    """
    if not _is_tree_model(bundle):
        return []

    try:
        raw_drivers = explain_single_row(
            bundle["raw_model"],
            X_transformed,
            bundle["feature_names"],
            top_k=top_k,
        )
        if not raw_drivers:
            return []

        drivers: list[RiskDriver] = []
        for item in raw_drivers:
            if not isinstance(item, dict):
                continue
            shap_val = float(item.get("shap_value", 0.0))
            if not math.isfinite(shap_val):
                continue
            direction = str(
                item.get(
                    "direction",
                    "increases_risk" if shap_val > 0.0 else "decreases_risk",
                )
            )
            drivers.append(
                RiskDriver(
                    feature=str(item.get("feature", "")),
                    shap_value=shap_val,
                    direction=direction,
                )
            )
        return drivers
    except Exception as exc:
        logger.warning("Could not compute SHAP risk drivers: %s", exc)
        return []


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service status and key model metadata."""
    bundle = get_model_bundle()
    feature_names = list(bundle["feature_names"])
    return HealthResponse(
        status="ok",
        model_name=str(bundle["best_model_name"]),
        optimal_threshold=float(bundle["optimal_threshold"]),
        num_features_transformed=len(feature_names),
    )


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Return the saved training metrics report.

    Raises:
        HTTPException: 404 if the report is missing, or 500 if it cannot be
            read or parsed as JSON.
    """
    if not _METRICS_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Metrics report not found at {_METRICS_PATH}. "
                "Run the training pipeline first to create it."
            ),
        )
    try:
        report = json.loads(_METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read metrics report at {_METRICS_PATH}: {exc}",
        ) from exc
    if not isinstance(report, dict):
        raise HTTPException(
            status_code=500,
            detail=f"Metrics report at {_METRICS_PATH} must contain a JSON object.",
        )
    return report


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Score one applicant and explain the top default-risk drivers.

    Args:
        payload: Applicant features and the number of risk drivers to return.

    Raises:
        HTTPException: 503 if the model bundle is unavailable, or 400 if the
            features cannot be transformed or scored.
    """
    bundle = get_model_bundle()
    if not payload.features:
        raise HTTPException(
            status_code=400,
            detail="features must contain at least one applicant field.",
        )

    columns = _expected_raw_columns(bundle)
    numeric_cols = {str(column) for column in bundle.get("numeric_cols") or []}
    feature_frame = _build_feature_frame(payload.features, columns, numeric_cols)

    try:
        X_transformed = bundle["preprocessor"].transform(feature_frame)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not transform applicant features: {exc}",
        ) from exc

    try:
        probabilities = bundle["calibrated_model"].predict_proba(X_transformed)
        probability = float(probabilities[0, 1])
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not compute default probability: {exc}",
        ) from exc

    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise HTTPException(
            status_code=400,
            detail=f"Model returned an invalid default probability: {probability!r}.",
        )

    threshold = float(bundle.get("optimal_threshold", _DEFAULT_THRESHOLD))
    prediction = 1 if probability >= threshold else 0
    decision = "High Risk (Default)" if prediction == 1 else "Low Risk (Approve)"
    top_risk_drivers = _compute_top_risk_drivers(
        bundle,
        X_transformed,
        payload.top_k,
    )

    return PredictResponse(
        model_name=str(bundle["best_model_name"]),
        default_probability=probability,
        threshold=threshold,
        prediction=prediction,
        decision=decision,
        top_risk_drivers=top_risk_drivers,
    )