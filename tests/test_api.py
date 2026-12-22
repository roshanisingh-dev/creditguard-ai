"""Tests for the CreditGuard AI FastAPI service in ``api.main``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import api.main as api_main
from api.main import app

NUMERIC_COLS = ["loan_amnt", "int_rate", "annual_inc", "dti", "acc_open_past_24mths"]
CATEGORICAL_COLS = ["term", "grade", "home_ownership"]
VALID_FEATURES: dict[str, Any] = {
    "loan_amnt": 15000.0,
    "int_rate": 12.5,
    "annual_inc": 65000.0,
    "dti": 18.2,
    "term": " 36 months",
    "grade": "B",
    "home_ownership": "RENT",
    "acc_open_past_24mths": 4,
}


def _build_bundle(tmp_path: Path) -> dict[str, Any]:
    """Fit a small real preprocessor and tree model and save the bundle."""
    rows = [
        [15000.0, 12.5, 65000.0, 18.2, 4, " 36 months", "B", "RENT", 0],
        [22000.0, 18.2, 48000.0, 29.5, 7, " 60 months", "D", "RENT", 1],
        [9000.0, 7.9, 95000.0, 11.0, 2, " 36 months", "A", "MORTGAGE", 0],
        [30000.0, 22.5, 39000.0, 35.0, 9, " 60 months", "E", "OWN", 1],
        [12000.0, 10.1, 72000.0, 15.0, 3, " 36 months", "B", "MORTGAGE", 0],
        [18000.0, 15.6, 55000.0, 24.0, 6, " 60 months", "C", "RENT", 1],
    ]
    columns = NUMERIC_COLS + CATEGORICAL_COLS
    frame = pd.DataFrame([row[:-1] for row in rows], columns=columns)
    target = [row[-1] for row in rows]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )
    X_transformed = preprocessor.fit_transform(frame)

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_transformed, target)

    bundle: dict[str, Any] = {
        "best_model_name": "random_forest",
        "preprocessor": preprocessor,
        "calibrated_model": model,
        "raw_model": model,
        "feature_names": [str(name) for name in preprocessor.get_feature_names_out()],
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "optimal_threshold": 0.5,
    }
    joblib.dump(bundle, tmp_path / "model_bundle.joblib")
    return bundle


@pytest.fixture()
def bundle_path(tmp_path: Path) -> Path:
    """Create a valid model bundle in a temporary directory."""
    _build_bundle(tmp_path)
    return tmp_path / "model_bundle.joblib"


@pytest.fixture()
def client(
    bundle_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """Return a TestClient pointed at temporary model and metrics files."""
    monkeypatch.setattr(api_main, "_BUNDLE_PATH", bundle_path)
    monkeypatch.setattr(api_main, "_METRICS_PATH", tmp_path / "missing_metrics.json")
    monkeypatch.setattr(api_main, "_MODEL_BUNDLE", None)
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        monkeypatch.setattr(api_main, "_MODEL_BUNDLE", None)


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_name"], str) and body["model_name"]
    assert 0.0 <= body["optimal_threshold"] <= 1.0
    assert body["num_features_transformed"] > 0


def test_metrics_endpoint(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_response = client.get("/metrics")
    assert missing_response.status_code == 404

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_model_name": "random_forest",
                "optimal_threshold": 0.5,
                "validation_metrics": {"random_forest": {"roc_auc": 0.91}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_main, "_METRICS_PATH", metrics_path)

    response = client.get("/metrics")

    assert response.status_code == 200
    body = response.json()
    assert "best_model_name" in body
    assert "optimal_threshold" in body


def test_predict_endpoint_valid_payload(client: TestClient) -> None:
    payload = {"features": VALID_FEATURES, "top_k": 5}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["prediction"] in {0, 1}
    assert body["decision"] in {"High Risk (Default)", "Low Risk (Approve)"}
    assert isinstance(body["top_risk_drivers"], list)
    assert len(body["top_risk_drivers"]) <= payload["top_k"]


def test_predict_endpoint_empty_features_returns_400(client: TestClient) -> None:
    response = client.post("/predict", json={"features": {}, "top_k": 5})

    assert response.status_code == 400