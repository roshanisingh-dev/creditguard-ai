"""Streamlit frontend for CreditGuard AI credit-default risk assessment.

The app talks to the FastAPI backend at ``CREDITGUARD_API_URL`` (default
``http://127.0.0.1:8000``) and reads the saved training report from
``REPORTS_DIR``. Class ``1`` marks a default or charged-off loan; class ``0``
marks a non-default or paid loan.

Run the app from the project root with::

    streamlit run ui/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import REPORTS_DIR

__all__ = ["main"]

_PAGE_TITLE = "CreditGuard AI — Credit Default Risk"
_DEFAULT_API_URL = "http://127.0.0.1:8000"
_REQUEST_TIMEOUT_SECONDS = 15

_TERM_OPTIONS = [" 36 months", " 60 months"]
_GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"]
_HOME_OWNERSHIP_OPTIONS = ["RENT", "OWN", "MORTGAGE", "OTHER"]


def get_api_url() -> str:
    """Return the backend base URL from the environment, without a trailing slash."""
    return os.environ.get("CREDITGUARD_API_URL", _DEFAULT_API_URL).rstrip("/")


def _format_probability(value: Any) -> str:
    """Format a probability in [0, 1] as a percentage string."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


def _format_threshold(value: Any) -> str:
    """Format a decision threshold with two decimal places."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    return f"{float(value):.2f}"


def _format_currency(value: Any) -> str:
    """Format a dollar amount with thousands separators."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    return f"${float(value):,.0f}"


def _extract_error_detail(response: requests.Response) -> str:
    """Extract a readable error message from a failed API response."""
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or response.reason or "Unknown error."

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail
        if detail is not None:
            return json.dumps(detail, default=str)
    return str(payload)


def _drivers_frame(drivers: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a clean table of SHAP risk drivers."""
    frame = pd.DataFrame(drivers)
    preferred = [
        column for column in ("feature", "shap_value", "direction") if column in frame.columns
    ]
    remaining = [column for column in frame.columns if column not in preferred]
    frame = frame[preferred + remaining]
    if "shap_value" in frame.columns:
        frame["shap_value"] = pd.to_numeric(frame["shap_value"], errors="coerce").round(4)
    return frame


def _validation_frame(validation_metrics: Any) -> pd.DataFrame | None:
    """Build a model comparison table sorted by validation ROC AUC."""
    if not isinstance(validation_metrics, dict) or not validation_metrics:
        return None

    rows = {
        str(model_name): metrics
        for model_name, metrics in validation_metrics.items()
        if isinstance(metrics, dict)
    }
    if not rows:
        return None

    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "model"
    frame = frame.reset_index()

    if "roc_auc" in frame.columns:
        frame["roc_auc"] = pd.to_numeric(frame["roc_auc"], errors="coerce")
        frame = frame.sort_values("roc_auc", ascending=False, na_position="last")

    for column in frame.columns:
        if column != "model" and pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].round(4)

    return frame.reset_index(drop=True)


def _shap_frame(shap_features: Any) -> pd.DataFrame | None:
    """Build a clean table of global SHAP feature importance."""
    if not isinstance(shap_features, list) or not shap_features:
        return None
    if not all(isinstance(item, dict) for item in shap_features):
        return None

    frame = pd.DataFrame(shap_features)
    preferred = [
        column for column in ("feature", "mean_abs_shap") if column in frame.columns
    ]
    remaining = [column for column in frame.columns if column not in preferred]
    frame = frame[preferred + remaining]
    if "mean_abs_shap" in frame.columns:
        frame["mean_abs_shap"] = pd.to_numeric(frame["mean_abs_shap"], errors="coerce").round(4)
    return frame


def _show_prediction_result(result: dict[str, Any]) -> None:
    """Render metric cards and risk drivers from a successful /predict response."""
    probability = result.get("default_probability")
    threshold = result.get("threshold", result.get("optimal_threshold"))
    decision = result.get("decision", "Unknown")

    probability_column, threshold_column, decision_column = st.columns(3)
    probability_column.metric("Default Probability", _format_probability(probability))
    threshold_column.metric("Optimal Threshold", _format_threshold(threshold))
    decision_column.metric("Decision", str(decision))

    st.subheader("Top Risk Drivers")
    st.caption(
        "Positive SHAP values increase default risk. Negative SHAP values decrease it."
    )
    drivers = result.get("top_risk_drivers")
    if not isinstance(drivers, list) or not drivers:
        st.info(
            "No risk drivers were returned for this applicant. "
            "The selected model may not support SHAP explanations."
        )
        return

    rows = [item for item in drivers if isinstance(item, dict)]
    if not rows:
        st.info("No risk drivers were returned for this applicant.")
        return
    st.dataframe(_drivers_frame(rows), hide_index=True, width="stretch")


def _submit_prediction(
    features: dict[str, Any],
    top_k: int,
) -> dict[str, Any] | None:
    """Send one applicant to the backend and return the response, or show an error."""
    api_url = get_api_url()
    try:
        response = requests.post(
            f"{api_url}/predict",
            json={"features": features, "top_k": top_k},
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout:
        st.error(
            f"The prediction request timed out after {_REQUEST_TIMEOUT_SECONDS} seconds. "
            f"Check that the CreditGuard API at {api_url} is running and responsive."
        )
        return None
    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not connect to the CreditGuard API at {api_url}. "
            "Start it with: uvicorn api.main:app --port 8000"
        )
        return None
    except requests.exceptions.RequestException as exc:
        st.error(f"The prediction request failed: {exc}")
        return None

    if response.status_code != 200:
        detail = _extract_error_detail(response)
        st.error(f"The API returned HTTP {response.status_code}: {detail}")
        return None

    try:
        result = response.json()
    except ValueError:
        st.error("The API returned a response that is not valid JSON.")
        return None
    if not isinstance(result, dict):
        st.error("The API returned an unexpected response format.")
        return None
    return result


def render_scorer_tab() -> None:
    """Render the Applicant Risk Scorer tab."""
    st.subheader("Applicant Risk Scorer")
    st.caption(
        "Enter applicant details to estimate the calibrated default probability "
        "and see the top SHAP risk drivers."
    )

    with st.form("applicant_risk_form"):
        first_row = st.columns(3)
        loan_amnt = first_row[0].number_input(
            "Loan amount ($)",
            min_value=500.0,
            max_value=100000.0,
            value=15000.0,
            step=500.0,
            format="%.2f",
            key="loan_amnt",
        )
        int_rate = first_row[1].number_input(
            "Interest rate (%)",
            min_value=0.0,
            max_value=100.0,
            value=13.5,
            step=0.1,
            format="%.2f",
            key="int_rate",
        )
        annual_inc = first_row[2].number_input(
            "Annual income ($)",
            min_value=0.0,
            max_value=10000000.0,
            value=65000.0,
            step=1000.0,
            format="%.2f",
            key="annual_inc",
        )

        second_row = st.columns(3)
        dti = second_row[0].number_input(
            "Debt-to-income ratio (DTI)",
            min_value=0.0,
            max_value=100.0,
            value=18.0,
            step=0.5,
            format="%.2f",
            key="dti",
        )
        term = second_row[1].selectbox(
            "Loan term",
            options=_TERM_OPTIONS,
            index=0,
            key="term",
        )
        grade = second_row[2].selectbox(
            "Loan grade",
            options=_GRADE_OPTIONS,
            index=2,
            key="grade",
        )

        third_row = st.columns(3)
        home_ownership = third_row[0].selectbox(
            "Home ownership",
            options=_HOME_OWNERSHIP_OPTIONS,
            index=0,
            key="home_ownership",
        )
        acc_open_past_24mths = third_row[1].number_input(
            "Accounts opened in past 24 months",
            min_value=0,
            max_value=100,
            value=5,
            step=1,
            key="acc_open_past_24mths",
        )
        top_k = third_row[2].slider(
            "Number of risk drivers (top_k)",
            min_value=3,
            max_value=10,
            value=5,
            step=1,
            key="top_k",
        )

        submitted = st.form_submit_button("Score Applicant", type="primary")

    if submitted:
        features: dict[str, Any] = {
            "loan_amnt": float(loan_amnt),
            "int_rate": float(int_rate),
            "annual_inc": float(annual_inc),
            "dti": float(dti),
            "term": term,
            "grade": grade,
            "home_ownership": home_ownership,
            "acc_open_past_24mths": int(acc_open_past_24mths),
        }
        result = _submit_prediction(features, int(top_k))
        if result is not None:
            _show_prediction_result(result)


def render_report_tab() -> None:
    """Render the Model & Threshold Report tab from reports/metrics.json."""
    st.subheader("Model & Threshold Report")
    metrics_path = Path(REPORTS_DIR) / "metrics.json"
    if not metrics_path.is_file():
        st.warning(
            f"No metrics report found at {metrics_path}. "
            "Run the training pipeline first: python -m src.train"
        )
        return

    try:
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read the metrics report at {metrics_path}: {exc}")
        return
    if not isinstance(report, dict):
        st.error(f"The metrics report at {metrics_path} must contain a JSON object.")
        return

    tuning = report.get("threshold_tuning")
    tuning = tuning if isinstance(tuning, dict) else {}
    model_name = report.get("best_model_name", "N/A")
    optimal_threshold = report.get("optimal_threshold", tuning.get("optimal_threshold"))
    cost_savings = tuning.get("cost_savings")

    model_column, threshold_column, savings_column = st.columns(3)
    model_column.metric("Selected Model", str(model_name))
    threshold_column.metric("Optimal Threshold", _format_threshold(optimal_threshold))
    savings_column.metric("Threshold Tuning Savings", _format_currency(cost_savings))

    default_cost = tuning.get("default_threshold_0_5_cost")
    optimal_cost = tuning.get("optimal_cost")
    if isinstance(default_cost, (int, float)) and isinstance(optimal_cost, (int, float)):
        st.caption(
            f"Expected cost at threshold 0.5: {_format_currency(default_cost)}  |  "
            f"Expected cost at optimal threshold: {_format_currency(optimal_cost)}"
        )

    st.subheader("Validation Model Comparison")
    comparison = _validation_frame(report.get("validation_metrics"))
    if comparison is None:
        st.info("No validation metrics are available in the report.")
    else:
        st.dataframe(comparison, hide_index=True, width="stretch")

    st.subheader("Global SHAP Feature Importance")
    shap_table = _shap_frame(report.get("shap_top_features"))
    if shap_table is None:
        st.info(
            "No global SHAP feature importance is available in the report. "
            "The selected model may not be tree-based."
        )
    else:
        st.dataframe(shap_table, hide_index=True, width="stretch")


def main() -> None:
    """Configure the page and render both tabs."""
    st.set_page_config(
        page_title=_PAGE_TITLE,
        page_icon="🛡️",
        layout="wide",
    )
    st.title(_PAGE_TITLE)
    st.caption(
        "Binary credit-default risk assessment (1 = default or charged-off, "
        "0 = non-default or paid). A missed default costs far more than a rejected "
        "good applicant: C_FN = $50,000 versus C_FP = $5,000. The decision threshold "
        "is tuned to minimize expected cost, and SHAP explainability shows which "
        "features raise or lower each applicant's risk."
    )

    scorer_tab, report_tab = st.tabs(
        ["Applicant Risk Scorer", "Model & Threshold Report"]
    )
    with scorer_tab:
        render_scorer_tab()
    with report_tab:
        render_report_tab()


if __name__ == "__main__":
    main()