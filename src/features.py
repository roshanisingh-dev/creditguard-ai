"""Feature engineering and preprocessing for the credit default model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATE_COL, TARGET_COL

# Columns that hold a value as a text percentage, such as "13.56%".
PERCENT_COLS: tuple[str, ...] = ("int_rate", "revol_util")

# Non-feature, high-cardinality text/ID/date columns excluded from modeling.
NON_FEATURE_COLS: frozenset[str] = frozenset(
    {
        TARGET_COL,
        DATE_COL,
        "_issue_dt",
        "emp_title",
        "title",
        "zip_code",
        "earliest_cr_line",
        "sec_app_earliest_cr_line",
        "url",
        "desc",
    }
)

# Post-origination / outcome columns that leak future repayment or default state.
LEAKAGE_PREFIXES: tuple[str, ...] = (
    "hardship_",
    "debt_settlement_",
    "settlement_",
    "payment_plan_",
)

LEAKAGE_COLS: frozenset[str] = frozenset(
    {
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "last_credit_pull_d",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "orig_projected_additional_accrued_interest",
        "pymnt_plan",
    }
)

# Ratios above this are treated as data errors, not real values.
RATIO_UPPER_BOUND: float = 10.0

# Ratio features that the engineer adds.
ENGINEERED_COLS: tuple[str, ...] = (
    "loan_to_income",
    "engineered_dti",
    "engineered_credit_util",
)


def _is_leakage_col(col: str) -> bool:
    """Return True if a column represents post-origination or leakage data."""
    return col in LEAKAGE_COLS or col.startswith(LEAKAGE_PREFIXES)


def _to_numeric(series: pd.Series) -> pd.Series:
    """Turn a numeric or text column into floats, with bad values as NaN."""
    if is_numeric_dtype(series):
        return series.astype("float64")
    cleaned = (
        series.astype("string").str.strip().str.replace("%", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    upper_bound: float = RATIO_UPPER_BOUND,
) -> pd.Series:
    """Divide two series safely.

    Missing inputs, zero or negative denominators and infinite results become
    NaN. Negative ratios become NaN, and large ratios are clipped.
    """
    num = pd.to_numeric(numerator, errors="coerce").astype("float64")
    den = pd.to_numeric(denominator, errors="coerce").astype("float64")

    valid = den.notna() & num.notna() & (den > 0)
    ratio = pd.Series(np.nan, index=num.index, dtype="float64")
    ratio[valid] = num[valid] / den[valid]

    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    ratio[ratio < 0] = np.nan
    return ratio.clip(upper=upper_bound)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean percentage columns and add safe ratio features.

    The transformer does not learn anything, so ``fit`` only returns ``self``.
    Missing inputs stay NaN. The transformer can run on the raw frame or on an
    already engineered frame.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "CreditFeatureEngineer":
        self._check_input(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_input(X)
        df = X.copy()

        for col in PERCENT_COLS:
            if col in df.columns:
                df[col] = _to_numeric(df[col])

        df["loan_to_income"] = self._ratio(
            df,
            numerator=("loan_amnt",),
            denominator=("annual_inc",),
        )
        df["engineered_dti"] = self._ratio(
            df,
            numerator=("loan_amnt", "revol_bal"),
            denominator=("annual_inc",),
        )
        df["engineered_credit_util"] = self._ratio(
            df,
            numerator=("revol_bal",),
            denominator=("total_rev_hi_lim",),
        )
        return df

    def get_feature_names_out(
        self, input_features: object = None
    ) -> np.ndarray:
        """Report output column names, so the pipeline can name features."""
        names = [] if input_features is None else [str(n) for n in input_features]
        names += [col for col in ENGINEERED_COLS if col not in names]
        return np.asarray(names, dtype=object)

    @staticmethod
    def _check_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer needs a pandas DataFrame")

    @staticmethod
    def _ratio(
        df: pd.DataFrame,
        numerator: tuple[str, ...],
        denominator: tuple[str, ...],
    ) -> pd.Series:
        """Sum the numerator columns and divide by the first present one."""
        if not all(col in df.columns for col in numerator + denominator):
            return pd.Series(np.nan, index=df.index, dtype="float64")

        num = sum(_to_numeric(df[col]) for col in numerator)
        return _safe_ratio(num, _to_numeric(df[denominator[0]]))


def build_preprocessor(
    X_train: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build the preprocessing step for the credit model.

    Returns the fitted-ready ``ColumnTransformer`` plus the numeric and
    categorical feature names found after feature engineering.

    The numeric branch runs ``CreditFeatureEngineer`` first, so the engineered
    ratios exist when the imputer and scaler run.
    """
    engineered = CreditFeatureEngineer().transform(X_train)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in engineered.columns:
        if col in NON_FEATURE_COLS or _is_leakage_col(col):
            continue
        series = engineered[col]
        if is_numeric_dtype(series) or is_bool_dtype(series):
            numeric_cols.append(col)
        elif is_string_dtype(series) or isinstance(
            series.dtype, pd.CategoricalDtype
        ):
            categorical_cols.append(col)

    numeric_inputs = [
        col
        for col in numeric_cols
        if col in X_train.columns and not _is_leakage_col(col)
    ]
    categorical_inputs = [
        col
        for col in categorical_cols
        if col in X_train.columns and not _is_leakage_col(col)
    ]
    numeric_inputs += [
        col
        for col in PERCENT_COLS
        if col in X_train.columns and not _is_leakage_col(col)
    ]
    numeric_inputs = list(dict.fromkeys(numeric_inputs))

    numeric_pipeline = Pipeline(
        steps=[
            ("engineer", CreditFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "encoder",
                OneHotEncoder(
                    max_categories=20,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []
    if numeric_inputs:
        transformers.append(("num", numeric_pipeline, numeric_inputs))
    if categorical_inputs:
        transformers.append(("cat", categorical_pipeline, categorical_inputs))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, numeric_cols, categorical_cols