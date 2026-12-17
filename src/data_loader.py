"""Load and clean Lending Club loan data for the credit risk model."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATE_COL,
    LEAKAGE_COLS,
    RANDOM_STATE,
    SAMPLE_SIZE,
    STATUS_COL,
    TARGET_COL,
)

# Resolved loan outcomes mapped to the binary target.
RESOLVED_STATUSES: dict[str, int] = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
}


def load_and_clean_lending_club(
    csv_path: str | Path,
    sample_size: int | None = SAMPLE_SIZE,
) -> pd.DataFrame:
    """Read a raw Lending Club CSV and return a cleaned modelling frame.

    Keeps only resolved loans, adds the binary ``TARGET_COL``, drops leakage
    columns, optionally samples, and adds a sorted ``_issue_dt`` column.
    """
    df = pd.read_csv(csv_path, low_memory=False)

    if STATUS_COL not in df.columns:
        raise ValueError(f"Missing required column: {STATUS_COL!r}")

    df = df[df[STATUS_COL].isin(RESOLVED_STATUSES)].copy()
    df[TARGET_COL] = df[STATUS_COL].map(RESOLVED_STATUSES).astype("int64")

    drop_cols = [STATUS_COL, *(LEAKAGE_COLS & set(df.columns))]
    df = df.drop(columns=drop_cols)

    if sample_size is not None and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=RANDOM_STATE)

    if DATE_COL in df.columns:
        df["_issue_dt"] = pd.to_datetime(
            df[DATE_COL], format="mixed", errors="coerce"
        )
        df = df.sort_values("_issue_dt", na_position="first").reset_index(drop=True)

    return df


def split_train_val_test(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the frame into train, validation and test sets.

    Uses a chronological split when ``_issue_dt`` is mostly present, else a
    stratified random split on ``TARGET_COL``.
    """
    total = val_size + test_size
    if not 0 < total < 1:
        raise ValueError("val_size + test_size must be between 0 and 1")

    has_dates = (
        "_issue_dt" in df.columns
        and df["_issue_dt"].notna().mean() >= 0.8
    )

    if has_dates:
        ordered = df.sort_values("_issue_dt", na_position="first").reset_index(drop=True)
        n_test = max(1, int(round(len(ordered) * test_size)))
        n_val = max(1, int(round(len(ordered) * val_size)))
        train_end = len(ordered) - n_val - n_test
        train = ordered.iloc[:train_end]
        val = ordered.iloc[train_end : train_end + n_val]
        test = ordered.iloc[train_end + n_val :]
        return (
            train.drop(columns="_issue_dt").reset_index(drop=True),
            val.drop(columns="_issue_dt").reset_index(drop=True),
            test.drop(columns="_issue_dt").reset_index(drop=True),
        )

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Need {TARGET_COL!r} for a stratified split when dates are missing"
        )

    train, holdout = train_test_split(
        df,
        test_size=total,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    val, test = train_test_split(
        holdout,
        test_size=test_size / total,
        stratify=holdout[TARGET_COL],
        random_state=RANDOM_STATE,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )