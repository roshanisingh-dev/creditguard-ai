from pathlib import Path
from typing import Final

BASE_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = BASE_DIR / "data"
ARTIFACTS_DIR: Final[Path] = BASE_DIR / "artifacts"
REPORTS_DIR: Final[Path] = BASE_DIR / "reports"

RANDOM_STATE: Final[int] = 42
SAMPLE_SIZE: Final[int] = 80_000
TARGET_COL: Final[str] = "target"
STATUS_COL: Final[str] = "loan_status"
DATE_COL: Final[str] = "issue_d"

LEAKAGE_COLS: Final[set[str]] = {
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "debt_settlement_flag",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
}

DEFAULT_COST_FN: Final[float] = 50_000.0
DEFAULT_COST_FP: Final[float] = 5_000.0