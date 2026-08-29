"""Configuration module for CreditGuard Fraud Detection System.

Centralizes paths, feature groups, modeling hyperparameters, cost parameters,
and risk tier thresholds. Uses pathlib to ensure cross-platform compatibility.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any


# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# File Paths
RAW_DATA_PATH = DATA_DIR / "transactions.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
THRESHOLD_PATH = ARTIFACTS_DIR / "threshold.json"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names.json"
DB_PATH = DATA_DIR / "predictions.db"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FeatureConfig:
    """Feature group definitions for training and inference."""

    # Raw input columns
    RAW_NUMERICAL_COLS: List[str] = field(
        default_factory=lambda: [
            "amount",
            "customer_age",
            "previous_transactions",
            "avg_transaction_amount",
            "account_age_days",
            "transaction_frequency",
            "distance_from_home",
            "failed_transaction_count",
            "time_since_last_transaction",
            "merchant_risk_score",
        ]
    )

    RAW_CATEGORICAL_COLS: List[str] = field(
        default_factory=lambda: [
            "merchant_category",
            "location",
            "payment_method",
            "device_type",
            "is_international",
        ]
    )

    TIME_COL: str = "transaction_time"
    TARGET_COL: str = "fraud"
    ID_COLS: List[str] = field(
        default_factory=lambda: ["transaction_id", "customer_id"]
    )

    # Engineered numerical columns
    ENGINEERED_NUMERICAL_COLS: List[str] = field(
        default_factory=lambda: [
            "amount_deviation",
            "amount_ratio_to_average",
            "velocity_score",
            "distance_to_account_age_ratio",
            "failed_transaction_ratio",
            "risk_score_composite",
            "time_since_last_transaction_hours",
        ]
    )

    # Engineered categorical/boolean columns
    ENGINEERED_CATEGORICAL_COLS: List[str] = field(
        default_factory=lambda: [
            "transaction_hour",
            "transaction_day_of_week",
            "is_weekend",
            "is_night",
            "is_high_value_transaction",
            "is_new_device",
        ]
    )


@dataclass
class CostConfig:
    """Cost configuration for cost-sensitive threshold optimization.
    
    False Positive: A legitimate transaction flagged as fraud.
      - Estimated customer friction, manual analyst review, OTP costs.
    False Negative: A fraudulent transaction allowed through.
      - Direct financial loss (chargeback, merchant fees, reimbursement).
    """

    COST_FP: float = 15.0   # $15 per manual review / customer friction
    COST_FN: float = 350.0  # $350 estimated average fraud chargeback loss
    DEFAULT_THRESHOLD: float = 0.50
    LOW_RISK_CUTOFF: float = 0.30


@dataclass
class AppConfig:
    """Master Application Configuration."""

    random_seed: int = 42
    test_size: float = 0.2
    n_splits: int = 5
    features: FeatureConfig = field(default_factory=FeatureConfig)
    cost: CostConfig = field(default_factory=CostConfig)


# Singleton instance
Config = AppConfig()
