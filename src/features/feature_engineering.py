"""Feature Engineering Module for CreditGuard Fraud Detection.

Transforms raw financial transaction attributes into behavioral, temporal,
spatial, and risk deviation features. Strictly prevents data leakage by ensuring
features only use information available at the exact time of the transaction.
"""

import sys
from pathlib import Path
from typing import Optional, Union, Dict, Any

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.utils.config import Config


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible feature engineering transformer for transaction data."""

    def __init__(self) -> None:
        pass

    def fit(self, X: Union[pd.DataFrame, Dict[str, Any]], y: Optional[pd.Series] = None) -> "FraudFeatureEngineer":
        """Fit transformer (stateless to guarantee zero data leakage)."""
        return self

    def transform(self, X: Union[pd.DataFrame, Dict[str, Any]]) -> pd.DataFrame:
        """Transform raw transaction features into model-ready engineered features.

        Args:
            X: Input DataFrame or dictionary containing raw transaction records.

        Returns:
            pd.DataFrame with all original and engineered features.
        """
        if isinstance(X, dict):
            df = pd.DataFrame([X])
        elif isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            raise TypeError(f"Expected DataFrame or dict, got {type(X)}")

        # 1. Temporal Feature Extraction
        if Config.features.TIME_COL in df.columns:
            dt_series = pd.to_datetime(df[Config.features.TIME_COL], errors="coerce")
            df["transaction_hour"] = dt_series.dt.hour.fillna(12).astype(int)
            df["transaction_day"] = dt_series.dt.day.fillna(15).astype(int)
            df["transaction_day_of_week"] = dt_series.dt.dayofweek.fillna(2).astype(int)
            df["is_weekend"] = (df["transaction_day_of_week"] >= 5).astype(int)
            # Night hours (01:00 - 05:00) represent high fraud concentration
            df["is_night"] = df["transaction_hour"].isin([1, 2, 3, 4, 5]).astype(int)
        else:
            # Fallbacks if timestamp is absent
            df["transaction_hour"] = df.get("transaction_hour", 12)
            df["transaction_day"] = df.get("transaction_day", 15)
            df["transaction_day_of_week"] = df.get("transaction_day_of_week", 2)
            df["is_weekend"] = df.get("is_weekend", 0)
            df["is_night"] = df.get("is_night", 0)

        # Ensure numerical columns are present and typed correctly as Series
        def _get_series(col_name: str, default_val: float) -> pd.Series:
            if col_name in df.columns:
                return pd.to_numeric(df[col_name], errors="coerce").fillna(default_val)
            return pd.Series(default_val, index=df.index, dtype=float)

        amount = _get_series("amount", 0.0)
        avg_amount = _get_series("avg_transaction_amount", 50.0)
        prev_tx = _get_series("previous_transactions", 5.0)
        failed_tx = _get_series("failed_transaction_count", 0.0)
        time_since = _get_series("time_since_last_transaction", 24.0)
        distance = _get_series("distance_from_home", 5.0)
        account_age = _get_series("account_age_days", 365.0)
        merchant_risk = _get_series("merchant_risk_score", 0.2)

        # 2. Behavioral & Amount Deviation Features (zero-division safe)
        df["amount_deviation"] = amount - avg_amount
        df["amount_ratio_to_average"] = amount / (avg_amount.clip(lower=1.0))
        df["is_high_value_transaction"] = (amount > 1000.0).astype(int)

        # 3. Velocity & Time Dynamics
        # High velocity: very low time_since_last_transaction yields high velocity score
        df["velocity_score"] = 1.0 / (time_since.clip(lower=0.01) + 0.05)
        df["time_since_last_transaction_hours"] = time_since

        # 4. Interaction & Risk Multipliers
        df["distance_to_account_age_ratio"] = distance / (account_age.clip(lower=1.0))
        df["failed_transaction_ratio"] = failed_tx / (prev_tx.clip(lower=0.0) + 1.0)
        df["risk_score_composite"] = merchant_risk * df["amount_ratio_to_average"]

        # 5. Device & Channel Nuances
        if "device_type" in df.columns:
            df["is_new_device"] = ((prev_tx < 3) & (df["device_type"] == "web_browser")).astype(int)
        else:
            df["is_new_device"] = 0

        # Fill any remaining NaNs
        df = df.fillna(0)

        return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Helper function to run feature engineering on a DataFrame."""
    transformer = FraudFeatureEngineer()
    return transformer.transform(df)
