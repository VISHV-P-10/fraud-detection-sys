"""Production Prediction Engine and Explainability Module for CreditGuard.

Loads serialized model and preprocessing artifacts, accepts raw transaction payloads,
executes zero-leakage feature transformations, computes fraud probabilities,
applies calibrated decision thresholds, assigns risk tiers, and generates
transparent feature attribution explanations.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd

from src.features.feature_engineering import FraudFeatureEngineer
from src.utils.config import (
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    THRESHOLD_PATH,
    Config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class FraudPredictor:
    """Production inference engine for real-time and batch credit card fraud detection."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        preprocessor_path: Path = PREPROCESSOR_PATH,
        threshold_path: Path = THRESHOLD_PATH,
        feature_names_path: Path = FEATURE_NAMES_PATH,
    ) -> None:
        """Initialize and load serialized ML artifacts."""
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.threshold_path = Path(threshold_path)
        self.feature_names_path = Path(feature_names_path)

        self.model = None
        self.preprocessor = None
        self.threshold_config = {}
        self.feature_metadata = {}
        self.feature_engineer = FraudFeatureEngineer()

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load serialized model, preprocessor, and configuration metadata from disk."""
        if not self.model_path.exists() or not self.preprocessor_path.exists():
            logger.warning(
                f"Model or Preprocessor artifact missing at {self.model_path}. "
                "Inference will require fitting or training first."
            )
            return

        try:
            self.model = joblib.load(self.model_path)
            self.preprocessor = joblib.load(self.preprocessor_path)
            logger.info("Successfully loaded model and preprocessor artifacts.")

            if self.threshold_path.exists():
                with open(self.threshold_path, "r") as f:
                    self.threshold_config = json.load(f)
            else:
                self.threshold_config = {
                    "optimal_threshold": Config.cost.DEFAULT_THRESHOLD,
                    "low_risk_cutoff": Config.cost.LOW_RISK_CUTOFF,
                }

            if self.feature_names_path.exists():
                with open(self.feature_names_path, "r") as f:
                    self.feature_metadata = json.load(f)
        except Exception as e:
            logger.error(f"Error loading artifacts: {e}", exc_info=True)

    @property
    def default_threshold(self) -> float:
        """Return the optimal calibrated decision threshold."""
        return float(self.threshold_config.get("optimal_threshold", 0.50))

    @property
    def low_risk_cutoff(self) -> float:
        """Return the low risk cutoff threshold."""
        return float(self.threshold_config.get("low_risk_cutoff", 0.30))

    def _generate_explanation(self, raw_record: Dict[str, Any], engineered_record: pd.Series) -> List[str]:
        """Generate human-understandable explanation factor bullet points for a flagged transaction."""
        reasons = []

        amount = float(raw_record.get("amount", 0.0))
        avg_amount = float(raw_record.get("avg_transaction_amount", 50.0))
        amount_ratio = float(engineered_record.get("amount_ratio_to_average", 1.0))
        hour = int(engineered_record.get("transaction_hour", 12))
        category = str(raw_record.get("merchant_category", ""))
        distance = float(raw_record.get("distance_from_home", 0.0))
        is_intl = int(raw_record.get("is_international", 0))
        failed_count = int(raw_record.get("failed_transaction_count", 0))
        time_since = float(raw_record.get("time_since_last_transaction", 24.0))
        merchant_risk = float(raw_record.get("merchant_risk_score", 0.2))
        account_age = int(raw_record.get("account_age_days", 365))

        # Check for specific anomaly conditions
        if amount_ratio >= 3.0:
            reasons.append(
                f"Transaction amount (₹{amount:,.2f}) is {amount_ratio:.1f}x higher than customer's historical average (₹{avg_amount:,.2f})"
            )
        elif amount > 25_000:
            reasons.append(f"Unusually high absolute transaction amount (₹{amount:,.2f})")

        if hour in [1, 2, 3, 4, 5]:
            reasons.append(f"Transaction occurred during unusual nocturnal hours ({hour:02d}:00)")

        if category in ["crypto_gaming", "jewelry_luxury", "electronics"]:
            reasons.append(f"High-risk merchant category flagged: '{category.replace('_', ' ').title()}'")

        if is_intl == 1 or distance > 1000:
            reasons.append(f"Geographical anomaly: distance from home is {distance:,.1f} km (International: {bool(is_intl)})")

        if time_since < 0.25:
            reasons.append(f"High transaction velocity: only {time_since*60:.0f} minutes since previous transaction")

        if failed_count >= 2:
            reasons.append(f"Suspicious precursor: {failed_count} failed transaction attempts in the last 24h")

        if merchant_risk >= 0.50:
            reasons.append(f"Elevated merchant risk score: {merchant_risk:.2f}")

        if account_age < 30 and amount_ratio > 1.5:
            reasons.append(f"New account profile ({account_age} days old) exhibiting accelerated spending")

        if not reasons:
            reasons.append("Overall multivariate risk pattern matches known fraud profile")

        return reasons

    def predict_transaction(
        self,
        transaction: Union[Dict[str, Any], pd.DataFrame],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Predict fraud probability, binary classification, risk tier, and explanation for a single transaction.

        Args:
            transaction: Raw transaction record as dictionary or single-row DataFrame.
            threshold: Optional custom decision threshold. If None, uses calibrated optimal threshold.

        Returns:
            Dictionary containing prediction results, probabilities, risk tiers, and explanations.
        """
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Model or preprocessor is not loaded. Please train or provide artifacts.")

        if isinstance(transaction, dict):
            raw_df = pd.DataFrame([transaction])
            raw_dict = transaction.copy()
        elif isinstance(transaction, pd.DataFrame):
            raw_df = transaction.copy()
            raw_dict = transaction.iloc[0].to_dict()
        else:
            raise TypeError(f"Expected dict or DataFrame, got {type(transaction)}")

        # 1. Feature Engineering
        df_eng = self.feature_engineer.transform(raw_df)

        # 2. Select columns expected by preprocessor
        num_cols = self.feature_metadata.get(
            "numerical_cols",
            Config.features.RAW_NUMERICAL_COLS + Config.features.ENGINEERED_NUMERICAL_COLS
        )
        cat_cols = self.feature_metadata.get(
            "categorical_cols",
            Config.features.RAW_CATEGORICAL_COLS + Config.features.ENGINEERED_CATEGORICAL_COLS
        )

        valid_num_cols = [c for c in num_cols if c in df_eng.columns]
        valid_cat_cols = [c for c in cat_cols if c in df_eng.columns]
        req_cols = valid_num_cols + valid_cat_cols

        X_input = df_eng[req_cols]

        # 3. Preprocess
        X_proc = self.preprocessor.transform(X_input)

        # 4. Predict Probability
        prob_arr = self.model.predict_proba(X_proc)
        fraud_prob = float(np.round(prob_arr[0, 1], 4))

        # 5. Apply Configurable Decision Threshold
        active_threshold = float(threshold) if threshold is not None else self.default_threshold
        prediction = 1 if fraud_prob >= active_threshold else 0

        # 6. Assign Risk Tier
        if fraud_prob < self.low_risk_cutoff:
            risk_level = "LOW"
            recommendation = "Approve transaction. Standard processing."
        elif fraud_prob < active_threshold:
            risk_level = "MEDIUM"
            recommendation = "Step-up authentication recommended (OTP / biometric verification)."
        else:
            risk_level = "HIGH"
            recommendation = "Flag for immediate review or block transaction. High risk of fraud."

        # 7. Generate Explanations
        reasons = self._generate_explanation(raw_dict, df_eng.iloc[0])

        return {
            "fraud_probability": fraud_prob,
            "prediction": prediction,
            "prediction_label": "FRAUD" if prediction == 1 else "LEGITIMATE",
            "risk_level": risk_level,
            "threshold": active_threshold,
            "recommendation": recommendation,
            "risk_factors": reasons,
            "is_anomaly": bool(prediction == 1),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Predict fraud probabilities and classifications for a batch of transactions.

        Args:
            df: DataFrame containing raw transaction records.
            threshold: Optional custom threshold.

        Returns:
            pd.DataFrame with added prediction columns.
        """
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Model or preprocessor is not loaded.")

        df_out = df.copy()
        df_eng = self.feature_engineer.transform(df_out)

        num_cols = self.feature_metadata.get(
            "numerical_cols",
            Config.features.RAW_NUMERICAL_COLS + Config.features.ENGINEERED_NUMERICAL_COLS
        )
        cat_cols = self.feature_metadata.get(
            "categorical_cols",
            Config.features.RAW_CATEGORICAL_COLS + Config.features.ENGINEERED_CATEGORICAL_COLS
        )

        req_cols = [c for c in num_cols + cat_cols if c in df_eng.columns]
        X_proc = self.preprocessor.transform(df_eng[req_cols])

        probs = self.model.predict_proba(X_proc)[:, 1]
        active_threshold = float(threshold) if threshold is not None else self.default_threshold
        preds = (probs >= active_threshold).astype(int)

        df_out["fraud_probability"] = np.round(probs, 4)
        df_out["prediction"] = preds
        df_out["risk_level"] = np.where(
            probs < self.low_risk_cutoff,
            "LOW",
            np.where(probs < active_threshold, "MEDIUM", "HIGH")
        )
        return df_out


# Singleton predictor instance
_predictor_instance = None


def get_predictor() -> FraudPredictor:
    """Get or create singleton FraudPredictor instance."""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = FraudPredictor()
    return _predictor_instance
