"""Prediction Logging and Basic Drift Monitoring for CreditGuard.

Implements SQLite audit logging for every inference request, extracts historical
prediction statistics, and calculates Population Stability Index (PSI) to detect
feature distribution drift between live scoring data and the training baseline.
"""

import json
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd

from src.utils.config import DB_PATH, RAW_DATA_PATH, Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_db_connection() -> sqlite3.Connection:
    """Create or connect to SQLite predictions database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database schema if not already created."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                transaction_id TEXT,
                customer_id TEXT,
                amount REAL,
                merchant_category TEXT,
                customer_age INTEGER,
                location TEXT,
                payment_method TEXT,
                fraud_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                prediction INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                actual_label INTEGER DEFAULT NULL
            )
        """)
        conn.commit()


# Initialize schema upon module import
try:
    init_db()
except Exception as e:
    logger.warning(f"Could not auto-initialize database: {e}")


def log_prediction(
    payload: Dict[str, Any],
    result: Dict[str, Any],
    latency_ms: float = 0.0,
    timestamp: Optional[str] = None,
) -> int:
    """Log an inference request and model prediction to the SQLite database.

    Args:
        payload: Raw transaction input dictionary.
        result: Prediction output dictionary from FraudPredictor.
        latency_ms: Inference execution time in milliseconds.
        timestamp: Optional ISO timestamp string. Defaults to current UTC time.

    Returns:
        Inserted record ID.
    """
    ts = timestamp or datetime.now().isoformat()
    try:
        with get_db_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    timestamp, transaction_id, customer_id, amount,
                    merchant_category, customer_age, location, payment_method,
                    fraud_probability, threshold, prediction, risk_level,
                    latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(payload.get("transaction_id", f"RT_{int(datetime.now().timestamp()*1000)}")),
                    str(payload.get("customer_id", "CUST_LIVE")),
                    float(payload.get("amount", 0.0)),
                    str(payload.get("merchant_category", "unknown")),
                    int(payload.get("customer_age", 35)),
                    str(payload.get("location", "unknown")),
                    str(payload.get("payment_method", "credit_card")),
                    float(result["fraud_probability"]),
                    float(result["threshold"]),
                    int(result["prediction"]),
                    str(result["risk_level"]),
                    float(np.round(latency_ms, 2)),
                ),
            )
            conn.commit()
            return cursor.lastrowid
    except Exception as e:
        logger.error(f"Failed to log prediction to database: {e}")
        return -1


def get_recent_predictions(limit: int = 50) -> pd.DataFrame:
    """Retrieve the most recent logged predictions as a pandas DataFrame."""
    try:
        with get_db_connection() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )
            return df
    except Exception as e:
        logger.error(f"Failed to fetch recent predictions: {e}")
        return pd.DataFrame()


def get_monitoring_summary() -> Dict[str, Any]:
    """Calculate key monitoring metrics across all logged predictions."""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM predictions")
            total = cursor.fetchone()[0]

            if total == 0:
                return {
                    "total_predictions": 0,
                    "flagged_fraud_count": 0,
                    "predicted_fraud_rate_pct": 0.0,
                    "avg_fraud_probability": 0.0,
                    "risk_breakdown": {"LOW": 0, "MEDIUM": 0, "HIGH": 0},
                    "avg_latency_ms": 0.0,
                }

            cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 1")
            flagged = cursor.fetchone()[0]

            cursor.execute("SELECT AVG(fraud_probability), AVG(latency_ms) FROM predictions")
            avg_prob, avg_lat = cursor.fetchone()

            cursor.execute("SELECT risk_level, COUNT(*) FROM predictions GROUP BY risk_level")
            risk_counts = dict(cursor.fetchall())

            return {
                "total_predictions": total,
                "flagged_fraud_count": flagged,
                "predicted_fraud_rate_pct": float(np.round((flagged / total) * 100.0, 2)),
                "avg_fraud_probability": float(np.round(avg_prob or 0.0, 4)),
                "risk_breakdown": {
                    "LOW": risk_counts.get("LOW", 0),
                    "MEDIUM": risk_counts.get("MEDIUM", 0),
                    "HIGH": risk_counts.get("HIGH", 0),
                },
                "avg_latency_ms": float(np.round(avg_lat or 0.0, 2)),
            }
    except Exception as e:
        logger.error(f"Error computing monitoring summary: {e}")
        return {
            "total_predictions": 0,
            "error": str(e),
        }


def calculate_psi(baseline: np.ndarray, current: np.ndarray, num_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between baseline and live distributions.

    PSI Interpretation:
      - PSI < 0.10: No significant shift (Stable)
      - 0.10 <= PSI < 0.25: Moderate shift (Monitor)
      - PSI >= 0.25: Substantial shift (Action / Retrain required)
    """
    baseline = baseline[~np.isnan(baseline)]
    current = current[~np.isnan(current)]

    if len(baseline) == 0 or len(current) == 0:
        return 0.0

    # Determine quantile bins based on baseline
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(baseline, quantiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    base_counts, _ = np.histogram(baseline, bins=bin_edges)
    curr_counts, _ = np.histogram(current, bins=bin_edges)

    base_pct = base_counts / len(baseline)
    curr_pct = curr_counts / len(current)

    # Smooth zero bins with small epsilon
    base_pct = np.clip(base_pct, 1e-5, 1.0)
    curr_pct = np.clip(curr_pct, 1e-5, 1.0)

    psi_values = (curr_pct - base_pct) * np.log(curr_pct / base_pct)
    return float(np.round(np.sum(psi_values), 4))


def compute_feature_drift() -> Dict[str, Any]:
    """Compare distributions of recent live predictions with the training baseline dataset."""
    if not RAW_DATA_PATH.exists():
        return {"status": "Baseline dataset not found", "drift_metrics": {}}

    recent_df = get_recent_predictions(limit=200)
    if len(recent_df) < 5:
        return {
            "status": "Insufficient live prediction data (at least 5 required)",
            "live_records_count": len(recent_df),
            "drift_metrics": {},
        }

    try:
        base_df = pd.read_csv(RAW_DATA_PATH, nrows=5000)
    except Exception as e:
        return {"status": f"Failed to load baseline: {e}", "drift_metrics": {}}

    drift_report = {}
    numerical_check_cols = ["amount", "customer_age"]

    for col in numerical_check_cols:
        if col in base_df.columns and col in recent_df.columns:
            base_arr = base_df[col].dropna().values
            curr_arr = recent_df[col].dropna().values

            psi = calculate_psi(base_arr, curr_arr)
            base_mean = float(np.round(np.mean(base_arr), 2))
            curr_mean = float(np.round(np.mean(curr_arr), 2))
            base_std = float(np.round(np.std(base_arr), 2))
            curr_std = float(np.round(np.std(curr_arr), 2))

            if psi < 0.10:
                verdict = "STABLE (No significant drift)"
            elif psi < 0.25:
                verdict = "WARNING (Moderate distribution shift)"
            else:
                verdict = "DRIFT DETECTED (Substantial distribution shift)"

            drift_report[col] = {
                "psi": psi,
                "verdict": verdict,
                "baseline_mean": base_mean,
                "current_mean": curr_mean,
                "baseline_std": base_std,
                "current_std": curr_std,
            }

    return {
        "status": "Drift analysis completed",
        "live_samples_analyzed": len(recent_df),
        "baseline_samples_compared": len(base_df),
        "drift_metrics": drift_report,
    }
