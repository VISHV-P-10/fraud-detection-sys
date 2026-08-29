"""Synthetic Transaction Dataset Generator for CreditGuard.

Generates a realistic, highly imbalanced credit card transaction dataset
with realistic behavioral, spatial, temporal, and merchant risk patterns.
Ensures reproducible output with fixed random seeding.
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd

from src.utils.config import RAW_DATA_PATH, Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Stable sigmoid activation."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def generate_synthetic_transactions(
    n_samples: int = 120_000,
    n_customers: int = 15_000,
    target_fraud_rate: float = 0.025,
    random_seed: int = 42,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate realistic credit card transaction dataset.

    Args:
        n_samples: Total number of transactions (>= 100,000).
        n_customers: Number of distinct customer profiles.
        target_fraud_rate: Target baseline fraud proportion (~0.015 - 0.035).
        random_seed: Random seed for reproducibility.
        output_path: Filepath to save the CSV. Defaults to Config.RAW_DATA_PATH.

    Returns:
        pd.DataFrame containing generated transaction records with fraud labels.
    """
    logger.info(f"Generating {n_samples:,} synthetic transactions with seed={random_seed}...")
    rng = np.random.default_rng(random_seed)

    # 1. Customer Profiles (Historical Baselines)
    customer_ids = np.array([f"CUST_{i:05d}" for i in range(1, n_customers + 1)])
    cust_age = rng.normal(loc=41.0, scale=12.0, size=n_customers).clip(18, 80).astype(int)
    cust_account_age = rng.exponential(scale=650, size=n_customers).clip(10, 3650).astype(int)
    cust_avg_amount = np.exp(rng.normal(loc=3.8, scale=0.75, size=n_customers)).clip(10.0, 2500.0)
    cust_freq = rng.gamma(shape=3.0, scale=1.5, size=n_customers).clip(0.5, 30.0)

    # Customer Home Cities
    cities = [
        "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai",
        "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Surat",
        "London", "New York", "Dubai", "Singapore"
    ]
    city_weights = [
        0.18, 0.16, 0.14, 0.10, 0.08,
        0.07, 0.06, 0.05, 0.04, 0.04,
        0.02, 0.02, 0.02, 0.02
    ]
    cust_home_city = rng.choice(cities, size=n_customers, p=city_weights)

    # Map transaction indices to customer profiles
    tx_cust_idx = rng.choice(n_customers, size=n_samples)
    tx_cust_id = customer_ids[tx_cust_idx]
    tx_age = cust_age[tx_cust_idx]
    tx_account_age = cust_account_age[tx_cust_idx]
    tx_avg_amount = cust_avg_amount[tx_cust_idx]
    tx_cust_freq = cust_freq[tx_cust_idx]
    tx_home_city = cust_home_city[tx_cust_idx]

    # 2. Transaction Timestamps (spanning 180 days)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    # Diurnal variation: Transactions peak during afternoon/evening, low at 01:00-06:00
    hour_probs = np.array([
        0.015, 0.008, 0.005, 0.004, 0.004, 0.008,  # 00-05
        0.018, 0.035, 0.055, 0.065, 0.070, 0.075,  # 06-11
        0.080, 0.075, 0.070, 0.068, 0.072, 0.080,  # 12-17
        0.085, 0.080, 0.065, 0.050, 0.035, 0.023   # 18-23
    ])
    hour_probs /= hour_probs.sum()

    tx_days = rng.integers(0, 180, size=n_samples)
    tx_hours = rng.choice(24, size=n_samples, p=hour_probs)
    tx_minutes = rng.integers(0, 60, size=n_samples)
    tx_seconds = rng.integers(0, 60, size=n_samples)

    timestamps = [
        start_time + timedelta(days=int(d), hours=int(h), minutes=int(m), seconds=int(s))
        for d, h, m, s in zip(tx_days, tx_hours, tx_minutes, tx_seconds)
    ]
    # Sort chronologically
    sort_order = np.argsort(timestamps)
    timestamps = [timestamps[i] for i in sort_order]
    tx_cust_id = tx_cust_id[sort_order]
    tx_age = tx_age[sort_order]
    tx_account_age = tx_account_age[sort_order]
    tx_avg_amount = tx_avg_amount[sort_order]
    tx_cust_freq = tx_cust_freq[sort_order]
    tx_home_city = tx_home_city[sort_order]
    tx_hours = tx_hours[sort_order]

    # 3. Transaction Amount (Log-Normal around customer baseline with occasional high spikes)
    amount_multiplier = np.exp(rng.normal(loc=0.0, scale=0.6, size=n_samples))
    # Add heavy right tail
    heavy_tail_mask = rng.random(size=n_samples) < 0.03
    amount_multiplier[heavy_tail_mask] *= rng.uniform(3.5, 12.0, size=heavy_tail_mask.sum())
    tx_amount = np.round(tx_avg_amount * amount_multiplier, 2).clip(1.50, 85_000.0)

    # 4. Merchant Category & Merchant Risk Score
    categories = [
        "grocery", "food_dining", "retail_shopping", "gas_transport",
        "online_services", "health_fitness", "travel_entertainment",
        "electronics", "jewelry_luxury", "crypto_gaming"
    ]
    cat_weights = [0.22, 0.18, 0.16, 0.12, 0.10, 0.07, 0.06, 0.05, 0.02, 0.02]
    cat_base_risk = {
        "grocery": 0.05,
        "food_dining": 0.08,
        "retail_shopping": 0.15,
        "gas_transport": 0.12,
        "online_services": 0.25,
        "health_fitness": 0.08,
        "travel_entertainment": 0.35,
        "electronics": 0.45,
        "jewelry_luxury": 0.65,
        "crypto_gaming": 0.75,
    }
    tx_category = rng.choice(categories, size=n_samples, p=cat_weights)
    tx_merchant_risk = np.array([
        np.clip(rng.normal(loc=cat_base_risk[c], scale=0.08), 0.01, 0.99)
        for c in tx_category
    ]).round(4)

    # 5. Location & Distance from Home
    # 88% transactions near home, 8% domestic travel, 4% international
    travel_type = rng.choice(["home", "domestic", "international"], size=n_samples, p=[0.88, 0.08, 0.04])
    tx_distance = np.zeros(n_samples, dtype=float)
    tx_location = np.empty(n_samples, dtype=object)
    tx_is_intl = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        if travel_type[i] == "home":
            tx_distance[i] = float(np.clip(rng.exponential(scale=4.5), 0.1, 45.0))
            tx_location[i] = tx_home_city[i]
            tx_is_intl[i] = 1 if tx_home_city[i] in ["London", "New York", "Dubai", "Singapore"] else 0
        elif travel_type[i] == "domestic":
            tx_distance[i] = rng.uniform(100.0, 1800.0)
            dom_cities = [c for c in cities[:10] if c != tx_home_city[i]]
            tx_location[i] = rng.choice(dom_cities)
            tx_is_intl[i] = 0
        else:
            tx_distance[i] = rng.uniform(2500.0, 11000.0)
            intl_cities = ["London", "New York", "Dubai", "Singapore"]
            tx_location[i] = rng.choice(intl_cities)
            tx_is_intl[i] = 1
    tx_distance = np.round(tx_distance, 2)

    # 6. Payment Methods & Devices
    payment_methods = ["credit_card", "debit_card", "upi", "net_banking", "digital_wallet"]
    pm_weights = [0.45, 0.25, 0.15, 0.08, 0.07]
    tx_payment_method = rng.choice(payment_methods, size=n_samples, p=pm_weights)

    devices = ["mobile_app", "web_browser", "pos_terminal", "wearable_iot"]
    dev_weights = [0.55, 0.25, 0.16, 0.04]
    tx_device = rng.choice(devices, size=n_samples, p=dev_weights)

    # 7. Customer Behavioral Features
    tx_prev_count = rng.integers(0, 120, size=n_samples)
    tx_failed_count = rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.84, 0.10, 0.035, 0.015, 0.007, 0.003])
    tx_time_since_last = np.round(np.clip(rng.exponential(scale=36.0, size=n_samples), 0.02, 720.0), 2)

    # 8. Realistic Multivariate Latent Fraud Score Model
    # Logit model baseline centered to achieve ~2.5% fraud rate
    # Baseline logit = -5.0
    logit = np.full(n_samples, -4.95, dtype=float)

    # (a) Amount deviation / ratio to average
    amount_ratio = tx_amount / (tx_avg_amount + 1e-5)
    logit += np.where(amount_ratio > 5.0, 2.2, 0.0)
    logit += np.where((amount_ratio > 2.5) & (amount_ratio <= 5.0), 1.2, 0.0)
    logit += np.where(amount_ratio < 0.3, -0.4, 0.0)

    # (b) Time of day: Unusually high risk between 01:00 and 05:00
    is_night_hour = (tx_hours >= 1) & (tx_hours <= 5)
    logit += np.where(is_night_hour, 1.45, 0.0)

    # (c) High-Risk Merchant Category & Merchant Score
    logit += (tx_merchant_risk - 0.20) * 2.6
    logit += np.where(np.isin(tx_category, ["crypto_gaming", "jewelry_luxury"]), 1.35, 0.0)
    logit += np.where(np.isin(tx_category, ["electronics", "travel_entertainment"]), 0.75, 0.0)
    logit += np.where(tx_category == "grocery", -0.9, 0.0)

    # (d) Spatial / Distance Anomaly
    logit += np.where(tx_distance > 3000.0, 1.6, 0.0)
    logit += np.where((tx_distance > 500.0) & (tx_distance <= 3000.0), 0.85, 0.0)
    logit += np.where(tx_is_intl == 1, 0.8, 0.0)

    # (e) Velocity & Rapid Consecutive Attempts
    is_rapid_velocity = tx_time_since_last < 0.25  # under 15 minutes
    logit += np.where(is_rapid_velocity, 1.8, 0.0)
    logit += np.where(tx_failed_count >= 3, 2.1, 0.0)
    logit += np.where(tx_failed_count == 2, 1.1, 0.0)

    # (f) Account Age & Previous Transaction History
    # New accounts (< 60 days) with high amount have amplified risk
    logit += np.where((tx_account_age < 60) & (amount_ratio > 2.0), 1.1, 0.0)
    logit += np.where(tx_prev_count < 3, 0.4, 0.0)

    # (g) Payment Method & Device nuances
    logit += np.where(tx_payment_method == "credit_card", 0.2, 0.0)
    logit += np.where(tx_device == "web_browser", 0.25, 0.0)

    # (h) Stochastic Noise for Realism
    noise = rng.normal(loc=0.0, scale=0.55, size=n_samples)
    final_prob = sigmoid(logit + noise)

    # Sample binary fraud target
    tx_fraud = (rng.random(size=n_samples) < final_prob).astype(int)

    # Build final DataFrame
    df = pd.DataFrame({
        "transaction_id": [f"TXN_{i:07d}" for i in range(1, n_samples + 1)],
        "customer_id": tx_cust_id,
        "amount": tx_amount,
        "transaction_time": [t.isoformat() for t in timestamps],
        "merchant_category": tx_category,
        "customer_age": tx_age,
        "location": tx_location,
        "payment_method": tx_payment_method,
        "previous_transactions": tx_prev_count,
        "avg_transaction_amount": np.round(tx_avg_amount, 2),
        "account_age_days": tx_account_age,
        "transaction_frequency": np.round(tx_cust_freq, 2),
        "distance_from_home": tx_distance,
        "device_type": tx_device,
        "is_international": tx_is_intl,
        "failed_transaction_count": tx_failed_count,
        "time_since_last_transaction": tx_time_since_last,
        "merchant_risk_score": tx_merchant_risk,
        "fraud": tx_fraud,
    })

    actual_fraud_count = df["fraud"].sum()
    actual_fraud_rate = (actual_fraud_count / len(df)) * 100.0
    logger.info(
        f"Dataset generated successfully: {len(df):,} records, "
        f"{actual_fraud_count:,} fraud cases ({actual_fraud_rate:.2f}% fraud rate)."
    )

    # Save to disk
    target_file = output_path or RAW_DATA_PATH
    target_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_file, index=False)
    logger.info(f"Saved dataset to {target_file}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic transaction dataset for CreditGuard.")
    parser.add_argument("--samples", type=int, default=120_000, help="Total number of transactions to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    generate_synthetic_transactions(n_samples=args.samples, random_seed=args.seed)
