"""Unit tests for synthetic dataset generation."""

import pytest
import numpy as np
import pandas as pd
from src.data.generate_data import generate_synthetic_transactions
from src.utils.config import Config


def test_generate_synthetic_transactions_shape_and_columns(tmp_path):
    """Test that data generator produces expected structure and schema."""
    output_file = tmp_path / "test_transactions.csv"
    df = generate_synthetic_transactions(n_samples=2000, n_customers=300, random_seed=42, output_path=output_file)

    assert len(df) == 2000
    assert output_file.exists()

    expected_cols = [
        "transaction_id",
        "customer_id",
        "amount",
        "transaction_time",
        "merchant_category",
        "customer_age",
        "location",
        "payment_method",
        "previous_transactions",
        "avg_transaction_amount",
        "account_age_days",
        "transaction_frequency",
        "distance_from_home",
        "device_type",
        "is_international",
        "failed_transaction_count",
        "time_since_last_transaction",
        "merchant_risk_score",
        "fraud",
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing required column: {col}"


def test_fraud_imbalance_rate():
    """Verify that fraud rate is realistically imbalanced (~1.5% to 5.0%)."""
    df = generate_synthetic_transactions(n_samples=5000, n_customers=500, random_seed=123)
    fraud_rate = df["fraud"].mean()
    assert 0.015 <= fraud_rate <= 0.055, f"Unrealistic fraud rate: {fraud_rate:.4f}"


def test_missing_values_and_id_uniqueness():
    """Verify no NaN values exist in generated data and transaction IDs are unique."""
    df = generate_synthetic_transactions(n_samples=1000, n_customers=100, random_seed=99)
    assert df.isnull().sum().sum() == 0, "Generated dataset contains unexpected NaNs"
    assert df["transaction_id"].nunique() == 1000, "Transaction IDs must be strictly unique"
    assert (df["amount"] > 0).all(), "All transaction amounts must be positive"
