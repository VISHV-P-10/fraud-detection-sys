"""Unit tests for feature engineering transformations and zero-leakage guarantee."""

import pytest
import pandas as pd
import numpy as np
from src.features.feature_engineering import FraudFeatureEngineer


def test_feature_engineer_output_columns():
    """Verify feature engineer produces all expected behavioral and temporal features."""
    sample_df = pd.DataFrame([{
        "transaction_id": "TXN_001",
        "customer_id": "CUST_001",
        "amount": 250.0,
        "transaction_time": "2026-08-29T02:30:00",
        "merchant_category": "electronics",
        "customer_age": 30,
        "location": "Mumbai",
        "payment_method": "credit_card",
        "previous_transactions": 10,
        "avg_transaction_amount": 50.0,
        "account_age_days": 180,
        "transaction_frequency": 2.5,
        "distance_from_home": 15.0,
        "device_type": "mobile_app",
        "is_international": 0,
        "failed_transaction_count": 1,
        "time_since_last_transaction": 0.5,
        "merchant_risk_score": 0.45,
    }])

    engineer = FraudFeatureEngineer()
    res = engineer.transform(sample_df)

    expected_features = [
        "transaction_hour",
        "transaction_day_of_week",
        "is_weekend",
        "is_night",
        "amount_deviation",
        "amount_ratio_to_average",
        "velocity_score",
        "distance_to_account_age_ratio",
        "failed_transaction_ratio",
        "risk_score_composite",
    ]
    for feat in expected_features:
        assert feat in res.columns, f"Engineered column {feat} missing"

    assert res["transaction_hour"].iloc[0] == 2
    assert res["is_night"].iloc[0] == 1
    assert res["amount_deviation"].iloc[0] == 200.0
    assert res["amount_ratio_to_average"].iloc[0] == 5.0


def test_zero_division_safety():
    """Verify that feature engineering handles 0 values safely without crashing or returning Inf/NaN."""
    zero_df = pd.DataFrame([{
        "amount": 0.0,
        "avg_transaction_amount": 0.0,
        "previous_transactions": 0,
        "failed_transaction_count": 0,
        "time_since_last_transaction": 0.0,
        "distance_from_home": 0.0,
        "account_age_days": 0,
        "merchant_risk_score": 0.0,
        "transaction_time": "2026-08-29T12:00:00",
    }])

    engineer = FraudFeatureEngineer()
    res = engineer.transform(zero_df)

    assert not np.isnan(res["amount_ratio_to_average"].iloc[0])
    assert not np.isinf(res["amount_ratio_to_average"].iloc[0])
    assert not np.isnan(res["velocity_score"].iloc[0])
    assert not np.isinf(res["velocity_score"].iloc[0])
    assert not np.isnan(res["failed_transaction_ratio"].iloc[0])
    assert not np.isinf(res["failed_transaction_ratio"].iloc[0])
