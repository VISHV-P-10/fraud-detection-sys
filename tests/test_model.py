"""Unit tests for model evaluation, threshold sweep, and predictor engine."""

import pytest
import numpy as np
import pandas as pd
from src.models.evaluate import (
    calculate_classification_metrics,
    evaluate_threshold_tradeoffs,
    find_optimal_threshold,
)
from src.models.predict import FraudPredictor


def test_calculate_classification_metrics():
    """Verify precision, recall, f1, and PR-AUC calculations."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.8, 0.85, 0.9])

    metrics = calculate_classification_metrics(y_true, y_pred, y_prob)

    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "pr_auc" in metrics
    assert "roc_auc" in metrics

    assert metrics["true_positives"] == 3
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 3
    assert metrics["recall"] == 0.75
    assert metrics["precision"] == 0.75


def test_evaluate_threshold_tradeoffs_and_optimization():
    """Verify threshold evaluation and cost-sensitive optimization."""
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.85, 0.95])

    tradeoff_df = evaluate_threshold_tradeoffs(y_true, y_prob, thresholds=[0.2, 0.5, 0.8], cost_fp=10.0, cost_fn=200.0)

    assert len(tradeoff_df) == 3
    assert "total_financial_cost" in tradeoff_df.columns
    assert "precision" in tradeoff_df.columns
    assert "recall" in tradeoff_df.columns

    opt = find_optimal_threshold(tradeoff_df, strategy="cost_minimization")
    assert "optimal_threshold" in opt
    assert opt["optimal_threshold"] in [0.2, 0.5, 0.8]


def test_fraud_predictor_structure_and_explanation():
    """Test FraudPredictor inference output structure and risk attribution."""
    predictor = FraudPredictor()
    if predictor.model is None:
        pytest.skip("Model artifacts not yet generated. Skipping inference test.")

    sample_tx = {
        # Core raw numerical features (all required by preprocessor)
        "amount": 55000.0,
        "customer_age": 25,
        "previous_transactions": 3,
        "avg_transaction_amount": 2500.0,
        "account_age_days": 90,         # ← required by preprocessor
        "transaction_frequency": 5.0,   # ← required by preprocessor
        "distance_from_home": 450.0,
        "failed_transaction_count": 2,
        "time_since_last_transaction": 0.15,
        "merchant_risk_score": 0.55,
        # Core raw categorical features
        "merchant_category": "electronics",
        "location": "Delhi",
        "payment_method": "credit_card",
        "device_type": "mobile",        # ← required by preprocessor
        "is_international": False,       # ← required by preprocessor
        # Temporal field (used by feature engineer)
        "transaction_time": "2026-08-29T02:30:00",
    }

    res = predictor.predict_transaction(sample_tx, threshold=0.60)

    assert "fraud_probability" in res
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert res["prediction"] in [0, 1]
    assert res["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert "recommendation" in res
    assert isinstance(res["risk_factors"], list)
    assert len(res["risk_factors"]) > 0
