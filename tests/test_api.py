"""Integration tests for FastAPI endpoints and request validation."""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Verify root endpoint status and metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "CreditGuard Fraud Detection System"
    assert data["status"] == "online"


def test_health_endpoint():
    """Verify healthcheck endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_predict_endpoint_valid():
    """Verify real-time prediction endpoint with a valid transaction."""
    payload = {
        "transaction_id": "TXN_TEST_999",
        "customer_id": "CUST_999",
        "amount": 48500.0,
        "transaction_time": "2026-08-29T02:14:00",
        "merchant_category": "electronics",
        "customer_age": 24,
        "location": "Delhi",
        "payment_method": "credit_card",
        "previous_transactions": 4,
        "avg_transaction_amount": 2800.0,
        "distance_from_home": 350.0,
        "failed_transaction_count": 2,
        "time_since_last_transaction": 0.2,
        "merchant_risk_score": 0.45,
    }
    response = client.post("/predict", json=payload)
    if response.status_code == 503:
        pytest.skip("Model not loaded yet. Skipping.")

    assert response.status_code == 200
    data = response.json()
    assert "fraud_probability" in data
    assert "prediction" in data
    assert "risk_level" in data
    assert "recommendation" in data
    assert "risk_factors" in data
    assert len(data["risk_factors"]) > 0


def test_predict_endpoint_invalid_amount():
    """Verify validation error when negative or zero amount is passed."""
    payload = {
        "amount": -50.0,
        "merchant_category": "grocery",
        "customer_age": 30,
        "location": "Mumbai",
        "payment_method": "credit_card",
        "avg_transaction_amount": 100.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Unprocessable Entity


def test_batch_predict_endpoint():
    """Verify batch prediction endpoint."""
    batch_payload = {
        "transactions": [
            {
                "transaction_id": "TXN_BATCH_1",
                "amount": 120.0,
                "merchant_category": "grocery",
                "customer_age": 40,
                "location": "Mumbai",
                "payment_method": "upi",
                "avg_transaction_amount": 150.0,
            },
            {
                "transaction_id": "TXN_BATCH_2",
                "amount": 85000.0,
                "merchant_category": "crypto_gaming",
                "customer_age": 22,
                "location": "Dubai",
                "payment_method": "credit_card",
                "avg_transaction_amount": 1200.0,
            },
        ]
    }
    response = client.post("/batch-predict", json=batch_payload)
    if response.status_code == 503:
        pytest.skip("Model not loaded yet. Skipping.")

    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 2
    assert len(data["predictions"]) == 2


def test_monitoring_stats_endpoint():
    """Verify monitoring statistics endpoint."""
    response = client.get("/monitoring/stats")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "drift_analysis" in data
