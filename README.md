# CreditGuard — Credit Card Fraud Detection System

> **End-to-end, production-quality ML system for detecting credit card fraud using cost-sensitive classification on imbalanced data.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-orange)](https://lightgbm.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Tests-14%2F14%20Passing-brightgreen)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Table of Contents

1. [Business Problem](#business-problem)
2. [Why Accuracy Alone Fails](#why-accuracy-alone-fails)
3. [System Architecture](#system-architecture)
4. [Project Structure](#project-structure)
5. [Dataset & Feature Engineering](#dataset--feature-engineering)
6. [Model Training & Evaluation](#model-training--evaluation)
7. [Performance Results](#performance-results)
8. [Decision Threshold & Cost Analysis](#decision-threshold--cost-analysis)
9. [API Reference](#api-reference)
10. [Streamlit Dashboard](#streamlit-dashboard)
11. [Monitoring & Drift Detection](#monitoring--drift-detection)
12. [Running Locally](#running-locally)
13. [Docker Deployment](#docker-deployment)
14. [Testing](#testing)
15. [Key Design Decisions](#key-design-decisions)

---

## Business Problem

Credit card fraud causes **$32+ billion in annual global losses**. Financial institutions must detect fraudulent transactions in real time while minimizing false alarms that harm genuine customers.

The challenge is twofold:
- **Class imbalance**: Fraud represents ~3% of transactions. A naive model predicting "legitimate" for everything achieves 97% accuracy while catching zero fraud.
- **Asymmetric costs**: A missed fraud ($350 chargeback loss) costs far more than a false alarm ($15 analyst review). Standard accuracy metrics ignore this.

CreditGuard treats fraud detection as a **cost-sensitive, imbalanced classification problem** and optimizes for business outcome, not accuracy.

---

## Why Accuracy Alone Fails

| Scenario | Accuracy | Fraud Caught |
|---|---|---|
| Predict everything as "Legitimate" | **96.79%** | **0%** — completely useless |
| Best-accuracy model (Gradient Boosting) | **96.99%** | **10.28% recall** — misses 9 in 10 frauds |
| **CreditGuard (LightGBM, cost-optimized)** | **82.72%** | **72.37% recall** — catches 7 in 10 frauds |

> CreditGuard has lower accuracy than a model that ignores fraud — and yet it prevents ~$136,000 more in losses per 24,000 transactions.

---

## System Architecture

```
RAW DATA (120k transactions, 3.21% fraud)
    |
    v
FraudFeatureEngineer (zero-leakage sklearn transformer)
    |
    v
Stratified 5-fold CV -- SMOTE inside folds -- 5 models compared
    |
    v
LightGBM (best PR-AUC) -- GridSearchCV tuning -- Threshold optimization
    |
    v
FastAPI REST API (/predict, /batch-predict, /metrics)
    |
    v
Streamlit Dashboard (Live Analyzer, KPI, Cost Simulator, EDA, Audit)
    |
    v
SQLite Audit Log + PSI Drift Monitor
```

---

## Project Structure

```
credit-card-fraud-detection/
+-- src/
|   +-- data/generate_data.py        # Synthetic data generator (120k transactions)
|   +-- features/feature_engineering.py  # Zero-leakage sklearn transformer
|   +-- models/
|   |   +-- train.py                 # CV training, tuning, artifact export
|   |   +-- evaluate.py              # Metrics, threshold sweep, cost curves
|   |   +-- predict.py               # Real-time inference + explainability engine
|   +-- monitoring/drift.py          # SQLite logger + PSI drift calculator
|   +-- utils/config.py              # Centralized configuration
+-- api/main.py                      # FastAPI REST endpoints
+-- app/streamlit_app.py             # Interactive Streamlit dashboard
+-- notebooks/01_fraud_detection_eda.ipynb  # Full EDA with 10 visualizations
+-- tests/
|   +-- test_data.py                 # Data generation + schema tests
|   +-- test_features.py             # Feature engineering + edge case tests
|   +-- test_model.py                # Metrics, threshold, inference tests
|   +-- test_api.py                  # FastAPI endpoint integration tests
+-- artifacts/                       # Saved model artifacts (git-ignored)
+-- data/                            # Raw data + SQLite prediction log (git-ignored)
+-- Dockerfile
+-- docker-compose.yml
+-- requirements.txt
```

---

## Dataset & Feature Engineering

### Synthetic Dataset
- **120,000 transactions**, 3,856 fraud cases (**3.21% fraud rate**), seed=42
- Realistic distributions: circadian fraud spikes (1-4 AM), merchant risk profiles, location anomalies

### Raw Features (16 columns)

| Feature | Type | Description |
|---|---|---|
| `amount` | numerical | Transaction value in USD |
| `customer_age` | numerical | Customer age |
| `previous_transactions` | numerical | Historical transaction count |
| `avg_transaction_amount` | numerical | Customer spending average |
| `account_age_days` | numerical | Days since account opened |
| `transaction_frequency` | numerical | Weekly transaction frequency |
| `distance_from_home` | numerical | km from registered address |
| `failed_transaction_count` | numerical | Recent failed attempts |
| `time_since_last_transaction` | numerical | Hours since last transaction |
| `merchant_risk_score` | numerical | Pre-computed merchant risk (0-1) |
| `merchant_category` | categorical | electronics, travel, grocery, etc. |
| `location` | categorical | City name |
| `payment_method` | categorical | credit_card, debit_card, mobile_pay, etc. |
| `device_type` | categorical | mobile, desktop, tablet |
| `is_international` | categorical | Cross-border transaction flag |
| `transaction_time` | datetime | ISO 8601 timestamp |

### Engineered Features (13, zero-leakage)

| Feature | Logic |
|---|---|
| `amount_deviation` | amount - avg_transaction_amount |
| `amount_ratio_to_average` | amount / (avg + 1) |
| `velocity_score` | failed_count x frequency |
| `distance_to_account_age_ratio` | distance / (account_age + 1) |
| `failed_transaction_ratio` | failed / (previous + 1) |
| `risk_score_composite` | Weighted: amount_dev + merchant_risk + velocity |
| `transaction_hour` | Hour 0-23 from timestamp |
| `is_night` | Hour 22:00-05:00 |
| `is_weekend` | Saturday or Sunday |
| `is_high_value_transaction` | amount > 95th-percentile (fit on train only) |

---

## Model Training & Evaluation

### Protocol
- 80/20 stratified split; 5-fold Stratified CV; SMOTE inside folds only
- Primary metric: **PR-AUC**

### Models Compared

| Model | CV PR-AUC | CV Recall | CV Accuracy |
|---|---|---|---|
| Logistic Regression (baseline) | 0.1801 | 59.7% | 88.3% |
| Decision Tree | 0.1023 | 37.8% | 90.7% |
| Random Forest | 0.2341 | 58.3% | 92.4% |
| Gradient Boosting | 0.1982 | 10.3% | **96.7%** |
| **LightGBM (selected)** | **0.2524** | **68.5%** | 85.1% |

---

## Performance Results

> Measured on the held-out test set (24,000 transactions, 771 fraud cases — never seen during training).

| Metric | Value |
|---|---|
| **PR-AUC (Average Precision)** | **0.2841** |
| **Recall (Fraud Detection Rate)** | **72.37%** |
| Precision | 12.42% |
| F1 Score (threshold=0.50) | 0.2120 |
| F1 Score (threshold=0.85, F1-optimal) | 0.3268 |
| ROC-AUC | 0.8421 |
| Accuracy | 82.72% |

### Confusion Matrix (threshold=0.50)

```
                   Predicted Legit    Predicted Fraud
Actual Legit            19,294              3,935
Actual Fraud               213                558
```

- Fraud caught: 558/771 = 72.37% Recall
- Fraud missed: 213 (each ~$350 loss)
- False alarms: 3,935 (each $15 review)

---

## Decision Threshold & Cost Analysis

| Threshold | Recall | Precision | F1 | Expected Cost |
|---|---|---|---|---|
| 0.05 | 98.2% | 3.8% | 0.073 | $850,335 |
| 0.30 | 84.1% | 8.1% | 0.148 | $281,070 |
| **0.50** | **72.4%** | **12.4%** | **0.212** | **$133,575** |
| 0.70 | 52.7% | 19.3% | 0.282 | $187,650 |
| 0.85 | 38.9% | 28.1% | 0.327 | $239,050 |

**Baseline (no model):** $269,850 | **CreditGuard at 0.50:** $133,575 → **$136,275 savings (50.5% reduction)**

---

## API Reference

FastAPI on **port 8000** — docs at http://localhost:8000/docs

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 15000.0,
    "transaction_time": "2026-08-29T02:45:00",
    "merchant_category": "electronics",
    "customer_age": 22,
    "location": "Mumbai",
    "payment_method": "credit_card",
    "device_type": "mobile",
    "is_international": false,
    "previous_transactions": 2,
    "avg_transaction_amount": 1200.0,
    "account_age_days": 45,
    "transaction_frequency": 3.0,
    "distance_from_home": 380.0,
    "failed_transaction_count": 3,
    "time_since_last_transaction": 0.08,
    "merchant_risk_score": 0.72
  }'
```

Response includes: `fraud_probability`, `prediction`, `risk_level` (LOW/MEDIUM/HIGH), `recommendation`, `risk_factors[]`, `threshold_used`, `processing_time_ms`.

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Service info |
| `/health` | GET | Health + model status |
| `/predict` | POST | Single transaction |
| `/batch-predict` | POST | Batch scoring |
| `/metrics` | GET | Model performance metrics |
| `/monitoring/stats` | GET | Prediction audit stats |

---

## Streamlit Dashboard

`streamlit run app/streamlit_app.py` → http://localhost:8501

| Tab | Contents |
|---|---|
| Live Transaction Analyzer | Real-time probability gauge, risk tier, explainability factors |
| Executive KPI Dashboard | PR-AUC, Recall, cost savings cards |
| Cost/Threshold Simulator | Adjust threshold + C_FP/C_FN interactively |
| EDA Insights Explorer | Imbalance, distributions, hourly fraud rate, correlation matrix |
| Audit Trail & Drift Monitor | Prediction log, PSI drift table with alerts |

---

## Monitoring & Drift Detection

All predictions logged to `data/predictions.db` (SQLite). PSI calculated on demand:

| PSI | Interpretation |
|---|---|
| < 0.10 | No change |
| 0.10-0.20 | Minor shift — monitor |
| >= 0.20 | **Significant drift — retrain** |

---

## Running Locally

```bash
pip install -r requirements.txt
python src/data/generate_data.py
python src/models/train.py
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
streamlit run app/streamlit_app.py
```

---

## Docker Deployment

```bash
docker-compose up --build
# API: http://localhost:8000  |  Dashboard: http://localhost:8501
```

---

## Testing

```bash
python -m pytest -v
# 14 passed in 9.88s
```

| Test File | Covers |
|---|---|
| `test_data.py` | Row count, fraud rate, schema, nulls, ID uniqueness |
| `test_features.py` | Engineered columns, zero-division safety |
| `test_model.py` | Metric calculations, cost threshold selection, inference structure |
| `test_api.py` | All endpoints, Pydantic validation, error handling |

---

## Key Design Decisions

1. **PR-AUC as primary metric** — not inflated by true negatives unlike ROC-AUC
2. **SMOTE inside CV folds only** — prevents leakage of synthetic samples into validation
3. **Cost-based threshold** — minimizes `C_FP x FP + C_FN x FN`, not F1
4. **sklearn Pipeline** — StandardScaler/OHE fit only on train; FraudFeatureEngineer as TransformerMixin
5. **LightGBM** — best CV PR-AUC, 3x faster than XGBoost enabling local tuning
6. **SQLite audit log** — zero-infrastructure logging; replace with PostgreSQL in production

---

*Built as a portfolio-grade ML engineering demonstration.*
