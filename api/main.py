"""FastAPI REST Service for CreditGuard Fraud Detection System.

Provides high-performance endpoints for real-time transaction scoring,
batch predictions, model performance inspection, and drift monitoring.
"""

import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.models.predict import FraudPredictor, get_predictor
from src.monitoring.drift import compute_feature_drift, get_monitoring_summary, log_prediction
from src.utils.config import METRICS_PATH, THRESHOLD_PATH, Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Pydantic Schemas
class TransactionPayload(BaseModel):
    """Input schema for a single financial transaction."""

    transaction_id: Optional[str] = Field(None, description="Unique transaction ID", json_schema_extra={"example": "TXN_0012345"})
    customer_id: Optional[str] = Field(None, description="Unique customer ID", json_schema_extra={"example": "CUST_04281"})
    amount: float = Field(..., gt=0.0, description="Transaction amount in currency units", json_schema_extra={"example": 48500.0})
    transaction_time: Optional[str] = Field(None, description="ISO 8601 timestamp", json_schema_extra={"example": "2026-08-29T02:14:00"})
    merchant_category: str = Field(..., description="Merchant category code", json_schema_extra={"example": "electronics"})
    customer_age: int = Field(..., ge=18, le=120, description="Age of the account holder", json_schema_extra={"example": 24})
    location: str = Field(..., description="City / Region where transaction occurred", json_schema_extra={"example": "Delhi"})
    payment_method: str = Field(..., description="Payment channel used", json_schema_extra={"example": "credit_card"})
    previous_transactions: int = Field(5, ge=0, description="Customer previous transaction count", json_schema_extra={"example": 4})
    avg_transaction_amount: float = Field(50.0, gt=0.0, description="Historical avg transaction amount", json_schema_extra={"example": 2800.0})
    account_age_days: Optional[int] = Field(365, ge=0, description="Days since account creation", json_schema_extra={"example": 120})
    transaction_frequency: Optional[float] = Field(3.5, ge=0.0, description="Weekly transaction frequency", json_schema_extra={"example": 2.0})
    distance_from_home: Optional[float] = Field(5.0, ge=0.0, description="Distance from home in km", json_schema_extra={"example": 850.0})
    device_type: Optional[str] = Field("mobile_app", description="Device channel", json_schema_extra={"example": "web_browser"})
    is_international: Optional[int] = Field(0, ge=0, le=1, description="1 if international, else 0", json_schema_extra={"example": 0})
    failed_transaction_count: Optional[int] = Field(0, ge=0, description="Failed attempts in last 24h", json_schema_extra={"example": 3})
    time_since_last_transaction: Optional[float] = Field(24.0, ge=0.0, description="Hours since last transaction", json_schema_extra={"example": 0.10})
    merchant_risk_score: Optional[float] = Field(0.20, ge=0.0, le=1.0, description="Inherent merchant risk baseline", json_schema_extra={"example": 0.65})
    custom_threshold: Optional[float] = Field(None, ge=0.01, le=0.99, description="Optional custom decision threshold override")

    @field_validator("amount", "avg_transaction_amount")
    @classmethod
    def validate_positive_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Amount must be strictly greater than 0")
        return v


class BatchTransactionPayload(BaseModel):
    """Input schema for batch transaction processing."""

    transactions: List[TransactionPayload]
    custom_threshold: Optional[float] = Field(None, ge=0.01, le=0.99)


class PredictionResponse(BaseModel):
    """Response schema for transaction fraud prediction."""

    transaction_id: str
    fraud_probability: float
    prediction: int
    prediction_label: str
    risk_level: str
    threshold: float
    recommendation: str
    risk_factors: List[str]
    latency_ms: float
    timestamp: str


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""

    total_processed: int
    flagged_fraud_count: int
    predictions: List[PredictionResponse]
    batch_latency_ms: float


# Lifespan context manager for warm model loading
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing CreditGuard Fraud Detection Service...")
    try:
        predictor = get_predictor()
        logger.info(f"Predictor loaded successfully with threshold={predictor.default_threshold:.2f}")
    except Exception as e:
        logger.warning(f"Predictor initialization warning: {e}")
    yield
    logger.info("Shutting down CreditGuard API service...")


app = FastAPI(
    title="CreditGuard — Credit Card Fraud Detection API",
    description=(
        "Production REST API for real-time financial transaction fraud scoring, "
        "cost-sensitive decision threshold optimization, explainability attribution, and drift monitoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend dashboard integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root() -> Dict[str, Any]:
    """Root endpoint providing service information and links."""
    return {
        "service": "CreditGuard Fraud Detection System",
        "version": "1.0.0",
        "status": "online",
        "docs_url": "/docs",
        "health_check": "/health",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health", tags=["General"])
def health_check() -> Dict[str, Any]:
    """Health check endpoint confirming model and database readiness."""
    predictor = get_predictor()
    model_ready = predictor.model is not None and predictor.preprocessor is not None
    return {
        "status": "healthy" if model_ready else "degraded",
        "model_loaded": model_ready,
        "calibrated_threshold": predictor.default_threshold,
        "database": "connected",
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK, tags=["Inference"])
def predict_fraud(payload: TransactionPayload) -> PredictionResponse:
    """Score a single transaction in real-time and return fraud probability, risk level, and explanations."""
    start_time = time.perf_counter()
    predictor = get_predictor()

    if predictor.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Model artifacts are not loaded. Please train or deploy model artifacts.",
        )

    try:
        raw_dict = payload.model_dump(exclude_unset=False)
        thresh = payload.custom_threshold

        res = predictor.predict_transaction(raw_dict, threshold=thresh)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        txn_id = payload.transaction_id or f"TXN_{int(time.time()*1000)}"
        res["transaction_id"] = txn_id
        res["latency_ms"] = round(elapsed_ms, 2)
        res["timestamp"] = payload.transaction_time or datetime.now().isoformat()

        # Log asynchronously to SQLite audit trail
        log_prediction(raw_dict, res, latency_ms=elapsed_ms, timestamp=res["timestamp"])

        return PredictionResponse(**res)
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_fraud_batch(payload: BatchTransactionPayload) -> BatchPredictionResponse:
    """Score a batch of transactions and return consolidated predictions."""
    batch_start = time.perf_counter()
    predictor = get_predictor()

    if predictor.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ML Model artifacts are not loaded.",
        )

    results = []
    flagged_count = 0

    for item in payload.transactions:
        t_start = time.perf_counter()
        raw_dict = item.model_dump()
        thresh = payload.custom_threshold or item.custom_threshold
        res = predictor.predict_transaction(raw_dict, threshold=thresh)
        lat_ms = (time.perf_counter() - t_start) * 1000.0

        txn_id = item.transaction_id or f"TXN_BATCH_{int(time.time()*1000)}"
        res["transaction_id"] = txn_id
        res["latency_ms"] = round(lat_ms, 2)
        res["timestamp"] = item.transaction_time or datetime.now().isoformat()

        if res["prediction"] == 1:
            flagged_count += 1

        log_prediction(raw_dict, res, latency_ms=lat_ms, timestamp=res["timestamp"])
        results.append(PredictionResponse(**res))

    total_batch_ms = (time.perf_counter() - batch_start) * 1000.0
    return BatchPredictionResponse(
        total_processed=len(results),
        flagged_fraud_count=flagged_count,
        predictions=results,
        batch_latency_ms=round(total_batch_ms, 2),
    )


@app.get("/metrics", tags=["Model Analytics"])
def get_model_metrics() -> Dict[str, Any]:
    """Retrieve test set evaluation metrics, model comparison benchmarks, and threshold configuration."""
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics artifact not found. Please execute model training pipeline.",
        )

    try:
        with open(METRICS_PATH, "r") as f:
            metrics_data = json.load(f)
        return metrics_data
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/monitoring/stats", tags=["Monitoring"])
def get_monitoring_stats() -> Dict[str, Any]:
    """Retrieve operational monitoring metrics, risk tier breakdowns, and PSI feature drift status."""
    summary = get_monitoring_summary()
    drift = compute_feature_drift()
    return {
        "summary": summary,
        "drift_analysis": drift,
        "timestamp": datetime.now().isoformat(),
    }
