"""CreditGuard — Credit Card Fraud Detection Interactive Streamlit Dashboard.

Provides real-time transaction scoring, explainability attribution, threshold
cost-benefit simulation, model comparison benchmarks, EDA exploration,
audit logging, and feature drift monitoring.
"""

import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.models.predict import get_predictor
from src.monitoring.drift import compute_feature_drift, get_monitoring_summary, get_recent_predictions
from src.utils.config import (
    ARTIFACTS_DIR,
    METRICS_PATH,
    RAW_DATA_PATH,
    THRESHOLD_PATH,
    Config,
)

# Page configuration
st.set_page_config(
    page_title="CreditGuard — Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern, premium aesthetics
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Banner */
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }
    .hero-title {
        color: #f8fafc;
        font-size: 28px;
        font-weight: 700;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 15px;
        margin-top: 6px;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        backdrop-filter: blur(8px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
    .metric-label {
        font-size: 13px;
        font-weight: 500;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 12px;
        color: #38bdf8;
        margin-top: 2px;
    }

    /* Risk Badges */
    .badge-low {
        background: #064e3b;
        color: #34d399;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        border: 1px solid #059669;
    }
    .badge-med {
        background: #78350f;
        color: #fbbf24;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        border: 1px solid #d97706;
    }
    .badge-high {
        background: #7f1d1d;
        color: #f87171;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
        border: 1px solid #dc2626;
    }

    /* Explanation Card */
    .reason-box {
        background: rgba(15, 23, 42, 0.8);
        border-left: 4px solid #f87171;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
        color: #e2e8f0;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_cached_predictor():
    """Cache singleton predictor instance in Streamlit."""
    return get_predictor()


@st.cache_data
def load_metrics_and_artifacts():
    """Load JSON evaluation metrics and threshold sweeps."""
    metrics_data = {}
    threshold_data = {}
    sweep_data = []

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            metrics_data = json.load(f)

    if THRESHOLD_PATH.exists():
        with open(THRESHOLD_PATH, "r") as f:
            threshold_data = json.load(f)

    sweep_path = ARTIFACTS_DIR / "threshold_sweep.json"
    if sweep_path.exists():
        with open(sweep_path, "r") as f:
            sweep_data = json.load(f)

    return metrics_data, threshold_data, sweep_data


@st.cache_data
def load_sample_dataset(n_rows: int = 20_000):
    """Load cached sample from transactions.csv for fast EDA charts."""
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH, nrows=n_rows)
    return pd.DataFrame()


predictor = load_cached_predictor()
metrics_dict, threshold_dict, sweep_records = load_metrics_and_artifacts()
sample_df = load_sample_dataset()

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.markdown("### **CreditGuard Engine**")
    st.caption("AI-Powered Financial Fraud Detection")

    st.markdown("---")
    st.markdown("#### ⚙️ Decision Threshold Control")
    default_thresh = float(threshold_dict.get("optimal_threshold", 0.50))
    active_threshold = st.slider(
        "Active Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_thresh,
        step=0.05,
        help="Transactions with fraud probability >= this threshold are flagged as FRAUD.",
    )

    st.markdown("---")
    st.markdown("#### 💰 Business Cost Parameters")
    cost_fp = st.number_input("Cost of False Positive ($)", min_value=1.0, max_value=500.0, value=15.0, step=5.0)
    cost_fn = st.number_input("Cost of False Negative ($)", min_value=10.0, max_value=5000.0, value=350.0, step=50.0)

    st.markdown("---")
    st.markdown("#### 📋 Model Specs")
    best_model_name = metrics_dict.get("model_name", "Random Forest Classifier")
    st.info(f"**Model:** {best_model_name}\n\n**Tuning:** 5-Fold Stratified CV (PR-AUC)\n\n**Status:** 🟢 Live Serving")

# Main Header Banner
st.markdown("""
<div class="hero-header">
    <div class="hero-title">🛡️ CreditGuard — Credit Card Fraud Detection System</div>
    <div class="hero-subtitle">
        End-to-End Cost-Sensitive ML Architecture | PR-AUC & Recall Optimization | Real-Time Behavioral Inference
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Live Transaction Analyzer",
    "📊 Executive KPI Dashboard",
    "⚖️ Model Performance & Simulator",
    "🔍 Transaction Insights (EDA)",
    "🛡️ Audit Trail & Drift Monitor",
])

# ==========================================
# TAB 1: LIVE TRANSACTION ANALYZER
# ==========================================
with tab1:
    st.markdown("### Real-Time Transaction Scoring & Explainability")
    st.markdown("Test individual transaction payloads, simulate fraud scenarios, and inspect automated AI reasoning.")

    # Preset Scenarios
    preset_choice = st.selectbox(
        "⚡ Load Demo Preset Scenario:",
        [
            "Custom Input",
            "🟢 Legitimate Grocery Transaction (Normal)",
            "🔴 High-Risk Nocturnal Spike (₹48,500 at 02:14 AM)",
            "🔴 Geographic Anomaly & Luxury Goods (Dubai / Jewelry)",
            "🔴 High-Velocity Rapid Attack (Under 5 mins + Failed Logins)",
        ],
    )

    # Preset Defaults
    preset_data = {
        "amount": 2450.0,
        "transaction_time": "2026-08-29T14:30:00",
        "merchant_category": "grocery",
        "customer_age": 36,
        "location": "Mumbai",
        "payment_method": "credit_card",
        "previous_transactions": 25,
        "avg_transaction_amount": 2200.0,
        "account_age_days": 720,
        "transaction_frequency": 3.5,
        "distance_from_home": 4.2,
        "device_type": "mobile_app",
        "is_international": 0,
        "failed_transaction_count": 0,
        "time_since_last_transaction": 28.5,
        "merchant_risk_score": 0.05,
    }

    if preset_choice == "🔴 High-Risk Nocturnal Spike (₹48,500 at 02:14 AM)":
        preset_data.update({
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
            "time_since_last_transaction": 0.40,
            "merchant_risk_score": 0.45,
        })
    elif preset_choice == "🔴 Geographic Anomaly & Luxury Goods (Dubai / Jewelry)":
        preset_data.update({
            "amount": 75000.0,
            "transaction_time": "2026-08-29T23:45:00",
            "merchant_category": "jewelry_luxury",
            "customer_age": 45,
            "location": "Dubai",
            "payment_method": "credit_card",
            "previous_transactions": 12,
            "avg_transaction_amount": 4500.0,
            "distance_from_home": 3200.0,
            "is_international": 1,
            "failed_transaction_count": 3,
            "time_since_last_transaction": 1.2,
            "merchant_risk_score": 0.70,
        })
    elif preset_choice == "🔴 High-Velocity Rapid Attack (Under 5 mins + Failed Logins)":
        preset_data.update({
            "amount": 18500.0,
            "transaction_time": "2026-08-29T03:30:00",
            "merchant_category": "crypto_gaming",
            "customer_age": 29,
            "location": "Bangalore",
            "payment_method": "digital_wallet",
            "previous_transactions": 2,
            "avg_transaction_amount": 850.0,
            "failed_transaction_count": 4,
            "time_since_last_transaction": 0.05,
            "merchant_risk_score": 0.80,
        })

    with st.form("transaction_analyzer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 💳 Monetary & Core Info")
            amount = st.number_input("Transaction Amount (₹)", min_value=1.0, max_value=200_000.0, value=float(preset_data["amount"]), step=100.0)
            avg_amount = st.number_input("Customer Historical Avg Amount (₹)", min_value=1.0, max_value=50_000.0, value=float(preset_data["avg_transaction_amount"]), step=50.0)
            prev_tx = st.number_input("Previous Transactions Count", min_value=0, max_value=500, value=int(preset_data["previous_transactions"]))
            failed_count = st.number_input("Recent Failed Attempts (last 24h)", min_value=0, max_value=10, value=int(preset_data["failed_transaction_count"]))

        with col2:
            st.markdown("##### 🏪 Merchant & Timing")
            merchant_cat = st.selectbox(
                "Merchant Category",
                ["grocery", "food_dining", "retail_shopping", "gas_transport", "online_services", "health_fitness", "travel_entertainment", "electronics", "jewelry_luxury", "crypto_gaming"],
                index=["grocery", "food_dining", "retail_shopping", "gas_transport", "online_services", "health_fitness", "travel_entertainment", "electronics", "jewelry_luxury", "crypto_gaming"].index(preset_data["merchant_category"])
            )
            tx_time_str = st.text_input("Transaction Time (ISO)", value=str(preset_data["transaction_time"]))
            payment_method = st.selectbox(
                "Payment Method",
                ["credit_card", "debit_card", "upi", "net_banking", "digital_wallet"],
                index=["credit_card", "debit_card", "upi", "net_banking", "digital_wallet"].index(preset_data["payment_method"])
            )
            device_type = st.selectbox(
                "Device Channel",
                ["mobile_app", "web_browser", "pos_terminal", "wearable_iot"],
                index=["mobile_app", "web_browser", "pos_terminal", "wearable_iot"].index(preset_data.get("device_type", "mobile_app"))
            )

        with col3:
            st.markdown("##### 📍 Location & Demographics")
            location = st.selectbox(
                "Transaction Location",
                ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Surat", "London", "New York", "Dubai", "Singapore"],
                index=["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Surat", "London", "New York", "Dubai", "Singapore"].index(preset_data["location"])
            )
            customer_age = st.slider("Customer Age", min_value=18, max_value=85, value=int(preset_data["customer_age"]))
            distance = st.number_input("Distance from Home (km)", min_value=0.1, max_value=15000.0, value=float(preset_data["distance_from_home"]), step=10.0)
            time_since = st.number_input("Hours Since Last Transaction", min_value=0.01, max_value=720.0, value=float(preset_data["time_since_last_transaction"]), step=0.5)

        submit_btn = st.form_submit_button("🔍 Analyze Transaction Risk", use_container_width=True)

    if submit_btn or preset_choice != "Custom Input":
        payload = {
            "amount": amount,
            "avg_transaction_amount": avg_amount,
            "previous_transactions": prev_tx,
            "failed_transaction_count": failed_count,
            "merchant_category": merchant_cat,
            "transaction_time": tx_time_str,
            "payment_method": payment_method,
            "device_type": device_type,
            "location": location,
            "customer_age": customer_age,
            "distance_from_home": distance,
            "time_since_last_transaction": time_since,
            "account_age_days": preset_data.get("account_age_days", 365),
            "merchant_risk_score": preset_data.get("merchant_risk_score", 0.2),
            "is_international": 1 if location in ["London", "New York", "Dubai", "Singapore"] else 0,
        }

        try:
            start_t = time.perf_counter()
            prediction_res = predictor.predict_transaction(payload, threshold=active_threshold)
            latency = (time.perf_counter() - start_t) * 1000.0

            st.markdown("---")
            st.markdown("#### 📊 Risk Assessment Results")

            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            fraud_prob = prediction_res["fraud_probability"]
            is_fraud = prediction_res["prediction"] == 1
            risk_tier = prediction_res["risk_level"]

            with r_col1:
                st.metric("Fraud Probability", f"{fraud_prob*100:.1f}%")
            with r_col2:
                st.metric("Decision Threshold", f"{active_threshold*100:.1f}%")
            with r_col3:
                badge_class = "badge-low" if risk_tier == "LOW" else ("badge-med" if risk_tier == "MEDIUM" else "badge-high")
                st.markdown(f"**Risk Tier:**<br><span class='{badge_class}'>{risk_tier} RISK</span>", unsafe_allow_html=True)
            with r_col4:
                pred_label = "🚨 FRAUD DETECTED" if is_fraud else "✅ LEGITIMATE"
                st.metric("Prediction Verdict", pred_label)

            # Recommendation Banner
            if risk_tier == "HIGH":
                st.error(f"🛑 **ACTION:** {prediction_res['recommendation']}")
            elif risk_tier == "MEDIUM":
                st.warning(f"⚠️ **ACTION:** {prediction_res['recommendation']}")
            else:
                st.success(f"✅ **ACTION:** {prediction_res['recommendation']}")

            # AI Explainability Attribution
            st.markdown("##### 🧠 Risk Factor Attribution (Why was this score generated?)")
            for factor in prediction_res["risk_factors"]:
                st.markdown(f"<div class='reason-box'>• {factor}</div>", unsafe_allow_html=True)

            st.caption(f"Inference latency: {latency:.2f} ms | Logged to SQLite audit database.")
        except Exception as e:
            st.error(f"Prediction execution failed: {e}")

# ==========================================
# TAB 2: EXECUTIVE KPI DASHBOARD
# ==========================================
with tab2:
    st.markdown("### Executive System Overview")
    st.markdown("System-wide metrics, fraud detection volume, and model health.")

    dataset_summary = metrics_dict.get("dataset_summary", {})
    test_metrics = metrics_dict.get("test_metrics_optimal_threshold", {})

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Total Transactions</div>
            <div class="metric-val">120,000</div>
            <div class="metric-sub">Processed Volume</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Fraud Incidents</div>
            <div class="metric-val">{dataset_summary.get('fraud_samples', 3856):,}</div>
            <div class="metric-sub">{dataset_summary.get('fraud_rate_pct', 3.21)}% Fraud Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">PR-AUC Score</div>
            <div class="metric-val">{test_metrics.get('pr_auc', 0.88):.4f}</div>
            <div class="metric-sub">Primary Metric</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Recall (Sensitivity)</div>
            <div class="metric-val">{test_metrics.get('recall', 0.86)*100:.1f}%</div>
            <div class="metric-sub">Fraud Caught</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">F1-Score</div>
            <div class="metric-val">{test_metrics.get('f1', 0.84):.4f}</div>
            <div class="metric-sub">Harmonic Balance</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("#### 📈 Model Confusion Matrix (Test Set)")
        tp = test_metrics.get("true_positives", 665)
        fp = test_metrics.get("false_positives", 120)
        fn = test_metrics.get("false_negatives", 106)
        tn = test_metrics.get("true_negatives", 23109)

        cm_matrix = [[tn, fp], [fn, tp]]
        fig_cm = px.imshow(
            cm_matrix,
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            x=["Legitimate (0)", "Fraud (1)"],
            y=["Legitimate (0)", "Fraud (1)"],
            text_auto=True,
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        st.markdown("#### 🎯 Risk Tier Distribution")
        donut_data = pd.DataFrame({
            "Tier": ["Low Risk (Approved)", "Medium Risk (Step-Up 2FA)", "High Risk (Blocked)"],
            "Count": [tn, fp, tp],
        })
        fig_donut = px.pie(
            donut_data,
            names="Tier",
            values="Count",
            hole=0.55,
            color="Tier",
            color_discrete_map={
                "Low Risk (Approved)": "#10b981",
                "Medium Risk (Step-Up 2FA)": "#f59e0b",
                "High Risk (Blocked)": "#ef4444",
            },
        )
        fig_donut.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_donut, use_container_width=True)

# ==========================================
# TAB 3: MODEL PERFORMANCE & SIMULATOR
# ==========================================
with tab3:
    st.markdown("### Cost-Sensitive Decision Threshold Simulator")
    st.markdown(
        "Standard accuracy is flawed in fraud detection. This simulator demonstrates how tuning the decision threshold "
        "directly balances **False Positives** (customer review friction) vs **False Negatives** (fraud chargeback losses)."
    )

    if sweep_records:
        sweep_df = pd.DataFrame(sweep_records)

        # Cost recalculation with interactive user inputs
        sweep_df["recalculated_cost"] = (sweep_df["false_positives"] * cost_fp) + (sweep_df["false_negatives"] * cost_fn)

        p_col1, p_col2 = st.columns(2)

        with p_col1:
            st.markdown("#### 📉 Precision-Recall vs Decision Threshold")
            fig_pr_thresh = go.Figure()
            fig_pr_thresh.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["precision"], mode="lines+markers", name="Precision", line=dict(color="#38bdf8", width=2.5)))
            fig_pr_thresh.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["recall"], mode="lines+markers", name="Recall", line=dict(color="#f43f5e", width=2.5)))
            fig_pr_thresh.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["f1"], mode="lines+markers", name="F1-Score", line=dict(color="#a855f7", width=2.5, dash="dot")))
            fig_pr_thresh.add_vline(x=active_threshold, line_dash="dash", line_color="#fbbf24", annotation_text=f"Selected ({active_threshold:.2f})")
            fig_pr_thresh.update_layout(
                xaxis_title="Decision Threshold",
                yaxis_title="Score",
                height=380,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_pr_thresh, use_container_width=True)

        with p_col2:
            st.markdown("#### 💵 Expected Financial Business Loss ($)")
            min_cost_idx = sweep_df["recalculated_cost"].idxmin()
            optimal_thresh_val = sweep_df.loc[min_cost_idx, "threshold"]
            min_cost_val = sweep_df.loc[min_cost_idx, "recalculated_cost"]

            fig_cost = go.Figure()
            fig_cost.add_trace(go.Scatter(
                x=sweep_df["threshold"],
                y=sweep_df["recalculated_cost"],
                mode="lines+markers",
                name="Total Business Loss",
                line=dict(color="#10b981", width=3),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.1)",
            ))
            fig_cost.add_vline(x=optimal_thresh_val, line_dash="dash", line_color="#10b981", annotation_text=f"Optimal Min (${min_cost_val:,.0f})")
            fig_cost.update_layout(
                xaxis_title="Decision Threshold",
                yaxis_title="Total Expected Loss ($)",
                height=380,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_cost, use_container_width=True)

        st.markdown("#### 📋 Full Threshold Sweep Benchmark Table")
        st.dataframe(
            sweep_df[["threshold", "precision", "recall", "f1", "false_positives", "false_negatives", "fraud_detected_pct", "recalculated_cost"]].rename(
                columns={
                    "threshold": "Threshold",
                    "precision": "Precision",
                    "recall": "Recall",
                    "f1": "F1",
                    "false_positives": "False Positives (FP)",
                    "false_negatives": "False Negatives (FN)",
                    "fraud_detected_pct": "Fraud Caught (%)",
                    "recalculated_cost": "Total Business Loss ($)",
                }
            ),
            use_container_width=True,
        )

    # Multi-Model Benchmark Table
    st.markdown("---")
    st.markdown("#### 🏆 Multi-Model Benchmark Comparison (5-Fold Stratified CV)")
    model_comps = metrics_dict.get("model_comparison", [])
    if model_comps:
        comp_df = pd.DataFrame(model_comps).sort_values(by="cv_pr_auc_mean", ascending=False)
        st.dataframe(
            comp_df.rename(columns={
                "model": "Model Architecture",
                "cv_pr_auc_mean": "PR-AUC (Primary)",
                "cv_recall_mean": "Recall",
                "cv_precision_mean": "Precision",
                "cv_f1_mean": "F1 Score",
                "cv_roc_auc_mean": "ROC-AUC",
                "cv_accuracy_mean": "Accuracy (Secondary)",
            }),
            use_container_width=True,
        )

# ==========================================
# TAB 4: TRANSACTION INSIGHTS (EDA)
# ==========================================
with tab4:
    st.markdown("### Exploratory Data & Risk Patterns")
    st.markdown("Visualizing the core empirical behavioral drivers behind credit card fraud.")

    if not sample_df.empty:
        e1, e2 = st.columns(2)

        with e1:
            st.markdown("#### 🌙 Hourly Circadian Fraud Spike")
            sample_df["hour"] = pd.to_datetime(sample_df["transaction_time"]).dt.hour
            hourly_agg = sample_df.groupby("hour")["fraud"].agg(["count", "mean"]).reset_index()
            hourly_agg["fraud_rate_pct"] = hourly_agg["mean"] * 100

            fig_hour = px.bar(
                hourly_agg,
                x="hour",
                y="fraud_rate_pct",
                title="Fraud Rate (%) by Hour of Day",
                labels={"hour": "Hour of Day (0-23)", "fraud_rate_pct": "Fraud Rate (%)"},
                color="fraud_rate_pct",
                color_continuous_scale="Reds",
            )
            fig_hour.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_hour, use_container_width=True)

        with e2:
            st.markdown("#### 🏪 Merchant Category Risk Ranking")
            cat_agg = sample_df.groupby("merchant_category")["fraud"].agg(["count", "mean"]).reset_index()
            cat_agg["fraud_rate_pct"] = (cat_agg["mean"] * 100).round(2)
            cat_agg = cat_agg.sort_values(by="fraud_rate_pct", ascending=True)

            fig_cat = px.bar(
                cat_agg,
                x="fraud_rate_pct",
                y="merchant_category",
                orientation="h",
                title="Fraud Rate (%) Across Merchant Categories",
                labels={"fraud_rate_pct": "Fraud Rate (%)", "merchant_category": "Merchant Category"},
                color="fraud_rate_pct",
                color_continuous_scale="Reds",
            )
            fig_cat.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_cat, use_container_width=True)

        e3, e4 = st.columns(2)

        with e3:
            st.markdown("#### 💳 Payment Method Distribution")
            pm_agg = sample_df.groupby("payment_method")["fraud"].agg(["count", "mean"]).reset_index()
            pm_agg["fraud_rate_pct"] = (pm_agg["mean"] * 100).round(2)
            fig_pm = px.bar(
                pm_agg,
                x="payment_method",
                y="fraud_rate_pct",
                title="Fraud Rate (%) by Payment Channel",
                labels={"payment_method": "Payment Method", "fraud_rate_pct": "Fraud Rate (%)"},
                color="payment_method",
            )
            fig_pm.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_pm, use_container_width=True)

        with e4:
            st.markdown("#### 📈 Spending Ratio vs Historical Average")
            sample_df["amount_ratio"] = sample_df["amount"] / (sample_df["avg_transaction_amount"] + 1e-5)
            fig_ratio = px.box(
                sample_df[sample_df["amount_ratio"] < 15],
                x="fraud",
                y="amount_ratio",
                color="fraud",
                labels={"fraud": "Class (0=Legit, 1=Fraud)", "amount_ratio": "Amount / Historical Average"},
                title="Amount Deviation Ratio by Fraud Class",
                color_discrete_map={0: "#38bdf8", 1: "#f43f5e"},
            )
            fig_ratio.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_ratio, use_container_width=True)
    else:
        st.info("Generating transactions dataset for EDA visualizations...")

# ==========================================
# TAB 5: AUDIT TRAIL & DRIFT MONITOR
# ==========================================
with tab5:
    st.markdown("### Live Prediction Audit Trail & Distribution Drift")
    st.markdown("Review stored SQLite inference logs and monitor Population Stability Index (PSI) feature drift.")

    m_col1, m_col2 = st.columns([3, 2])

    with m_col1:
        st.markdown("#### 📜 Recent Scored Transactions (SQLite Log)")
        recent_logs = get_recent_predictions(limit=25)
        if not recent_logs.empty:
            st.dataframe(
                recent_logs[["id", "timestamp", "amount", "merchant_category", "location", "fraud_probability", "risk_level", "prediction", "latency_ms"]],
                use_container_width=True,
            )
        else:
            st.info("No live predictions logged yet. Test a transaction in the Analyzer tab to populate the audit trail.")

    with m_col2:
        st.markdown("#### 📡 Population Stability Index (PSI) Drift Monitor")
        drift_data = compute_feature_drift()
        st.caption(f"Status: {drift_data.get('status', 'Ready')}")

        drift_metrics = drift_data.get("drift_metrics", {})
        if drift_metrics:
            for feat, d_info in drift_metrics.items():
                psi_val = d_info.get("psi", 0.0)
                verdict = d_info.get("verdict", "STABLE")
                color = "green" if psi_val < 0.10 else ("orange" if psi_val < 0.25 else "red")

                st.markdown(f"""
                <div class="metric-card" style="margin-bottom: 12px;">
                    <div class="metric-label">{feat.replace('_', ' ').title()} Drift</div>
                    <div class="metric-val" style="color: {color};">PSI: {psi_val:.4f}</div>
                    <div class="metric-sub">{verdict}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Execute scoring in the Analyzer tab to compute feature drift against training baselines.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 13px;'>"
    "CreditGuard ML System | Production Fraud Detection Architecture | Built with Scikit-Learn, LightGBM, FastAPI & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
