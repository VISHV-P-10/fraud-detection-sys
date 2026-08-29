"""Model Evaluation and Cost Analysis Module for CreditGuard.

Calculates fraud-focused evaluation metrics (PR-AUC, Recall, Precision, F1, ROC-AUC),
conducts decision threshold sweeps, and computes financial cost tradeoffs.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)

from src.utils.config import Config


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive classification metrics emphasizing imbalanced fraud performance.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Predicted binary labels (0 or 1).
        y_prob: Predicted fraud probabilities for class 1.

    Returns:
        Dictionary containing all evaluation metrics, rates, and confusion matrix components.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = len(y_true)

    metrics = {
        "accuracy": float(np.round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(np.round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(np.round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "f1": float(np.round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "total_samples": int(total),
        "fraud_cases": int(tp + fn),
        "legit_cases": int(tn + fp),
        "false_positive_rate": float(np.round(fp / (fp + tn), 4)) if (fp + tn) > 0 else 0.0,
        "false_negative_rate": float(np.round(fn / (fn + tp), 4)) if (fn + tp) > 0 else 0.0,
    }

    if y_prob is not None:
        try:
            metrics["roc_auc"] = float(np.round(roc_auc_score(y_true, y_prob), 4))
        except Exception:
            metrics["roc_auc"] = 0.0

        try:
            metrics["pr_auc"] = float(np.round(average_precision_score(y_true, y_prob), 4))
        except Exception:
            metrics["pr_auc"] = 0.0
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics


def evaluate_threshold_tradeoffs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[List[float]] = None,
    cost_fp: float = Config.cost.COST_FP,
    cost_fn: float = Config.cost.COST_FN,
) -> pd.DataFrame:
    """Evaluate performance, counts, and financial business costs across a range of thresholds.

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted fraud probabilities for class 1.
        thresholds: List of candidate thresholds (default: 0.05 to 0.95 in 0.05 steps).
        cost_fp: Dollar cost associated with each False Positive (customer friction/review).
        cost_fn: Dollar cost associated with each False Negative (fraud chargeback loss).

    Returns:
        pd.DataFrame summarizing precision, recall, f1, errors, and expected financial cost.
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.05, 1.00, 0.05)]

    records = []
    total_fraud = int((y_true == 1).sum())
    total_legit = int((y_true == 0).sum())

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        flagged = int(tp + fp)

        # Expected financial loss = FP * cost_fp + FN * cost_fn
        total_cost = (fp * cost_fp) + (fn * cost_fn)
        fraud_caught_pct = (tp / total_fraud * 100.0) if total_fraud > 0 else 0.0

        records.append({
            "threshold": float(thresh),
            "precision": float(np.round(prec, 4)),
            "recall": float(np.round(rec, 4)),
            "f1": float(np.round(f1, 4)),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "transactions_flagged": int(flagged),
            "fraud_detected_pct": float(np.round(fraud_caught_pct, 2)),
            "fp_cost": float(np.round(fp * cost_fp, 2)),
            "fn_cost": float(np.round(fn * cost_fn, 2)),
            "total_financial_cost": float(np.round(total_cost, 2)),
        })

    return pd.DataFrame(records)


def find_optimal_threshold(
    tradeoff_df: pd.DataFrame,
    strategy: str = "cost_minimization",
) -> Dict[str, Any]:
    """Find the optimal decision threshold based on business strategy.

    Args:
        tradeoff_df: Output from evaluate_threshold_tradeoffs.
        strategy: 'cost_minimization' or 'f1_maximization'.

    Returns:
        Dictionary detailing the selected threshold, reason, and expected metrics.
    """
    if strategy == "cost_minimization":
        best_row = tradeoff_df.loc[tradeoff_df["total_financial_cost"].idxmin()]
        reason = "Minimizes total expected financial losses (False Positive review cost + False Negative fraud losses)"
    elif strategy == "f1_maximization":
        best_row = tradeoff_df.loc[tradeoff_df["f1"].idxmax()]
        reason = "Maximizes harmonic mean of Precision and Recall (F1 score)"
    else:
        # Default to 0.50
        best_row = tradeoff_df.loc[(tradeoff_df["threshold"] - 0.50).abs().idxmin()]
        reason = "Standard baseline threshold (0.50)"

    return {
        "optimal_threshold": float(best_row["threshold"]),
        "strategy": strategy,
        "reason": reason,
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1": float(best_row["f1"]),
        "false_positives": int(best_row["false_positives"]),
        "false_negatives": int(best_row["false_negatives"]),
        "fraud_detected_pct": float(best_row["fraud_detected_pct"]),
        "total_financial_cost": float(best_row["total_financial_cost"]),
    }
