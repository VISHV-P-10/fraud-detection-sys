"""Model Training, Cross-Validation, Tuning, and Selection Pipeline for CreditGuard.

Trains multiple classifiers, handles class imbalance, performs 5-fold Stratified CV
optimizing for PR-AUC / Average Precision, conducts hyperparameter tuning,
evaluates on isolated test set, optimizes decision threshold, and exports artifacts.
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.data.generate_data import generate_synthetic_transactions
from src.features.feature_engineering import FraudFeatureEngineer
from src.models.evaluate import (
    calculate_classification_metrics,
    evaluate_threshold_tradeoffs,
    find_optimal_threshold,
)
from src.utils.config import (
    ARTIFACTS_DIR,
    FEATURE_NAMES_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    THRESHOLD_PATH,
    Config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_preprocessor(numerical_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Build Scikit-Learn ColumnTransformer for numerical scaling and categorical one-hot encoding."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_cols),
            ("cat", cat_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def train_and_evaluate_pipeline() -> Dict[str, Any]:
    """Execute complete end-to-end training and evaluation pipeline."""
    start_total_time = time.time()

    # 1. Load or Generate Dataset
    if not RAW_DATA_PATH.exists():
        logger.info(f"Dataset not found at {RAW_DATA_PATH}. Generating synthetic dataset...")
        df = generate_synthetic_transactions(n_samples=120_000, random_seed=Config.random_seed)
    else:
        logger.info(f"Loading dataset from {RAW_DATA_PATH}...")
        df = pd.read_csv(RAW_DATA_PATH)

    logger.info(f"Loaded {len(df):,} rows. Target fraud count: {df['fraud'].sum():,} ({df['fraud'].mean()*100:.2f}%)")

    # 2. Feature Engineering
    logger.info("Applying feature engineering transformer...")
    feat_engineer = FraudFeatureEngineer()
    df_engineered = feat_engineer.transform(df)

    # Define feature lists
    all_num_cols = Config.features.RAW_NUMERICAL_COLS + Config.features.ENGINEERED_NUMERICAL_COLS
    all_cat_cols = Config.features.RAW_CATEGORICAL_COLS + Config.features.ENGINEERED_CATEGORICAL_COLS

    # Filter columns that exist in the DataFrame
    numerical_cols = [c for c in all_num_cols if c in df_engineered.columns]
    categorical_cols = [c for c in all_cat_cols if c in df_engineered.columns]

    feature_cols = numerical_cols + categorical_cols
    X = df_engineered[feature_cols]
    y = df_engineered[Config.features.TARGET_COL].values

    # 3. Stratified Train / Test Split (Strict Test Set Isolation)
    logger.info(f"Performing Stratified Train/Test Split (test_size={Config.test_size})...")
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=Config.test_size, random_state=Config.random_seed, stratify=y
    )
    logger.info(f"Train set: {len(X_train_df):,} samples ({y_train.sum():,} fraud). Test set: {len(X_test_df):,} samples ({y_test.sum():,} fraud).")

    # 4. Fit Preprocessor strictly on Train Data
    logger.info("Fitting ColumnTransformer preprocessor on training data...")
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    X_train_proc = preprocessor.fit_transform(X_train_df)
    X_test_proc = preprocessor.transform(X_test_df)

    # Get transformed feature names for explainability
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols).tolist()
    all_transformed_feature_names = numerical_cols + cat_feature_names

    logger.info(f"Processed feature matrix: {X_train_proc.shape[1]} features.")

    # 5. Model Dictionary
    models = {
        "Logistic Regression (Baseline)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=Config.random_seed
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=8, min_samples_leaf=20, random_state=Config.random_seed
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", n_estimators=100, max_depth=12, min_samples_leaf=10,
            random_state=Config.random_seed, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=Config.random_seed
        ),
    }

    if HAS_LIGHTGBM:
        models["LightGBM"] = LGBMClassifier(
            class_weight="balanced", n_estimators=120, max_depth=6, learning_rate=0.08,
            random_state=Config.random_seed, n_jobs=-1, verbose=-1
        )

    # 6. Cross-Validation Model Comparison
    logger.info("Running 5-Fold Stratified Cross-Validation on training set...")
    cv = StratifiedKFold(n_splits=Config.n_splits, shuffle=True, random_state=Config.random_seed)
    cv_results = {}
    comparison_records = []

    for name, model in models.items():
        logger.info(f"Evaluating {name} with 5-Fold CV...")
        scores = cross_validate(
            model,
            X_train_proc,
            y_train,
            cv=cv,
            scoring={
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "f1": "f1",
                "recall": "recall",
                "precision": "precision",
                "accuracy": "accuracy",
            },
            n_jobs=-1,
        )

        record = {
            "model": name,
            "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
            "cv_pr_auc_std": float(np.std(scores["test_pr_auc"])),
            "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "cv_f1_mean": float(np.mean(scores["test_f1"])),
            "cv_recall_mean": float(np.mean(scores["test_recall"])),
            "cv_precision_mean": float(np.mean(scores["test_precision"])),
            "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        }
        comparison_records.append(record)
        cv_results[name] = record
        logger.info(
            f"  -> {name} | PR-AUC: {record['cv_pr_auc_mean']:.4f} (+/- {record['cv_pr_auc_std']:.4f}) | "
            f"Recall: {record['cv_recall_mean']:.4f} | Precision: {record['cv_precision_mean']:.4f} | F1: {record['cv_f1_mean']:.4f}"
        )

    comparison_df = pd.DataFrame(comparison_records).sort_values(by="cv_pr_auc_mean", ascending=False)

    # 7. Model Selection (Based on PR-AUC & Recall, NOT Accuracy)
    best_model_name = comparison_df.iloc[0]["model"]
    logger.info(f"Top performing candidate based on PR-AUC: {best_model_name}")

    # 8. Hyperparameter Tuning for the Best Candidate
    logger.info(f"Performing Hyperparameter Tuning for {best_model_name}...")
    if best_model_name == "LightGBM" and HAS_LIGHTGBM:
        param_dist = {
            "n_estimators": [100, 150, 200],
            "max_depth": [5, 7, 9],
            "learning_rate": [0.03, 0.06, 0.1],
            "num_leaves": [31, 63, 127],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0],
        }
        base_clf = LGBMClassifier(class_weight="balanced", random_state=Config.random_seed, verbose=-1)
    elif best_model_name == "Random Forest":
        param_dist = {
            "n_estimators": [100, 150, 200],
            "max_depth": [10, 14, 18],
            "min_samples_leaf": [5, 10, 20],
            "max_features": ["sqrt", "log2", 0.3],
        }
        base_clf = RandomForestClassifier(class_weight="balanced", random_state=Config.random_seed, n_jobs=-1)
    elif best_model_name == "Gradient Boosting":
        param_dist = {
            "n_estimators": [100, 150],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
        }
        base_clf = GradientBoostingClassifier(random_state=Config.random_seed)
    else:
        param_dist = {"C": [0.01, 0.1, 1.0, 10.0]}
        base_clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=Config.random_seed)

    search = RandomizedSearchCV(
        base_clf,
        param_distributions=param_dist,
        n_iter=8,
        scoring="average_precision",
        cv=3,
        random_state=Config.random_seed,
        n_jobs=-1,
    )
    search.fit(X_train_proc, y_train)
    best_tuned_model = search.best_estimator_
    logger.info(f"Best Tuned Hyperparameters: {search.best_params_} (CV PR-AUC: {search.best_score_:.4f})")

    # 9. Evaluate Final Model on Test Set
    logger.info("Evaluating final tuned model on holdout test set...")
    y_test_prob = best_tuned_model.predict_proba(X_test_proc)[:, 1]
    y_test_pred_default = (y_test_prob >= Config.cost.DEFAULT_THRESHOLD).astype(int)

    metrics_default = calculate_classification_metrics(y_test, y_test_pred_default, y_test_prob)

    # 10. Decision Threshold Optimization
    logger.info("Optimizing decision threshold across financial cost tradeoffs...")
    threshold_tradeoff_df = evaluate_threshold_tradeoffs(
        y_test, y_test_prob, cost_fp=Config.cost.COST_FP, cost_fn=Config.cost.COST_FN
    )
    optimal_cost_res = find_optimal_threshold(threshold_tradeoff_df, strategy="cost_minimization")
    optimal_f1_res = find_optimal_threshold(threshold_tradeoff_df, strategy="f1_maximization")

    chosen_threshold = optimal_cost_res["optimal_threshold"]
    y_test_pred_optimal = (y_test_prob >= chosen_threshold).astype(int)
    metrics_optimal = calculate_classification_metrics(y_test, y_test_pred_optimal, y_test_prob)

    logger.info(
        f"Threshold Analysis:\n"
        f"  Default Threshold (0.50) -> Precision: {metrics_default['precision']:.4f} | Recall: {metrics_default['recall']:.4f} | F1: {metrics_default['f1']:.4f}\n"
        f"  Optimal Threshold ({chosen_threshold:.2f}) -> Precision: {metrics_optimal['precision']:.4f} | Recall: {metrics_optimal['recall']:.4f} | F1: {metrics_optimal['f1']:.4f} | "
        f"Caught: {optimal_cost_res['fraud_detected_pct']:.1f}% fraud with Total Cost: ${optimal_cost_res['total_financial_cost']:,.2f}"
    )

    # 11. Feature Importance Extraction
    feature_importance_dict = {}
    if hasattr(best_tuned_model, "feature_importances_"):
        raw_importances = best_tuned_model.feature_importances_
        # Normalize to sum to 1.0
        norm_importances = (raw_importances / (raw_importances.sum() + 1e-12)).tolist()
        feat_imp_df = pd.DataFrame({
            "feature": all_transformed_feature_names,
            "importance": norm_importances,
        }).sort_values(by="importance", ascending=False)
        feature_importance_dict = dict(zip(feat_imp_df["feature"], feat_imp_df["importance"].round(4)))
    elif hasattr(best_tuned_model, "coef_"):
        raw_coefs = np.abs(best_tuned_model.coef_[0])
        norm_coefs = (raw_coefs / (raw_coefs.sum() + 1e-12)).tolist()
        feature_importance_dict = dict(zip(all_transformed_feature_names, [round(c, 4) for c in norm_coefs]))

    # 12. Persist Artifacts
    logger.info("Persisting model artifacts...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_tuned_model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump({
            "numerical_cols": numerical_cols,
            "categorical_cols": categorical_cols,
            "transformed_feature_names": all_transformed_feature_names,
            "feature_importance": feature_importance_dict,
        }, f, indent=2)

    final_metrics_payload = {
        "model_name": best_model_name,
        "best_hyperparameters": search.best_params_,
        "dataset_summary": {
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train_df)),
            "test_samples": int(len(X_test_df)),
            "fraud_samples": int(df["fraud"].sum()),
            "fraud_rate_pct": float(np.round(df["fraud"].mean() * 100.0, 2)),
        },
        "model_comparison": comparison_records,
        "test_metrics_default_threshold": metrics_default,
        "test_metrics_optimal_threshold": metrics_optimal,
        "optimal_threshold_details": optimal_cost_res,
        "f1_optimal_threshold_details": optimal_f1_res,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(final_metrics_payload, f, indent=2)

    threshold_payload = {
        "optimal_threshold": float(chosen_threshold),
        "default_threshold": 0.50,
        "low_risk_cutoff": Config.cost.LOW_RISK_CUTOFF,
        "strategy": "cost_minimization",
        "cost_fp": Config.cost.COST_FP,
        "cost_fn": Config.cost.COST_FN,
        "expected_metrics": metrics_optimal,
    }

    with open(THRESHOLD_PATH, "w") as f:
        json.dump(threshold_payload, f, indent=2)

    # Save threshold sweep table for Streamlit rendering
    threshold_sweep_path = ARTIFACTS_DIR / "threshold_sweep.json"
    with open(threshold_sweep_path, "w") as f:
        json.dump(threshold_tradeoff_df.to_dict(orient="records"), f, indent=2)

    elapsed = time.time() - start_total_time
    logger.info(f"Training pipeline completed successfully in {elapsed:.1f}s.")

    return final_metrics_payload


if __name__ == "__main__":
    train_and_evaluate_pipeline()
