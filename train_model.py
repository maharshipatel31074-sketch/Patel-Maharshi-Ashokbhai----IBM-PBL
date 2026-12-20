"""
train_model.py
--------------
Training script for the Smart Healthcare Recommendation System.

Trains three classifiers on the UCI Diabetes 130-US Hospitals dataset:
  1. Logistic Regression
  2. Random Forest Classifier
  3. Gradient Boosting Classifier

Selects the best model based on ROC-AUC on the test set.
Saves the trained model, preprocessor and feature names to models/best_model.joblib.
Saves evaluation metrics and comparison to results/.

Usage:
    python train_model.py

Dataset:
    https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
    CC BY 4.0 — Clore, M. et al. (2014). Diabetes 130-US Hospitals for Years 1999-2008.
    UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
"""

import os
import sys
import time
import json
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

from src.preprocessing import run_full_preprocessing
from src.evaluation import (
    compute_metrics, save_metrics, save_comparison_csv,
    plot_confusion_matrix, plot_roc_curve, plot_precision_recall,
    print_metrics_table,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─── Model definitions ────────────────────────────────────────────────────────

def build_models(class_weights: dict) -> dict:
    """Return a dict of {model_name: model_instance}."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight=class_weights,
            solver="lbfgs",
            C=0.5,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=class_weights,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        ),
    }


# ─── Training loop ─────────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test,
                       feature_names, class_weights, preprocessor):
    """Train all models, evaluate them, return the best bundle."""
    models = build_models(class_weights)
    comparison_rows = []
    best_model = None
    best_score = -1.0
    best_name = ""
    all_metrics = {}

    for name, model in models.items():
        print(f"\n[Training] {name}...")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"[Training] Done in {elapsed:.1f}s")

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        all_metrics[name] = metrics
        print_metrics_table(metrics, name)

        # Save plots
        cm = np.array(metrics["confusion_matrix"])
        plot_confusion_matrix(cm, name, RESULTS_DIR)
        plot_roc_curve(y_test, y_proba, name, RESULTS_DIR)
        plot_precision_recall(y_test, y_proba, name, RESULTS_DIR)
        save_metrics(metrics, name, RESULTS_DIR)

        comparison_rows.append({
            "model": name,
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "roc_auc": round(metrics["roc_auc"], 4),
            "pr_auc": round(metrics["pr_auc"], 4),
            "train_time_s": round(elapsed, 2),
        })

        # Select by F1 score to balance precision/recall on imbalanced data
        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_model = model
            best_name = name

    save_comparison_csv(comparison_rows, RESULTS_DIR)
    print(f"\n[Training] Best model: {best_name} (F1 = {best_score:.4f})")

    return best_model, best_name, all_metrics[best_name]


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Smart Healthcare Recommendation System")
    print("  Model Training Script")
    print("=" * 60)

    # ── Step 1: Preprocessing ─────────────────────────────────────
    print("\n[Step 1/3] Preprocessing dataset...")
    (X_train, X_test, y_train, y_test,
     preprocessor, feature_names, class_weights) = run_full_preprocessing()

    # ── Step 2: Train & evaluate ──────────────────────────────────
    print("\n[Step 2/3] Training and evaluating models...")
    best_model, best_name, best_metrics = train_and_evaluate(
        X_train, X_test, y_train, y_test,
        feature_names, class_weights, preprocessor
    )

    # ── Step 3: Save best model ───────────────────────────────────
    print("\n[Step 3/3] Saving best model...")
    bundle = {
        "model": best_model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "model_name": best_name,
        "metrics": best_metrics,
        "class_weights": class_weights,
    }
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(bundle, model_path, compress=3)
    print(f"[Saved] Model -> {model_path}")

    # Print final summary
    print("\n" + "=" * 60)
    print("  Training Complete")
    print("=" * 60)
    print(f"  Best model  : {best_name}")
    print(f"  ROC-AUC     : {best_metrics['roc_auc']:.4f}")
    print(f"  F1-score    : {best_metrics['f1']:.4f}")
    print(f"  Recall      : {best_metrics['recall']:.4f}")
    print(f"  Accuracy    : {best_metrics['accuracy']:.4f}")
    print("=" * 60)
    print(f"\n  Model saved  -> {model_path}")
    print(f"  Results dir  -> {RESULTS_DIR}")
    print("\n  Run the app with:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
