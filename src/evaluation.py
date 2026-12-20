"""
evaluation.py
-------------
Model evaluation utilities: metrics, charts, comparison.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
)
import warnings
warnings.filterwarnings("ignore")


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Compute a full suite of classification metrics."""
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["Not Readmitted", "Readmitted <30d"], output_dict=True
        ),
    }


def save_metrics(metrics: dict, model_name: str, results_dir: str):
    """Save metrics dict to results/model_metrics.json."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "model_metrics.json")
    # Load existing or create new
    if os.path.exists(path):
        with open(path) as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {}
    all_metrics[model_name] = metrics
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"[Evaluation] Metrics saved -> {path}")


def save_comparison_csv(comparison_rows: list, results_dir: str):
    """Save model comparison table to results/model_comparison.csv."""
    os.makedirs(results_dir, exist_ok=True)
    df = pd.DataFrame(comparison_rows)
    path = os.path.join(results_dir, "model_comparison.csv")
    df.to_csv(path, index=False)
    print(f"[Evaluation] Comparison CSV saved -> {path}")


def plot_confusion_matrix(cm, model_name: str, results_dir: str):
    """Save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    classes = ["Not Readmitted", "Readmitted"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    path = os.path.join(results_dir, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_roc_curve(y_true, y_proba, model_name: str, results_dir: str):
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = os.path.join(results_dir, f"roc_{model_name.replace(' ', '_')}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_precision_recall(y_true, y_proba, model_name: str, results_dir: str):
    """Save Precision-Recall curve plot."""
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"PR-AUC = {pr_auc:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall — {model_name}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = os.path.join(results_dir, f"pr_{model_name.replace(' ', '_')}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def print_metrics_table(metrics: dict, model_name: str):
    """Print a formatted metrics summary to stdout."""
    print(f"\n{'='*50}")
    print(f"  Model: {model_name}")
    print(f"{'='*50}")
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        print(f"  {key:<20}: {metrics[key]:.4f}")
    cm = np.array(metrics["confusion_matrix"])
    print(f"  Confusion matrix:\n    TN={cm[0,0]}  FP={cm[0,1]}\n    FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"{'='*50}\n")
