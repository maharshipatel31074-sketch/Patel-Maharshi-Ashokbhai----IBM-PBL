"""
prediction.py
-------------
Loads the trained model pipeline and generates readmission predictions
for individual patients.
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

# Default paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")

# Risk thresholds
RISK_LOW = 0.30
RISK_HIGH = 0.55


def load_model(model_path: str = None):
    """Load saved model bundle (dict with model, preprocessor, feature_names)."""
    path = model_path or MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. "
            "Please run `python train_model.py` first."
        )
    bundle = joblib.load(path)
    return bundle


def classify_risk(probability: float) -> tuple:
    """
    Convert probability to a risk category.
    Returns (category_str, color_str, description_str).
    """
    if probability >= RISK_HIGH:
        return "High Risk", "#d32f2f", (
            "This patient has a high probability of hospital readmission within 30 days. "
            "Immediate post-discharge planning and close follow-up are strongly recommended."
        )
    elif probability >= RISK_LOW:
        return "Moderate Risk", "#f57c00", (
            "This patient has a moderate readmission risk. "
            "Standard follow-up and monitoring are recommended."
        )
    else:
        return "Low Risk", "#388e3c", (
            "This patient has a low probability of readmission within 30 days. "
            "Routine discharge procedures and standard follow-up are appropriate."
        )


def build_input_dataframe(patient_data: dict) -> pd.DataFrame:
    """
    Convert a flat patient_data dict into a single-row DataFrame
    compatible with the preprocessing pipeline.
    """
    return pd.DataFrame([patient_data])


def predict_readmission(patient_data: dict, bundle: dict = None, model_path: str = None):
    """
    Generate readmission prediction for a single patient.

    Parameters
    ----------
    patient_data : dict
        Flat dict of feature values matching the training features.
    bundle : dict, optional
        Pre-loaded model bundle (avoids disk I/O on repeated calls).
    model_path : str, optional
        Path to .joblib file; uses default if omitted.

    Returns
    -------
    dict with keys:
        probability, risk_category, risk_color, risk_description,
        feature_importances (list of (name, value) tuples),
        model_name
    """
    if bundle is None:
        bundle = load_model(model_path)

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    feature_names = bundle["feature_names"]
    model_name = bundle.get("model_name", "Best Model")

    # Build DataFrame
    input_df = build_input_dataframe(patient_data)

    # Ensure all expected columns exist (fill missing with NaN)
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = np.nan

    # Keep only expected columns in correct order
    input_df = input_df[feature_names]

    # Preprocess
    X_proc = preprocessor.transform(input_df)

    # Predict
    probability = float(model.predict_proba(X_proc)[0][1])
    risk_category, risk_color, risk_description = classify_risk(probability)

    # Feature importances
    feature_importances = get_feature_importances(model, feature_names)

    return {
        "probability": probability,
        "risk_category": risk_category,
        "risk_color": risk_color,
        "risk_description": risk_description,
        "feature_importances": feature_importances,
        "model_name": model_name,
    }


def get_feature_importances(model, feature_names: list) -> list:
    """
    Extract feature importances from tree-based models or coefficients
    from linear models. Returns sorted list of (feature_name, importance).
    """
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is None or len(importances) != len(feature_names):
        return []

    pairs = sorted(
        zip(feature_names, importances.tolist()),
        key=lambda x: x[1], reverse=True
    )
    # Normalise to percentages
    total = sum(v for _, v in pairs) or 1.0
    return [(name, round(100 * val / total, 2)) for name, val in pairs]


def batch_predict(records: list, bundle: dict = None, model_path: str = None) -> list:
    """Generate predictions for a list of patient dicts."""
    if bundle is None:
        bundle = load_model(model_path)
    return [predict_readmission(rec, bundle=bundle) for rec in records]
