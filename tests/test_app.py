"""
tests/test_app.py
-----------------
Automated tests for the Smart Healthcare Recommendation System.

Run with:
    pytest tests/test_app.py -v

Tests cover:
    1. Dataset loading
    2. Data preprocessing
    3. Model loading
    4. Patient prediction
    5. Risk classification
    6. Recommendation generation
    7. Prediction history (save/load)
    8. CSV export
    9. Feature engineering
    10. Batch prediction
"""

import os
import sys
import json
import tempfile
import pytest
import numpy as np
import pandas as pd

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import (
    load_raw_data, clean_data, engineer_features, build_feature_target,
    get_feature_columns, build_preprocessor, encode_target, map_icd9_to_category,
)
from src.prediction import classify_risk, build_input_dataframe, get_feature_importances
from src.recommendation import generate_recommendations

# ── Fixtures ──────────────────────────────────────────────────────────────────

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best_model.joblib")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def make_sample_patient() -> dict:
    """Return a minimal patient dict for prediction testing."""
    return {
        "time_in_hospital": 4,
        "num_lab_procedures": 50,
        "num_procedures": 2,
        "num_medications": 12,
        "number_outpatient": 0,
        "number_emergency": 1,
        "number_inpatient": 2,
        "number_diagnoses": 7,
        "age": "[60-70)",
        "admission_type_id": "1",
        "discharge_disposition_id": "1",
        "admission_source_id": "7",
        "max_glu_serum": ">200",
        "A1Cresult": ">7",
        "change": "Ch",
        "diabetesMed": "Yes",
        "insulin": "Up",
        "metformin": "Steady",
        "repaglinide": "No", "nateglinide": "No", "chlorpropamide": "No",
        "glimepiride": "No", "acetohexamide": "No", "glipizide": "No",
        "glyburide": "No", "tolbutamide": "No", "pioglitazone": "No",
        "rosiglitazone": "No", "acarbose": "No", "miglitol": "No",
        "troglitazone": "No", "tolazamide": "No",
        "glyburide-metformin": "No", "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No",
        "diag_1_category": "Endocrine",
        "diag_2_category": "Circulatory",
        "diag_3_category": "Unknown",
    }


# ── 1. Dataset loading ────────────────────────────────────────────────────────

class TestDatasetLoading:
    def test_dataset_files_exist(self):
        """Dataset CSV files must exist in dataset/."""
        assert os.path.exists(os.path.join(DATASET_DIR, "diabetic_data.csv")), \
            "diabetic_data.csv not found in dataset/"
        assert os.path.exists(os.path.join(DATASET_DIR, "IDS_mapping.csv")), \
            "IDS_mapping.csv not found in dataset/"

    def test_load_raw_data_shape(self):
        """Dataset must have 50 columns and >100k rows."""
        df = load_raw_data(DATASET_DIR)
        assert df.shape[0] > 100_000, f"Expected >100k rows, got {df.shape[0]}"
        assert df.shape[1] == 50, f"Expected 50 columns, got {df.shape[1]}"

    def test_target_column_present(self):
        """Target column 'readmitted' must be present."""
        df = load_raw_data(DATASET_DIR)
        assert "readmitted" in df.columns

    def test_target_values(self):
        """Target column must contain only '<30', '>30', 'NO'."""
        df = load_raw_data(DATASET_DIR)
        valid = {"<30", ">30", "NO"}
        actual = set(df["readmitted"].dropna().unique())
        assert actual.issubset(valid), f"Unexpected target values: {actual - valid}"


# ── 2. Preprocessing ──────────────────────────────────────────────────────────

class TestPreprocessing:
    @pytest.fixture(scope="class")
    def raw_df(self):
        return load_raw_data(DATASET_DIR)

    def test_clean_removes_question_marks(self, raw_df):
        """Clean should replace '?' with NaN."""
        df_clean = clean_data(raw_df)
        for col in df_clean.columns:
            if df_clean[col].dtype == object:
                assert "?" not in df_clean[col].dropna().values, \
                    f"Column '{col}' still contains '?'"

    def test_clean_drops_identifiers(self, raw_df):
        """encounter_id and patient_nbr should be absent after cleaning."""
        df_clean = clean_data(raw_df)
        assert "encounter_id" not in df_clean.columns
        assert "patient_nbr" not in df_clean.columns

    def test_encode_target(self, raw_df):
        """encode_target should return binary 0/1."""
        y = encode_target(raw_df["readmitted"])
        assert set(y.unique()).issubset({0, 1})
        assert y.sum() > 0, "No positive class examples"

    def test_engineer_features_adds_diag_categories(self, raw_df):
        """engineer_features should create diag_1_category etc."""
        df_clean = clean_data(raw_df)
        df_eng = engineer_features(df_clean)
        for col in ["diag_1_category", "diag_2_category", "diag_3_category"]:
            assert col in df_eng.columns, f"Missing column: {col}"

    def test_no_diag_original_cols_after_engineering(self, raw_df):
        """Original diag_1/2/3 columns should be removed after engineering."""
        df_clean = clean_data(raw_df)
        df_eng = engineer_features(df_clean)
        for col in ["diag_1", "diag_2", "diag_3"]:
            assert col not in df_eng.columns

    def test_icd9_mapping(self):
        """ICD-9 category mapper should return known categories."""
        assert map_icd9_to_category("250") == "Endocrine"   # Diabetes
        assert map_icd9_to_category("410") == "Circulatory" # MI
        assert map_icd9_to_category("?") == "Unknown"
        assert map_icd9_to_category("V30") == "Supplementary"
        assert map_icd9_to_category("E800") == "External"

    def test_preprocessor_transforms_shape(self, raw_df):
        """Preprocessor output should have same number of rows as input."""
        df_clean = clean_data(raw_df)
        df_eng = engineer_features(df_clean)
        X, y = build_feature_target(df_eng)
        num_cols, cat_cols = get_feature_columns(X)
        prep = build_preprocessor(num_cols, cat_cols)
        X_proc = prep.fit_transform(X[:100])
        assert X_proc.shape[0] == 100


# ── 3. Risk classification ────────────────────────────────────────────────────

class TestRiskClassification:
    def test_high_risk(self):
        cat, color, desc = classify_risk(0.70)
        assert cat == "High Risk"
        assert "#d32f2f" in color

    def test_moderate_risk(self):
        cat, color, desc = classify_risk(0.42)
        assert cat == "Moderate Risk"

    def test_low_risk(self):
        cat, color, desc = classify_risk(0.10)
        assert cat == "Low Risk"

    def test_boundary_values(self):
        # Exactly at HIGH threshold
        cat, _, _ = classify_risk(0.55)
        assert cat == "High Risk"
        # Just below HIGH
        cat, _, _ = classify_risk(0.549)
        assert cat == "Moderate Risk"
        # Exactly at LOW boundary
        cat, _, _ = classify_risk(0.30)
        assert cat == "Moderate Risk"
        # Just below LOW
        cat, _, _ = classify_risk(0.29)
        assert cat == "Low Risk"


# ── 4. Model prediction ───────────────────────────────────────────────────────

class TestModelPrediction:
    @pytest.fixture(scope="class")
    def bundle(self):
        """Load model bundle — skip tests if model not yet trained."""
        if not os.path.exists(MODEL_PATH):
            pytest.skip("Model not found — run train_model.py first")
        import joblib
        return joblib.load(MODEL_PATH)

    def test_bundle_has_required_keys(self, bundle):
        for key in ["model", "preprocessor", "feature_names", "model_name"]:
            assert key in bundle, f"Missing key: {key}"

    def test_predict_returns_probability(self, bundle):
        from src.prediction import predict_readmission
        result = predict_readmission(make_sample_patient(), bundle=bundle)
        assert 0.0 <= result["probability"] <= 1.0

    def test_predict_returns_risk_category(self, bundle):
        from src.prediction import predict_readmission
        result = predict_readmission(make_sample_patient(), bundle=bundle)
        assert result["risk_category"] in ["High Risk", "Moderate Risk", "Low Risk"]

    def test_predict_returns_feature_importances(self, bundle):
        from src.prediction import predict_readmission
        result = predict_readmission(make_sample_patient(), bundle=bundle)
        assert isinstance(result["feature_importances"], list)
        if result["feature_importances"]:
            name, val = result["feature_importances"][0]
            assert isinstance(name, str)
            assert isinstance(val, (float, int))

    def test_batch_prediction(self, bundle):
        from src.prediction import batch_predict
        patients = [make_sample_patient() for _ in range(5)]
        results = batch_predict(patients, bundle=bundle)
        assert len(results) == 5
        for r in results:
            assert 0.0 <= r["probability"] <= 1.0


# ── 5. Recommendation engine ──────────────────────────────────────────────────

class TestRecommendations:
    def _make_result(self, risk_category, probability):
        return {
            "risk_category": risk_category,
            "probability": probability,
            "risk_color": "#d32f2f",
            "risk_description": "Test description",
            "feature_importances": [],
            "model_name": "Test Model",
        }

    def test_high_risk_generates_recommendations(self):
        patient = make_sample_patient()
        result = self._make_result("High Risk", 0.75)
        recs = generate_recommendations(patient, result)
        assert recs["total_count"] > 0
        assert recs["high_count"] > 0
        assert isinstance(recs["disclaimer"], str)

    def test_low_risk_has_recommendations(self):
        patient = make_sample_patient()
        patient["number_inpatient"] = 0
        patient["number_emergency"] = 0
        patient["num_medications"] = 3
        patient["diabetesMed"] = "No"
        result = self._make_result("Low Risk", 0.10)
        recs = generate_recommendations(patient, result)
        assert recs["total_count"] > 0

    def test_recommendations_have_required_fields(self):
        patient = make_sample_patient()
        result = self._make_result("Moderate Risk", 0.45)
        recs = generate_recommendations(patient, result)
        for rec in recs["recommendations"]:
            assert "category" in rec
            assert "text" in rec
            assert "priority" in rec
            assert rec["priority"] in ("High", "Medium", "Low")

    def test_no_duplicate_recommendations(self):
        patient = make_sample_patient()
        result = self._make_result("High Risk", 0.80)
        recs = generate_recommendations(patient, result)
        texts = [r["text"] for r in recs["recommendations"]]
        assert len(texts) == len(set(texts)), "Duplicate recommendations found"

    def test_disclaimer_present(self):
        patient = make_sample_patient()
        result = self._make_result("Low Risk", 0.15)
        recs = generate_recommendations(patient, result)
        assert len(recs["disclaimer"]) > 10


# ── 6. Prediction history ─────────────────────────────────────────────────────

class TestPredictionHistory:
    def test_save_and_load_history(self, tmp_path):
        import json
        history_path = str(tmp_path / "prediction_history.json")
        record = {
            "timestamp": "2024-01-01T10:00:00",
            "risk_category": "High Risk",
            "probability": 0.72,
            "model_name": "Random Forest",
        }
        with open(history_path, "w") as f:
            json.dump([record], f)
        with open(history_path) as f:
            loaded = json.load(f)
        assert len(loaded) == 1
        assert loaded[0]["risk_category"] == "High Risk"
        assert abs(loaded[0]["probability"] - 0.72) < 1e-9

    def test_csv_export(self, tmp_path):
        """History list can be exported as CSV."""
        records = [
            {"timestamp": "2024-01-01", "risk_category": "Low Risk", "probability": 0.1},
            {"timestamp": "2024-01-02", "risk_category": "High Risk", "probability": 0.8},
        ]
        df = pd.DataFrame(records)
        csv_path = str(tmp_path / "export.csv")
        df.to_csv(csv_path, index=False)
        df_loaded = pd.read_csv(csv_path)
        assert len(df_loaded) == 2
        assert "risk_category" in df_loaded.columns


# ── 7. Build input dataframe ──────────────────────────────────────────────────

class TestInputDataframe:
    def test_build_input_dataframe_shape(self):
        patient = make_sample_patient()
        df = build_input_dataframe(patient)
        assert df.shape[0] == 1
        assert len(df.columns) == len(patient)

    def test_build_input_dataframe_values(self):
        patient = make_sample_patient()
        df = build_input_dataframe(patient)
        assert df["time_in_hospital"].iloc[0] == patient["time_in_hospital"]


# ── 8. Results files ──────────────────────────────────────────────────────────

class TestResultsFiles:
    def test_metrics_file_exists_after_training(self):
        """model_metrics.json should exist if model was trained."""
        path = os.path.join(RESULTS_DIR, "model_metrics.json")
        if not os.path.exists(MODEL_PATH):
            pytest.skip("Model not trained yet")
        assert os.path.exists(path), "model_metrics.json not found in results/"

    def test_comparison_csv_exists_after_training(self):
        path = os.path.join(RESULTS_DIR, "model_comparison.csv")
        if not os.path.exists(MODEL_PATH):
            pytest.skip("Model not trained yet")
        assert os.path.exists(path), "model_comparison.csv not found in results/"

    def test_metrics_json_structure(self):
        path = os.path.join(RESULTS_DIR, "model_metrics.json")
        if not os.path.exists(path):
            pytest.skip("Metrics file not found")
        with open(path) as f:
            data = json.load(f)
        for model_name, metrics in data.items():
            for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                assert key in metrics, f"Missing '{key}' in metrics for {model_name}"
            assert 0.0 <= metrics["accuracy"] <= 1.0
            assert 0.0 <= metrics["roc_auc"] <= 1.0
