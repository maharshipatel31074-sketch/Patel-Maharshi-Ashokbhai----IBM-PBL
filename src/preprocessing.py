"""
preprocessing.py
----------------
Data loading and preprocessing pipeline for the UCI Diabetes 130-US Hospitals dataset.

Dataset source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
License: CC BY 4.0
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─── Column definitions ───────────────────────────────────────────────────────

# Columns to drop: identifiers, columns with high missingness, or leakage risk
DROP_COLS = [
    "encounter_id",   # identifier
    "patient_nbr",    # identifier (used only for grouping in split)
    "weight",         # >96% missing
    "payer_code",     # >52% missing, not clinically essential
    "medical_specialty",  # >49% missing
    "examide",        # constant
    "citoglipton",    # constant
]

# Sensitive demographic cols — excluded from features (fairness policy)
SENSITIVE_COLS = ["race", "gender"]

TARGET_COL = "readmitted"

# ICD-9 diagnosis columns
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]

# Categorical columns (after engineering)
LOW_CARD_CAT = [
    "age", "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

NUMERIC_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]

ENGINEERED_CATS = ["diag_1_category", "diag_2_category", "diag_3_category"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def map_icd9_to_category(code: str) -> str:
    """Map an ICD-9 code string to a broad diagnostic category."""
    if pd.isna(code) or str(code).strip() in ("?", ""):
        return "Unknown"
    code_str = str(code).strip().upper()
    if code_str.startswith("V"):
        return "Supplementary"
    if code_str.startswith("E"):
        return "External"
    try:
        c = float(code_str)
    except ValueError:
        return "Unknown"
    if 1 <= c <= 139:
        return "Infectious"
    if 140 <= c <= 239:
        return "Neoplasms"
    if 240 <= c <= 279:
        return "Endocrine"
    if 280 <= c <= 289:
        return "Blood"
    if 290 <= c <= 319:
        return "Mental"
    if 320 <= c <= 389:
        return "Nervous"
    if 390 <= c <= 459:
        return "Circulatory"
    if 460 <= c <= 519:
        return "Respiratory"
    if 520 <= c <= 579:
        return "Digestive"
    if 580 <= c <= 629:
        return "Genitourinary"
    if 630 <= c <= 679:
        return "Pregnancy"
    if 680 <= c <= 709:
        return "Skin"
    if 710 <= c <= 739:
        return "Musculoskeletal"
    if 740 <= c <= 759:
        return "Congenital"
    if 760 <= c <= 779:
        return "Perinatal"
    if 780 <= c <= 799:
        return "Symptoms"
    if 800 <= c <= 999:
        return "Injury"
    return "Other"


def encode_target(series: pd.Series) -> pd.Series:
    """Encode target: '<30' → 1 (readmitted), '>30' or 'NO' → 0."""
    return (series == "<30").astype(int)


# ─── Main pipeline ────────────────────────────────────────────────────────────

def load_raw_data(dataset_dir: str = None) -> pd.DataFrame:
    """Load diabetic_data.csv from the dataset directory."""
    if dataset_dir is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        dataset_dir = os.path.join(base, "dataset")
    path = os.path.join(dataset_dir, "diabetic_data.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Please download it first.")
    df = pd.read_csv(path, low_memory=False)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, handle '?' missing values, drop high-missingness columns."""
    df = df.copy()

    # Replace '?' with NaN
    df.replace("?", np.nan, inplace=True)

    # Remove exact duplicates
    df.drop_duplicates(inplace=True)

    # Drop defined columns that exist
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    # Drop sensitive columns
    df.drop(columns=[c for c in SENSITIVE_COLS if c in df.columns], inplace=True)

    # Drop rows where target is missing
    df = df[df[TARGET_COL].notna()].copy()

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features from ICD-9 diagnosis codes."""
    df = df.copy()
    for col in DIAG_COLS:
        new_col = col + "_category"
        if col in df.columns:
            df[new_col] = df[col].apply(map_icd9_to_category)
        else:
            df[new_col] = "Unknown"
    # Drop original diagnosis codes
    df.drop(columns=[c for c in DIAG_COLS if c in df.columns], inplace=True)
    return df


def build_feature_target(df: pd.DataFrame):
    """Split DataFrame into X features and y target."""
    y = encode_target(df[TARGET_COL])
    X = df.drop(columns=[TARGET_COL])
    return X, y


def get_feature_columns(X: pd.DataFrame):
    """Return categorical and numeric column lists present in X."""
    cat_cols = [c for c in LOW_CARD_CAT + ENGINEERED_CATS if c in X.columns]
    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    """Build a ColumnTransformer for numeric scaling + categorical encoding."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as SKPipeline

    numeric_pipeline = SKPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = SKPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols),
    ], remainder="drop")

    return preprocessor


def patient_aware_split(X: pd.DataFrame, y: pd.Series, patient_ids: pd.Series,
                        test_size: float = 0.20, random_state: int = 42):
    """
    Split data at the patient level to prevent leakage.
    Patients in the test set do not appear in the training set.
    """
    unique_patients = patient_ids.unique()
    rng = np.random.RandomState(random_state)
    rng.shuffle(unique_patients)
    n_test = int(len(unique_patients) * test_size)
    test_patients = set(unique_patients[:n_test])
    test_mask = patient_ids.isin(test_patients)
    X_train = X[~test_mask]
    X_test = X[test_mask]
    y_train = y[~test_mask]
    y_test = y[test_mask]
    return X_train, X_test, y_train, y_test


def run_full_preprocessing(dataset_dir: str = None):
    """
    End-to-end preprocessing. Returns:
        X_train_proc, X_test_proc, y_train, y_test,
        preprocessor, feature_names, class_weights
    """
    # 1. Load
    raw = load_raw_data(dataset_dir)
    # Save patient_nbr before dropping for grouping
    if "patient_nbr" in raw.columns:
        patient_ids = raw["patient_nbr"].copy()
    else:
        patient_ids = pd.Series(range(len(raw)), name="patient_nbr")

    # 2. Clean
    df = clean_data(raw)
    # Realign patient_ids to cleaned df index
    patient_ids = patient_ids.loc[df.index].reset_index(drop=True)
    df = df.reset_index(drop=True)

    # 3. Engineer features
    df = engineer_features(df)

    # 4. Build X, y
    X, y = build_feature_target(df)

    # 5. Split at patient level
    X_train, X_test, y_train, y_test = patient_aware_split(X, y, patient_ids)

    # 6. Build preprocessor and fit on train only
    num_cols, cat_cols = get_feature_columns(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train)

    X_train_proc = preprocessor.transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # 7. Feature names
    feature_names = num_cols + cat_cols

    # 8. Class weights for imbalance
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    class_weights = {0: 1.0, 1: n_neg / n_pos}

    print(f"[Preprocessing] Train size: {len(y_train)}, Test size: {len(y_test)}")
    print(f"[Preprocessing] Positive class (readmitted <30d): {n_pos} ({100*n_pos/len(y_train):.1f}%)")
    print(f"[Preprocessing] Feature count: {len(feature_names)}")

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, feature_names, class_weights


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, prep, feats, cw = run_full_preprocessing()
    print("Feature names:", feats)
    print("Class weights:", cw)
