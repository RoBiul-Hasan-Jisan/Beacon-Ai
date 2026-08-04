"""
preprocessing.py
-----------------
Loading, cleaning, encoding and scaling logic for the UCI "Predict Students'
Dropout and Academic Success" dataset.

The dataset ships as a semicolon-separated CSV with 36 numerically-coded
features (categoricals are already integer-coded by the UCI source) plus a
string target column ("Dropout" / "Enrolled" / "Graduate").

Design choices:
  * Categorical columns (nominal codes such as Course, Nationality, parents'
    occupation/qualification, Application mode) are label-encoded but also
    flagged so the model / SHAP layer can treat them appropriately.
  * Continuous columns are standard-scaled (zero mean, unit variance) which
    benefits Logistic Regression and the MLP; tree models are insensitive to
    scaling but we scale everything consistently so one `scaler.pkl` serves
    every model in the comparison.
  * Class imbalance (Graduate ~50%, Dropout ~32%, Enrolled ~18%) is handled
    with SMOTE oversampling applied ONLY to the training fold, never to
    validation/test, to avoid leakage.
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

from config import (
    RAW_DATA_PATH, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE, VAL_SIZE,
    EDA_SUMMARY_PATH,
)

# Columns that are genuinely nominal/categorical codes (not ordinal/numeric
# in a meaningful sense). These get called out in metadata for SHAP/UI use,
# even though they're already integer-coded in the raw file.
NOMINAL_COLUMNS = [
    "Marital status", "Application mode", "Course", "Daytime/evening attendance\t",
    "Previous qualification", "Nacionality", "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
    "Displaced", "Educational special needs", "Debtor", "Tuition fees up to date",
    "Gender", "Scholarship holder", "International",
]

BINARY_COLUMNS = [
    "Daytime/evening attendance\t", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the semicolon-separated UCI CSV, handling the BOM in the header."""
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def run_eda(df: pd.DataFrame) -> dict:
    """Compute a compact EDA summary (used by the analytics dashboard)."""
    summary = {
        "n_samples": int(len(df)),
        "n_features": int(df.shape[1] - 1),
        "target_distribution": df[TARGET_COLUMN].value_counts().to_dict(),
        "missing_values_total": int(df.isnull().sum().sum()),
        "numeric_describe": json.loads(df.describe().to_json()),
        "correlations_with_target_placeholder": True,
    }
    return summary


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop exact duplicates, handle any stray missing values."""
    df = df.drop_duplicates().reset_index(drop=True)
    # The UCI release has no missing values, but guard against upstream drift.
    if df.isnull().sum().sum() > 0:
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df


def encode_target(df: pd.DataFrame):
    """Label-encode the target string column -> {0,1,2}."""
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COLUMN])
    # Force a stable, human-friendly ordering: Dropout=0, Enrolled=1, Graduate=2
    # LabelEncoder sorts alphabetically which already gives this exact order,
    # but we assert it explicitly so downstream code can rely on it.
    assert list(le.classes_) == ["Dropout", "Enrolled", "Graduate"], le.classes_
    return y, le


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN])
    return X


def build_train_val_test_split(X: pd.DataFrame, y: np.ndarray):
    """Stratified 65/15/20 train/val/test split."""
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    val_ratio_of_remaining = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_ratio_of_remaining,
        random_state=RANDOM_STATE, stratify=y_train_full
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale_features(X_train, X_val, X_test):
    """Fit a StandardScaler on train only, apply to val/test."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def balance_classes(X_train_scaled, y_train, random_state=RANDOM_STATE):
    """Apply SMOTE to the training fold only."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    return X_res, y_res


def full_preprocessing_pipeline(path: str = RAW_DATA_PATH, save_eda: bool = True):
    """
    End-to-end preprocessing used by both training and (indirectly) inference.
    Returns a dict bundling every artifact the training script needs.
    """
    df = load_raw_data(path)
    df = clean_data(df)

    if save_eda:
        summary = run_eda(df)
        with open(EDA_SUMMARY_PATH, "w") as f:
            json.dump(summary, f, indent=2, default=str)

    y, label_encoder = encode_target(df)
    X = split_features_target(df)
    feature_names = list(X.columns)

    X_train, X_val, X_test, y_train, y_val, y_test = build_train_val_test_split(X, y)

    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_val, X_test
    )

    X_train_bal, y_train_bal = balance_classes(X_train_scaled, y_train)

    return {
        "df": df,
        "feature_names": feature_names,
        "label_encoder": label_encoder,
        "scaler": scaler,
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_bal": X_train_bal,
        "y_train_bal": y_train_bal,
        "X_train_raw": X_train,
        "X_val_raw": X_val,
        "X_test_raw": X_test,
    }


if __name__ == "__main__":
    bundle = full_preprocessing_pipeline()
    print("Loaded:", bundle["df"].shape)
    print("Features:", len(bundle["feature_names"]))
    print("Train (balanced):", bundle["X_train_bal"].shape)
    print("Val:", bundle["X_val"].shape)
    print("Test:", bundle["X_test"].shape)
    print("Class balance after SMOTE:", np.bincount(bundle["y_train_bal"]))
