"""
config.py
---------
Central configuration for the Student Success Prediction System.
Keeping paths/constants in one place makes the project easy to move,
containerize, or deploy without hunting through every module.
"""

import os

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

RAW_DATA_PATH = os.path.join(DATA_DIR, "data.csv")

# ---------------------------------------------------------------------------
# Artifact file names (all written by src/train_models.py)
# ---------------------------------------------------------------------------
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.json")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
ALL_MODELS_COMPARISON_PATH = os.path.join(MODELS_DIR, "model_comparison.json")
SHAP_EXPLAINER_PATH = os.path.join(MODELS_DIR, "shap_explainer.pkl")
SHAP_BACKGROUND_PATH = os.path.join(MODELS_DIR, "shap_background.pkl")
EDA_SUMMARY_PATH = os.path.join(MODELS_DIR, "eda_summary.json")

# ---------------------------------------------------------------------------
# Modeling constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET_COLUMN = "Target"
TEST_SIZE = 0.20
VAL_SIZE = 0.15  # carved out of the remaining train split
N_SPLITS_CV = 5
OPTUNA_TRIALS = 15  # per model; raise for a more exhaustive search (constrained for compute/memory budget)

CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]

# Human-readable names for the raw UCI columns (semicolon-separated csv,
# already descriptive) - kept here in case renaming is desired later.
RAW_TARGET_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
