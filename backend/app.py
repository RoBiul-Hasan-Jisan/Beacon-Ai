"""
app.py — Student Success Prediction API (production JSON backend)
--------------------------------------------------------------------------
Pure JSON API consumed by the Next.js frontend. No server-rendered HTML.

Endpoints:
  GET  /api/health              liveness/readiness probe
  GET  /api/dashboard            KPI summary + model leaderboard + class dist
  GET  /api/analytics             full model comparison + SHAP global importance
  GET  /api/form-schema           field metadata for the dynamic prediction form
  POST /api/predict                run a prediction, returns full explainable result
  GET  /api/report/<id>.pdf       download a previously generated prediction as PDF

Run (dev):   FLASK_ENV=development python app.py
Run (prod):  gunicorn -c gunicorn.conf.py wsgi:app
"""

import os
import sys
import json
import uuid
import logging
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_file, abort
from flask_cors import CORS

# Make src/ importable
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_DIR)

from config import (  # noqa: E402
    BEST_MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_NAMES_PATH,
    METADATA_PATH, ALL_MODELS_COMPARISON_PATH, EDA_SUMMARY_PATH, CLASS_NAMES,
)
from explainability import ExplainabilityEngine, FEATURE_DESCRIPTIONS  # noqa: E402
from recommendations import generate_recommendations  # noqa: E402
from pdf_report import build_pdf_report  # noqa: E402


# ---------------------------------------------------------------------------
# App & logging setup
# ---------------------------------------------------------------------------
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("student_success_api")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "dev-secret-key-change-in-production"
)
# CORS: restrict to the configured frontend origin(s) in production.
FRONTEND_ORIGINS = os.environ.get("FRONTEND_ORIGIN", "https://beacon-ai-pi.vercel.app/").split(",")
CORS(app, resources={r"/api/*": {"origins": FRONTEND_ORIGINS}}, supports_credentials=False)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

MAX_CACHE_ENTRIES = int(os.environ.get("PREDICTION_CACHE_SIZE", "500"))

# ---------------------------------------------------------------------------
# Load artifacts once at process startup (shared across workers via preload)
# ---------------------------------------------------------------------------
try:
    model = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    with open(FEATURE_NAMES_PATH) as f:
        FEATURE_NAMES = json.load(f)
    with open(METADATA_PATH) as f:
        METADATA = json.load(f)
    with open(ALL_MODELS_COMPARISON_PATH) as f:
        MODEL_COMPARISON = json.load(f)

    EDA_SUMMARY = {}
    if os.path.exists(EDA_SUMMARY_PATH):
        with open(EDA_SUMMARY_PATH) as f:
            EDA_SUMMARY = json.load(f)

    _BACKGROUND = np.zeros((30, len(FEATURE_NAMES)))
    explainer_engine = ExplainabilityEngine(model=model, feature_names=FEATURE_NAMES, background=_BACKGROUND)

    # Precompute global SHAP importance once at startup (cheap for TreeExplainer,
    # avoids recomputation on every /api/analytics call).
    GLOBAL_IMPORTANCE = explainer_engine.global_importance(
        np.zeros((1, len(FEATURE_NAMES))), CLASS_NAMES, top_n=15
    )
    logger.info("Model artifacts loaded successfully. Best model: %s", METADATA["best_model_name"])
except Exception:
    logger.exception("Failed to load model artifacts at startup")
    raise

# In-memory cache of recent predictions (keyed by uuid) so the PDF route can
# regenerate a report without the client resubmitting the whole form.
# For multi-worker/production deployments, swap this for Redis or a DB table.
_PREDICTION_CACHE = {}


def _cache_put(key, value):
    if len(_PREDICTION_CACHE) > MAX_CACHE_ENTRIES:
        oldest = next(iter(_PREDICTION_CACHE))
        _PREDICTION_CACHE.pop(oldest, None)
    _PREDICTION_CACHE[key] = value


# ---------------------------------------------------------------------------
# Form field metadata — drives the dynamic prediction form on the frontend
# ---------------------------------------------------------------------------
FORM_FIELDS = [
    {"name": "Marital status", "type": "select", "options": [[1, "Single"], [2, "Married"], [3, "Widower"], [4, "Divorced"], [5, "Facto union"], [6, "Legally separated"]], "default": 1, "group": "Demographics"},
    {"name": "Application mode", "type": "number", "default": 1, "min": 1, "max": 57, "group": "Admissions", "help": "UCI application-mode code (1-57)"},
    {"name": "Application order", "type": "number", "default": 1, "min": 0, "max": 9, "group": "Admissions"},
    {"name": "Course", "type": "number", "default": 9500, "min": 1, "max": 9999, "group": "Admissions", "help": "UCI course code"},
    {"name": "Daytime/evening attendance\t", "type": "select", "options": [[1, "Daytime"], [0, "Evening"]], "default": 1, "group": "Admissions", "label": "Attendance"},
    {"name": "Previous qualification", "type": "number", "default": 1, "min": 1, "max": 43, "group": "Admissions"},
    {"name": "Previous qualification (grade)", "type": "number", "default": 130, "min": 0, "max": 200, "step": 0.1, "group": "Admissions"},
    {"name": "Nacionality", "type": "number", "default": 1, "min": 1, "max": 109, "group": "Demographics", "label": "Nationality"},
    {"name": "Mother's qualification", "type": "number", "default": 1, "min": 1, "max": 44, "group": "Family"},
    {"name": "Father's qualification", "type": "number", "default": 1, "min": 1, "max": 44, "group": "Family"},
    {"name": "Mother's occupation", "type": "number", "default": 5, "min": 0, "max": 194, "group": "Family"},
    {"name": "Father's occupation", "type": "number", "default": 5, "min": 0, "max": 195, "group": "Family"},
    {"name": "Admission grade", "type": "number", "default": 130, "min": 0, "max": 200, "step": 0.1, "group": "Admissions"},
    {"name": "Displaced", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 0, "group": "Demographics"},
    {"name": "Educational special needs", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 0, "group": "Demographics"},
    {"name": "Debtor", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 0, "group": "Financial"},
    {"name": "Tuition fees up to date", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 1, "group": "Financial"},
    {"name": "Gender", "type": "select", "options": [[1, "Male"], [0, "Female"]], "default": 1, "group": "Demographics"},
    {"name": "Scholarship holder", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 0, "group": "Financial"},
    {"name": "Age at enrollment", "type": "number", "default": 20, "min": 15, "max": 70, "group": "Demographics"},
    {"name": "International", "type": "select", "options": [[1, "Yes"], [0, "No"]], "default": 0, "group": "Demographics"},
    {"name": "Curricular units 1st sem (credited)", "type": "number", "default": 0, "min": 0, "max": 30, "group": "1st Semester"},
    {"name": "Curricular units 1st sem (enrolled)", "type": "number", "default": 6, "min": 0, "max": 30, "group": "1st Semester"},
    {"name": "Curricular units 1st sem (evaluations)", "type": "number", "default": 8, "min": 0, "max": 40, "group": "1st Semester"},
    {"name": "Curricular units 1st sem (approved)", "type": "number", "default": 5, "min": 0, "max": 30, "group": "1st Semester"},
    {"name": "Curricular units 1st sem (grade)", "type": "number", "default": 12, "min": 0, "max": 20, "step": 0.01, "group": "1st Semester"},
    {"name": "Curricular units 1st sem (without evaluations)", "type": "number", "default": 0, "min": 0, "max": 20, "group": "1st Semester"},
    {"name": "Curricular units 2nd sem (credited)", "type": "number", "default": 0, "min": 0, "max": 30, "group": "2nd Semester"},
    {"name": "Curricular units 2nd sem (enrolled)", "type": "number", "default": 6, "min": 0, "max": 30, "group": "2nd Semester"},
    {"name": "Curricular units 2nd sem (evaluations)", "type": "number", "default": 8, "min": 0, "max": 40, "group": "2nd Semester"},
    {"name": "Curricular units 2nd sem (approved)", "type": "number", "default": 5, "min": 0, "max": 30, "group": "2nd Semester"},
    {"name": "Curricular units 2nd sem (grade)", "type": "number", "default": 12, "min": 0, "max": 20, "step": 0.01, "group": "2nd Semester"},
    {"name": "Curricular units 2nd sem (without evaluations)", "type": "number", "default": 0, "min": 0, "max": 20, "group": "2nd Semester"},
    {"name": "Unemployment rate", "type": "number", "default": 11.1, "min": 0, "max": 30, "step": 0.1, "group": "Macroeconomic"},
    {"name": "Inflation rate", "type": "number", "default": 1.4, "min": -5, "max": 10, "step": 0.1, "group": "Macroeconomic"},
    {"name": "GDP", "type": "number", "default": 1.0, "min": -10, "max": 10, "step": 0.01, "group": "Macroeconomic"},
]
FIELD_GROUPS = ["Demographics", "Admissions", "Family", "Financial", "1st Semester", "2nd Semester", "Macroeconomic"]


# ---------------------------------------------------------------------------
# Core prediction logic (shared by /api/predict)
# ---------------------------------------------------------------------------
def risk_score_from_proba(proba, class_names=CLASS_NAMES):
    p_dropout = proba[class_names.index("Dropout")]
    p_enrolled = proba[class_names.index("Enrolled")]
    p_graduate = proba[class_names.index("Graduate")]
    score = 100 * (p_dropout * 1.0 + p_enrolled * 0.4 + p_graduate * 0.0)
    return float(np.clip(score, 0, 100))


def risk_band(score):
    if score >= 70:
        return "High Risk", "danger"
    if score >= 40:
        return "Moderate Risk", "warning"
    return "Low Risk", "success"


def run_prediction(raw_form: dict):
    x_raw = np.array([[float(raw_form[f]) for f in FEATURE_NAMES]])
    x_scaled = scaler.transform(x_raw)[0]

    proba = model.predict_proba(x_scaled.reshape(1, -1))[0]
    pred_idx = int(np.argmax(proba))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(proba[pred_idx]) * 100

    score = risk_score_from_proba(proba)
    band_label, band_class = risk_band(score)

    contributions, narrative = explainer_engine.explain_instance(x_scaled, pred_idx, CLASS_NAMES)
    recs = generate_recommendations(raw_form, pred_label, score)

    return {
        "id": str(uuid.uuid4())[:8],
        "prediction": pred_label,
        "confidence": round(confidence, 1),
        "probabilities": {CLASS_NAMES[i]: round(float(proba[i]) * 100, 1) for i in range(len(CLASS_NAMES))},
        "risk_score": round(score, 1),
        "risk_band": band_label,
        "risk_band_class": band_class,
        "contributions": contributions,
        "narrative": narrative,
        "recommendations": [r.__dict__ for r in recs],
        "raw_form": raw_form,
        "model_name": METADATA["best_model_name"],
    }


# ---------------------------------------------------------------------------
# Error handlers — always return JSON, never HTML error pages
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "not_found", "message": str(e)}), 404


@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": "bad_request", "message": str(e)}), 400


@app.errorhandler(500)
def server_error(e):
    logger.exception("Internal server error")
    return jsonify({"error": "internal_server_error", "message": "An unexpected error occurred."}), 500


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": METADATA["best_model_name"],
        "n_features": len(FEATURE_NAMES),
    })


@app.route("/api/dashboard")
def dashboard():
    best_metrics = MODEL_COMPARISON[METADATA["best_model_name"]]
    return jsonify({
        "metadata": METADATA,
        "best_metrics": best_metrics,
        "target_distribution": EDA_SUMMARY.get("target_distribution", {}),
        "model_comparison": MODEL_COMPARISON,
        "class_names": CLASS_NAMES,
    })


@app.route("/api/analytics")
def analytics():
    return jsonify({
        "metadata": METADATA,
        "model_comparison": MODEL_COMPARISON,
        "global_importance": GLOBAL_IMPORTANCE,
        "class_names": CLASS_NAMES,
        "eda_summary": EDA_SUMMARY,
    })


@app.route("/api/form-schema")
def form_schema():
    return jsonify({
        "fields": FORM_FIELDS,
        "groups": FIELD_GROUPS,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        abort(400, description="Request body must be JSON with feature values.")

    missing = [f for f in FEATURE_NAMES if f not in data]
    raw_form = {}
    field_defaults = {f["name"]: f["default"] for f in FORM_FIELDS}
    for f in FEATURE_NAMES:
        try:
            raw_form[f] = float(data.get(f, field_defaults.get(f, 0)))
        except (TypeError, ValueError):
            abort(400, description=f"Invalid numeric value for field '{f}'.")

    result = run_prediction(raw_form)
    _cache_put(result["id"], result)

    response = dict(result)
    if missing:
        response["warnings"] = [f"Missing fields defaulted: {', '.join(missing)}"]
    return jsonify(response)


@app.route("/api/report/<pred_id>.pdf")
def report(pred_id):
    result = _PREDICTION_CACHE.get(pred_id)
    if result is None:
        abort(404, description="That report has expired or does not exist. Please run the prediction again.")

    pdf_path = os.path.join(REPORTS_DIR, f"student_report_{pred_id}.pdf")
    if not os.path.exists(pdf_path):
        build_pdf_report(result, pdf_path, feature_descriptions=FEATURE_DESCRIPTIONS)
    return send_file(pdf_path, as_attachment=True, download_name=f"student_success_report_{pred_id}.pdf")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV") == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
