"""
explainability.py
------------------
SHAP-based explainability layer built on top of the best trained model.

Provides:
  * `build_explainer()`      - constructs (and caches) a SHAP explainer
                                appropriate to the model type (tree vs. other).
  * `global_feature_importance()` - mean |SHAP value| ranking across the test
                                     set, used by the Analytics Dashboard.
  * `explain_instance()`     - per-student SHAP values + a plain-English
                                narrative of the top contributing factors,
                                used by the Prediction page.

Tree ensembles (RandomForest, XGBoost, LightGBM, CatBoost) get the fast
`shap.TreeExplainer`. Logistic Regression and MLP fall back to
`shap.KernelExplainer` / `shap.Explainer` with a small background sample
(since they are not tree-based, this is slower but still tractable given the
36-feature, small-N dataset).
"""

import numpy as np
import joblib
import shap

from config import (
    BEST_MODEL_PATH, FEATURE_NAMES_PATH, METADATA_PATH,
)

# Human-friendly descriptions for the raw UCI feature codes — used to turn
# SHAP output into sentences a school counselor can actually act on.
FEATURE_DESCRIPTIONS = {
    "Curricular units 1st sem (approved)": "number of 1st-semester course units passed",
    "Curricular units 2nd sem (approved)": "number of 2nd-semester course units passed",
    "Curricular units 1st sem (grade)": "average 1st-semester grade",
    "Curricular units 2nd sem (grade)": "average 2nd-semester grade",
    "Curricular units 1st sem (enrolled)": "number of 1st-semester units enrolled",
    "Curricular units 2nd sem (enrolled)": "number of 2nd-semester units enrolled",
    "Curricular units 1st sem (evaluations)": "number of 1st-semester evaluations taken",
    "Curricular units 2nd sem (evaluations)": "number of 2nd-semester evaluations taken",
    "Tuition fees up to date": "whether tuition fees are paid up to date",
    "Scholarship holder": "scholarship status",
    "Debtor": "outstanding debtor status",
    "Age at enrollment": "age at enrollment",
    "Admission grade": "admission grade",
    "Previous qualification (grade)": "grade of previous qualification",
    "Gender": "gender",
    "Displaced": "displaced-student status",
    "Unemployment rate": "regional unemployment rate at enrollment",
    "Inflation rate": "regional inflation rate at enrollment",
    "GDP": "regional GDP at enrollment",
    "Application mode": "application mode / entry route",
    "Application order": "preference order of this course choice",
    "Course": "enrolled course/programme",
    "Marital status": "marital status",
    "International": "international-student status",
    "Educational special needs": "special educational needs status",
}


class ExplainabilityEngine:
    """Wraps a fitted model + background data to produce SHAP explanations."""

    def __init__(self, model=None, feature_names=None, background=None):
        self.model = model or joblib.load(BEST_MODEL_PATH)
        with open(FEATURE_NAMES_PATH) as f:
            import json
            self.feature_names = feature_names or json.load(f)
        self.background = background
        self.explainer = None
        self._build()

    def _model_kind(self):
        name = type(self.model).__name__
        if name in ("RandomForestClassifier", "XGBClassifier", "LGBMClassifier", "CatBoostClassifier"):
            return "tree"
        return "other"

    def _build(self):
        kind = self._model_kind()
        if kind == "tree":
            # TreeExplainer works directly off the trained trees - fast & exact.
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # For LogisticRegression / MLP use a small background sample so
            # KernelExplainer stays fast. Background is supplied by caller
            # (e.g. a subsample of the scaled training data); fall back to
            # zeros if none was given (still functional, just less precise).
            bg = self.background
            if bg is None:
                bg = np.zeros((50, len(self.feature_names)))
            self.explainer = shap.Explainer(self.model.predict_proba, bg)

    def shap_values_for(self, X):
        """Return SHAP values shaped (n_samples, n_features, n_classes) uniformly."""
        raw = self.explainer(X) if not isinstance(self.explainer, shap.TreeExplainer) else self.explainer.shap_values(X)

        if isinstance(raw, list):
            # older API: list of (n_samples, n_features) per class
            values = np.stack(raw, axis=-1)
        elif hasattr(raw, "values"):
            values = raw.values
            if values.ndim == 2:
                values = values[..., np.newaxis]
        else:
            values = raw
            if values.ndim == 2:
                values = values[..., np.newaxis]
        return values

    def global_importance(self, X, class_names, top_n=15):
        """Mean |SHAP| per feature, averaged over classes, for dashboard bar chart."""
        values = self.shap_values_for(X)  # (n, n_features, n_classes)
        mean_abs = np.abs(values).mean(axis=(0, 2))  # (n_features,)
        order = np.argsort(mean_abs)[::-1][:top_n]
        return [
            {"feature": self.feature_names[i], "importance": float(mean_abs[i])}
            for i in order
        ]

    def explain_instance(self, x_row, predicted_class_idx, class_names, top_n=6):
        """
        x_row: 1D scaled feature vector for a single student.
        Returns top contributing features (with signed SHAP value) for the
        predicted class, plus a plain-English narrative.
        """
        X = x_row.reshape(1, -1)
        values = self.shap_values_for(X)  # (1, n_features, n_classes)
        class_values = values[0, :, predicted_class_idx]

        order = np.argsort(np.abs(class_values))[::-1][:top_n]
        contributions = []
        for i in order:
            fname = self.feature_names[i]
            contributions.append({
                "feature": fname,
                "description": FEATURE_DESCRIPTIONS.get(fname, fname),
                "shap_value": float(class_values[i]),
                "direction": "increases" if class_values[i] > 0 else "decreases",
                "raw_value": float(x_row[i]),
            })

        narrative = self._build_narrative(contributions, class_names[predicted_class_idx])
        return contributions, narrative

    @staticmethod
    def _build_narrative(contributions, predicted_label):
        pushes_up = [c for c in contributions if c["shap_value"] > 0]
        pushes_down = [c for c in contributions if c["shap_value"] < 0]

        lines = [f"The model predicts **{predicted_label}** primarily because of:"]
        if pushes_up:
            top_up = ", ".join(c["description"] for c in pushes_up[:3])
            lines.append(f"- Factors increasing this likelihood: {top_up}.")
        if pushes_down:
            top_down = ", ".join(c["description"] for c in pushes_down[:3])
            lines.append(f"- Factors decreasing this likelihood: {top_down}.")
        return "\n".join(lines)


if __name__ == "__main__":
    # Quick self-test once models/ artifacts exist.
    import json
    from preprocessing import full_preprocessing_pipeline

    bundle = full_preprocessing_pipeline(save_eda=False)
    engine = ExplainabilityEngine(background=bundle["X_train"][:50])

    sample_X = bundle["X_test"][:5]
    with open(METADATA_PATH) as f:
        meta = json.load(f)
    class_names = meta["class_names"]

    preds = engine.model.predict(sample_X)
    for i in range(5):
        contributions, narrative = engine.explain_instance(sample_X[i], preds[i], class_names)
        print(f"\nStudent {i} -> predicted {class_names[preds[i]]}")
        print(narrative)
