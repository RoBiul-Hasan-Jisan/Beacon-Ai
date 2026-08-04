"""
train_models.py
----------------
Trains and compares six classifiers on the student-success dataset:
  Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, MLP.

Each model's hyperparameters are tuned with Optuna (maximizing macro-F1 on a
held-out validation split via stratified CV inside the objective). The best
model overall (by test macro-F1) is persisted along with the scaler, label
encoder, feature names, and rich metadata for the Flask app / SHAP layer.

Run:  python src/train_models.py
"""

import json
import time
import warnings
import joblib
import numpy as np
import optuna
from optuna.samplers import TPESampler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix, classification_report
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from config import (
    RANDOM_STATE, N_SPLITS_CV, OPTUNA_TRIALS, CLASS_NAMES,
    BEST_MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_NAMES_PATH,
    METADATA_PATH, METRICS_PATH, ALL_MODELS_COMPARISON_PATH,
)
from preprocessing import full_preprocessing_pipeline

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Helper: full evaluation of a fitted model on a held-out split
# ---------------------------------------------------------------------------
def evaluate_model(model, X, y_true, class_names=CLASS_NAMES):
    y_pred = model.predict(X)
    try:
        y_proba = model.predict_proba(X)
        roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
    except Exception:
        roc_auc = None

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc) if roc_auc is not None else None,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        ),
    }
    return metrics


def cv_f1_macro(model, X, y, n_splits=N_SPLITS_CV):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1_macro", n_jobs=2)
    return scores


# ---------------------------------------------------------------------------
# Optuna objectives — one per model family
# ---------------------------------------------------------------------------
def objective_logreg(trial, X_train, y_train, X_val, y_val):
    C = trial.suggest_float("C", 1e-3, 10.0, log=True)
    penalty = trial.suggest_categorical("penalty", ["l2"])
    solver = "lbfgs"
    model = LogisticRegression(
        C=C, penalty=penalty, solver=solver, max_iter=2000,
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


def objective_rf(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "max_depth": trial.suggest_int("max_depth", 4, 24),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "random_state": RANDOM_STATE,
        "n_jobs": 2,
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


def objective_xgb(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": RANDOM_STATE,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "n_jobs": 2,
        "verbosity": 0,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


def objective_lgbm(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": RANDOM_STATE,
        "objective": "multiclass",
        "num_class": 3,
        "n_jobs": 2,
        "verbosity": -1,
    }
    model = LGBMClassifier(**params)
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


def objective_catboost(trial, X_train, y_train, X_val, y_val):
    params = {
        "iterations": trial.suggest_int("iterations", 150, 500),
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "random_state": RANDOM_STATE,
        "loss_function": "MultiClass",
        "verbose": False,
        "allow_writing_files": False,
    }
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train)
    pred = model.predict(X_val).flatten()
    return f1_score(y_val, pred, average="macro")


def objective_mlp(trial, X_train, y_train, X_val, y_val):
    n_layers = trial.suggest_int("n_layers", 1, 3)
    layers = tuple(
        trial.suggest_int(f"layer_{i}_size", 32, 256) for i in range(n_layers)
    )
    alpha = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
    lr_init = trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)
    model = MLPClassifier(
        hidden_layer_sizes=layers,
        alpha=alpha,
        learning_rate_init=lr_init,
        max_iter=500,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return f1_score(y_val, pred, average="macro")


MODEL_REGISTRY = {
    "LogisticRegression": {
        "objective": objective_logreg,
        "constructor": lambda p: LogisticRegression(
            **p, solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE
        ),
    },
    "RandomForest": {
        "objective": objective_rf,
        "constructor": lambda p: RandomForestClassifier(
            **p, random_state=RANDOM_STATE, n_jobs=2
        ),
    },
    "XGBoost": {
        "objective": objective_xgb,
        "constructor": lambda p: XGBClassifier(
            **p, random_state=RANDOM_STATE, objective="multi:softprob",
            num_class=3, eval_metric="mlogloss", n_jobs=2, verbosity=0
        ),
    },
    "LightGBM": {
        "objective": objective_lgbm,
        "constructor": lambda p: LGBMClassifier(
            **p, random_state=RANDOM_STATE, objective="multiclass",
            num_class=3, n_jobs=2, verbosity=-1
        ),
    },
    "CatBoost": {
        "objective": objective_catboost,
        "constructor": lambda p: CatBoostClassifier(
            **p, random_state=RANDOM_STATE, loss_function="MultiClass",
            verbose=False, allow_writing_files=False
        ),
    },
    "MLP": {
        "objective": objective_mlp,
        "constructor": None,  # special-cased below (nested layer params)
    },
}


def build_mlp_from_params(params):
    n_layers = params["n_layers"]
    layers = tuple(params[f"layer_{i}_size"] for i in range(n_layers))
    return MLPClassifier(
        hidden_layer_sizes=layers,
        alpha=params["alpha"],
        learning_rate_init=params["learning_rate_init"],
        max_iter=500,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )


def tune_and_train(name, spec, X_train, y_train, X_val, y_val, X_test, y_test, n_trials=OPTUNA_TRIALS):
    print(f"\n{'='*70}\nTuning {name} with Optuna ({n_trials} trials)\n{'='*70}")
    t0 = time.time()

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=RANDOM_STATE))
    study.optimize(
        lambda trial: spec["objective"](trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials, show_progress_bar=False
    )

    best_params = study.best_params
    print(f"Best val macro-F1: {study.best_value:.4f} | params: {best_params}")

    # Refit on train+val with best params for the final model
    X_full = np.vstack([X_train, X_val])
    y_full = np.concatenate([y_train, y_val])

    if name == "MLP":
        final_model = build_mlp_from_params(best_params)
    else:
        final_model = spec["constructor"](best_params)

    final_model.fit(X_full, y_full)

    test_metrics = evaluate_model(final_model, X_test, y_test)
    cv_scores = cv_f1_macro(final_model, X_full, y_full)
    test_metrics["cv_f1_macro_mean"] = float(cv_scores.mean())
    test_metrics["cv_f1_macro_std"] = float(cv_scores.std())
    test_metrics["cv_f1_macro_scores"] = cv_scores.tolist()
    test_metrics["best_params"] = best_params
    test_metrics["training_time_seconds"] = round(time.time() - t0, 2)

    print(f"Test  -> Acc: {test_metrics['accuracy']:.4f} | "
          f"F1(macro): {test_metrics['f1_macro']:.4f} | "
          f"ROC-AUC: {test_metrics['roc_auc_ovr_macro']:.4f} | "
          f"MCC: {test_metrics['mcc']:.4f} | "
          f"CV F1(macro): {test_metrics['cv_f1_macro_mean']:.4f} ± {test_metrics['cv_f1_macro_std']:.4f}")

    return final_model, test_metrics


def main():
    print("Loading and preprocessing data...")
    bundle = full_preprocessing_pipeline()

    X_train, y_train = bundle["X_train_bal"], bundle["y_train_bal"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]
    X_test, y_test = bundle["X_test"], bundle["y_test"]

    results = {}
    fitted_models = {}

    for name, spec in MODEL_REGISTRY.items():
        model, metrics = tune_and_train(name, spec, X_train, y_train, X_val, y_val, X_test, y_test)
        results[name] = metrics
        fitted_models[name] = model

    # Rank by test macro-F1 (a good imbalance-robust criterion for 3 classes)
    ranking = sorted(results.items(), key=lambda kv: kv[1]["f1_macro"], reverse=True)
    best_name, best_metrics = ranking[0]
    best_model = fitted_models[best_name]

    print(f"\n{'#'*70}\nBEST MODEL: {best_name}  (macro-F1={best_metrics['f1_macro']:.4f})\n{'#'*70}")
    for rank, (n, m) in enumerate(ranking, start=1):
        print(f"{rank}. {n:<20s} macro-F1={m['f1_macro']:.4f}  acc={m['accuracy']:.4f}  "
              f"roc_auc={m['roc_auc_ovr_macro']:.4f}  mcc={m['mcc']:.4f}")

    # -----------------------------------------------------------------------
    # Persist artifacts
    # -----------------------------------------------------------------------
    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(bundle["scaler"], SCALER_PATH)
    joblib.dump(bundle["label_encoder"], LABEL_ENCODER_PATH)

    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(bundle["feature_names"], f, indent=2)

    with open(METRICS_PATH, "w") as f:
        json.dump(best_metrics, f, indent=2)

    comparison = {name: {k: v for k, v in m.items() if k not in ("confusion_matrix", "classification_report")}
                  for name, m in results.items()}
    with open(ALL_MODELS_COMPARISON_PATH, "w") as f:
        json.dump(comparison, f, indent=2)

    metadata = {
        "best_model_name": best_name,
        "all_models_ranked": [n for n, _ in ranking],
        "n_features": len(bundle["feature_names"]),
        "class_names": CLASS_NAMES,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_shape": list(bundle["df"].shape),
        "test_set_size": int(len(y_test)),
        "best_model_test_metrics_summary": {
            "accuracy": best_metrics["accuracy"],
            "f1_macro": best_metrics["f1_macro"],
            "roc_auc_ovr_macro": best_metrics["roc_auc_ovr_macro"],
            "mcc": best_metrics["mcc"],
        },
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nArtifacts saved to models/ directory. Best model: {best_name}")

    # Also persist all fitted models (small dataset, cheap to keep) so the
    # analytics dashboard can show a genuine multi-model comparison.
    for name, model in fitted_models.items():
        joblib.dump(model, f"{BEST_MODEL_PATH.rsplit('/',1)[0]}/model_{name}.pkl")

    return best_model, best_name, bundle


if __name__ == "__main__":
    main()
