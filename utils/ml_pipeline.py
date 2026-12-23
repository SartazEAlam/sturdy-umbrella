"""
Machine Learning Training & Evaluation Pipeline
================================================
Trains, cross-validates, compares, stress-tests, and persists classification
and regression models on `data/BTech_Student_Performance_Dataset.xlsx`.

Features:
- Excludes `student_id`, `student_name`, and `performance_score` from model
  inputs to avoid ID overfitting and target leakage.
- Wraps StandardScaler inside sklearn Pipelines for leak-free CV.
- Evaluates hold-out 80/20 stratified test metrics AND 5-fold Stratified CV.
- Runs a Gaussian Noise Sensitivity Stress Test (sigma = 0..10 pts) to show
  how models behave under realistic grading/exam variance.
- Exports human-readable Decision Tree rules via `export_text`.
- Guards Streamlit caching behind `st.runtime.exists()` for clean CLI logs.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from utils.data_processing import (
    BASE_DIR,
    DEFAULT_DATA_PATH,
    _has_streamlit_runtime,
    get_dataset_fingerprint,
    load_data,
    score_to_category,
)
from utils.theme import CATEGORY_ORDER, FEATURE_COLS, FEATURE_LABELS


MODELS_DIR = os.path.join(BASE_DIR, "models")
BUNDLE_PATH = os.path.join(MODELS_DIR, "trained_bundle.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")

NOISE_LEVELS = [0, 2, 4, 6, 8, 10]

MODEL_DESCRIPTIONS = {
    "Logistic Regression": {
        "icon": "📈",
        "description": (
            "Linear multi-class classifier with L2 regularization and standardized "
            "features. Highly interpretable and ideal when tier boundaries are linear."
        ),
    },
    "Decision Tree": {
        "icon": "🌳",
        "description": (
            "Interpretable rule-based tree (max depth 5) that partitions students "
            "using axis-aligned thresholds. Easy to explain but sensitive to small shifts."
        ),
    },
    "Random Forest": {
        "icon": "🌲",
        "description": (
            "Bagged ensemble of 200 decision trees that averages diverse splits "
            "to reduce variance and capture non-linear feature interactions."
        ),
    },
    "SVM (RBF)": {
        "icon": "🧭",
        "description": (
            "Support Vector Machine with an RBF kernel and probability calibration "
            "(CalibratedClassifierCV). Maximizes separation margins between tiers."
        ),
    },
}

_SIMPLICITY_PRIORITY = {
    "Logistic Regression": 4,
    "Random Forest": 3,
    "SVM (RBF)": 2,
    "Decision Tree": 1,
}

_cached_bundle_fn: Dict[str, object] = {}


def _build_classifiers() -> Dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), ensemble=False, cv=5)),
        ]),
    }


def _build_regressors() -> Dict[str, Pipeline]:
    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "Random Forest Regressor": Pipeline([
            ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]),
    }


def _extract_feature_importance(
    model_name: str,
    pipe: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"method": "unknown", "scores": {}, "class_coefficients": None}
    if model_name == "Logistic Regression":
        clf = pipe.named_steps["clf"]
        abs_mean = np.mean(np.abs(clf.coef_), axis=0)
        total = float(abs_mean.sum()) or 1.0
        result["method"] = "Normalized |Std. Coefficient|"
        result["scores"] = {col: round(float(val / total), 4) for col, val in zip(FEATURE_COLS, abs_mean)}
        result["class_coefficients"] = {
            cls: {col: round(float(coef), 4) for col, coef in zip(FEATURE_COLS, row)}
            for cls, row in zip(clf.classes_, clf.coef_)
        }
    elif model_name in ("Decision Tree", "Random Forest"):
        importances = pipe.named_steps["clf"].feature_importances_
        result["method"] = "Gini Importance"
        result["scores"] = {col: round(float(val), 4) for col, val in zip(FEATURE_COLS, importances)}
    else:
        perm = permutation_importance(
            pipe, X_eval, y_eval, n_repeats=15, random_state=42, scoring="f1_weighted"
        )
        raw = np.maximum(0.0, perm.importances_mean)
        total = float(raw.sum()) or 1.0
        result["method"] = "Permutation Importance (Test)"
        result["scores"] = {col: round(float(val / total), 4) for col, val in zip(FEATURE_COLS, raw)}
    return result


def _run_noise_stress_test(
    X: pd.DataFrame,
    y_score: pd.Series,
    noise_levels: List[int] = NOISE_LEVELS,
) -> Dict[str, Any]:
    """
    Evaluate 5-fold Stratified CV Weighted F1 & Accuracy for all 4 classifiers
    when realistic zero-mean Gaussian score noise N(0, sigma^2) is added before
    assigning tier labels — modeling unmeasured real-world exam variance.
    """
    rng = np.random.default_rng(42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: Dict[str, List[Dict[str, float]]] = {name: [] for name in MODEL_DESCRIPTIONS}

    for sigma in noise_levels:
        if sigma == 0:
            noisy_scores = y_score.values
        else:
            noisy_scores = np.clip(y_score.values + rng.normal(0.0, float(sigma), size=len(y_score)), 0.0, 100.0)
        y_noisy = pd.Series([score_to_category(float(s)) for s in noisy_scores], index=y_score.index)

        # Ensure minimum 5 samples per class so 5-fold StratifiedKFold stays valid
        min_cls = int(y_noisy.value_counts().min())
        if len(y_noisy.unique()) < 3 or min_cls < 5:
            continue

        for name, pipe in _build_classifiers().items():
            cv_res = cross_validate(
                pipe, X, y_noisy, cv=skf, scoring=["accuracy", "f1_weighted"]
            )
            results[name].append({
                "sigma": int(sigma),
                "cv_f1_mean": round(float(cv_res["test_f1_weighted"].mean()), 4),
                "cv_f1_std": round(float(cv_res["test_f1_weighted"].std()), 4),
                "cv_acc_mean": round(float(cv_res["test_accuracy"].mean()), 4),
            })

    return {
        "sigmas": [int(s) for s in noise_levels],
        "models": results,
    }


def train_and_evaluate(
    filepath: str = DEFAULT_DATA_PATH,
    save_artifacts: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = load_data(filepath)
    if df is None or df.empty:
        raise ValueError(f"Could not load a valid dataset from {filepath}")

    fingerprint = get_dataset_fingerprint(filepath)
    X = df[FEATURE_COLS].copy()
    y_cls = df["performance_category"].copy()
    y_reg = df["performance_score"].copy()

    idx_train, idx_test = train_test_split(
        df.index, test_size=0.20, stratify=y_cls, random_state=42
    )
    X_train, X_test = X.loc[idx_train], X.loc[idx_test]
    y_cls_train, y_cls_test = y_cls.loc[idx_train], y_cls.loc[idx_test]
    y_reg_train, y_reg_test = y_reg.loc[idx_train], y_reg.loc[idx_test]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    classifiers = _build_classifiers()
    trained_classifiers: Dict[str, Pipeline] = {}
    classifier_metrics: Dict[str, Dict[str, Any]] = {}
    feature_importances: Dict[str, Dict[str, Any]] = {}

    for name, pipe in classifiers.items():
        cv_res = cross_validate(
            pipe,
            X,
            y_cls,
            cv=skf,
            scoring=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
            return_train_score=False,
        )

        pipe.fit(X_train, y_cls_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)
        cls_order = list(pipe.classes_)

        acc = float(accuracy_score(y_cls_test, y_pred))
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_cls_test, y_pred, average="weighted", zero_division=0
        )
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_cls_test, y_pred, average="macro", zero_division=0
        )

        try:
            roc_auc = float(roc_auc_score(y_cls_test, y_proba, multi_class="ovr", average="macro", labels=cls_order))
        except Exception:
            roc_auc = 0.0

        cm = confusion_matrix(y_cls_test, y_pred, labels=CATEGORY_ORDER).tolist()
        report = classification_report(
            y_cls_test, y_pred, labels=CATEGORY_ORDER, output_dict=True, zero_division=0
        )

        misclassified = []
        for row_idx, actual, pred in zip(idx_test, y_cls_test, y_pred):
            if actual != pred:
                rec = df.loc[row_idx]
                misclassified.append({
                    "student_id": str(rec["student_id"]),
                    "performance_score": float(rec["performance_score"]),
                    "actual": str(actual),
                    "predicted": str(pred),
                })

        classifier_metrics[name] = {
            "test_accuracy": round(acc, 4),
            "test_precision_weighted": round(float(prec_w), 4),
            "test_recall_weighted": round(float(rec_w), 4),
            "test_f1_weighted": round(float(f1_w), 4),
            "test_precision_macro": round(float(prec_m), 4),
            "test_recall_macro": round(float(rec_m), 4),
            "test_f1_macro": round(float(f1_m), 4),
            "test_roc_auc_macro": round(roc_auc, 4),
            "cv_accuracy_mean": round(float(cv_res["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(cv_res["test_accuracy"].std()), 4),
            "cv_precision_mean": round(float(cv_res["test_precision_weighted"].mean()), 4),
            "cv_recall_mean": round(float(cv_res["test_recall_weighted"].mean()), 4),
            "cv_f1_mean": round(float(cv_res["test_f1_weighted"].mean()), 4),
            "cv_f1_std": round(float(cv_res["test_f1_weighted"].std()), 4),
            "cv_accuracy_folds": [round(float(v), 4) for v in cv_res["test_accuracy"]],
            "cv_f1_folds": [round(float(v), 4) for v in cv_res["test_f1_weighted"]],
            "confusion_matrix": cm,
            "per_class_report": {
                cls: {
                    "precision": round(float(report[cls]["precision"]), 4),
                    "recall": round(float(report[cls]["recall"]), 4),
                    "f1-score": round(float(report[cls]["f1-score"]), 4),
                    "support": int(report[cls]["support"]),
                }
                for cls in CATEGORY_ORDER
            },
            "misclassified_test": misclassified,
        }

        feature_importances[name] = _extract_feature_importance(name, pipe, X_test, y_cls_test)

        # Fit final serving pipeline on all 145 records
        serving_pipe = _build_classifiers()[name]
        serving_pipe.fit(X, y_cls)
        trained_classifiers[name] = serving_pipe

    best_classifier = max(
        classifier_metrics.keys(),
        key=lambda n: (
            classifier_metrics[n]["cv_f1_mean"],
            classifier_metrics[n]["cv_accuracy_mean"],
            classifier_metrics[n]["test_f1_weighted"],
            classifier_metrics[n]["test_accuracy"],
            _SIMPLICITY_PRIORITY.get(n, 0),
        ),
    )

    # Human-readable Decision Tree rules (from the serving tree)
    dt_clf = trained_classifiers["Decision Tree"].named_steps["clf"]
    decision_tree_rules = export_text(
        dt_clf,
        feature_names=[FEATURE_LABELS[f] for f in FEATURE_COLS],
        decimals=1,
        show_weights=True,
    )

    # Companion noise stress test (answers "Why is accuracy 100%?")
    noise_stress_test = _run_noise_stress_test(X, y_reg)

    # Companion regressors
    regressors = _build_regressors()
    trained_regressors: Dict[str, Pipeline] = {}
    regressor_metrics: Dict[str, Dict[str, Any]] = {}

    for name, pipe in regressors.items():
        cv_reg = cross_validate(pipe, X, y_reg, cv=kf, scoring=["r2", "neg_mean_absolute_error"])
        pipe.fit(X_train, y_reg_train)
        pred_score = pipe.predict(X_test)
        entry: Dict[str, Any] = {
            "test_r2": round(float(r2_score(y_reg_test, pred_score)), 5),
            "test_mae": round(float(mean_absolute_error(y_reg_test, pred_score)), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_reg_test, pred_score))), 4),
            "cv_r2_mean": round(float(cv_reg["test_r2"].mean()), 5),
            "cv_r2_std": round(float(cv_reg["test_r2"].std()), 5),
            "cv_mae_mean": round(float(-cv_reg["test_neg_mean_absolute_error"].mean()), 4),
            "test_actual": [round(float(v), 1) for v in y_reg_test],
            "test_predicted": [round(float(v), 1) for v in pred_score],
            "test_student_ids": [str(df.loc[i, "student_id"]) for i in idx_test],
        }
        if name == "Ridge Regression":
            scaler = pipe.named_steps["scaler"]
            reg = pipe.named_steps["reg"]
            unscaled_coef = reg.coef_ / scaler.scale_
            unscaled_intercept = float(reg.intercept_ - np.sum(reg.coef_ * scaler.mean_ / scaler.scale_))
            entry["learned_weights"] = {col: round(float(w), 4) for col, w in zip(FEATURE_COLS, unscaled_coef)}
            entry["learned_intercept"] = round(unscaled_intercept, 4)

        regressor_metrics[name] = entry

        serving_reg = _build_regressors()[name]
        serving_reg.fit(X, y_reg)
        trained_regressors[name] = serving_reg

    best_regressor = max(
        regressor_metrics.keys(),
        key=lambda n: (regressor_metrics[n]["cv_r2_mean"], -regressor_metrics[n]["cv_mae_mean"]),
    )

    low_max = float(df.loc[df["performance_category"] == "Low", "performance_score"].max())
    med_min = float(df.loc[df["performance_category"] == "Medium", "performance_score"].min())
    med_max = float(df.loc[df["performance_category"] == "Medium", "performance_score"].max())
    high_min = float(df.loc[df["performance_category"] == "High", "performance_score"].min())

    cohort_stats = {
        col: {
            "mean": round(float(df[col].mean()), 2),
            "std": round(float(df[col].std()), 2),
            "min": round(float(df[col].min()), 1),
            "max": round(float(df[col].max()), 1),
        }
        for col in FEATURE_COLS + ["performance_score"]
    }

    metrics_report: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_file": os.path.basename(filepath),
        "dataset_fingerprint": fingerprint,
        "n_samples": int(len(df)),
        "n_train": int(len(idx_train)),
        "n_test": int(len(idx_test)),
        "cv_folds": 5,
        "random_state": 42,
        "features": FEATURE_COLS,
        "excluded_columns": ["student_id", "student_name", "performance_score"],
        "class_labels": CATEGORY_ORDER,
        "class_distribution": {cls: int((y_cls == cls).sum()) for cls in CATEGORY_ORDER},
        "tier_margins": {
            "low_max": low_max,
            "medium_min": med_min,
            "gap_low_medium": round(med_min - low_max, 1),
            "medium_max": med_max,
            "high_min": high_min,
            "gap_medium_high": round(high_min - med_max, 1),
        },
        "best_classifier": best_classifier,
        "best_regressor": best_regressor,
        "classifiers": classifier_metrics,
        "feature_importances": feature_importances,
        "decision_tree_rules": decision_tree_rules,
        "decision_tree_depth": int(dt_clf.get_depth()),
        "decision_tree_leaves": int(dt_clf.get_n_leaves()),
        "noise_stress_test": noise_stress_test,
        "regressors": regressor_metrics,
        "cohort_stats": cohort_stats,
    }

    bundle: Dict[str, Any] = {
        "classifiers": trained_classifiers,
        "regressors": trained_regressors,
        "best_classifier": best_classifier,
        "best_regressor": best_regressor,
        "features": FEATURE_COLS,
        "class_labels": CATEGORY_ORDER,
        "dataset_fingerprint": fingerprint,
        "metrics": metrics_report,
    }

    if save_artifacts:
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(bundle, BUNDLE_PATH)
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_report, f, indent=2)

    return bundle, metrics_report


def _load_or_train_uncached(filepath: str = DEFAULT_DATA_PATH) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    current_fp = get_dataset_fingerprint(filepath)
    if os.path.exists(BUNDLE_PATH) and os.path.exists(METRICS_PATH):
        try:
            bundle = joblib.load(BUNDLE_PATH)
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            if (
                bundle.get("dataset_fingerprint") == current_fp
                and set(MODEL_DESCRIPTIONS.keys()).issubset(set(bundle.get("classifiers", {}).keys()))
                and "noise_stress_test" in metrics
                and "decision_tree_rules" in metrics
            ):
                return bundle, metrics
        except Exception:
            pass
    return train_and_evaluate(filepath=filepath, save_artifacts=True)


def _get_cached_bundle_and_metrics(filepath: str, fingerprint: str):
    if "loader" not in _cached_bundle_fn:
        import streamlit as st

        @st.cache_resource(show_spinner="Training ML models on BTech dataset...")
        def _inner(p: str, _fp: str):
            return _load_or_train_uncached(p)

        _cached_bundle_fn["loader"] = _inner
    return _cached_bundle_fn["loader"](filepath, fingerprint)


def get_model_bundle(filepath: Optional[str] = None) -> Dict[str, Any]:
    path = filepath or DEFAULT_DATA_PATH
    if _has_streamlit_runtime():
        bundle, _ = _get_cached_bundle_and_metrics(path, get_dataset_fingerprint(path))
        return bundle
    bundle, _ = _load_or_train_uncached(path)
    return bundle


def get_model_metrics(filepath: Optional[str] = None) -> Dict[str, Any]:
    path = filepath or DEFAULT_DATA_PATH
    if _has_streamlit_runtime():
        _, metrics = _get_cached_bundle_and_metrics(path, get_dataset_fingerprint(path))
        return metrics
    _, metrics = _load_or_train_uncached(path)
    return metrics


def force_retrain(filepath: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    path = filepath or DEFAULT_DATA_PATH
    bundle, metrics = train_and_evaluate(filepath=path, save_artifacts=True)
    if "loader" in _cached_bundle_fn:
        _cached_bundle_fn["loader"].clear()
    return bundle, metrics


def get_classifier_names() -> List[str]:
    return list(MODEL_DESCRIPTIONS.keys())
