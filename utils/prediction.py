"""
Prediction Utilities
=====================
Serves real-time single predictions, verified "Path to Next Tier" study plans,
batch inference, and downloadable reports using trained ML models from
`utils/ml_pipeline.py`.
"""

from __future__ import annotations

import html
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.data_processing import (
    compute_formula_score,
    get_cohort_percentiles,
    load_data,
)
from utils.ml_pipeline import get_model_bundle
from utils.theme import (
    CATEGORY_ORDER,
    FEATURE_COLS,
    FORMULA_WEIGHTS,
    STUDY_HOURS_SCALE,
    TIER_HIGH_THRESHOLD,
    TIER_LOW_THRESHOLD,
)


def _clean(val, min_v: float, max_v: float, default: float) -> float:
    try:
        if val is None:
            return default
        f_val = float(val)
        if math.isnan(f_val) or math.isinf(f_val):
            return default
        return max(min_v, min(max_v, f_val))
    except (ValueError, TypeError):
        return default


def _generate_recommendations(
    attendance: float,
    internal_marks: float,
    assignment_marks: float,
    previous_marks: float,
    study_hours: float,
    category: str,
    predicted_score: float,
) -> List[str]:
    recs: List[str] = []

    if attendance < 65:
        recs.append(
            f"Attendance is critically low ({attendance:.1f}%). Prioritize reaching at least 75% to avoid exam/concept gaps."
        )
    elif attendance < 80:
        recs.append(
            f"Raising attendance from {attendance:.1f}% to 85%+ adds consistent lecture reinforcement and boosts performance stability."
        )

    if previous_marks < 55:
        recs.append(
            f"Previous exam marks ({previous_marks:.1f}) show foundational gaps — revise prerequisite topics before new modules."
        )
    elif previous_marks < 70:
        recs.append(
            f"Target core weak chapters from previous exams ({previous_marks:.1f}); previous marks carry the highest correlation with final score."
        )

    if internal_marks < 55:
        recs.append(
            f"Internal marks ({internal_marks:.1f}) need immediate attention — schedule faculty doubt-clearing and practice past mid-sem papers."
        )
    elif internal_marks < 75:
        recs.append(
            f"Boost internal assessments ({internal_marks:.1f}) by reviewing quiz errors; internal marks account for 25% of the score formula."
        )

    if assignment_marks < 55:
        recs.append(
            f"Assignment marks ({assignment_marks:.1f}) are below benchmark — ensure timely, rubric-aligned submissions for quick score gains."
        )
    elif assignment_marks < 75:
        recs.append(
            f"Aim for 80+ on remaining assignments (currently {assignment_marks:.1f}) since coursework carries 20% weight."
        )

    if study_hours < 4.0:
        recs.append(
            f"Daily study hours ({study_hours:.1f} hrs) are low — gradually increase to 5–6 focused hrs/day using structured revision blocks."
        )
    elif study_hours < 6.5 and category != "High":
        recs.append(
            f"Increasing focused study from {study_hours:.1f} to ~7.0 hrs/day can lift the composite score by ~{(7.0 - study_hours) * 2.0:.1f} pts."
        )

    if category == "Low":
        gap = max(0.0, TIER_LOW_THRESHOLD - predicted_score)
        recs.insert(
            0,
            f"Student is currently in the At-Risk (Low) tier — roughly +{gap:.1f} score points are needed to enter the Medium tier (50+).",
        )
    elif category == "Medium":
        gap = max(0.0, TIER_HIGH_THRESHOLD - predicted_score)
        recs.insert(
            0,
            f"Roughly +{gap:.1f} score points would elevate this student from Medium into the High Performance tier (75+).",
        )
    else:
        recs.insert(
            0,
            "Strong standing across indicators — maintain consistent study routines, consider peer mentoring, and pursue advanced projects.",
        )

    return recs


def predict_performance(
    attendance: float,
    internal_marks: float,
    assignment_marks: float,
    previous_marks: float,
    study_hours: float,
    model_name: Optional[str] = None,
    cohort_df: Optional[pd.DataFrame] = None,
) -> Tuple[str, float, Dict[str, Any]]:
    """Predict student performance tier & continuous score using trained ML models."""
    attendance = _clean(attendance, 0.0, 100.0, 72.0)
    internal_marks = _clean(internal_marks, 0.0, 100.0, 60.0)
    assignment_marks = _clean(assignment_marks, 0.0, 100.0, 60.0)
    previous_marks = _clean(previous_marks, 0.0, 100.0, 60.0)
    study_hours = _clean(study_hours, 0.0, 12.0, 5.5)

    bundle = get_model_bundle()
    classifiers = bundle["classifiers"]
    chosen_model = model_name if model_name in classifiers else bundle["best_classifier"]
    clf = classifiers[chosen_model]

    reg_name = bundle["best_regressor"]
    reg = bundle["regressors"][reg_name]

    input_row = pd.DataFrame([{
        "attendance": attendance,
        "internal_marks": internal_marks,
        "assignment_marks": assignment_marks,
        "previous_marks": previous_marks,
        "study_hours": study_hours,
    }])[FEATURE_COLS]

    category = str(clf.predict(input_row)[0])
    proba_arr = clf.predict_proba(input_row)[0]
    cls_labels = list(clf.classes_)
    raw_proba = {str(lbl): float(p) for lbl, p in zip(cls_labels, proba_arr)}
    probabilities = {cat: round(raw_proba.get(cat, 0.0), 4) for cat in CATEGORY_ORDER}
    confidence = round(probabilities.get(category, max(probabilities.values())) * 100.0, 1)

    predicted_score = round(max(0.0, min(100.0, float(reg.predict(input_row)[0]))), 1)
    formula_score = compute_formula_score(
        attendance, internal_marks, assignment_marks, previous_marks, study_hours
    )

    study_hours_normalized = round(min(100.0, (study_hours / STUDY_HOURS_SCALE) * 100.0), 1)

    weighted_contributions = {
        "Attendance (10%)": round(FORMULA_WEIGHTS["attendance"] * attendance, 1),
        "Internal Marks (25%)": round(FORMULA_WEIGHTS["internal_marks"] * internal_marks, 1),
        "Assignment Marks (20%)": round(FORMULA_WEIGHTS["assignment_marks"] * assignment_marks, 1),
        "Previous Marks (25%)": round(FORMULA_WEIGHTS["previous_marks"] * previous_marks, 1),
        "Study Hours (20%)": round(FORMULA_WEIGHTS["study_hours"] * study_hours_normalized, 1),
    }

    df_ref = cohort_df if cohort_df is not None else load_data()
    cohort_avg = {}
    percentiles = {}
    if df_ref is not None and not df_ref.empty:
        cohort_avg = {col: round(float(df_ref[col].mean()), 1) for col in FEATURE_COLS + ["performance_score"]}
        percentiles = get_cohort_percentiles(
            df_ref,
            {
                "attendance": attendance,
                "internal_marks": internal_marks,
                "assignment_marks": assignment_marks,
                "previous_marks": previous_marks,
                "study_hours": study_hours,
                "performance_score": predicted_score,
            },
        )

    recommendations = _generate_recommendations(
        attendance, internal_marks, assignment_marks, previous_marks, study_hours,
        category, predicted_score,
    )

    safe_model = html.escape(chosen_model)
    safe_reg = html.escape(reg_name)
    interpretations = {
        "High": (
            f"The <b>{safe_model}</b> model classifies this student as <b>High Performing</b> "
            f"({confidence:.1f}% confidence) with an estimated score of <b>{predicted_score:.1f} / 100</b> "
            f"(using {safe_reg}). Attendance, coursework, and study commitment are well above cohort averages."
        ),
        "Medium": (
            f"The <b>{safe_model}</b> model classifies this student as <b>Medium Performing</b> "
            f"({confidence:.1f}% confidence) with an estimated score of <b>{predicted_score:.1f} / 100</b> "
            f"(using {safe_reg}). Performance is steady, with clear opportunities to reach the High tier (75+)."
        ),
        "Low": (
            f"The <b>{safe_model}</b> model flags this student as <b>Low Performing / At-Risk</b> "
            f"({confidence:.1f}% confidence) with an estimated score of <b>{predicted_score:.1f} / 100</b> "
            f"(using {safe_reg}). Proactive mentoring and targeted academic support are recommended."
        ),
    }

    details: Dict[str, Any] = {
        "model_used": chosen_model,
        "regressor_used": reg_name,
        "score": predicted_score,
        "formula_score": formula_score,
        "category": category,
        "confidence": confidence,
        "probabilities": probabilities,
        "attendance": attendance,
        "internal_marks": internal_marks,
        "assignment_marks": assignment_marks,
        "previous_marks": previous_marks,
        "study_hours": study_hours,
        "study_hours_normalized": study_hours_normalized,
        "weighted_contributions": weighted_contributions,
        "cohort_avg": cohort_avg,
        "percentiles": percentiles,
        "recommendations": recommendations,
        "interpretation": interpretations.get(category, ""),
    }

    return category, predicted_score, details


def compute_next_tier_plan(
    attendance: float,
    internal_marks: float,
    assignment_marks: float,
    previous_marks: float,
    study_hours: float,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute a realistic, ML-verified improvement plan to move the student into
    the next performance tier (`Low -> Medium` or `Medium -> High`).

    Prioritizes actionable current-semester levers (Attendance, Assignment Marks,
    Internal Marks, Study Hours) while keeping historical `Previous Marks` fixed.
    Every proposed step is verified directly against the trained ML classifier
    and regressor.
    """
    bundle = get_model_bundle()
    classifiers = bundle["classifiers"]
    chosen_model = model_name if model_name in classifiers else bundle["best_classifier"]
    clf = classifiers[chosen_model]
    reg = bundle["regressors"][bundle["best_regressor"]]

    def _eval(state: Dict[str, float]) -> Tuple[str, float, float]:
        row = pd.DataFrame([state])[FEATURE_COLS]
        cat = str(clf.predict(row)[0])
        proba = clf.predict_proba(row)[0]
        cls_list = list(clf.classes_)
        conf = float(proba[cls_list.index(cat)] * 100.0) if cat in cls_list else float(max(proba) * 100.0)
        sc = round(max(0.0, min(100.0, float(reg.predict(row)[0]))), 1)
        return cat, sc, round(conf, 1)

    orig = {
        "attendance": _clean(attendance, 0.0, 100.0, 72.0),
        "internal_marks": _clean(internal_marks, 0.0, 100.0, 60.0),
        "assignment_marks": _clean(assignment_marks, 0.0, 100.0, 60.0),
        "previous_marks": _clean(previous_marks, 0.0, 100.0, 60.0),
        "study_hours": _clean(study_hours, 0.0, 12.0, 5.5),
    }
    cur_cat, cur_score, cur_conf = _eval(orig)

    if cur_cat == "High":
        return {
            "already_top": True,
            "current_tier": cur_cat,
            "target_tier": "High",
            "achieved": True,
            "margin_above_cutoff": round(cur_score - TIER_HIGH_THRESHOLD, 1),
            "before": {"category": cur_cat, "score": cur_score, "confidence": cur_conf},
            "after": {"category": cur_cat, "score": cur_score, "confidence": cur_conf},
            "changes": [],
            "model_used": chosen_model,
            "target_profile": dict(orig),
        }

    target_tier = "Medium" if cur_cat == "Low" else "High"
    target_cutoff = TIER_LOW_THRESHOLD if target_tier == "Medium" else TIER_HIGH_THRESHOLD

    # Controllable levers: (key, step_size, realistic_cap, display_label, unit, score_pts_per_unit)
    levers = [
        ("internal_marks", 2.0, 92.0, "Internal Marks", "pts", 0.25),
        ("assignment_marks", 2.0, 95.0, "Assignment Marks", "pts", 0.20),
        ("study_hours", 0.3, 9.0, "Study Hours / Day", "hrs", 2.00),
        ("attendance", 2.0, 95.0, "Attendance", "%", 0.10),
    ]

    state = dict(orig)
    achieved = False

    # Greedy balanced step-up prioritizing lower-relative levers with strong score impact
    for _ in range(120):
        cat_now, score_now, _ = _eval(state)
        tier_rank = {"Low": 0, "Medium": 1, "High": 2}
        if tier_rank[cat_now] >= tier_rank[target_tier] and score_now >= target_cutoff + 0.5:
            achieved = True
            break

        # Score candidates by weighted gain modulated by headroom below realistic cap
        best_lever = None
        best_priority = -1.0
        for key, step, cap, *_ , pts_per_unit in levers:
            if state[key] >= cap - 1e-6:
                continue
            headroom_frac = (cap - state[key]) / cap
            priority = (step * pts_per_unit) * (0.6 + 0.8 * headroom_frac)
            if priority > best_priority:
                best_priority = priority
                best_lever = (key, step, cap)

        if best_lever is None:
            break

        key, step, cap = best_lever
        state[key] = round(min(cap, state[key] + step), 1)

    after_cat, after_score, after_conf = _eval(state)
    tier_rank = {"Low": 0, "Medium": 1, "High": 2}
    if tier_rank[after_cat] >= tier_rank[target_tier]:
        achieved = True

    changes = []
    for key, _, _, label, unit, pts_per_unit in levers:
        delta = round(state[key] - orig[key], 1)
        if delta > 0:
            changes.append({
                "key": key,
                "factor": label,
                "current": orig[key],
                "target": state[key],
                "delta": delta,
                "unit": unit,
                "est_score_gain": round(delta * pts_per_unit, 1),
            })

    return {
        "already_top": False,
        "current_tier": cur_cat,
        "target_tier": target_tier,
        "target_cutoff": target_cutoff,
        "achieved": achieved,
        "before": {"category": cur_cat, "score": cur_score, "confidence": cur_conf},
        "after": {"category": after_cat, "score": after_score, "confidence": after_conf},
        "changes": changes,
        "model_used": chosen_model,
        "target_profile": state,
    }


def predict_batch(df: pd.DataFrame, model_name: Optional[str] = None) -> pd.DataFrame:
    bundle = get_model_bundle()
    classifiers = bundle["classifiers"]
    chosen_model = model_name if model_name in classifiers else bundle["best_classifier"]
    clf = classifiers[chosen_model]
    reg = bundle["regressors"][bundle["best_regressor"]]

    X = df[FEATURE_COLS].copy()
    preds = clf.predict(X)
    probas = clf.predict_proba(X)
    cls_labels = list(clf.classes_)
    pred_scores = reg.predict(X)

    out = df.copy()
    out["predicted_category"] = [str(p) for p in preds]
    out["predicted_score"] = [round(max(0.0, min(100.0, float(s))), 1) for s in pred_scores]

    for cat in CATEGORY_ORDER:
        if cat in cls_labels:
            col_idx = cls_labels.index(cat)
            out[f"prob_{cat.lower()}"] = [round(float(row[col_idx]) * 100.0, 1) for row in probas]
        else:
            out[f"prob_{cat.lower()}"] = 0.0

    out["confidence_pct"] = [round(float(max(row)) * 100.0, 1) for row in probas]
    out["risk_flag"] = out["predicted_category"].apply(
        lambda c: "High Risk" if c == "Low" else ("Monitor" if c == "Medium" else "On Track")
    )
    out["model_used"] = chosen_model
    return out


def build_prediction_report(student_label: str, details: Dict[str, Any]) -> str:
    probs = details["probabilities"]
    lines = [
        "STUDENT PERFORMANCE PREDICTION REPORT",
        "=" * 42,
        f"Generated:           {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Student Identifier:  {student_label}",
        f"Classifier Model:    {details['model_used']}",
        f"Score Regressor:     {details['regressor_used']}",
        "",
        "PREDICTION SUMMARY",
        "-" * 42,
        f"Predicted Category:  {details['category']}",
        f"Model Confidence:    {details['confidence']:.1f}%",
        f"Predicted Score:     {details['score']:.1f} / 100",
        f"Formula Check Score: {details['formula_score']:.1f} / 100 (Dataset Notes weights)",
        f"Class Probabilities: High {probs['High']:.1%} | Medium {probs['Medium']:.1%} | Low {probs['Low']:.1%}",
        "",
        "INPUT ACADEMIC PROFILE",
        "-" * 42,
        f"Attendance:          {details['attendance']:.1f}%",
        f"Internal Marks:      {details['internal_marks']:.1f} / 100",
        f"Assignment Marks:    {details['assignment_marks']:.1f} / 100",
        f"Previous Marks:      {details['previous_marks']:.1f} / 100",
        f"Study Hours/Day:     {details['study_hours']:.1f} hrs (scaled: {details['study_hours_normalized']:.1f}%)",
        "",
        "WEIGHTED SCORE CONTRIBUTIONS (Dataset Notes)",
        "-" * 42,
    ]
    for k, v in details["weighted_contributions"].items():
        lines.append(f"{k:24s} {v:.1f} pts")

    lines.extend(["", "RECOMMENDATIONS", "-" * 42])
    for idx, rec in enumerate(details["recommendations"], 1):
        lines.append(f"{idx}. {rec}")

    lines.extend([
        "",
        "Note: Model trained on the synthetic BTech_Student_Performance_Dataset.xlsx demo workbook.",
    ])
    return "\n".join(lines)
