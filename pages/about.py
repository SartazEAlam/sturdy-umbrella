"""
About Project Page
===================
Documents the completed BTech Student Performance Prediction & Analysis System,
its dataset profile, scoring formula, live ML results, privacy guidance,
architecture, and technology stack.
"""

import pandas as pd
import streamlit as st

from utils.data_processing import load_data, load_dataset_notes
from utils.ml_pipeline import get_model_metrics
from utils.theme import render_hero_banner


def render():
    """Render the About Project page."""
    df = load_data()
    metrics = get_model_metrics()
    notes = load_dataset_notes()

    best_name = metrics["best_classifier"]
    best_m = metrics["classifiers"][best_name]
    n_students = len(df) if df is not None else metrics["n_samples"]

    render_hero_banner(
        eyebrow="Documentation",
        title="About This Project",
        subtitle="Complete B.Tech CSE capstone architecture, dataset documentation, ML methodology, and ethical-use guidance.",
        badges=[
            ("Records", f"{n_students}"),
            ("Models", "4 Clf + 2 Reg"),
            ("Status", "Complete"),
        ],
    )

    st.markdown(
        f'<div class="success-banner">'
        f'✅ <strong>Status: Complete End-to-End ML Application</strong> — '
        f'Active best classifier: <b>{best_name}</b> (5-Fold CV F1: <b>{best_m["cv_f1_mean"]:.1%}</b> · '
        f'Hold-out Test Acc: <b>{best_m["test_accuracy"]:.1%}</b>) &nbsp;|&nbsp; '
        f'Score regressor: <b>{metrics["best_regressor"]}</b> '
        f'(R²: <b>{metrics["regressors"][metrics["best_regressor"]]["test_r2"]:.5f}</b>)'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ================================================================
    # OBJECTIVE & DATASET PROFILE
    # ================================================================
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">🎯 Objective &amp; Input Factors</p>', unsafe_allow_html=True)
        st.markdown(
            "This system analyzes academic indicators to classify students into **High**, **Medium**, or **Low** "
            "performance tiers, estimate continuous performance scores (0–100), and surface early-warning signals "
            "so educators can prioritize targeted academic support."
        )
        for icon, label in [
            ("📋", "Attendance Percentage (0–100%) — 10% formula weight"),
            ("📝", "Internal Examination Marks (0–100) — 25% formula weight"),
            ("📄", "Assignment Marks (0–100) — 20% formula weight"),
            ("📊", "Previous Examination Marks (0–100) — 25% formula weight"),
            ("⏰", "Study Hours / Day (scaled 0–10 hrs → 0–100) — 20% formula weight"),
        ]:
            st.markdown(f"&nbsp;&nbsp;{icon}&nbsp; **{label}**")

    with col2:
        st.markdown('<p class="section-header">🏷️ Performance Tiers &amp; Dataset Split</p>', unsafe_allow_html=True)
        dist = metrics["class_distribution"]
        st.markdown(f"&nbsp;&nbsp;🟢 **High** (score ≥ 75) — **{dist['High']}** students ({dist['High']/n_students*100:.1f}%)")
        st.markdown(f"&nbsp;&nbsp;🟡 **Medium** (50 to &lt; 75) — **{dist['Medium']}** students ({dist['Medium']/n_students*100:.1f}%)")
        st.markdown(f"&nbsp;&nbsp;🔴 **Low / At-Risk** (score &lt; 50) — **{dist['Low']}** students ({dist['Low']/n_students*100:.1f}%)")
        st.markdown("")
        st.markdown(
            '<div class="info-box">'
            '<strong>Leakage Prevention:</strong> <code>Student ID</code>, <code>Student Name</code>, '
            'and <code>Performance Score</code> are strictly excluded from classifier and regressor inputs. '
            'Feature scaling is fit inside scikit-learn <code>Pipeline</code> objects per fold.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ================================================================
    # WORKBOOK DATASET NOTES
    # ================================================================
    st.markdown('<p class="section-header">📄 Dataset Notes &amp; Ethical Use</p>', unsafe_allow_html=True)
    if notes:
        st.dataframe(pd.DataFrame(notes, columns=["Field", "Workbook Note"]), hide_index=True, width="stretch")

    st.markdown(
        '<div class="note-banner">'
        '🕶️ <strong>Privacy &amp; Anonymization:</strong> In accordance with the workbook\'s '
        '<code>Dataset Notes</code>, use the <b>Anonymize student names</b> toggle in the sidebar '
        'to mask supplied names as <code>Student (STUxxx)</code> before presenting, screenshotting, or exporting data.'
        '</div>',
        unsafe_allow_html=True,
    )

    # ================================================================
    # ML MODELS
    # ================================================================
    st.markdown('<p class="section-header">🤖 Machine Learning Suite</p>', unsafe_allow_html=True)
    algo_cols = st.columns(4)
    algos = [
        ("📈", "Logistic Regression", "Standardized linear multi-class classifier (L2 regularized)."),
        ("🌳", "Decision Tree", "Interpretable rule-based tree constrained to max depth 5."),
        ("🌲", "Random Forest", "200-tree bagged ensemble for low-variance predictions."),
        ("🧭", "SVM (RBF)", "Margin-maximizing RBF kernel calibrated with CalibratedClassifierCV."),
    ]
    for col, (icon, name, desc) in zip(algo_cols, algos):
        m = metrics["classifiers"][name]
        with col:
            st.markdown(
                f'<div class="about-card">'
                f'<h3>{icon} {name}</h3>'
                f'<div style="font-size:0.84rem; color:var(--text-secondary); line-height:1.5; margin-bottom:0.5rem;">{desc}</div>'
                f'<div style="font-size:0.82rem; color:var(--text-primary); font-weight:600;">'
                f'Test Acc: {m["test_accuracy"]:.1%} · CV F1: {m["cv_f1_mean"]:.1%}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ================================================================
    # WORKFLOW & TECH STACK
    # ================================================================
    st.markdown('<p class="section-header">🔄 End-to-End Pipeline</p>', unsafe_allow_html=True)
    steps = [
        ("1️⃣", "Excel Ingestion", "Load XLSX with openpyxl or stdlib fallback"),
        ("2️⃣", "Validation", "Coerce types, normalize homoglyphs, check bounds"),
        ("3️⃣", "EDA", "Inspect distributions, correlations & outliers"),
        ("4️⃣", "Splitting & CV", "Stratified 80/20 split + 5-fold Stratified CV"),
        ("5️⃣", "Model Training", "Train 4 classifiers & 2 score regressors"),
        ("6️⃣", "Evaluation", "Compare F1, Accuracy, ROC-AUC, CM, R², MAE"),
        ("7️⃣", "Persistence", "Save artifacts + SHA-256 fingerprint to models/"),
        ("8️⃣", "Interactive App", "Single, What-If & Batch prediction + exports"),
    ]
    for row_slice in (steps[:4], steps[4:]):
        r_cols = st.columns(4)
        for col, (icon, title, desc) in zip(r_cols, row_slice):
            with col:
                st.markdown(
                    f'<div class="kpi-card" style="padding:0.9rem 0.6rem; margin-bottom:0.6rem;">'
                    f'<div style="font-size:1.45rem;">{icon}</div>'
                    f'<div style="font-weight:700; font-size:0.86rem; color:var(--text-primary); margin:0.2rem 0;">{title}</div>'
                    f'<div style="font-size:0.76rem; color:var(--text-secondary);">{desc}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    st.markdown('<p class="section-header">🛠️ Technology Stack</p>', unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**Core & Data**\n- 🐍 Python 3.11+\n- 📊 Pandas & NumPy\n- 📗 OpenPyXL (+ stdlib XML fallback)")
    with t2:
        st.markdown("**Machine Learning**\n- 🤖 Scikit-learn (Pipelines, CV, Calibration)\n- 💾 Joblib (model persistence)\n- 📐 Statsmodels (OLS trendlines)")
    with t3:
        st.markdown("**Frontend & Visualization**\n- 🌐 Streamlit\n- 📈 Plotly Interactive Charts\n- 🎨 Custom Dark/Light CSS")
