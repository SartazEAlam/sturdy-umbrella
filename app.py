"""
Student Performance Prediction & Analysis System
==================================================
Main Streamlit application entry point.

Run with:
    streamlit run app.py
"""

import importlib
import os
import streamlit as st

st.set_page_config(
    page_title="Student Performance Prediction & Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css():
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

from utils.data_processing import load_data
from utils.ml_pipeline import get_model_metrics
from pages import dashboard, prediction, analysis, model_comparison, about

for _mod in (dashboard, prediction, analysis, model_comparison, about):
    importlib.reload(_mod)


# ------------------------------------------------------------------
# Sidebar Brand, Pill Navigation & Global Controls
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">🎓</div>
            <div class="sidebar-title">Student Performance</div>
            <div class="sidebar-sub">ML Analytics &amp; Early Warning</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        options=[
            "📊 Dashboard",
            "🎯 Student Prediction",
            "🔬 Performance Analysis",
            "🤖 Model Comparison",
            "ℹ️ About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    df_meta = load_data()
    metrics_meta = get_model_metrics() if df_meta is not None else None
    if df_meta is not None and metrics_meta is not None:
        best_name = metrics_meta["best_classifier"]
        best_cv = metrics_meta["classifiers"][best_name]["cv_f1_mean"]
        st.markdown(
            f"""
            <div class="sidebar-badge">
                📁 <b>Dataset:</b> {len(df_meta)} BTech records<br>
                🏆 <b>Best Model:</b> {best_name}<br>
                ✅ <b>5-Fold CV F1:</b> {best_cv:.1%}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown('<div class="sidebar-section-label">Preferences</div>', unsafe_allow_html=True)
    st.toggle(
        "🕶️ Anonymize student names",
        value=False,
        key="anonymize_names",
        help="Replaces supplied student names with Student (STUxxx) across tables, charts, lookups, and exports.",
    )

    st.radio(
        "Theme",
        options=["🌙 Dark", "☀️ Light"],
        horizontal=True,
        key="app_theme",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(
        """
        <div style="text-align: center; padding: 0.2rem 0;">
            <div class="sidebar-footer-title">B.TECH CSE CAPSTONE</div>
            <div class="sidebar-footer-sub">
                Powered by Scikit-learn &amp; Plotly
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Dynamic Theme Tokens: Obsidian Studio (Dark) vs Porcelain Studio (Light)
# ------------------------------------------------------------------
if st.session_state.get("app_theme", "🌙 Dark") == "🌙 Dark":
    st.markdown(
        """
        <style>
        :root, body, .stApp {
            --bg-primary: #090c14;
            --bg-secondary: #0d121d;
            --accent-primary: #6366f1;
            --accent-text: #a5b4fc;
            --text-primary: #f8fafc !important;
            --text-secondary: #cbd5e1 !important;
            --text-muted: #8b9bb4 !important;
            --card-bg: rgba(19, 25, 40, 0.78) !important;
            --card-border: rgba(148, 163, 184, 0.14) !important;
            --card-shadow: 0 4px 20px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.03) !important;
            --card-hover-shadow: 0 12px 30px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
            --hero-bg: linear-gradient(135deg, rgba(24, 32, 54, 0.92) 0%, rgba(15, 20, 34, 0.94) 100%) !important;
            --eyebrow-bg: rgba(99, 102, 241, 0.12) !important;
            --eyebrow-border: rgba(99, 102, 241, 0.32) !important;
            --chip-bg: rgba(15, 21, 35, 0.85) !important;
            --nav-hover-bg: rgba(99, 102, 241, 0.09) !important;
            --nav-active-bg: rgba(99, 102, 241, 0.16) !important;
            --nav-active-border: rgba(99, 102, 241, 0.38) !important;
            --card-high-bg: radial-gradient(circle at top, rgba(16, 185, 129, 0.16), rgba(15, 21, 35, 0.94) 70%) !important;
            --card-medium-bg: radial-gradient(circle at top, rgba(245, 158, 11, 0.16), rgba(15, 21, 35, 0.94) 70%) !important;
            --card-low-bg: radial-gradient(circle at top, rgba(244, 63, 94, 0.18), rgba(15, 21, 35, 0.94) 70%) !important;
            --info-bg: rgba(30, 41, 68, 0.65) !important;
            --info-border: rgba(99, 102, 241, 0.28) !important;
            --info-text: #e2e8f0 !important;
            --success-bg: rgba(16, 185, 129, 0.11) !important;
            --success-border: rgba(16, 185, 129, 0.42) !important;
            --success-text: #6ee7b7 !important;
            --banner-bg: rgba(245, 158, 11, 0.10) !important;
            --banner-border: rgba(245, 158, 11, 0.40) !important;
            --banner-text: #fcd34d !important;
            --border-color: rgba(148, 163, 184, 0.14) !important;
            --about-card-bg: rgba(19, 25, 40, 0.78) !important;
            --input-bg: rgba(13, 18, 30, 0.9) !important;
            --popover-bg: #151c2c !important;
            --popover-hover: #24304a !important;
            --code-bg: #0c111c !important;
            --toggle-track-off: #334155 !important;
            --toggle-track-border: #475569 !important;
            --scrollbar-thumb: rgba(148, 163, 184, 0.25);
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #090c14 !important;
            background-image:
                radial-gradient(at 8% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 48%),
                radial-gradient(at 92% 100%, rgba(16, 185, 129, 0.08) 0px, transparent 46%) !important;
            color: #f8fafc !important;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0d121d !important;
            border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
        }
        [data-testid="stSidebar"] * { color: #e2e8f0; }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"] {
            background-color: #151c2c !important;
            color: #f8fafc !important;
        }
        li[role="option"] { color: #f8fafc !important; }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #24304a !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        :root, body, .stApp {
            --bg-primary: #f4f6fb;
            --bg-secondary: #ffffff;
            --accent-primary: #4f46e5;
            --accent-text: #4338ca;
            --text-primary: #0f172a !important;
            --text-secondary: #334155 !important;
            --text-muted: #64748b !important;
            --card-bg: rgba(255, 255, 255, 0.94) !important;
            --card-border: #e2e8f0 !important;
            --card-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 22px rgba(15, 23, 42, 0.05) !important;
            --card-hover-shadow: 0 4px 10px rgba(15, 23, 42, 0.06), 0 16px 32px rgba(79, 70, 229, 0.10) !important;
            --hero-bg: linear-gradient(135deg, #ffffff 0%, #f1f5ff 100%) !important;
            --eyebrow-bg: rgba(79, 70, 229, 0.07) !important;
            --eyebrow-border: rgba(79, 70, 229, 0.22) !important;
            --chip-bg: #eef2ff !important;
            --nav-hover-bg: rgba(79, 70, 229, 0.06) !important;
            --nav-active-bg: rgba(79, 70, 229, 0.11) !important;
            --nav-active-border: rgba(79, 70, 229, 0.28) !important;
            --card-high-bg: radial-gradient(circle at top, rgba(16, 185, 129, 0.12), #ffffff 72%) !important;
            --card-medium-bg: radial-gradient(circle at top, rgba(245, 158, 11, 0.13), #ffffff 72%) !important;
            --card-low-bg: radial-gradient(circle at top, rgba(244, 63, 94, 0.12), #ffffff 72%) !important;
            --info-bg: #eef2ff !important;
            --info-border: #c7d2fe !important;
            --info-text: #1e293b !important;
            --success-bg: #ecfdf5 !important;
            --success-border: #6ee7b7 !important;
            --success-text: #065f46 !important;
            --banner-bg: #fffbeb !important;
            --banner-border: #fcd34d !important;
            --banner-text: #92400e !important;
            --border-color: #e2e8f0 !important;
            --about-card-bg: #ffffff !important;
            --input-bg: #ffffff !important;
            --popover-bg: #ffffff !important;
            --popover-hover: #eef2ff !important;
            --code-bg: #f1f5f9 !important;
            --toggle-track-off: #cbd5e1 !important;
            --toggle-track-border: #94a3b8 !important;
            --scrollbar-thumb: rgba(100, 116, 139, 0.35);
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #f4f6fb !important;
            background-image:
                radial-gradient(at 6% 0%, rgba(99, 102, 241, 0.09) 0px, transparent 48%),
                radial-gradient(at 94% 100%, rgba(16, 185, 129, 0.07) 0px, transparent 45%) !important;
            color: #0f172a !important;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff !important;
            border-right: 1px solid #e2e8f0 !important;
        }
        [data-testid="stSidebar"] * { color: #0f172a !important; }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"] {
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            color: #0f172a !important;
        }
        li[role="option"] { color: #0f172a !important; }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #eef2ff !important;
            color: #0f172a !important;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: #1e293b;
        }
        [data-testid="stCode"], pre, pre code {
            background-color: #f1f5f9 !important;
            color: #0f172a !important;
        }
        /* Keep active Theme pill text pure white in Light mode */
        [data-testid="stSidebar"] div[role="radiogroup"][aria-orientation="horizontal"] > label:has(input:checked) p,
        [data-testid="stSidebar"] div[role="radiogroup"][aria-orientation="horizontal"] > label:has(input:checked) span {
            color: #ffffff !important;
        }
        /* Keep sidebar buttons/toggle crisp in Light mode */
        [data-testid="stSidebar"] div[role="radiogroup"]:not([aria-orientation="horizontal"]) > label:has(input:checked) p {
            color: #4338ca !important;
        }
        /* Ensure sidebar alert & tooltip icons remain legible */
        [data-testid="stAlert"] p, [data-testid="stAlert"] strong {
            color: #0f172a !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Page Routing
# ------------------------------------------------------------------
if page == "📊 Dashboard":
    dashboard.render()
elif page == "🎯 Student Prediction":
    prediction.render()
elif page == "🔬 Performance Analysis":
    analysis.render()
elif page == "🤖 Model Comparison":
    model_comparison.render()
elif page == "ℹ️ About Project":
    about.render()
