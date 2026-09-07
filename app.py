"""
Student Performance Prediction & Analysis System
==================================================
Main application entry point.

This is a Streamlit-based academic analytics dashboard that provides:
- Dashboard with KPI cards and charts
- Student performance prediction
- Exploratory data analysis
- Machine learning model comparison
- Project information

Run with: streamlit run app.py
"""

import streamlit as st
import os

# ------------------------------------------------------------------
# Page Configuration (must be the first Streamlit command)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction & Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Load Custom CSS
# ------------------------------------------------------------------
def load_css():
    """Load custom CSS from assets/style.css."""
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

import importlib

# ------------------------------------------------------------------
# Import page modules (with hot-reloading support)
# ------------------------------------------------------------------
from pages import dashboard, prediction, analysis, model_comparison, about
for _mod in (dashboard, prediction, analysis, model_comparison, about):
    importlib.reload(_mod)

# ------------------------------------------------------------------
# Sidebar Navigation
# ------------------------------------------------------------------
with st.sidebar:
    # Project title
    st.markdown(
        """
        <div style="text-align: center; padding: 1rem 0 1.5rem 0;">
            <div style="font-size: 2rem;">🎓</div>
            <div class="sidebar-title">Student Performance</div>
            <div class="sidebar-title">Prediction & Analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # Navigation menu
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

    # Theme selector
    st.radio(
        "Theme",
        options=["🌙 Dark", "☀️ Light"],
        horizontal=True,
        key="app_theme",
    )

    # Footer
    st.divider()
    st.markdown(
        """
        <div style="text-align: center; padding: 0.5rem 0;">
            <div class="sidebar-footer-title">
                CAPSTONE PROJECT
            </div>
            <div class="sidebar-footer-sub">
                Student Performance<br>
                Prediction & Analysis System
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# Apply Dynamic Theme Styles
# ------------------------------------------------------------------
if st.session_state.get("app_theme", "🌙 Dark") == "🌙 Dark":
    st.markdown(
        """
        <style>
        :root, body, .stApp {
            --bg-primary: #0e1117;
            --bg-secondary: #161a23;
            --text-primary: #f1f3f9 !important;
            --text-secondary: #cbd5e1 !important;
            --text-muted: #94a3b8 !important;
            --card-bg: linear-gradient(135deg, #1e222b 0%, #151821 100%) !important;
            --card-border: #2d323f !important;
            --card-shadow: 0 4px 12px rgba(0, 0, 0, 0.35) !important;
            --card-hover-shadow: 0 6px 20px rgba(0, 0, 0, 0.5) !important;
            --card-high-bg: linear-gradient(135deg, #0a2618 0%, #151821 100%) !important;
            --card-medium-bg: linear-gradient(135deg, #2b1f06 0%, #151821 100%) !important;
            --card-low-bg: linear-gradient(135deg, #2c0e14 0%, #151821 100%) !important;
            --info-bg: #151f33 !important;
            --info-text: #e2e8f0 !important;
            --banner-bg: linear-gradient(135deg, #332701 0%, #241c00 100%) !important;
            --banner-border: #856404 !important;
            --banner-text: #ffd166 !important;
            --border-color: #2d323f !important;
            --about-card-bg: #1a1e27 !important;
            --chart-container-bg: #1a1e27 !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0e1117 !important;
            color: #f1f3f9 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #161a23 !important;
            border-right: 1px solid #2d323f !important;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        .sidebar-title {
            color: #f1f3f9 !important;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #1e222b 0%, #151821 100%) !important;
            border: 1px solid #2d323f !important;
        }
        [data-testid="stMetricValue"] {
            color: #f1f3f9 !important;
        }
        [data-testid="stMetricLabel"] {
            color: #cbd5e1 !important;
        }
        [data-testid="stForm"] {
            background: linear-gradient(135deg, #161a23 0%, #12151c 100%) !important;
            border: 1px solid #2d323f !important;
        }
        [data-testid="stWidgetLabel"],
        label[data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] span,
        .stSlider label,
        .stTextInput label,
        .stSelectbox label {
            color: #f1f3f9 !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }
        div[data-baseweb="base-input"],
        div[data-baseweb="input"],
        .stTextInput > div,
        .stTextInput > div > div {
            background-color: #1a1e27 !important;
            border: 1px solid #2d323f !important;
            border-radius: 8px !important;
        }
        div[data-baseweb="base-input"] input,
        div[data-baseweb="input"] input,
        .stTextInput input,
        [data-testid="stTextInput"] input {
            color: #f1f3f9 !important;
            background-color: transparent !important;
        }
        .stTextInput input::placeholder {
            color: #64748b !important;
        }
        div[data-testid="stThumbValue"],
        div[data-baseweb="slider"] div {
            color: #f1f3f9 !important;
            font-weight: 600 !important;
        }
        [data-testid="stTooltipIcon"] svg {
            fill: #94a3b8 !important;
        }
        div[data-testid="stFormSubmitButton"] button,
        .stButton button {
            background: linear-gradient(135deg, #4361ee 0%, #3a0ca3 100%) !important;
            color: #ffffff !important;
            border: none !important;
            box-shadow: 0 4px 14px rgba(67, 97, 238, 0.4) !important;
        }
        div[data-testid="stFormSubmitButton"] button p,
        div[data-testid="stFormSubmitButton"] button span,
        .stButton button p,
        .stButton button span {
            color: #ffffff !important;
            font-weight: 600 !important;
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
            --bg-primary: #f8fafc;
            --bg-secondary: #ffffff;
            --text-primary: #0f172a !important;
            --text-secondary: #334155 !important;
            --text-muted: #64748b !important;
            --card-bg: #ffffff !important;
            --card-border: #e2e8f0 !important;
            --card-shadow: 0 2px 8px rgba(0, 0, 0, 0.06) !important;
            --card-hover-shadow: 0 6px 18px rgba(0, 0, 0, 0.1) !important;
            --card-high-bg: linear-gradient(135deg, #f0fdf4 0%, #ffffff 100%) !important;
            --card-medium-bg: linear-gradient(135deg, #fffbeb 0%, #ffffff 100%) !important;
            --card-low-bg: linear-gradient(135deg, #fef2f2 0%, #ffffff 100%) !important;
            --info-bg: #eef2ff !important;
            --info-text: #1e293b !important;
            --banner-bg: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%) !important;
            --banner-border: #f59e0b !important;
            --banner-text: #92400e !important;
            --border-color: #e2e8f0 !important;
            --about-card-bg: #ffffff !important;
            --chart-container-bg: #ffffff !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #f8fafc !important;
            color: #0f172a !important;
        }
        [data-testid="stSidebar"] {
            background-color: #ffffff !important;
            border-right: 1px solid #e2e8f0 !important;
        }
        [data-testid="stSidebar"] * {
            color: #0f172a !important;
        }
        .sidebar-title {
            color: #0f172a !important;
        }
        .main-header, .section-header {
            color: #0f172a !important;
        }
        .main-subtitle {
            color: #334155 !important;
        }
        .kpi-card {
            background: #ffffff !important;
            border-color: #e2e8f0 !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06) !important;
        }
        .kpi-card .kpi-value {
            color: #0f172a !important;
        }
        .kpi-card .kpi-label {
            color: #475569 !important;
        }
        [data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
        }
        [data-testid="stMetricValue"] {
            color: #0f172a !important;
        }
        [data-testid="stMetricLabel"] {
            color: #475569 !important;
        }
        [data-testid="stForm"] {
            background: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
        }
        [data-testid="stWidgetLabel"],
        label[data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] span,
        .stSlider label,
        .stTextInput label,
        .stSelectbox label {
            color: #0f172a !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }
        div[data-baseweb="base-input"],
        div[data-baseweb="input"],
        .stTextInput > div,
        .stTextInput > div > div {
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
        }
        div[data-baseweb="base-input"] input,
        div[data-baseweb="input"] input,
        .stTextInput input,
        [data-testid="stTextInput"] input {
            color: #0f172a !important;
            background-color: transparent !important;
        }
        .stTextInput input::placeholder {
            color: #94a3b8 !important;
        }
        div[data-testid="stThumbValue"],
        div[data-baseweb="slider"] div {
            color: #0f172a !important;
            font-weight: 600 !important;
        }
        [data-testid="stTooltipIcon"] svg {
            fill: #64748b !important;
        }
        div[data-testid="stFormSubmitButton"] button,
        .stButton button {
            background: linear-gradient(135deg, #4361ee 0%, #3a0ca3 100%) !important;
            color: #ffffff !important;
            border: none !important;
            box-shadow: 0 4px 14px rgba(67, 97, 238, 0.35) !important;
        }
        div[data-testid="stFormSubmitButton"] button p,
        div[data-testid="stFormSubmitButton"] button span,
        .stButton button p,
        .stButton button span {
            color: #ffffff !important;
            font-weight: 600 !important;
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
