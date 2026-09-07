"""
Theme Utility Functions
========================
Provides theme state checking and chart styling parameters
to ensure full visibility and high contrast in both Dark and Light themes.
"""

import streamlit as st


def is_dark_theme() -> bool:
    """Return True if active theme is Dark, False if Light."""
    return st.session_state.get("app_theme", "🌙 Dark") == "🌙 Dark"


def get_chart_template() -> str:
    """Return the Plotly template matching the active theme."""
    return "plotly_dark" if is_dark_theme() else "plotly_white"


def get_chart_font_color() -> str:
    """Return primary text color for chart titles, ticks, and labels."""
    return "#f1f3f9" if is_dark_theme() else "#0f172a"


def get_chart_grid_color() -> str:
    """Return grid line color matching the active theme."""
    return "#2d323f" if is_dark_theme() else "#e2e8f0"


def get_kpi_card_style(category: str) -> tuple:
    """Return CSS class and emoji bullet for category KPI cards."""
    styles = {
        "High": ("kpi-green", "🟢"),
        "Medium": ("kpi-orange", "🟡"),
        "Low": ("kpi-purple", "🔴"),
    }
    return styles.get(category, ("kpi-blue", "🔵"))
