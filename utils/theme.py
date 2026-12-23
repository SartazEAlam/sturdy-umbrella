"""
Theme & Shared Visual Constants
================================
Provides design-system tokens, reusable hero/section UI helpers, and
theme-matched Plotly styling so every page shares a cohesive, modern
look across both Dark ("Obsidian Studio") and Light ("Porcelain Studio") modes.
"""

from __future__ import annotations

import html
from typing import Iterable, Optional, Tuple

import streamlit as st


# ------------------------------------------------------------------
# Shared domain constants (harmonized modern palette)
# ------------------------------------------------------------------
CATEGORY_ORDER = ["High", "Medium", "Low"]

CATEGORY_COLORS = {
    "High": "#10b981",     # Emerald
    "Medium": "#f59e0b",   # Amber
    "Low": "#f43f5e",      # Rose
}

MODEL_COLORS = {
    "Logistic Regression": "#6366f1",  # Indigo
    "Decision Tree": "#ec4899",        # Pink
    "Random Forest": "#10b981",        # Emerald
    "SVM (RBF)": "#f59e0b",            # Amber
}

FEATURE_COLS = [
    "attendance",
    "internal_marks",
    "assignment_marks",
    "previous_marks",
    "study_hours",
]

FEATURE_LABELS = {
    "attendance": "Attendance (%)",
    "internal_marks": "Internal Marks",
    "assignment_marks": "Assignment Marks",
    "previous_marks": "Previous Marks",
    "study_hours": "Study Hours (hrs/day)",
    "performance_score": "Performance Score",
}

SHORT_LABELS = {
    "attendance": "Attendance",
    "internal_marks": "Internal Marks",
    "assignment_marks": "Assignment Marks",
    "previous_marks": "Previous Marks",
    "study_hours": "Study Hours",
    "performance_score": "Performance Score",
}

# Weights documented in the workbook's "Dataset Notes" sheet
FORMULA_WEIGHTS = {
    "attendance": 0.10,
    "internal_marks": 0.25,
    "assignment_marks": 0.20,
    "previous_marks": 0.25,
    "study_hours": 0.20,  # scaled as (study_hours / 10.0) * 100
}

STUDY_HOURS_SCALE = 10.0
TIER_LOW_THRESHOLD = 50.0
TIER_HIGH_THRESHOLD = 75.0


# ------------------------------------------------------------------
# Reusable UI Chrome Helpers (zero-indent HTML to avoid Markdown code blocks)
# ------------------------------------------------------------------
def render_hero_banner(
    eyebrow: str,
    title: str,
    subtitle: str,
    badges: Optional[Iterable[Tuple[str, str]]] = None,
) -> None:
    chips_html = ""
    if badges:
        items = [
            f'<div class="hero-chip">'
            f'<span class="hero-chip-label">{html.escape(str(lbl))}</span>'
            f'<span class="hero-chip-value">{html.escape(str(val))}</span>'
            f'</div>'
            for lbl, val in badges
        ]
        chips_html = f'<div class="hero-chips">{"".join(items)}</div>'

    markup = (
        f'<div class="hero-banner">'
        f'<div class="hero-left">'
        f'<div class="hero-eyebrow"><span class="eyebrow-dot"></span>{html.escape(eyebrow)}</div>'
        f'<div class="hero-title">{html.escape(title)}</div>'
        f'<div class="hero-subtitle">{html.escape(subtitle)}</div>'
        f'</div>'
        f'{chips_html}'
        f'</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_card(
    icon: str,
    label: str,
    value: str,
    sub: str = "",
    css_class: str = "kpi-blue",
) -> None:
    sub_html = f'<div class="kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
    markup = (
        f'<div class="kpi-card {html.escape(css_class)}">'
        f'<div class="kpi-top">'
        f'<div class="kpi-icon-badge">{icon}</div>'
        f'<div class="kpi-label">{html.escape(str(label))}</div>'
        f'</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'{sub_html}'
        f'</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Theme helpers
# ------------------------------------------------------------------
def is_dark_theme() -> bool:
    return st.session_state.get("app_theme", "🌙 Dark") == "🌙 Dark"


def get_chart_template() -> str:
    return "plotly_dark" if is_dark_theme() else "plotly_white"


def get_chart_font_color() -> str:
    return "#e2e8f0" if is_dark_theme() else "#0f172a"


def get_chart_grid_color() -> str:
    return "rgba(148, 163, 184, 0.16)" if is_dark_theme() else "rgba(15, 23, 42, 0.10)"


def get_chart_muted_color() -> str:
    return "#94a3b8" if is_dark_theme() else "#475569"


def get_kpi_card_style(category: str) -> tuple:
    styles = {
        "High": ("kpi-green", "🟢"),
        "Medium": ("kpi-amber", "🟡"),
        "Low": ("kpi-rose", "🔴"),
    }
    return styles.get(category, ("kpi-blue", "🔵"))


def get_category_badge_color(category: str) -> str:
    return CATEGORY_COLORS.get(category, "#6366f1")


def hex_to_rgb(hex_color: str) -> str:
    try:
        cleaned = hex_color.lstrip("#")
        if len(cleaned) == 6:
            return f"{int(cleaned[0:2], 16)}, {int(cleaned[2:4], 16)}, {int(cleaned[4:6], 16)}"
    except Exception:
        pass
    return "99, 102, 241"


def apply_base_chart_layout(fig, height: int = 380, margin=None):
    """
    Apply consistent transparent, high-contrast theme-aware styling to Plotly
    figures — explicitly coloring axes, ticks, legends, and polar tracks while
    preventing Plotly 7 from rendering 'undefined' on untitled charts.
    """
    dark = is_dark_theme()
    fc = get_chart_font_color()
    gc = get_chart_grid_color()
    muted = get_chart_muted_color()

    layout_updates = dict(
        template=get_chart_template(),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=margin or dict(t=38, b=45, l=45, r=20),
        font=dict(color=fc, family="Inter, Plus Jakarta Sans, sans-serif", size=12),
        legend=dict(font=dict(color=fc, size=11.5), title=dict(font=dict(color=fc))),
        hoverlabel=dict(
            bgcolor="#131928" if dark else "#ffffff",
            bordercolor="#6366f1",
            font=dict(color="#f8fafc" if dark else "#0f172a", family="Inter, sans-serif"),
        ),
    )

    # Guard against Plotly 7 auto-rendering "undefined" when title_font is set without text
    existing_title = getattr(getattr(fig.layout, "title", None), "text", None)
    if existing_title:
        layout_updates["title"] = dict(
            text=existing_title,
            font=dict(color=fc, family="Plus Jakarta Sans, Inter, sans-serif", size=14),
        )
    else:
        layout_updates["title"] = dict(text="")

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        gridcolor=gc,
        zerolinecolor=gc,
        showline=False,
        tickfont=dict(color=fc),
        title_font=dict(color=muted, size=12),
    )
    fig.update_yaxes(
        gridcolor=gc,
        zerolinecolor=gc,
        showline=False,
        tickfont=dict(color=fc),
        title_font=dict(color=muted, size=12),
    )

    # Polar (radar) charts need explicit high-contrast axis & grid colors
    if hasattr(fig.layout, "polar") and fig.layout.polar:
        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                angularaxis=dict(
                    tickfont=dict(color=fc, size=11.5),
                    gridcolor=gc,
                    linecolor=gc,
                ),
                radialaxis=dict(
                    tickfont=dict(color=muted, size=10),
                    gridcolor=gc,
                    linecolor=gc,
                ),
            )
        )

    return fig
