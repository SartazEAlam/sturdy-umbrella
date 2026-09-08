"""
Student Prediction Page
========================
Input form for student academic data, rule-based prediction,
result display with score breakdown and radar chart.
"""

import streamlit as st
import plotly.graph_objects as go
from utils.prediction import predict_performance


# ------------------------------------------------------------------
# Category styling
# ------------------------------------------------------------------
CATEGORY_STYLES = {
    "High": {"color": "#06d6a0", "emoji": "🟢", "bg": "linear-gradient(135deg, #0a2618 0%, #151821 100%)"},
    "Medium": {"color": "#ffd166", "emoji": "🟡", "bg": "linear-gradient(135deg, #2b1f06 0%, #151821 100%)"},
    "Low": {"color": "#ef476f", "emoji": "🔴", "bg": "linear-gradient(135deg, #2c0e14 0%, #151821 100%)"},
}

from utils.theme import get_chart_template, get_chart_font_color


def render():
    """Render the Student Prediction page."""

    # --- Header ---
    st.markdown('<p class="main-header">🎯 Predict Student Performance</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="main-subtitle">'
        'Enter academic information to estimate the student\'s performance category.'
        '</p>',
        unsafe_allow_html=True,
    )

    # --- Prototype notice ---
    st.markdown(
        '<div class="prototype-banner">'
        '⚠️ Prototype Mode — Using rule-based prediction. '
        'ML models will be integrated in the next phase.'
        '</div>',
        unsafe_allow_html=True,
    )

    # ================================================================
    # DEMO PRESET LOADER (Quick-test for presentations & reviews)
    # ================================================================
    demo_profiles = {
        "Custom Input (Manual)": {
            "sid": "", "att": 75, "im": 65, "am": 70, "pm": 60, "sh": 3.5
        },
        "🟢 High Performer Sample (STU001: 92% Att, 85 Marks, 5.0h Study)": {
            "sid": "STU001", "att": 92, "im": 85, "am": 88, "pm": 84, "sh": 5.0
        },
        "🟡 Medium Performer Sample (STU023: 72% Att, 64 Marks, 3.5h Study)": {
            "sid": "STU023", "att": 72, "im": 64, "am": 68, "pm": 62, "sh": 3.5
        },
        "🔴 Low Performer / At-Risk Sample (STU045: 42% Att, 38 Marks, 1.5h Study)": {
            "sid": "STU045", "att": 42, "im": 38, "am": 45, "pm": 40, "sh": 1.5
        },
    }

    selected_profile_name = st.selectbox(
        "💡 Quick Demo Profile (Select to pre-fill sliders or customize manually)",
        options=list(demo_profiles.keys()),
        index=0,
        help="Select a benchmark student profile to instantly populate realistic academic records for demonstration.",
    )
    profile_data = demo_profiles[selected_profile_name]

    # ================================================================
    # INPUT FORM
    # ================================================================
    st.markdown('<p class="section-header">📝 Academic Information</p>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        # Row 1: Student ID (Optional report reference)
        student_id = st.text_input(
            "Student Identifier / Name (Optional)",
            value=profile_data["sid"],
            placeholder="e.g., STU001 or Jane Doe",
            help="Optional identifier to label the student performance report.",
        )

        # Row 2: Attendance and Internal Marks
        col1, col2 = st.columns(2)
        with col1:
            attendance = st.slider(
                "Attendance (%)",
                min_value=0,
                max_value=100,
                value=int(profile_data["att"]),
                step=1,
                help="Student's attendance percentage (0–100).",
            )
        with col2:
            internal_marks = st.slider(
                "Internal Examination Marks",
                min_value=0,
                max_value=100,
                value=int(profile_data["im"]),
                step=1,
                help="Internal exam marks (0–100).",
            )

        # Row 3: Assignment and Previous Marks
        col3, col4 = st.columns(2)
        with col3:
            assignment_marks = st.slider(
                "Assignment Marks",
                min_value=0,
                max_value=100,
                value=int(profile_data["am"]),
                step=1,
                help="Assignment marks (0–100).",
            )
        with col4:
            previous_marks = st.slider(
                "Previous Examination Marks",
                min_value=0,
                max_value=100,
                value=int(profile_data["pm"]),
                step=1,
                help="Previous exam marks (0–100).",
            )

        # Row 4: Study Hours (Realistic 0 to 8 hours/day scale)
        study_hours = st.slider(
            "Study Hours per Day",
            min_value=0.0,
            max_value=8.0,
            value=float(profile_data["sh"]),
            step=0.5,
            help="Average daily study hours outside class (Target: 4–6 hrs/day).",
        )

        # Submit button
        submitted = st.form_submit_button(
            "🔍 Predict Performance",
            width="stretch",
        )

    # ================================================================
    # PREDICTION RESULT
    # ================================================================
    if submitted:
        # --- Run prediction ---
        category, score, details = predict_performance(
            attendance, internal_marks, assignment_marks,
            previous_marks, study_hours,
        )

        style = CATEGORY_STYLES[category]
        sid_display = student_id.strip() if student_id and student_id.strip() else "—"

        st.markdown("<br>", unsafe_allow_html=True)

        # ---- Result Card ----
        sid_badge = f'<span style="font-size: 0.95rem; font-weight: 500; opacity: 0.85;">Student ID: <b>{sid_display}</b> &nbsp;•&nbsp; </span>' if sid_display != "—" else ""
        st.markdown(
            f"""
            <div class="result-card {category.lower()}">
                <div class="result-label">Predicted Performance Category</div>
                <div class="result-value {category.lower()}">{style['emoji']} {category.upper()}</div>
                <div class="result-score">{sid_badge}Composite Performance Score: <b>{score} / 100</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---- Interpretation ----
        st.markdown('<p class="section-header">💡 Performance Summary & Recommendations</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="info-box">{details["interpretation"]}</div>',
            unsafe_allow_html=True,
        )

        # ================================================================
        # VISUALIZATION — Radar Chart
        # ================================================================
        st.markdown('<p class="section-header">📈 Student Profile Visualization</p>', unsafe_allow_html=True)

        viz_col1, viz_col2 = st.columns([3, 2])

        with viz_col1:
            # Radar chart of academic factors
            categories_list = ["Attendance", "Internal Marks", "Assignment Marks", "Previous Marks", "Study Hours (% of 6h goal)"]
            values = [
                attendance,
                internal_marks,
                assignment_marks,
                previous_marks,
                details["study_hours_normalized"],
            ]
            # Close the radar polygon
            categories_list_closed = categories_list + [categories_list[0]]
            values_closed = values + [values[0]]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=values_closed,
                theta=categories_list_closed,
                fill="toself",
                fillcolor=f"rgba({_hex_to_rgb(style['color'])}, 0.15)",
                line=dict(color=style["color"], width=2),
                marker=dict(size=6, color=style["color"]),
                name="Student",
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100]),
                ),
                showlegend=False,
                template=get_chart_template(),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                margin=dict(t=40, b=40, l=60, r=60),
                font=dict(color=get_chart_font_color()),
            )
            st.plotly_chart(fig_radar)

        with viz_col2:
            # Weighted contribution bar chart
            st.markdown('<p class="section-header" style="margin-top:0; font-size:1.05rem; border-bottom:none;">Weighted Contributions</p>', unsafe_allow_html=True)

            contributions = details["weighted_contributions"]
            fig_contrib = go.Figure()
            fig_contrib.add_trace(go.Bar(
                x=list(contributions.values()),
                y=list(contributions.keys()),
                orientation="h",
                marker_color=[
                    "#4361ee", "#4361ee", "#4895ef", "#4895ef", "#7209b7"
                ],
                text=[f"{v:.1f}" for v in contributions.values()],
                textposition="outside",
                textfont=dict(color=get_chart_font_color()),
            ))
            fig_contrib.update_layout(
                template=get_chart_template(),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                margin=dict(t=20, b=20, l=10, r=40),
                xaxis_title="Contribution to Score",
                xaxis=dict(range=[0, 30]),
                yaxis=dict(autorange="reversed"),
                font=dict(color=get_chart_font_color()),
            )
            st.plotly_chart(fig_contrib)


def _hex_to_rgb(hex_color):
    """Convert hex color string to comma-separated RGB values."""
    try:
        hex_color = hex_color.lstrip("#")
        if len(hex_color) == 6:
            r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
            return f"{r}, {g}, {b}"
    except Exception:
        pass
    return "67, 97, 238"
