"""
Dashboard Page
===============
Main overview page showing KPI cards, performance charts,
and a recent student records table.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from utils.data_processing import load_data, get_summary_stats
from utils.theme import get_chart_template, get_chart_font_color


# ------------------------------------------------------------------
# Color palette used across charts
# ------------------------------------------------------------------
CATEGORY_COLORS = {
    "High": "#06d6a0",
    "Medium": "#ffd166",
    "Low": "#ef476f",
}


def render():
    """Render the Dashboard page."""

    chart_tmpl = get_chart_template()
    chart_fc = get_chart_font_color()

    # --- Header ---
    st.markdown('<p class="main-header">📊 Student Performance Prediction & Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="main-subtitle">'
        'Analyze academic factors and predict student performance using machine learning.'
        '</p>',
        unsafe_allow_html=True,
    )

    # --- Load data ---
    df = load_data()
    if df is None or df.empty:
        st.warning("Unable to load the student dataset or dataset is empty. Please check the data file.")
        return

    stats = get_summary_stats(df)

    # ================================================================
    # KPI CARDS
    # ================================================================
    kpi_cols = st.columns(5)

    kpi_data = [
        ("👥", "Total Students", str(stats["total_students"]), "kpi-blue"),
        ("📋", "Avg Attendance", f"{stats['avg_attendance']}%", "kpi-green"),
        ("📝", "Avg Internal Marks", str(stats["avg_internal_marks"]), "kpi-orange"),
        ("⏰", "Avg Study Hours", f"{stats['avg_study_hours']} hrs", "kpi-purple"),
        ("🏆", "High Performers", str(stats["high_performers"]), "kpi-teal"),
    ]

    for col, (icon, label, value, css_class) in zip(kpi_cols, kpi_data):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card {css_class}">
                    <div class="kpi-icon">{icon}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ================================================================
    # CHARTS — Row 1 (two columns)
    # ================================================================
    chart_col1, chart_col2 = st.columns(2)

    # ---- Chart 1: Performance Distribution (Donut) ----
    with chart_col1:
        st.markdown('<p class="section-header">Performance Distribution</p>', unsafe_allow_html=True)

        category_counts = df["performance_category"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        fig_donut = go.Figure(data=[go.Pie(
            labels=category_counts.index,
            values=category_counts.values,
            hole=0.5,
            sort=False,
            marker=dict(colors=[CATEGORY_COLORS[cat] for cat in category_counts.index]),
            textinfo="label+percent",
            textfont=dict(size=13, color=chart_fc),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>",
        )])
        fig_donut.update_layout(
            template=chart_tmpl,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(t=20, b=40, l=20, r=20),
            showlegend=True,
            font=dict(color=chart_fc),
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_donut)

    # ---- Chart 2: Academic Factors by Performance Tier ----
    with chart_col2:
        st.markdown('<p class="section-header">Average Academic Marks by Tier</p>', unsafe_allow_html=True)
        marks_cols = ["attendance", "internal_marks", "assignment_marks", "previous_marks"]
        marks_labels = {
            "attendance": "Attendance (%)",
            "internal_marks": "Internal Marks",
            "assignment_marks": "Assignment",
            "previous_marks": "Previous Exam",
        }
        grouped_marks = df.groupby("performance_category")[marks_cols].mean().reindex(["High", "Medium", "Low"], fill_value=0)

        fig_marks = go.Figure()
        for cat in ["High", "Medium", "Low"]:
            fig_marks.add_trace(go.Bar(
                name=cat,
                x=[marks_labels[c] for c in marks_cols],
                y=[round(v, 1) for v in grouped_marks.loc[cat].values],
                marker_color=CATEGORY_COLORS[cat],
                text=[f"{v:.1f}" for v in grouped_marks.loc[cat].values],
                textposition="outside",
                textfont=dict(color=chart_fc, size=11),
            ))
        fig_marks.update_layout(
            barmode="group",
            template=chart_tmpl,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(t=30, b=60, l=40, r=20),
            font=dict(color=chart_fc),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            yaxis_title="Average Score (0–100)",
            yaxis=dict(range=[0, 110]),
        )
        st.plotly_chart(fig_marks)

    # ================================================================
    # CHARTS — Row 2 (two columns)
    # ================================================================
    chart_col3, chart_col4 = st.columns(2)

    # ---- Chart 3: Study Hours by Performance Tier ----
    with chart_col3:
        st.markdown('<p class="section-header">Average Study Hours by Tier</p>', unsafe_allow_html=True)
        sh_grouped = df.groupby("performance_category")["study_hours"].mean().reindex(["High", "Medium", "Low"], fill_value=0)
        fig_sh = go.Figure()
        fig_sh.add_trace(go.Bar(
            x=sh_grouped.index,
            y=[round(v, 1) for v in sh_grouped.values],
            marker_color=[CATEGORY_COLORS[c] for c in sh_grouped.index],
            text=[f"{v:.1f} hrs/day" for v in sh_grouped.values],
            textposition="outside",
            textfont=dict(color=chart_fc, size=13),
        ))
        max_sh = float(max(sh_grouped.values)) if len(sh_grouped) > 0 else 6.0
        fig_sh.update_layout(
            template=chart_tmpl,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(t=30, b=40, l=40, r=20),
            font=dict(color=chart_fc),
            yaxis_title="Hours per Day",
            yaxis=dict(range=[0, max_sh * 1.35]),
            xaxis_title="Performance Tier",
        )
        st.plotly_chart(fig_sh)

    # ---- Chart 4: Key Academic Insights ----
    with chart_col4:
        st.markdown('<p class="section-header">💡 Key Academic Findings</p>', unsafe_allow_html=True)
        cohort_high_pct = round(stats['high_performers'] / len(df) * 100, 1) if len(df) > 0 else 0
        st.markdown(
            f"""
            <div style="display: flex; flex-direction: column; gap: 0.75rem; margin-top: 0.2rem;">
                <div class="kpi-card" style="text-align: left; padding: 0.85rem 1.1rem; border-left: 4px solid #06d6a0;">
                    <div style="font-weight: 600; color: #06d6a0; font-size: 0.95rem; margin-bottom: 0.2rem;">
                        🏆 High Performer Benchmark
                    </div>
                    <div style="font-size: 0.88rem; color: var(--text-secondary); line-height: 1.4;">
                        High performers represent <b>{stats['high_performers']}</b> students ({cohort_high_pct}% of cohort), 
                        maintaining strong attendance (>80%) and 5+ daily study hours.
                    </div>
                </div>
                <div class="kpi-card" style="text-align: left; padding: 0.85rem 1.1rem; border-left: 4px solid #ffd166;">
                    <div style="font-weight: 600; color: #ffd166; font-size: 0.95rem; margin-bottom: 0.2rem;">
                        📋 Strongest Indicators
                    </div>
                    <div style="font-size: 0.88rem; color: var(--text-secondary); line-height: 1.4;">
                        Attendance and Internal Assessment marks exhibit the strongest relationship with performance tiers across all students.
                    </div>
                </div>
                <div class="kpi-card" style="text-align: left; padding: 0.85rem 1.1rem; border-left: 4px solid #ef476f;">
                    <div style="font-weight: 600; color: #ef476f; font-size: 0.95rem; margin-bottom: 0.2rem;">
                        ⚠️ Early Warning Threshold
                    </div>
                    <div style="font-size: 0.88rem; color: var(--text-secondary); line-height: 1.4;">
                        Students with attendance below 60% or studying under 2.0 hrs/day are at highest risk of falling into the Low Performance tier.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ================================================================
    # RECENT STUDENT RECORDS
    # ================================================================
    st.markdown('<p class="section-header">Recent Student Records</p>', unsafe_allow_html=True)

    # Display first 10 records with formatted columns
    display_df = df.head(10).copy()
    display_df.columns = [
        "Student ID", "Attendance (%)", "Internal Marks", "Assignment Marks",
        "Previous Marks", "Study Hours", "Performance Score", "Performance"
    ]

    st.dataframe(
        display_df,
        hide_index=True,
        column_config={
            "Attendance (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "Study Hours": st.column_config.NumberColumn(format="%.1f hrs"),
            "Performance Score": st.column_config.NumberColumn(format="%.1f"),
            "Performance": st.column_config.TextColumn(),
        },
    )
