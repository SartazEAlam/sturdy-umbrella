"""
Dashboard Page
===============
Main cohort analytics dashboard with interactive filters, KPI cards,
visualizations, dynamic data-driven insights, Top/At-Risk views,
full sortable student records explorer, and CSV export.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from utils.data_processing import (
    DISPLAY_COLUMN_MAP,
    apply_anonymization,
    get_correlation_matrix,
    get_summary_stats,
    load_data,
    to_excel_bytes,
)
from utils.theme import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    FEATURE_COLS,
    SHORT_LABELS,
    TIER_HIGH_THRESHOLD,
    TIER_LOW_THRESHOLD,
    apply_base_chart_layout,
    get_chart_font_color,
    render_hero_banner,
    render_kpi_card,
)


def _format_records_table(frame):
    """Prepare a clean display DataFrame with human-friendly column names."""
    cols = [
        "student_id",
        "student_name",
        "attendance",
        "internal_marks",
        "assignment_marks",
        "previous_marks",
        "study_hours",
        "performance_score",
        "performance_category",
    ]
    return frame[cols].rename(columns=DISPLAY_COLUMN_MAP)


def render():
    """Render the Dashboard page."""
    chart_fc = get_chart_font_color()
    anonymize = st.session_state.get("anonymize_names", False)

    # --- Load data ---
    raw_df = load_data()
    if raw_df is None or raw_df.empty:
        st.warning("Unable to load `data/BTech_Student_Performance_Dataset.xlsx`. Please verify the file.")
        return

    df_full = apply_anonymization(raw_df, anonymize=anonymize)

    # --- Hero Header ---
    render_hero_banner(
        eyebrow="Analytics Overview",
        title="Student Performance Dashboard",
        subtitle="Interactive overview of the BTech student cohort — filter, uncover academic trends, flag at-risk students, and export reports.",
        badges=[
            ("Cohort", f"{len(df_full)} Students"),
            ("Source", "Excel XLSX"),
            ("Privacy", "Anonymized" if anonymize else "Named"),
        ],
    )

    # ================================================================
    # INTERACTIVE COHORT FILTERS
    # ================================================================
    with st.expander("🔎 Filter Cohort", expanded=False):
        f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 1.5, 1.5])
        with f_col1:
            search_q = st.text_input(
                "Search Student ID or Name",
                placeholder="e.g., STU004 or MUSKAAN",
                key="dash_search",
            )
        with f_col2:
            selected_tiers = st.multiselect(
                "Performance Category",
                options=CATEGORY_ORDER,
                default=CATEGORY_ORDER,
                key="dash_tiers",
            )
        with f_col3:
            att_min, att_max = float(df_full["attendance"].min()), float(df_full["attendance"].max())
            att_range = st.slider(
                "Attendance Range (%)",
                min_value=0.0,
                max_value=100.0,
                value=(round(att_min, 0), round(att_max, 0)),
                step=1.0,
                key="dash_att",
            )
        with f_col4:
            sh_min = float(df_full["study_hours"].min())
            sh_max = float(df_full["study_hours"].max())
            sh_range = st.slider(
                "Study Hours Range",
                min_value=0.0,
                max_value=12.0,
                value=(max(0.0, float(int(sh_min))), min(12.0, float(int(sh_max) + 1))),
                step=0.5,
                key="dash_sh",
            )

    df = df_full.copy()
    if selected_tiers:
        df = df[df["performance_category"].isin(selected_tiers)]
    else:
        df = df.iloc[0:0]

    df = df[
        (df["attendance"] >= att_range[0]) & (df["attendance"] <= att_range[1])
        & (df["study_hours"] >= sh_range[0]) & (df["study_hours"] <= sh_range[1])
    ]
    if search_q and search_q.strip():
        q = search_q.strip().lower()
        df = df[
            df["student_id"].str.lower().str.contains(q, na=False)
            | df["student_name"].str.lower().str.contains(q, na=False)
        ]

    if df.empty:
        st.info("No student records match the current filters. Adjust your search or slider ranges.")
        return

    is_filtered = len(df) != len(df_full)
    if is_filtered:
        st.caption(f"Showing **{len(df)}** of **{len(df_full)}** students matching active filters.")

    stats = get_summary_stats(df)

    # ================================================================
    # KPI CARDS
    # ================================================================
    total = stats["total_students"]
    high_pct = round(stats["high_performers"] / total * 100, 1) if total else 0.0
    low_pct = round(stats["low_performers"] / total * 100, 1) if total else 0.0

    kpi_data = [
        ("👥", "Students Shown", str(total), f"of {len(df_full)} total" if is_filtered else "Full BTech cohort", "kpi-blue"),
        ("📋", "Avg Attendance", f"{stats['avg_attendance']}%", f"Min {df['attendance'].min():.1f}% · Max {df['attendance'].max():.1f}%", "kpi-teal"),
        ("🎯", "Avg Performance Score", f"{stats['avg_performance_score']}", f"Internal {stats['avg_internal_marks']} · Prev {stats['avg_previous_marks']}", "kpi-orange"),
        ("⏰", "Avg Study Hours", f"{stats['avg_study_hours']} hrs", f"Median {df['study_hours'].median():.1f} hrs/day", "kpi-amber"),
        ("🏆", "High / At-Risk", f"{stats['high_performers']} / {stats['low_performers']}", f"High {high_pct}% · Low {low_pct}%", "kpi-green"),
    ]

    kpi_cols = st.columns(5)
    for col, (icon, label, value, sub, css_class) in zip(kpi_cols, kpi_data):
        with col:
            render_kpi_card(icon, label, value, sub, css_class)

    st.markdown("<br>", unsafe_allow_html=True)

    # ================================================================
    # CHARTS — ROW 1
    # ================================================================
    chart_col1, chart_col2 = st.columns([1, 1.35])

    with chart_col1:
        st.markdown('<p class="section-header">Performance Distribution</p>', unsafe_allow_html=True)
        cat_counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
        fig_donut = go.Figure(data=[go.Pie(
            labels=cat_counts.index,
            values=cat_counts.values,
            hole=0.52,
            sort=False,
            marker=dict(colors=[CATEGORY_COLORS[c] for c in cat_counts.index]),
            textinfo="label+percent",
            textfont=dict(size=13, color=chart_fc),
            hovertemplate="<b>%{label}</b><br>Students: %{value}<br>Share: %{percent}<extra></extra>",
        )])
        apply_base_chart_layout(fig_donut, height=360, margin=dict(t=20, b=45, l=20, r=20))
        fig_donut.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
            annotations=[dict(
                text=f"<b>{total}</b><br>Students",
                x=0.5, y=0.5, font_size=15, font_color=chart_fc, showarrow=False,
            )],
        )
        st.plotly_chart(fig_donut, width="stretch", theme=None)

    with chart_col2:
        st.markdown('<p class="section-header">Average Academic Metrics by Tier</p>', unsafe_allow_html=True)
        metrics_cols = ["attendance", "internal_marks", "assignment_marks", "previous_marks", "performance_score"]
        grouped = df.groupby("performance_category")[metrics_cols].mean().reindex(CATEGORY_ORDER)
        present_tiers = [t for t in CATEGORY_ORDER if t in grouped.index and grouped.loc[t].notna().any()]

        fig_marks = go.Figure()
        for cat in present_tiers:
            vals = grouped.loc[cat]
            fig_marks.add_trace(go.Bar(
                name=cat,
                x=[SHORT_LABELS[c] for c in metrics_cols],
                y=[round(float(v), 1) for v in vals.values],
                marker_color=CATEGORY_COLORS[cat],
                text=[f"{v:.1f}" for v in vals.values],
                textposition="outside",
                textfont=dict(color=chart_fc, size=10),
            ))
        apply_base_chart_layout(fig_marks, height=360, margin=dict(t=25, b=60, l=45, r=20))
        fig_marks.update_layout(
            barmode="group",
            yaxis_title="Average (0–100)",
            yaxis=dict(range=[0, 112]),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_marks, width="stretch", theme=None)

    # ================================================================
    # CHARTS — ROW 2
    # ================================================================
    chart_col3, chart_col4 = st.columns([1.25, 1])

    with chart_col3:
        st.markdown('<p class="section-header">Performance Score Distribution & Thresholds</p>', unsafe_allow_html=True)
        fig_hist = px.histogram(
            df,
            x="performance_score",
            color="performance_category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"performance_category": CATEGORY_ORDER},
            nbins=20,
            labels={"performance_score": "Performance Score", "performance_category": "Tier"},
            opacity=0.85,
            barmode="stack",
        )
        fig_hist.add_vline(
            x=TIER_LOW_THRESHOLD, line_dash="dash", line_color="#f43f5e",
            annotation_text="Low/Med (50)", annotation_position="top left",
            annotation_font_color=chart_fc,
        )
        fig_hist.add_vline(
            x=TIER_HIGH_THRESHOLD, line_dash="dash", line_color="#10b981",
            annotation_text="Med/High (75)", annotation_position="top right",
            annotation_font_color=chart_fc,
        )
        apply_base_chart_layout(fig_hist, height=340, margin=dict(t=35, b=55, l=45, r=20))
        fig_hist.update_layout(
            yaxis_title="Students",
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title_text=""),
        )
        st.plotly_chart(fig_hist, width="stretch", theme=None)

    with chart_col4:
        st.markdown('<p class="section-header">Average Study Hours by Tier</p>', unsafe_allow_html=True)
        sh_grouped = df.groupby("performance_category")["study_hours"].mean().reindex(CATEGORY_ORDER).dropna()
        fig_sh = go.Figure()
        fig_sh.add_trace(go.Bar(
            x=list(sh_grouped.index),
            y=[round(float(v), 2) for v in sh_grouped.values],
            marker_color=[CATEGORY_COLORS[c] for c in sh_grouped.index],
            text=[f"{v:.1f} hrs/day" for v in sh_grouped.values],
            textposition="outside",
            textfont=dict(color=chart_fc, size=12),
        ))
        max_sh = float(sh_grouped.max()) if not sh_grouped.empty else 8.0
        apply_base_chart_layout(fig_sh, height=340, margin=dict(t=35, b=45, l=45, r=20))
        fig_sh.update_layout(
            yaxis_title="Hours per Day",
            yaxis=dict(range=[0, max_sh * 1.32]),
            xaxis_title="Performance Tier",
        )
        st.plotly_chart(fig_sh, width="stretch", theme=None)

    # ================================================================
    # DYNAMIC DATA-DRIVEN INSIGHTS
    # ================================================================
    st.markdown('<p class="section-header">💡 Live Cohort Insights</p>', unsafe_allow_html=True)

    # Compute real correlations safely (require >= 3 rows with variance)
    strongest_text = "Insufficient variation in the current filtered view to rank correlations."
    if len(df) >= 3 and df["performance_score"].std() > 0:
        corr = get_correlation_matrix(df)["performance_score"].drop("performance_score").dropna()
        if not corr.empty:
            corr_sorted = corr.sort_values(ascending=False)
            top1_col, top1_val = corr_sorted.index[0], float(corr_sorted.iloc[0])
            top2_col, top2_val = (corr_sorted.index[1], float(corr_sorted.iloc[1])) if len(corr_sorted) > 1 else (None, 0.0)
            second_part = f", followed by <b>{SHORT_LABELS[top2_col]}</b> (r = {top2_val:.2f})" if top2_col else ""
            strongest_text = (
                f"<b>{SHORT_LABELS[top1_col]}</b> shows the strongest correlation with Performance Score "
                f"(r = <b>{top1_val:.2f}</b>){second_part}."
            )

    high_df = df[df["performance_category"] == "High"]
    low_df = df[df["performance_category"] == "Low"]
    low_att_df = df[df["attendance"] < 60.0]
    low_att_risk_pct = (
        round((low_att_df["performance_category"] == "Low").mean() * 100, 1)
        if not low_att_df.empty else 0.0
    )

    high_text = (
        f"<b>{len(high_df)}</b> students ({high_pct}%) sit in the High tier (score ≥ 75), "
        f"averaging <b>{high_df['attendance'].mean():.1f}%</b> attendance and "
        f"<b>{high_df['study_hours'].mean():.1f} hrs/day</b> study time."
        if not high_df.empty else "No High-tier students in the current filtered view."
    )
    risk_text = (
        f"<b>{len(low_df)}</b> students ({low_pct}%) are in the Low / At-Risk tier (score &lt; 50). "
        f"Among students with attendance &lt; 60% (n={len(low_att_df)}), "
        f"<b>{low_att_risk_pct}%</b> fall into the Low tier."
        if not low_df.empty else "No Low-tier (At-Risk) students in the current filtered view."
    )

    ins_cols = st.columns(3)
    insight_cards = [
        ("🏆 High Performer Profile", "#10b981", high_text),
        ("📈 Strongest Predictors", "#f59e0b", strongest_text),
        ("⚠️ Early Warning Signal", "#f43f5e", risk_text),
    ]
    for col, (title, accent, body) in zip(ins_cols, insight_cards):
        with col:
            st.markdown(
                f'<div class="kpi-card" style="--kpi-accent: {accent}; text-align: left; justify-content: flex-start;">'
                f'<div style="font-weight: 700; color: {accent}; font-size: 0.94rem; margin-bottom: 0.4rem;">{title}</div>'
                f'<div style="font-size: 0.87rem; color: var(--text-secondary); line-height: 1.55;">{body}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ================================================================
    # STUDENT RECORDS EXPLORER
    # ================================================================
    st.markdown('<p class="section-header">📋 Student Records Explorer</p>', unsafe_allow_html=True)

    tab_all, tab_top, tab_risk = st.tabs([
        f"All Filtered ({len(df)})",
        f"Top Performers ({min(15, len(high_df)) if not high_df.empty else 0})",
        f"At-Risk Watchlist ({len(low_df)})",
    ])

    col_cfg = {
        "Attendance (%)": st.column_config.NumberColumn(format="%.1f%%"),
        "Internal Marks": st.column_config.NumberColumn(format="%.1f"),
        "Assignment Marks": st.column_config.NumberColumn(format="%.1f"),
        "Previous Marks": st.column_config.NumberColumn(format="%.1f"),
        "Study Hours": st.column_config.NumberColumn(format="%.1f hrs"),
        "Performance Score": st.column_config.ProgressColumn(
            "Performance Score", min_value=0, max_value=100, format="%.1f"
        ),
    }

    with tab_all:
        export_df = _format_records_table(df)
        st.dataframe(export_df, hide_index=True, column_config=col_cfg, width="stretch", height=380)
        dl1, dl2, _ = st.columns([1.2, 1.2, 2])
        with dl1:
            st.download_button(
                "⬇️ Download Filtered (CSV)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="btech_student_records_filtered.csv",
                mime="text/csv",
                key="dash_dl_all_csv",
            )
        xlsx_all = to_excel_bytes(export_df, sheet_name="Filtered Students")
        if xlsx_all is not None:
            with dl2:
                st.download_button(
                    "📗 Download Filtered (XLSX)",
                    data=xlsx_all,
                    file_name="btech_student_records_filtered.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dash_dl_all_xlsx",
                )

    with tab_top:
        if high_df.empty:
            st.info("No High-performing students match the current filters.")
        else:
            top_df = _format_records_table(
                high_df.sort_values("performance_score", ascending=False).head(15)
            )
            st.dataframe(top_df, hide_index=True, column_config=col_cfg, width="stretch")

    with tab_risk:
        if low_df.empty:
            st.success("No At-Risk (Low-tier) students match the current filters.")
        else:
            risk_df = _format_records_table(
                low_df.sort_values("performance_score", ascending=True)
            )
            st.dataframe(risk_df, hide_index=True, column_config=col_cfg, width="stretch")
            rdl1, rdl2, _ = st.columns([1.2, 1.2, 2])
            with rdl1:
                st.download_button(
                    "⬇️ Download At-Risk (CSV)",
                    data=risk_df.to_csv(index=False).encode("utf-8"),
                    file_name="btech_at_risk_students.csv",
                    mime="text/csv",
                    key="dash_dl_risk_csv",
                )
            xlsx_risk = to_excel_bytes(risk_df, sheet_name="At-Risk Watchlist")
            if xlsx_risk is not None:
                with rdl2:
                    st.download_button(
                        "📗 Download At-Risk (XLSX)",
                        data=xlsx_risk,
                        file_name="btech_at_risk_students.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="dash_dl_risk_xlsx",
                    )
