"""
Performance Analysis Page
==========================
Comprehensive exploratory data analysis (EDA) of the BTech Excel dataset,
organized into clean tabs covering all five academic factors, quality checks,
interactive scatter exploration, correlations, tier comparison, outliers,
and early-warning threshold analysis.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.data_processing import (
    DISPLAY_COLUMN_MAP,
    apply_anonymization,
    get_correlation_matrix,
    get_data_quality_report,
    get_iqr_outliers,
    load_data,
    load_dataset_notes,
)
from utils.theme import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    FEATURE_COLS,
    FEATURE_LABELS,
    SHORT_LABELS,
    TIER_HIGH_THRESHOLD,
    TIER_LOW_THRESHOLD,
    apply_base_chart_layout,
    get_chart_font_color,
    get_kpi_card_style,
    render_hero_banner,
)


def render():
    """Render the Performance Analysis page."""
    chart_fc = get_chart_font_color()
    anonymize = st.session_state.get("anonymize_names", False)

    raw_df = load_data()
    if raw_df is None or raw_df.empty:
        st.warning("Unable to load `data/BTech_Student_Performance_Dataset.xlsx`.")
        return

    render_hero_banner(
        eyebrow="Exploratory Analysis",
        title="Performance Analysis & EDA",
        subtitle="Deep statistical exploration across all 145 BTech student records, five academic predictors, correlations, and outliers.",
        badges=[
            ("Records", f"{len(raw_df)}"),
            ("Predictors", "5 Features"),
            ("Views", "5 Tabs"),
        ],
    )

    st.markdown(
        '<div class="note-banner">'
        'ℹ️ <strong>Dataset Transparency (from Workbook Notes):</strong> Academic values in '
        '<code>BTech_Student_Performance_Dataset.xlsx</code> are synthetically generated for '
        'demonstration and project evaluation — they are not verified institutional records.'
        '</div>',
        unsafe_allow_html=True,
    )

    df_full = apply_anonymization(raw_df, anonymize=anonymize)

    # Optional tier filter
    tier_filter = st.multiselect(
        "Filter tiers across charts (defaults to all tiers)",
        options=CATEGORY_ORDER,
        default=CATEGORY_ORDER,
        key="eda_tier_filter",
    )
    df = df_full[df_full["performance_category"].isin(tier_filter)] if tier_filter else df_full.iloc[0:0]
    if df.empty:
        st.info("Select at least one performance category to view analysis.")
        return

    tab_overview, tab_factors, tab_scatter, tab_corr, tab_tiers = st.tabs([
        "📊 Overview & Data Quality",
        "📚 All Academic Factors",
        "🔎 Relationships & Scatter",
        "🔗 Correlations & Importance",
        "⚖️ Tier Comparison & Outliers",
    ])

    # ================================================================
    # TAB 1: OVERVIEW, DESCRIPTIVE STATS & DATA QUALITY
    # ================================================================
    with tab_overview:
        cat_counts = df["performance_category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
        dist_cols = st.columns(3)
        for col, cat in zip(dist_cols, CATEGORY_ORDER):
            count = int(cat_counts.get(cat, 0))
            pct = round(count / len(df) * 100, 1) if len(df) else 0.0
            css_class, dot = get_kpi_card_style(cat)
            with col:
                st.markdown(
                    f'<div class="kpi-card {css_class}" style="padding: 1rem;">'
                    f'<div class="kpi-label">{dot} {cat} Performers</div>'
                    f'<div class="kpi-value" style="font-size: 1.55rem;">{count} '
                    f'<span style="font-size:0.95rem; color:var(--text-secondary); font-weight:500;">({pct}%)</span></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        c1, c2 = st.columns(2)
        with c1:
            fig_bar = go.Figure(go.Bar(
                x=cat_counts.index,
                y=cat_counts.values,
                marker_color=[CATEGORY_COLORS[c] for c in cat_counts.index],
                text=cat_counts.values,
                textposition="outside",
                textfont=dict(size=13, color=chart_fc),
            ))
            apply_base_chart_layout(fig_bar, height=340, margin=dict(t=40, b=40, l=45, r=20))
            fig_bar.update_layout(title="Student Count by Performance Tier", yaxis_title="Students")
            st.plotly_chart(fig_bar, width="stretch", theme=None)

        with c2:
            fig_score = px.histogram(
                df,
                x="performance_score",
                color="performance_category",
                color_discrete_map=CATEGORY_COLORS,
                category_orders={"performance_category": CATEGORY_ORDER},
                nbins=22,
                opacity=0.85,
                barmode="stack",
                labels={"performance_score": "Performance Score", "performance_category": "Tier"},
            )
            fig_score.add_vline(x=TIER_LOW_THRESHOLD, line_dash="dash", line_color="#f43f5e", annotation_text="50", annotation_font_color=chart_fc)
            fig_score.add_vline(x=TIER_HIGH_THRESHOLD, line_dash="dash", line_color="#10b981", annotation_text="75", annotation_font_color=chart_fc)
            apply_base_chart_layout(fig_score, height=340, margin=dict(t=40, b=55, l=45, r=20))
            fig_score.update_layout(
                title="Performance Score Distribution",
                yaxis_title="Students",
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title_text=""),
            )
            st.plotly_chart(fig_score, width="stretch", theme=None)

        st.markdown('<p class="section-header">📐 Descriptive Statistics</p>', unsafe_allow_html=True)
        num_cols = FEATURE_COLS + ["performance_score"]
        desc = df[num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
        desc.index = [DISPLAY_COLUMN_MAP.get(i, i) for i in desc.index]
        desc.columns = ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max"]
        st.dataframe(desc, width="stretch")

        st.markdown('<p class="section-header">✅ Data Quality &amp; Workbook Integrity (Full Dataset)</p>', unsafe_allow_html=True)
        qr = get_data_quality_report(df_full)
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("Valid Records", f"{qr['valid_rows']} / {qr['raw_rows']}")
        q2.metric("Missing Values", qr["missing_values_raw"])
        q3.metric("Duplicate IDs", qr["duplicate_ids"])
        q4.metric("Threshold Mismatches", qr["threshold_mismatches"])
        q5.metric("Formula Check MAE", f"{qr['formula_mae']:.3f}")

        if qr["homoglyphs_normalized"] > 0:
            st.caption(
                f"🔧 Note: {qr['homoglyphs_normalized']} student name(s) contained Greek homoglyph characters "
                "(e.g., `Τ`, `Α`, `Ι` in `STU011` and `STU049`) and were normalized to Latin ASCII in memory "
                "for consistent display and search — the original `.xlsx` file remains unmodified."
            )

        bounds = qr["tier_bounds"]
        if bounds["low_max"] is not None and bounds["medium_min"] is not None:
            st.caption(
                f"📏 Observed score gaps: Low max **{bounds['low_max']}** → Medium min **{bounds['medium_min']}** "
                f"(gap {bounds['medium_min'] - bounds['low_max']:.1f} pts) · "
                f"Medium max **{bounds['medium_max']}** → High min **{bounds['high_min']}** "
                f"(gap {bounds['high_min'] - bounds['medium_max']:.1f} pts)."
            )

        notes = load_dataset_notes()
        if notes:
            with st.expander("📄 View Workbook 'Dataset Notes' Sheet"):
                notes_df = pd.DataFrame(notes, columns=["Topic", "Note"])
                st.dataframe(notes_df, hide_index=True, width="stretch")

    # ================================================================
    # TAB 2: ALL FIVE ACADEMIC FACTORS
    # ================================================================
    with tab_factors:
        chosen_factor = st.selectbox(
            "Select Academic Factor to Inspect",
            options=FEATURE_COLS,
            format_func=lambda c: FEATURE_LABELS[c],
            key="eda_factor_focus",
        )
        fc1, fc2 = st.columns(2)
        with fc1:
            fig_box = px.box(
                df,
                x="performance_category",
                y=chosen_factor,
                color="performance_category",
                color_discrete_map=CATEGORY_COLORS,
                category_orders={"performance_category": CATEGORY_ORDER},
                labels={chosen_factor: FEATURE_LABELS[chosen_factor], "performance_category": "Tier"},
                points="all",
            )
            apply_base_chart_layout(fig_box, height=380, margin=dict(t=40, b=40, l=50, r=20))
            fig_box.update_layout(showlegend=False, title=f"{SHORT_LABELS[chosen_factor]} Box Plot by Tier")
            st.plotly_chart(fig_box, width="stretch", theme=None)

        with fc2:
            fig_violin = px.violin(
                df,
                x="performance_category",
                y=chosen_factor,
                color="performance_category",
                color_discrete_map=CATEGORY_COLORS,
                category_orders={"performance_category": CATEGORY_ORDER},
                labels={chosen_factor: FEATURE_LABELS[chosen_factor], "performance_category": "Tier"},
                box=True,
            )
            apply_base_chart_layout(fig_violin, height=380, margin=dict(t=40, b=40, l=50, r=20))
            fig_violin.update_layout(showlegend=False, title=f"{SHORT_LABELS[chosen_factor]} Violin Distribution")
            st.plotly_chart(fig_violin, width="stretch", theme=None)

        st.markdown('<p class="section-header">All 5 Predictors Overview (Overlaid Histograms)</p>', unsafe_allow_html=True)
        for pair in [FEATURE_COLS[:2], FEATURE_COLS[2:4], FEATURE_COLS[4:]]:
            cols = st.columns(len(pair))
            for col_ui, feat in zip(cols, pair):
                with col_ui:
                    fig_h = px.histogram(
                        df,
                        x=feat,
                        color="performance_category",
                        color_discrete_map=CATEGORY_COLORS,
                        category_orders={"performance_category": CATEGORY_ORDER},
                        nbins=18,
                        barmode="overlay",
                        opacity=0.68,
                        labels={feat: FEATURE_LABELS[feat], "performance_category": "Tier"},
                    )
                    apply_base_chart_layout(fig_h, height=290, margin=dict(t=35, b=55, l=45, r=15))
                    fig_h.update_layout(
                        title=SHORT_LABELS[feat],
                        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5, title_text=""),
                    )
                    st.plotly_chart(fig_h, width="stretch", theme=None)

    # ================================================================
    # TAB 3: INTERACTIVE SCATTER EXPLORER
    # ================================================================
    with tab_scatter:
        s1, s2, s3 = st.columns([1.2, 1.2, 0.8])
        all_axes = FEATURE_COLS + ["performance_score"]
        with s1:
            x_axis = st.selectbox("X Axis", options=all_axes, index=all_axes.index("study_hours"), format_func=lambda c: FEATURE_LABELS[c], key="eda_x")
        with s2:
            y_axis = st.selectbox("Y Axis", options=all_axes, index=all_axes.index("performance_score"), format_func=lambda c: FEATURE_LABELS[c], key="eda_y")
        with s3:
            show_trend = st.toggle("OLS Trendline", value=True, key="eda_trend")

        scatter_kwargs = dict(
            data_frame=df,
            x=x_axis,
            y=y_axis,
            color="performance_category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"performance_category": CATEGORY_ORDER},
            hover_data=["student_id", "student_name", "performance_score"],
            labels={x_axis: FEATURE_LABELS[x_axis], y_axis: FEATURE_LABELS[y_axis], "performance_category": "Tier"},
            opacity=0.82,
        )
        fig_sc = None
        if show_trend and len(df) >= 4 and x_axis != y_axis:
            try:
                fig_sc = px.scatter(**scatter_kwargs, trendline="ols")
            except Exception:
                fig_sc = px.scatter(**scatter_kwargs)
        else:
            fig_sc = px.scatter(**scatter_kwargs)

        apply_base_chart_layout(fig_sc, height=470, margin=dict(t=40, b=55, l=55, r=20))
        fig_sc.update_layout(
            title=f"{SHORT_LABELS[x_axis]} vs {SHORT_LABELS[y_axis]}",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""),
        )
        st.plotly_chart(fig_sc, width="stretch", theme=None)

        if x_axis != y_axis and len(df) >= 3 and df[x_axis].std() > 0 and df[y_axis].std() > 0:
            r_val = float(df[x_axis].corr(df[y_axis]))
            strength = "very strong" if abs(r_val) >= 0.8 else ("strong" if abs(r_val) >= 0.6 else ("moderate" if abs(r_val) >= 0.4 else "weak"))
            st.info(f"Observed Pearson correlation between **{SHORT_LABELS[x_axis]}** and **{SHORT_LABELS[y_axis]}**: **r = {r_val:.3f}** ({strength}).")

    # ================================================================
    # TAB 4: CORRELATIONS & IMPORTANCE
    # ================================================================
    with tab_corr:
        if len(df) < 3:
            st.info("At least 3 records are required to compute a meaningful correlation matrix.")
        else:
            corr_matrix = get_correlation_matrix(df)
            corr_disp = corr_matrix.rename(index=SHORT_LABELS, columns=SHORT_LABELS)

            cc1, cc2 = st.columns([1.25, 1])
            with cc1:
                st.markdown('<p class="section-header" style="margin-top:0;">Pearson Correlation Heatmap</p>', unsafe_allow_html=True)
                fig_hm = px.imshow(
                    corr_disp,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    labels=dict(color="r"),
                )
                apply_base_chart_layout(fig_hm, height=440, margin=dict(t=25, b=45, l=50, r=20))
                st.plotly_chart(fig_hm, width="stretch", theme=None)

            with cc2:
                st.markdown('<p class="section-header" style="margin-top:0;">Correlation with Performance Score</p>', unsafe_allow_html=True)
                perf_corr = corr_matrix["performance_score"].drop("performance_score").dropna().sort_values(ascending=False)
                fig_fc = go.Figure(go.Bar(
                    x=perf_corr.values,
                    y=[SHORT_LABELS.get(c, c) for c in perf_corr.index],
                    orientation="h",
                    marker_color=["#10b981" if v >= 0 else "#f43f5e" for v in perf_corr.values],
                    text=[f"{v:.3f}" for v in perf_corr.values],
                    textposition="outside",
                    textfont=dict(color=chart_fc, size=12),
                ))
                apply_base_chart_layout(fig_fc, height=440, margin=dict(t=25, b=45, l=20, r=55))
                fig_fc.update_layout(
                    xaxis=dict(range=[min(-0.1, float(perf_corr.min()) - 0.15), 1.12], title="Pearson r"),
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig_fc, width="stretch", theme=None)

            if not perf_corr.empty:
                top_name = SHORT_LABELS.get(perf_corr.index[0], perf_corr.index[0])
                low_name = SHORT_LABELS.get(perf_corr.index[-1], perf_corr.index[-1])
                st.markdown(
                    f'<div class="info-box">'
                    f'<strong>Key Finding:</strong> In the selected cohort, <b>{top_name}</b> exhibits the strongest '
                    f'linear association with Performance Score (r = <b>{perf_corr.iloc[0]:.3f}</b>), while '
                    f'<b>{low_name}</b> has the lowest among the five predictors (r = <b>{perf_corr.iloc[-1]:.3f}</b>). '
                    f'Note that correlation reflects statistical association rather than causal proof.'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ================================================================
    # TAB 5: TIER COMPARISON, OUTLIERS & EARLY WARNING
    # ================================================================
    with tab_tiers:
        st.markdown('<p class="section-header" style="margin-top:0;">Mean &amp; Median Comparison by Tier</p>', unsafe_allow_html=True)
        agg_cols = FEATURE_COLS + ["performance_score"]
        mean_tbl = df.groupby("performance_category")[agg_cols].mean().reindex(CATEGORY_ORDER).dropna(how="all").round(1)
        med_tbl = df.groupby("performance_category")[agg_cols].median().reindex(CATEGORY_ORDER).dropna(how="all").round(1)
        mean_tbl.columns = [DISPLAY_COLUMN_MAP[c] for c in mean_tbl.columns]
        med_tbl.columns = [DISPLAY_COLUMN_MAP[c] for c in med_tbl.columns]

        tc1, tc2 = st.columns(2)
        with tc1:
            st.caption("Tier Means")
            st.dataframe(mean_tbl, width="stretch")
        with tc2:
            st.caption("Tier Medians")
            st.dataframe(med_tbl, width="stretch")

        st.markdown('<p class="section-header">🔍 Outlier Detection (1.5 × IQR Rule)</p>', unsafe_allow_html=True)
        outlier_df = get_iqr_outliers(df)
        st.dataframe(outlier_df, hide_index=True, width="stretch")

        st.markdown('<p class="section-header">⚠️ Early-Warning Rule Simulator</p>', unsafe_allow_html=True)
        st.caption("Explore how simple attendance and study-hour thresholds flag Low-performing (At-Risk) students.")
        ew1, ew2 = st.columns(2)
        with ew1:
            att_cut = st.slider("Attendance Warning Threshold (%)", 40, 90, 60, step=1, key="ew_att")
        with ew2:
            sh_cut = st.slider("Study Hours Warning Threshold (hrs/day)", 1.0, 8.0, 4.0, step=0.2, key="ew_sh")

        flagged = df[(df["attendance"] < att_cut) | (df["study_hours"] < sh_cut)]
        actual_low = df[df["performance_category"] == "Low"]
        captured_low = flagged[flagged["performance_category"] == "Low"]
        recall_pct = (len(captured_low) / len(actual_low) * 100.0) if len(actual_low) else 0.0
        precision_pct = (len(captured_low) / len(flagged) * 100.0) if len(flagged) else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Students Flagged", f"{len(flagged)} ({len(flagged)/len(df)*100:.1f}%)")
        m2.metric("Low-Tier Recall (Captured)", f"{recall_pct:.1f}%", f"{len(captured_low)} / {len(actual_low)}")
        m3.metric("Flag Precision (Truly Low)", f"{precision_pct:.1f}%")
