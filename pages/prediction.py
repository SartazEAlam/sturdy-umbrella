"""
Student Prediction Page
========================
Real ML-powered performance prediction across four workflows:
1. Single Student Prediction (persists across downloads/reruns, HTML-escaped,
   includes verified "Path to Next Tier" study plan & TXT/CSV/XLSX exports).
2. What-If Simulator (live reactive sliders, gauge, and next-tier plan).
3. Compare Students (side-by-side radar, bar & delta table vs another student
   or any tier/cohort average).
4. Batch Prediction (CSV / XLSX upload, validation, inference & CSV/XLSX export).
"""

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_processing import (
    DISPLAY_COLUMN_MAP,
    apply_anonymization,
    load_data,
    parse_uploaded_batch_file,
    to_excel_bytes,
)
from utils.ml_pipeline import get_classifier_names, get_model_metrics
from utils.prediction import (
    build_prediction_report,
    compute_next_tier_plan,
    predict_batch,
    predict_performance,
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
    hex_to_rgb,
    render_hero_banner,
)


CATEGORY_EMOJI = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def _pick_representative_presets(df: pd.DataFrame):
    presets = {
        "Custom Input (Manual)": {
            "sid": "", "name": "", "att": 72.0, "im": 60.0, "am": 60.0, "pm": 60.0, "sh": 5.5, "actual": None,
        }
    }
    for tier in CATEGORY_ORDER:
        sub = df[df["performance_category"] == tier].copy()
        if sub.empty:
            continue
        med = sub["performance_score"].median()
        sub["_dist"] = (sub["performance_score"] - med).abs()
        row = sub.sort_values("_dist").iloc[0]
        label = (
            f"{CATEGORY_EMOJI[tier]} {tier} Median Student — "
            f"{row['student_id']} ({row['student_name']}, Score {row['performance_score']:.1f})"
        )
        presets[label] = {
            "sid": str(row["student_id"]),
            "name": str(row["student_name"]),
            "att": float(row["attendance"]),
            "im": float(row["internal_marks"]),
            "am": float(row["assignment_marks"]),
            "pm": float(row["previous_marks"]),
            "sh": float(row["study_hours"]),
            "actual": str(row["performance_category"]),
            "actual_score": float(row["performance_score"]),
        }
    return presets


def _render_prediction_visuals(details: dict, attendance: float, internal: float, assignment: float, previous: float, study_hours: float, key_prefix: str = "single"):
    chart_fc = get_chart_font_color()
    cat = details["category"]
    accent = CATEGORY_COLORS.get(cat, "#6366f1")

    v1, v2, v3 = st.columns([1, 1.25, 1.1])

    with v1:
        st.markdown('<p class="section-header" style="font-size:1.03rem;">Class Probabilities</p>', unsafe_allow_html=True)
        probs = details["probabilities"]
        fig_prob = go.Figure(go.Bar(
            x=[probs[c] * 100.0 for c in CATEGORY_ORDER],
            y=CATEGORY_ORDER,
            orientation="h",
            marker_color=[CATEGORY_COLORS[c] for c in CATEGORY_ORDER],
            text=[f"{probs[c] * 100.0:.1f}%" for c in CATEGORY_ORDER],
            textposition="outside",
            textfont=dict(color=chart_fc, size=12),
        ))
        apply_base_chart_layout(fig_prob, height=320, margin=dict(t=22, b=42, l=15, r=58))
        fig_prob.update_layout(xaxis=dict(range=[0, 125], title="Probability (%)"), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_prob, width="stretch", theme=None, key=f"{key_prefix}_prob")

    with v2:
        st.markdown('<p class="section-header" style="font-size:1.03rem;">Student vs Cohort Average</p>', unsafe_allow_html=True)
        labels = ["Attendance", "Internal", "Assignment", "Previous", "Study Hrs<br>(% of 10h)"]
        student_vals = [attendance, internal, assignment, previous, details["study_hours_normalized"]]
        cohort = details.get("cohort_avg", {})
        cohort_vals = [
            cohort.get("attendance", 71.8),
            cohort.get("internal_marks", 60.4),
            cohort.get("assignment_marks", 60.4),
            cohort.get("previous_marks", 60.0),
            min(100.0, cohort.get("study_hours", 5.5) / 10.0 * 100.0),
        ]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=cohort_vals + [cohort_vals[0]],
            theta=labels + [labels[0]],
            name="Cohort Avg",
            line=dict(color="#64748b", width=2, dash="dash"),
            fill="toself",
            fillcolor="rgba(100, 116, 139, 0.14)",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=student_vals + [student_vals[0]],
            theta=labels + [labels[0]],
            name="Student",
            line=dict(color=accent, width=2.5),
            fill="toself",
            fillcolor=f"rgba({hex_to_rgb(accent)}, 0.22)",
            marker=dict(size=6, color=accent),
        ))
        apply_base_chart_layout(fig_radar, height=320, margin=dict(t=28, b=66, l=64, r=68))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(color=chart_fc)),
        )
        st.plotly_chart(fig_radar, width="stretch", theme=None, key=f"{key_prefix}_radar")

    with v3:
        st.markdown('<p class="section-header" style="font-size:1.03rem;">Score Breakdown (Weights)</p>', unsafe_allow_html=True)
        contrib = details["weighted_contributions"]
        fig_contrib = go.Figure(go.Bar(
            x=list(contrib.values()),
            y=list(contrib.keys()),
            orientation="h",
            marker_color=["#6366f1", "#8b5cf6", "#14b8a6", "#38bdf8", "#f59e0b"],
            text=[f"{v:.1f} pts" for v in contrib.values()],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=chart_fc, size=11),
        ))
        apply_base_chart_layout(fig_contrib, height=320, margin=dict(t=22, b=42, l=15, r=68))
        fig_contrib.update_layout(xaxis=dict(range=[0, 35], title="Points toward 100"), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_contrib, width="stretch", theme=None, key=f"{key_prefix}_contrib")


def _render_next_tier_plan(plan: dict):
    """Display the ML-verified 'Path to Next Tier' improvement table."""
    st.markdown('<p class="section-header">🗺️ Path to Next Tier (ML-Verified Study Plan)</p>', unsafe_allow_html=True)
    if plan["already_top"]:
        st.success(
            f"Already in the **High Performance** tier (**+{plan['margin_above_cutoff']:.1f}** points above the 75 cutoff). "
            "Focus on sustaining current habits and peer mentoring."
        )
        return

    b = plan["before"]
    a = plan["after"]
    if plan["achieved"]:
        st.markdown(
            f'<div class="success-banner">'
            f'🎯 <strong>Verified Transition by {html.escape(plan["model_used"])}:</strong> '
            f'{html.escape(b["category"])} (<b>{b["score"]:.1f}</b>, {b["confidence"]:.0f}% conf.) '
            f'&nbsp;→&nbsp; '
            f'{html.escape(a["category"])} (<b>{a["score"]:.1f}</b>, {a["confidence"]:.0f}% conf.) '
            f'using actionable current-semester improvements (historical <i>Previous Marks</i> held constant).'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(
            f"Even at realistic current-semester targets, the profile moves from **{b['category']} ({b['score']:.1f})** "
            f"to **{a['category']} ({a['score']:.1f})** — reaching **{plan['target_tier']}** also requires closing foundational "
            "gaps reflected in historical `Previous Marks`."
        )

    if plan["changes"]:
        plan_rows = [
            {
                "Actionable Lever": c["factor"],
                "Current": f"{c['current']:.1f} {c['unit']}",
                "Suggested Target": f"{c['target']:.1f} {c['unit']}",
                "Increase Needed": f"+{c['delta']:.1f} {c['unit']}",
                "Est. Score Gain": f"+{c['est_score_gain']:.1f} pts",
            }
            for c in plan["changes"]
        ]
        st.dataframe(pd.DataFrame(plan_rows), hide_index=True, width="stretch")


def _build_comparison_options(df: pd.DataFrame) -> dict:
    """Build selectable benchmark averages + all dataset students."""
    options = {
        "📊 Cohort Average (All Students)": {
            "label": "Cohort Average",
            "attendance": float(df["attendance"].mean()),
            "internal_marks": float(df["internal_marks"].mean()),
            "assignment_marks": float(df["assignment_marks"].mean()),
            "previous_marks": float(df["previous_marks"].mean()),
            "study_hours": float(df["study_hours"].mean()),
            "actual_score": float(df["performance_score"].mean()),
            "actual_tier": "Benchmark",
        }
    }
    for tier in CATEGORY_ORDER:
        sub = df[df["performance_category"] == tier]
        if not sub.empty:
            options[f"{CATEGORY_EMOJI[tier]} {tier} Tier Average (n={len(sub)})"] = {
                "label": f"{tier} Tier Avg",
                "attendance": float(sub["attendance"].mean()),
                "internal_marks": float(sub["internal_marks"].mean()),
                "assignment_marks": float(sub["assignment_marks"].mean()),
                "previous_marks": float(sub["previous_marks"].mean()),
                "study_hours": float(sub["study_hours"].mean()),
                "actual_score": float(sub["performance_score"].mean()),
                "actual_tier": tier,
            }
    for _, r in df.iterrows():
        key = f"{r['student_id']} — {r['student_name']} ({r['performance_category']}, {r['performance_score']:.1f})"
        options[key] = {
            "label": f"{r['student_id']} ({r['student_name']})",
            "attendance": float(r["attendance"]),
            "internal_marks": float(r["internal_marks"]),
            "assignment_marks": float(r["assignment_marks"]),
            "previous_marks": float(r["previous_marks"]),
            "study_hours": float(r["study_hours"]),
            "actual_score": float(r["performance_score"]),
            "actual_tier": str(r["performance_category"]),
        }
    return options


def render():
    anonymize = st.session_state.get("anonymize_names", False)
    raw_df = load_data()
    if raw_df is None or raw_df.empty:
        st.warning("Unable to load `data/BTech_Student_Performance_Dataset.xlsx`.")
        return

    df = apply_anonymization(raw_df, anonymize=anonymize)
    metrics = get_model_metrics()
    best_model = metrics["best_classifier"]
    model_names = get_classifier_names()
    best_cv_f1 = metrics["classifiers"][best_model]["cv_f1_mean"]
    best_test_acc = metrics["classifiers"][best_model]["test_accuracy"]

    render_hero_banner(
        eyebrow="ML Inference Engine",
        title="Predict Student Performance",
        subtitle="Generate real-time ML predictions, verified study plans, side-by-side comparisons, and batch scores.",
        badges=[
            ("Default Model", best_model),
            ("5-Fold CV F1", f"{best_cv_f1:.1%}"),
            ("Test Acc", f"{best_test_acc:.1%}"),
        ],
    )

    st.markdown(
        f'<div class="success-banner">'
        f'✅ <strong>Trained ML Engine Ready</strong> — Trained on <b>{metrics["n_samples"]}</b> BTech student records '
        f'with companion score regressor <b>{html.escape(metrics["best_regressor"])}</b>.'
        f'</div>',
        unsafe_allow_html=True,
    )

    tab_single, tab_whatif, tab_compare, tab_batch = st.tabs([
        "🎯 Single Prediction",
        "🧪 What-If Simulator",
        "⚖️ Compare Students",
        "📂 Batch Prediction (CSV / XLSX)",
    ])

    # ================================================================
    # TAB 1: SINGLE STUDENT PREDICTION (persistent across reruns!)
    # ================================================================
    with tab_single:
        ctl_col1, ctl_col2 = st.columns([1.2, 2])
        with ctl_col1:
            selected_model = st.selectbox(
                "Classification Model",
                options=model_names,
                index=model_names.index(best_model) if best_model in model_names else 0,
                help="Compare live predictions from any of the four trained classifiers.",
                key="pred_model_select",
            )
        with ctl_col2:
            mode = st.radio(
                "Input Source",
                options=["Manual / Tier Preset", "Load Existing Dataset Student"],
                horizontal=True,
                key="pred_input_mode",
            )

        if mode == "Manual / Tier Preset":
            presets = _pick_representative_presets(df)
            chosen_preset = st.selectbox(
                "Quick Benchmark Preset (real median student from each tier)",
                options=list(presets.keys()),
                index=0,
                key="pred_preset_select",
            )
            profile = presets[chosen_preset]
        else:
            options_map = {
                f"{r['student_id']} — {r['student_name']} ({r['performance_category']}, {r['performance_score']:.1f})": r
                for _, r in df.iterrows()
            }
            chosen_label = st.selectbox(
                "Select Student from BTech Dataset",
                options=list(options_map.keys()),
                key="pred_existing_student",
            )
            row = options_map[chosen_label]
            profile = {
                "sid": str(row["student_id"]),
                "name": str(row["student_name"]),
                "att": float(row["attendance"]),
                "im": float(row["internal_marks"]),
                "am": float(row["assignment_marks"]),
                "pm": float(row["previous_marks"]),
                "sh": float(row["study_hours"]),
                "actual": str(row["performance_category"]),
                "actual_score": float(row["performance_score"]),
            }

        form_key = f"prediction_form_{profile['sid']}_{mode}"
        with st.form(form_key):
            default_label = f"{profile['sid']} — {profile['name']}" if profile["sid"] else ""
            student_label = st.text_input(
                "Student ID / Name (Optional)",
                value=default_label,
                placeholder="e.g., STU146 — Rahul Das",
            )

            c1, c2 = st.columns(2)
            with c1:
                attendance = st.slider("Attendance (%)", 0.0, 100.0, float(profile["att"]), step=0.5)
                assignment_marks = st.slider("Assignment Marks", 0.0, 100.0, float(profile["am"]), step=0.5)
            with c2:
                internal_marks = st.slider("Internal Examination Marks", 0.0, 100.0, float(profile["im"]), step=0.5)
                previous_marks = st.slider("Previous Examination Marks", 0.0, 100.0, float(profile["pm"]), step=0.5)

            study_hours = st.slider(
                "Study Hours per Day",
                0.0,
                12.0,
                float(profile["sh"]),
                step=0.1,
                help="Dataset values range from 1.5 to 9.9 hrs/day (scaled 0–10 hrs in Dataset Notes formula).",
            )

            submitted = st.form_submit_button("🔍 Run ML Prediction", width="stretch")

        if submitted:
            category, pred_score, details = predict_performance(
                attendance, internal_marks, assignment_marks, previous_marks, study_hours,
                model_name=selected_model, cohort_df=df,
            )
            plan = compute_next_tier_plan(
                attendance, internal_marks, assignment_marks, previous_marks, study_hours,
                model_name=selected_model,
            )
            st.session_state["last_prediction"] = {
                "category": category,
                "pred_score": pred_score,
                "details": details,
                "plan": plan,
                "inputs": {
                    "attendance": attendance,
                    "internal_marks": internal_marks,
                    "assignment_marks": assignment_marks,
                    "previous_marks": previous_marks,
                    "study_hours": study_hours,
                },
                "raw_label": student_label.strip() if student_label and student_label.strip() else "Manual Profile",
                "sid": profile["sid"] or "student",
                "model": selected_model,
                "actual": profile.get("actual"),
                "actual_score": profile.get("actual_score"),
            }

        saved = st.session_state.get("last_prediction")
        if saved:
            category = saved["category"]
            pred_score = saved["pred_score"]
            details = saved["details"]
            inp = saved["inputs"]
            emoji = CATEGORY_EMOJI.get(category, "🔵")

            # HTML-escape user-provided text to prevent broken markup or XSS
            safe_label = html.escape(saved["raw_label"])
            safe_model = html.escape(saved["model"])
            # Respect anonymize toggle if an existing dataset student is displayed
            if anonymize and saved["sid"] != "student":
                safe_label = html.escape(f"Student ({saved['sid']})")
                report_label = f"Student ({saved['sid']})"
            else:
                report_label = saved["raw_label"]

            actual_badge = ""
            if saved.get("actual"):
                match_txt = "✅ Matches Actual" if saved["actual"] == category else "⚠️ Differs from Actual"
                actual_badge = (
                    f"<br><span style='font-size:0.9rem; opacity:0.9;'>"
                    f"Dataset Actual: <b>{html.escape(saved['actual'])}</b> ({saved['actual_score']:.1f}) · {match_txt}"
                    f"</span>"
                )

            hdr_r1, hdr_r2 = st.columns([4, 1])
            with hdr_r2:
                if st.button("✖ Clear Result", key="clear_last_pred", width="stretch"):
                    st.session_state.pop("last_prediction", None)
                    st.rerun()

            st.markdown(
                f'<div class="result-card {category.lower()}">'
                f'<div class="result-label">Predicted Performance Tier · {safe_model}</div>'
                f'<div class="result-value {category.lower()}">{emoji} {category.upper()}</div>'
                f'<div class="result-score">'
                f'Student: <b>{safe_label}</b> &nbsp;•&nbsp; Confidence: <b>{details["confidence"]:.1f}%</b><br>'
                f'ML Estimated Score: <b>{pred_score:.1f} / 100</b> &nbsp;•&nbsp; '
                f'Workbook Formula Check: <b>{details["formula_score"]:.1f} / 100</b>'
                f'{actual_badge}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown(f'<div class="info-box">{details["interpretation"]}</div>', unsafe_allow_html=True)

            pcts = details.get("percentiles", {})
            if pcts:
                p_cols = st.columns(6)
                for col, (k, lbl) in zip(
                    p_cols,
                    [
                        ("attendance", "Attendance"),
                        ("internal_marks", "Internal"),
                        ("assignment_marks", "Assignment"),
                        ("previous_marks", "Previous"),
                        ("study_hours", "Study Hrs"),
                        ("performance_score", "Est. Score"),
                    ],
                ):
                    col.metric(f"{lbl} %ile", f"{pcts.get(k, 0):.0f}th")

            _render_prediction_visuals(
                details,
                inp["attendance"],
                inp["internal_marks"],
                inp["assignment_marks"],
                inp["previous_marks"],
                inp["study_hours"],
                key_prefix="single",
            )

            _render_next_tier_plan(saved["plan"])

            st.markdown('<p class="section-header">🧭 Personalized Recommendations</p>', unsafe_allow_html=True)
            for rec in details["recommendations"]:
                st.markdown(f'<div class="rec-item">• {html.escape(rec)}</div>', unsafe_allow_html=True)

            report_txt = build_prediction_report(report_label, details)
            row_export = pd.DataFrame([{
                "Student": report_label,
                "Model": details["model_used"],
                "Attendance (%)": inp["attendance"],
                "Internal Marks": inp["internal_marks"],
                "Assignment Marks": inp["assignment_marks"],
                "Previous Marks": inp["previous_marks"],
                "Study Hours": inp["study_hours"],
                "Predicted Score": details["score"],
                "Formula Check Score": details["formula_score"],
                "Predicted Category": details["category"],
                "Confidence (%)": details["confidence"],
                "Prob High (%)": round(details["probabilities"]["High"] * 100, 1),
                "Prob Medium (%)": round(details["probabilities"]["Medium"] * 100, 1),
                "Prob Low (%)": round(details["probabilities"]["Low"] * 100, 1),
            }])

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "⬇️ Download Report (TXT)",
                    data=report_txt.encode("utf-8"),
                    file_name=f"prediction_report_{saved['sid']}.txt",
                    mime="text/plain",
                    key="pred_dl_txt",
                )
            with dl2:
                st.download_button(
                    "⬇️ Download Result (CSV)",
                    data=row_export.to_csv(index=False).encode("utf-8"),
                    file_name=f"prediction_result_{saved['sid']}.csv",
                    mime="text/csv",
                    key="pred_dl_csv",
                )
            xlsx_single = to_excel_bytes(row_export, sheet_name="Prediction Result")
            if xlsx_single is not None:
                with dl3:
                    st.download_button(
                        "📗 Download Result (XLSX)",
                        data=xlsx_single,
                        file_name=f"prediction_result_{saved['sid']}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key="pred_dl_xlsx",
                    )

    # ================================================================
    # TAB 2: LIVE WHAT-IF SIMULATOR
    # ================================================================
    with tab_whatif:
        st.markdown(
            '<div class="info-box">'
            'Move any slider below to see <b>live ML predictions</b> update instantaneously, '
            'along with an ML-verified <b>Path to Next Tier</b> study plan.'
            '</div>',
            unsafe_allow_html=True,
        )

        w_left, w_right = st.columns([1.05, 1.35])
        with w_left:
            wi_model = st.selectbox("Model", options=model_names, index=model_names.index(best_model), key="wi_model")
            wi_att = st.slider("Attendance (%)", 0.0, 100.0, 62.0, step=1.0, key="wi_att")
            wi_im = st.slider("Internal Marks", 0.0, 100.0, 52.0, step=1.0, key="wi_im")
            wi_am = st.slider("Assignment Marks", 0.0, 100.0, 55.0, step=1.0, key="wi_am")
            wi_pm = st.slider("Previous Marks", 0.0, 100.0, 50.0, step=1.0, key="wi_pm")
            wi_sh = st.slider("Study Hours / Day", 0.0, 12.0, 4.0, step=0.2, key="wi_sh")

        wi_cat, wi_score, wi_details = predict_performance(
            wi_att, wi_im, wi_am, wi_pm, wi_sh, model_name=wi_model, cohort_df=df
        )
        wi_plan = compute_next_tier_plan(wi_att, wi_im, wi_am, wi_pm, wi_sh, model_name=wi_model)

        with w_right:
            wi_emoji = CATEGORY_EMOJI[wi_cat]
            st.markdown(
                f'<div class="result-card {wi_cat.lower()}" style="margin-top:0;">'
                f'<div class="result-label">Live Simulated Outcome · {html.escape(wi_model)}</div>'
                f'<div class="result-value {wi_cat.lower()}">{wi_emoji} {wi_cat.upper()}</div>'
                f'<div class="result-score">'
                f'Estimated Score: <b>{wi_score:.1f} / 100</b> &nbsp;•&nbsp; '
                f'Confidence: <b>{wi_details["confidence"]:.1f}%</b>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=wi_score,
                title={"text": "Predicted Performance Score (Cutoffs: 50 & 75)", "font": {"color": get_chart_font_color(), "size": 14}},
                number={"font": {"color": get_chart_font_color(), "size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": get_chart_font_color()},
                    "bar": {"color": CATEGORY_COLORS[wi_cat]},
                    "steps": [
                        {"range": [0, TIER_LOW_THRESHOLD], "color": "rgba(239, 71, 111, 0.22)"},
                        {"range": [TIER_LOW_THRESHOLD, TIER_HIGH_THRESHOLD], "color": "rgba(255, 209, 102, 0.22)"},
                        {"range": [TIER_HIGH_THRESHOLD, 100], "color": "rgba(6, 214, 160, 0.22)"},
                    ],
                    "threshold": {"line": {"color": get_chart_font_color(), "width": 3}, "value": wi_score},
                },
            ))
            apply_base_chart_layout(fig_gauge, height=265, margin=dict(t=40, b=10, l=25, r=25))
            st.plotly_chart(fig_gauge, width="stretch", theme=None, key="wi_gauge")

        _render_next_tier_plan(wi_plan)

    # ================================================================
    # TAB 3: SIDE-BY-SIDE STUDENT COMPARISON
    # ================================================================
    with tab_compare:
        st.markdown(
            '<div class="info-box">'
            'Compare any two students — or benchmark a student directly against the '
            '<b>Cohort Average</b> or <b>High / Medium / Low Tier Average</b>.'
            '</div>',
            unsafe_allow_html=True,
        )
        comp_options = _build_comparison_options(df)
        opt_keys = list(comp_options.keys())

        sel_a, sel_b = st.columns(2)
        default_a = min(4, len(opt_keys) - 1)
        default_b = 1 if len(opt_keys) > 1 else 0  # High Tier Average
        with sel_a:
            choice_a = st.selectbox("Profile A (Primary)", options=opt_keys, index=default_a, key="cmp_a")
        with sel_b:
            choice_b = st.selectbox("Profile B (Benchmark)", options=opt_keys, index=default_b, key="cmp_b")

        prof_a = comp_options[choice_a]
        prof_b = comp_options[choice_b]

        cat_a, sc_a, det_a = predict_performance(
            prof_a["attendance"], prof_a["internal_marks"], prof_a["assignment_marks"],
            prof_a["previous_marks"], prof_a["study_hours"], model_name=best_model, cohort_df=df,
        )
        cat_b, sc_b, det_b = predict_performance(
            prof_b["attendance"], prof_b["internal_marks"], prof_b["assignment_marks"],
            prof_b["previous_marks"], prof_b["study_hours"], model_name=best_model, cohort_df=df,
        )

        # Side-by-side summary cards
        kc1, kc2, kc3 = st.columns([1.2, 1.2, 0.9])
        with kc1:
            st.metric(
                f"Profile A: {prof_a['label'][:28]}",
                f"{sc_a:.1f} / 100",
                f"Predicted: {cat_a} ({det_a['confidence']:.0f}%)",
            )
        with kc2:
            st.metric(
                f"Profile B: {prof_b['label'][:28]}",
                f"{sc_b:.1f} / 100",
                f"Predicted: {cat_b} ({det_b['confidence']:.0f}%)",
            )
        with kc3:
            st.metric("Score Δ (A − B)", f"{sc_a - sc_b:+.1f} pts")

        chart_fc = get_chart_font_color()
        cc1, cc2 = st.columns(2)
        with cc1:
            r_labels = ["Attendance", "Internal", "Assignment", "Previous", "Study Hrs\n(% of 10h)"]
            va = [prof_a["attendance"], prof_a["internal_marks"], prof_a["assignment_marks"], prof_a["previous_marks"], min(100.0, prof_a["study_hours"] / 10.0 * 100.0)]
            vb = [prof_b["attendance"], prof_b["internal_marks"], prof_b["assignment_marks"], prof_b["previous_marks"], min(100.0, prof_b["study_hours"] / 10.0 * 100.0)]

            fig_cr = go.Figure()
            fig_cr.add_trace(go.Scatterpolar(
                r=va + [va[0]], theta=r_labels + [r_labels[0]],
                name=prof_a["label"][:24], line=dict(color="#6366f1", width=2.5),
                fill="toself", fillcolor="rgba(99, 102, 241, 0.20)",
            ))
            fig_cr.add_trace(go.Scatterpolar(
                r=vb + [vb[0]], theta=r_labels + [r_labels[0]],
                name=prof_b["label"][:24], line=dict(color="#10b981", width=2.5, dash="dash"),
                fill="toself", fillcolor="rgba(16, 185, 129, 0.16)",
            ))
            apply_base_chart_layout(fig_cr, height=360, margin=dict(t=35, b=50, l=45, r=45))
            fig_cr.update_layout(
                title="Profile Radar Overlay",
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_cr, width="stretch", theme=None, key="cmp_radar")

        with cc2:
            bar_keys = ["attendance", "internal_marks", "assignment_marks", "previous_marks", "actual_score"]
            bar_labels = ["Attendance", "Internal", "Assignment", "Previous", "Score"]
            fig_cb = go.Figure()
            fig_cb.add_trace(go.Bar(
                name=prof_a["label"][:22],
                x=bar_labels,
                y=[round(prof_a[k], 1) for k in bar_keys],
                marker_color="#6366f1",
                text=[f"{prof_a[k]:.1f}" for k in bar_keys],
                textposition="outside",
                textfont=dict(color=chart_fc, size=10),
            ))
            fig_cb.add_trace(go.Bar(
                name=prof_b["label"][:22],
                x=bar_labels,
                y=[round(prof_b[k], 1) for k in bar_keys],
                marker_color="#10b981",
                text=[f"{prof_b[k]:.1f}" for k in bar_keys],
                textposition="outside",
                textfont=dict(color=chart_fc, size=10),
            ))
            apply_base_chart_layout(fig_cb, height=360, margin=dict(t=35, b=55, l=45, r=20))
            fig_cb.update_layout(
                title="Metric-by-Metric Comparison",
                barmode="group",
                yaxis=dict(range=[0, 112], title="0–100 Scale"),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_cb, width="stretch", theme=None, key="cmp_bar")

        delta_rows = []
        for k, lbl in [
            ("attendance", "Attendance (%)"),
            ("internal_marks", "Internal Marks"),
            ("assignment_marks", "Assignment Marks"),
            ("previous_marks", "Previous Marks"),
            ("study_hours", "Study Hours / Day"),
            ("actual_score", "Performance Score"),
        ]:
            delta_rows.append({
                "Metric": lbl,
                prof_a["label"][:26]: round(prof_a[k], 1),
                prof_b["label"][:26]: round(prof_b[k], 1),
                "Delta (A − B)": round(prof_a[k] - prof_b[k], 1),
            })
        cmp_df = pd.DataFrame(delta_rows)
        st.dataframe(cmp_df, hide_index=True, width="stretch")

        cd1, cd2, _ = st.columns([1.2, 1.2, 2])
        with cd1:
            st.download_button(
                "⬇️ Download Comparison (CSV)",
                data=cmp_df.to_csv(index=False).encode("utf-8"),
                file_name="student_comparison.csv",
                mime="text/csv",
                key="cmp_dl_csv",
            )
        xlsx_cmp = to_excel_bytes(cmp_df, sheet_name="Comparison")
        if xlsx_cmp is not None:
            with cd2:
                st.download_button(
                    "📗 Download Comparison (XLSX)",
                    data=xlsx_cmp,
                    file_name="student_comparison.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="cmp_dl_xlsx",
                )

    # ================================================================
    # TAB 4: BATCH PREDICTION (CSV / XLSX)
    # ================================================================
    with tab_batch:
        st.markdown(
            '<div class="info-box">'
            'Upload a <b>.csv</b> or <b>.xlsx</b> file with student records to score an entire class at once. '
            'Required columns (case-insensitive): <code>Attendance (%)</code>, <code>Internal Marks</code>, '
            '<code>Assignment Marks</code>, <code>Previous Marks</code>, <code>Study Hours</code> '
            '(optional: <code>Student ID</code>, <code>Student Name</code>, <code>Performance</code>).'
            '</div>',
            unsafe_allow_html=True,
        )

        b_col1, b_col2 = st.columns([1.2, 1])
        with b_col1:
            batch_model = st.selectbox("Model for Batch Inference", options=model_names, index=model_names.index(best_model), key="batch_model")
        with b_col2:
            template_df = pd.DataFrame([
                {
                    "Student ID": "NEW001", "Student Name": "Sample Student A",
                    "Attendance (%)": 88.0, "Internal Marks": 82.0,
                    "Assignment Marks": 85.0, "Previous Marks": 79.0, "Study Hours": 7.5,
                },
                {
                    "Student ID": "NEW002", "Student Name": "Sample Student B",
                    "Attendance (%)": 64.0, "Internal Marks": 58.0,
                    "Assignment Marks": 62.0, "Previous Marks": 55.0, "Study Hours": 4.8,
                },
                {
                    "Student ID": "NEW003", "Student Name": "Sample Student C",
                    "Attendance (%)": 46.0, "Internal Marks": 38.0,
                    "Assignment Marks": 42.0, "Previous Marks": 35.0, "Study Hours": 2.4,
                },
            ])
            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "⬇️ Download Sample Template (CSV)",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="batch_prediction_template.csv",
                mime="text/csv",
                key="batch_tmpl_csv",
            )

        uploaded = st.file_uploader("Upload Student File (.csv or .xlsx)", type=["csv", "xlsx"])
        if uploaded is not None:
            parsed_df, note_msg = parse_uploaded_batch_file(uploaded)
            if parsed_df is None:
                st.error(note_msg or "Failed to parse uploaded file.")
            else:
                if note_msg:
                    st.warning(note_msg)
                parsed_df = apply_anonymization(parsed_df, anonymize=anonymize)
                result_df = predict_batch(parsed_df, model_name=batch_model)

                st.success(f"Predicted **{len(result_df)}** student records using **{batch_model}**.")

                counts = result_df["predicted_category"].value_counts()
                bk1, bk2, bk3, bk4 = st.columns(4)
                bk1.metric("Total Predicted", len(result_df))
                bk2.metric("🟢 High", int(counts.get("High", 0)))
                bk3.metric("🟡 Medium", int(counts.get("Medium", 0)))
                bk4.metric("🔴 Low / High Risk", int(counts.get("Low", 0)))

                if "actual_category" in result_df.columns:
                    valid_gt = result_df["actual_category"].isin(CATEGORY_ORDER)
                    if valid_gt.any():
                        match_rate = (
                            result_df.loc[valid_gt, "actual_category"]
                            == result_df.loc[valid_gt, "predicted_category"]
                        ).mean()
                        st.info(
                            f"Ground-truth labels detected for **{int(valid_gt.sum())}** row(s) — "
                            f"Agreement with **{batch_model}**: **{match_rate:.1%}**."
                        )

                bc_counts = counts.reindex(CATEGORY_ORDER, fill_value=0)
                fig_batch = go.Figure(go.Bar(
                    x=bc_counts.index,
                    y=bc_counts.values,
                    marker_color=[CATEGORY_COLORS[c] for c in bc_counts.index],
                    text=bc_counts.values,
                    textposition="outside",
                    textfont=dict(color=get_chart_font_color(), size=13),
                ))
                apply_base_chart_layout(fig_batch, height=280, margin=dict(t=25, b=40, l=45, r=20))
                fig_batch.update_layout(yaxis_title="Students", xaxis_title="Predicted Tier")
                st.plotly_chart(fig_batch, width="stretch", theme=None, key="batch_dist")

                display_cols = [
                    "student_id", "student_name", "attendance", "internal_marks",
                    "assignment_marks", "previous_marks", "study_hours",
                    "predicted_score", "predicted_category", "confidence_pct",
                    "risk_flag", "prob_high", "prob_medium", "prob_low",
                ]
                if "actual_category" in result_df.columns:
                    display_cols.insert(9, "actual_category")

                rename_out = {
                    **DISPLAY_COLUMN_MAP,
                    "predicted_score": "Predicted Score",
                    "predicted_category": "Predicted Tier",
                    "actual_category": "Actual Tier",
                    "confidence_pct": "Confidence (%)",
                    "risk_flag": "Risk Status",
                    "prob_high": "P(High) %",
                    "prob_medium": "P(Medium) %",
                    "prob_low": "P(Low) %",
                }
                show_df = result_df[display_cols].rename(columns=rename_out)
                st.dataframe(show_df, hide_index=True, width="stretch", height=360)

                bd1, bd2, _ = st.columns([1.3, 1.3, 2])
                with bd1:
                    st.download_button(
                        "⬇️ Download Predictions (CSV)",
                        data=show_df.to_csv(index=False).encode("utf-8"),
                        file_name="batch_student_predictions.csv",
                        mime="text/csv",
                        key="batch_dl_csv",
                    )
                xlsx_batch = to_excel_bytes(show_df, sheet_name="Batch Predictions")
                if xlsx_batch is not None:
                    with bd2:
                        st.download_button(
                            "📗 Download Predictions (XLSX)",
                            data=xlsx_batch,
                            file_name="batch_student_predictions.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key="batch_dl_xlsx",
                        )
