"""
Model Comparison Page
======================
Displays REAL evaluation metrics, cross-validation results, noise sensitivity
stress testing, confusion matrices, per-class classification reports, feature
importances, interpretable Decision Tree rules, companion regressor diagnostics,
and one-click model retraining.
"""

import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_processing import to_excel_bytes
from utils.ml_pipeline import (
    MODEL_DESCRIPTIONS,
    force_retrain,
    get_classifier_names,
    get_model_metrics,
)
from utils.theme import (
    CATEGORY_ORDER,
    FEATURE_COLS,
    FORMULA_WEIGHTS,
    MODEL_COLORS,
    SHORT_LABELS,
    STUDY_HOURS_SCALE,
    apply_base_chart_layout,
    get_chart_font_color,
    render_hero_banner,
)


def render():
    chart_fc = get_chart_font_color()

    metrics = get_model_metrics()
    best_name = metrics["best_classifier"]
    best_m = metrics["classifiers"][best_name]
    model_names = get_classifier_names()

    render_hero_banner(
        eyebrow="Model Benchmarks",
        title="ML Model Comparison & Evaluation",
        subtitle="Real scikit-learn training, 5-fold stratified CV, noise stress testing, interpretable tree rules, and hold-out evaluation.",
        badges=[
            ("Best Model", best_name),
            ("Split", f"{metrics['n_train']} / {metrics['n_test']}"),
            ("CV F1", f"{best_m['cv_f1_mean']:.1%}"),
        ],
    )

    act_col, _ = st.columns([1.2, 4])
    with act_col:
        if st.button("🔄 Retrain All Models", width="stretch"):
            with st.spinner("Retraining all classifiers, regressors, and noise stress test..."):
                force_retrain()
            st.toast("Models retrained and saved to models/!", icon="✅")
            st.rerun()

    st.markdown(
        f'<div class="success-banner">'
        f'🏆 <strong>Selected Best Classifier: {html.escape(best_name)}</strong> &nbsp;•&nbsp; '
        f'5-Fold CV F1: <b>{best_m["cv_f1_mean"]:.1%} ± {best_m["cv_f1_std"]:.1%}</b> &nbsp;•&nbsp; '
        f'Test Accuracy: <b>{best_m["test_accuracy"]:.1%}</b> &nbsp;•&nbsp; '
        f'Trained: <b>{html.escape(metrics["trained_at"])}</b>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-header">📋 Classifiers Evaluated</p>', unsafe_allow_html=True)
    m_cols = st.columns(len(model_names))
    for col, name in zip(m_cols, model_names):
        info = MODEL_DESCRIPTIONS[name]
        cm = metrics["classifiers"][name]
        is_best = name == best_name
        badge = '<span class="tier-pill high">★ Best Model</span>' if is_best else ""
        accent = MODEL_COLORS.get(name, "#6366f1")
        with col:
            st.markdown(
                f'<div class="kpi-card" style="--kpi-accent:{accent}; text-align:left; justify-content:space-between; min-height:205px;">'
                f'<div>'
                f'<div style="font-size:1.35rem; margin-bottom:0.35rem;">{info["icon"]} {badge}</div>'
                f'<div style="font-weight:700; font-size:0.98rem; color:var(--text-primary); margin-bottom:0.35rem;">{html.escape(name)}</div>'
                f'<div style="font-size:0.82rem; color:var(--text-secondary); line-height:1.45;">{html.escape(info["description"])}</div>'
                f'</div>'
                f'<div style="margin-top:0.75rem; font-size:0.8rem; color:var(--text-primary); font-weight:600;">'
                f'Test Acc: {cm["test_accuracy"]:.1%} &nbsp;|&nbsp; CV F1: {cm["cv_f1_mean"]:.1%}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    tab_metrics, tab_noise, tab_cm, tab_imp, tab_reg = st.tabs([
        "📊 Metrics & CV",
        "🧪 Noise Stress Test",
        "🧩 Confusion Matrices",
        "🧠 Importance & Tree Rules",
        "📈 Score Regressors",
    ])

    # ================================================================
    # TAB 1: METRICS TABLE & CHARTS
    # ================================================================
    with tab_metrics:
        rows = []
        for name in model_names:
            m = metrics["classifiers"][name]
            rows.append({
                "Model": f"★ {name}" if name == best_name else name,
                "Test Accuracy": m["test_accuracy"],
                "Test Precision (W)": m["test_precision_weighted"],
                "Test Recall (W)": m["test_recall_weighted"],
                "Test F1 (W)": m["test_f1_weighted"],
                "Test F1 (Macro)": m["test_f1_macro"],
                "ROC-AUC (Macro)": m["test_roc_auc_macro"],
                "CV Accuracy (Mean ± Std)": f"{m['cv_accuracy_mean']:.3f} ± {m['cv_accuracy_std']:.3f}",
                "CV F1 (Mean ± Std)": f"{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}",
            })
        tbl_df = pd.DataFrame(rows)
        st.dataframe(
            tbl_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Test Accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Test Precision (W)": st.column_config.NumberColumn(format="%.3f"),
                "Test Recall (W)": st.column_config.NumberColumn(format="%.3f"),
                "Test F1 (W)": st.column_config.NumberColumn(format="%.3f"),
                "Test F1 (Macro)": st.column_config.NumberColumn(format="%.3f"),
                "ROC-AUC (Macro)": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        mdl1, mdl2, _ = st.columns([1.3, 1.3, 2])
        with mdl1:
            st.download_button(
                "⬇️ Download Metrics (CSV)",
                data=tbl_df.to_csv(index=False).encode("utf-8"),
                file_name="model_comparison_metrics.csv",
                mime="text/csv",
                key="mc_dl_csv",
            )
        xlsx_mc = to_excel_bytes(tbl_df, sheet_name="Model Metrics")
        if xlsx_mc is not None:
            with mdl2:
                st.download_button(
                    "📗 Download Metrics (XLSX)",
                    data=xlsx_mc,
                    file_name="model_comparison_metrics.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="mc_dl_xlsx",
                )

        c1, c2 = st.columns(2)
        with c1:
            fig_test = go.Figure()
            metric_keys = [
                ("test_accuracy", "Accuracy"),
                ("test_precision_weighted", "Precision"),
                ("test_recall_weighted", "Recall"),
                ("test_f1_weighted", "F1-Score"),
            ]
            for name in model_names:
                m = metrics["classifiers"][name]
                fig_test.add_trace(go.Bar(
                    name=name,
                    x=[lbl for _, lbl in metric_keys],
                    y=[m[k] for k, _ in metric_keys],
                    marker_color=MODEL_COLORS[name],
                    text=[f"{m[k]:.1%}" for k, _ in metric_keys],
                    textposition="outside",
                    textfont=dict(size=10, color=chart_fc),
                ))
            apply_base_chart_layout(fig_test, height=390, margin=dict(t=40, b=65, l=45, r=20))
            fig_test.update_layout(
                title=f"Hold-out Test Metrics (n = {metrics['n_test']})",
                barmode="group",
                yaxis=dict(range=[0, 1.14], tickformat=".0%"),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_test, width="stretch", theme=None)

        with c2:
            fig_cv = go.Figure()
            fig_cv.add_trace(go.Bar(
                name="CV Mean F1 (Weighted)",
                x=model_names,
                y=[metrics["classifiers"][n]["cv_f1_mean"] for n in model_names],
                error_y=dict(
                    type="data",
                    array=[metrics["classifiers"][n]["cv_f1_std"] for n in model_names],
                    visible=True,
                    color=chart_fc,
                ),
                marker_color=[MODEL_COLORS[n] for n in model_names],
                text=[f"{metrics['classifiers'][n]['cv_f1_mean']:.1%}" for n in model_names],
                textposition="outside",
                textfont=dict(size=11, color=chart_fc),
            ))
            apply_base_chart_layout(fig_cv, height=390, margin=dict(t=40, b=65, l=45, r=20))
            fig_cv.update_layout(
                title="5-Fold Stratified CV Weighted F1 (±1 Std)",
                yaxis=dict(range=[0.75, 1.07], tickformat=".0%"),
                showlegend=False,
            )
            st.plotly_chart(fig_cv, width="stretch", theme=None)

        st.markdown('<p class="section-header">Fold-by-Fold Cross-Validation Stability</p>', unsafe_allow_html=True)
        fig_folds = go.Figure()
        folds_x = [f"Fold {i + 1}" for i in range(metrics["cv_folds"])]
        for name in model_names:
            fig_folds.add_trace(go.Scatter(
                x=folds_x,
                y=metrics["classifiers"][name]["cv_f1_folds"],
                mode="lines+markers",
                name=name,
                line=dict(color=MODEL_COLORS[name], width=2.5),
                marker=dict(size=8),
            ))
        apply_base_chart_layout(fig_folds, height=310, margin=dict(t=25, b=55, l=45, r=20))
        fig_folds.update_layout(
            yaxis=dict(range=[0.80, 1.03], title="Weighted F1", tickformat=".0%"),
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_folds, width="stretch", theme=None)

        tm = metrics["tier_margins"]
        st.markdown(
            f'<div class="note-banner">'
            f'🔍 <strong>Why are scores so high? (Leakage &amp; Synthetic Data Check)</strong><br>'
            f'<code>performance_score</code>, <code>student_id</code>, and <code>student_name</code> are '
            f'<strong>strictly excluded</strong> from training features — there is zero target leakage. '
            f'Per the workbook\'s <code>Dataset Notes</code>, the synthetic score is a linear weighted sum of the '
            f'5 predictors thresholded at 50 and 75, and the dataset has clean margins between tiers '
            f'(Low max <b>{tm["low_max"]}</b> vs Medium min <b>{tm["medium_min"]}</b>; '
            f'Medium max <b>{tm["medium_max"]}</b> vs High min <b>{tm["high_min"]}</b>). '
            f'Open the <b>Noise Stress Test</b> tab to see how accuracy behaves under realistic exam variance.'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ================================================================
    # TAB 2: NOISE SENSITIVITY / STRESS TEST
    # ================================================================
    with tab_noise:
        st.markdown(
            '<div class="info-box">'
            '<strong>Real-World Robustness Test:</strong> To simulate unmeasured real-world exam stress, '
            'attendance anomalies, and grading variance, we add zero-mean Gaussian noise '
            '<code>N(0, σ²)</code> to <code>Performance Score</code> (re-thresholded at 50 &amp; 75) '
            'and re-run <b>5-fold Stratified Cross-Validation</b> for every classifier at each noise level.'
            '</div>',
            unsafe_allow_html=True,
        )

        nst = metrics.get("noise_stress_test", {})
        nst_models = nst.get("models", {})
        if not nst_models:
            st.warning("Noise stress test data unavailable. Click **Retrain Models** above to generate it.")
        else:
            fig_noise = go.Figure()
            for name in model_names:
                pts = nst_models.get(name, [])
                if not pts:
                    continue
                fig_noise.add_trace(go.Scatter(
                    x=[p["sigma"] for p in pts],
                    y=[p["cv_f1_mean"] for p in pts],
                    mode="lines+markers",
                    name=name,
                    line=dict(color=MODEL_COLORS[name], width=3),
                    marker=dict(size=9),
                    hovertemplate=f"<b>{name}</b><br>Noise σ = ±%{{x}} pts<br>CV F1 = %{{y:.1%}}<extra></extra>",
                ))
            apply_base_chart_layout(fig_noise, height=400, margin=dict(t=40, b=55, l=55, r=25))
            fig_noise.update_layout(
                title="5-Fold CV Weighted F1 vs. Score Noise Level (σ)",
                xaxis=dict(title="Gaussian Score Noise σ (points on 0–100 scale)", dtick=2),
                yaxis=dict(title="5-Fold CV Weighted F1", range=[0.55, 1.04], tickformat=".0%"),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_noise, width="stretch", theme=None)

            # Build readable pivot table
            table_rows = []
            for sigma in nst.get("sigmas", []):
                row = {"Noise σ (± pts)": f"±{sigma}"}
                for name in model_names:
                    match = [p for p in nst_models.get(name, []) if p["sigma"] == sigma]
                    row[name] = f"{match[0]['cv_f1_mean']:.1%} (±{match[0]['cv_f1_std']:.1%})" if match else "—"
                table_rows.append(row)
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

            # Dynamic takeaway at highest tested noise level
            max_sigma = nst["sigmas"][-1]
            hi_scores = []
            for name in model_names:
                m = [p for p in nst_models.get(name, []) if p["sigma"] == max_sigma]
                if m:
                    hi_scores.append((name, m[0]["cv_f1_mean"]))
            if hi_scores:
                hi_scores.sort(key=lambda kv: kv[1], reverse=True)
                leader, lead_f1 = hi_scores[0]
                trailer, trail_f1 = hi_scores[-1]
                st.success(
                    f"📌 **Stress-Test Takeaway (at σ = ±{max_sigma} pts):** "
                    f"**{leader}** retains the highest resilience (**{lead_f1:.1%}** CV F1), while "
                    f"**{trailer}** drops to **{trail_f1:.1%}** — illustrating realistic institutional performance "
                    f"compared to the noise-free synthetic dataset (`σ = 0`)."
                )

    # ================================================================
    # TAB 3: CONFUSION MATRICES & CLASSIFICATION REPORTS
    # ================================================================
    with tab_cm:
        cm_cols = st.columns(2)
        for idx, name in enumerate(model_names):
            cm_vals = metrics["classifiers"][name]["confusion_matrix"]
            with cm_cols[idx % 2]:
                fig_cm = px.imshow(
                    cm_vals,
                    x=CATEGORY_ORDER,
                    y=CATEGORY_ORDER,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                )
                apply_base_chart_layout(fig_cm, height=310, margin=dict(t=40, b=45, l=55, r=20))
                fig_cm.update_layout(title=f"{name} — Confusion Matrix (Test n={metrics['n_test']})")
                st.plotly_chart(fig_cm, width="stretch", theme=None)

        st.markdown('<p class="section-header">Per-Class Classification Report</p>', unsafe_allow_html=True)
        rep_model = st.selectbox("Inspect Model", options=model_names, index=model_names.index(best_name), key="cm_rep_model")
        rep = metrics["classifiers"][rep_model]["per_class_report"]
        rep_rows = [
            {
                "Tier": cls,
                "Precision": rep[cls]["precision"],
                "Recall": rep[cls]["recall"],
                "F1-Score": rep[cls]["f1-score"],
                "Support (Test)": rep[cls]["support"],
            }
            for cls in CATEGORY_ORDER
        ]
        st.dataframe(
            pd.DataFrame(rep_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.3f"),
                "Recall": st.column_config.NumberColumn(format="%.3f"),
                "F1-Score": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        mis = metrics["classifiers"][rep_model]["misclassified_test"]
        if mis:
            st.warning(f"{len(mis)} misclassified test student(s) by {rep_model}:")
            st.dataframe(pd.DataFrame(mis), hide_index=True, width="stretch")
        else:
            st.success(f"Zero misclassifications on the {metrics['n_test']}-student hold-out test set for {rep_model}.")

    # ================================================================
    # TAB 4: FEATURE IMPORTANCE, COEFFICIENTS & DECISION TREE RULES
    # ================================================================
    with tab_imp:
        imp_model = st.selectbox("Select Model", options=model_names, index=model_names.index("Random Forest"), key="imp_model_select")
        imp_info = metrics["feature_importances"][imp_model]
        scores_map = imp_info["scores"]
        sorted_items = sorted(scores_map.items(), key=lambda kv: kv[1], reverse=True)

        ic1, ic2 = st.columns([1.2, 1])
        with ic1:
            fig_imp = go.Figure(go.Bar(
                x=[v for _, v in sorted_items],
                y=[SHORT_LABELS.get(k, k) for k, _ in sorted_items],
                orientation="h",
                marker_color=MODEL_COLORS.get(imp_model, "#6366f1"),
                text=[f"{v:.1%}" for _, v in sorted_items],
                textposition="outside",
                textfont=dict(color=chart_fc, size=12),
            ))
            apply_base_chart_layout(fig_imp, height=340, margin=dict(t=40, b=40, l=20, r=55))
            fig_imp.update_layout(
                title=f"{imp_model} — {imp_info['method']}",
                xaxis=dict(range=[0, max([v for _, v in sorted_items] + [0.3]) * 1.25], tickformat=".0%"),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_imp, width="stretch", theme=None)

        with ic2:
            comp_rows = []
            for feat in FEATURE_COLS:
                row = {"Feature": SHORT_LABELS[feat]}
                for n in model_names:
                    row[n] = round(metrics["feature_importances"][n]["scores"].get(feat, 0.0) * 100, 1)
                comp_rows.append(row)
            st.markdown('<p class="section-header" style="margin-top:0; font-size:1.05rem;">Normalized Share Across Models (%)</p>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

        lr_coefs = metrics["feature_importances"]["Logistic Regression"].get("class_coefficients")
        if lr_coefs:
            st.markdown('<p class="section-header">Logistic Regression Signed Standardized Coefficients</p>', unsafe_allow_html=True)
            coef_df = pd.DataFrame(lr_coefs).reindex(FEATURE_COLS)
            coef_df.index = [SHORT_LABELS[f] for f in coef_df.index]
            coef_df = coef_df[[c for c in CATEGORY_ORDER if c in coef_df.columns]].round(3)
            st.dataframe(coef_df, width="stretch")
            st.caption("Positive values push prediction toward that tier; negative values push away (per 1 standard deviation increase).")

        # Interpretable Decision Tree Rules
        dt_rules = metrics.get("decision_tree_rules", "")
        if dt_rules:
            st.markdown(
                f'<p class="section-header">🌳 Interpretable Decision Tree Rules '
                f'(Depth {metrics.get("decision_tree_depth", "?")}, {metrics.get("decision_tree_leaves", "?")} Leaves)</p>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Exact human-readable classification thresholds learned by the Decision Tree (`max_depth=5`). "
                "Weights show sample counts in `[High, Low, Medium]` alphabetical class order."
            )
            st.code(dt_rules, language="text")

    # ================================================================
    # TAB 5: COMPANION REGRESSORS (SCORE 0–100)
    # ================================================================
    with tab_reg:
        st.markdown(
            '<div class="info-box">'
            'Alongside tier classification, companion regressors predict the continuous '
            '<b>Performance Score (0–100)</b> directly from the 5 academic features.'
            '</div>',
            unsafe_allow_html=True,
        )
        reg_names = list(metrics["regressors"].keys())
        reg_rows = []
        for rn in reg_names:
            r = metrics["regressors"][rn]
            reg_rows.append({
                "Regressor": f"★ {rn}" if rn == metrics["best_regressor"] else rn,
                "Test R²": r["test_r2"],
                "Test MAE": r["test_mae"],
                "Test RMSE": r["test_rmse"],
                "CV R² (Mean ± Std)": f"{r['cv_r2_mean']:.5f} ± {r['cv_r2_std']:.5f}",
                "CV MAE": r["cv_mae_mean"],
            })
        st.dataframe(pd.DataFrame(reg_rows), hide_index=True, width="stretch")

        rc1, rc2 = st.columns(2)
        best_reg_name = metrics["best_regressor"]
        br = metrics["regressors"][best_reg_name]
        with rc1:
            fig_act_pred = go.Figure()
            fig_act_pred.add_trace(go.Scatter(
                x=br["test_actual"],
                y=br["test_predicted"],
                mode="markers",
                text=br["test_student_ids"],
                hovertemplate="<b>%{text}</b><br>Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
                marker=dict(size=9, color="#6366f1", opacity=0.85),
                name="Test Students",
            ))
            fig_act_pred.add_trace(go.Scatter(
                x=[25, 100], y=[25, 100],
                mode="lines",
                line=dict(color="#10b981", dash="dash", width=2),
                name="Perfect Fit (y = x)",
            ))
            apply_base_chart_layout(fig_act_pred, height=360, margin=dict(t=40, b=50, l=50, r=20))
            fig_act_pred.update_layout(
                title=f"{best_reg_name}: Actual vs Predicted Score (Test)",
                xaxis_title="Actual Performance Score",
                yaxis_title="Predicted Performance Score",
                legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_act_pred, width="stretch", theme=None)

        with rc2:
            ridge = metrics["regressors"].get("Ridge Regression", {})
            if "learned_weights" in ridge:
                doc_weights = {
                    "attendance": FORMULA_WEIGHTS["attendance"],
                    "internal_marks": FORMULA_WEIGHTS["internal_marks"],
                    "assignment_marks": FORMULA_WEIGHTS["assignment_marks"],
                    "previous_marks": FORMULA_WEIGHTS["previous_marks"],
                    "study_hours": FORMULA_WEIGHTS["study_hours"] * (100.0 / STUDY_HOURS_SCALE),
                }
                w_rows = [
                    {
                        "Feature": SHORT_LABELS[f],
                        "Dataset Notes Weight": round(doc_weights[f], 4),
                        "Ridge Learned Weight": ridge["learned_weights"][f],
                        "Abs Diff": round(abs(ridge["learned_weights"][f] - doc_weights[f]), 4),
                    }
                    for f in FEATURE_COLS
                ]
                st.markdown('<p class="section-header" style="margin-top:0; font-size:1.05rem;">Learned Weights vs Workbook Formula</p>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(w_rows), hide_index=True, width="stretch")
                st.caption(
                    f"Learned intercept: **{ridge['learned_intercept']:.4f}** (exact formula intercept: `0.0000`). "
                    "Tiny differences are due only to 1-decimal rounding in the workbook values and L2 regularization."
                )
