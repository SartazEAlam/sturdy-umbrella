# Student Performance Prediction & Analysis System

A complete, machine-learning-powered **Streamlit** application built on the **BTech Student Performance Dataset** (`data/BTech_Student_Performance_Dataset.xlsx`).

It analyzes student academic indicators (attendance, internal marks, assignment marks, previous marks, and daily study hours), compares trained scikit-learn classifiers and regressors using cross-validation and a stratified hold-out split, and delivers real-time single-student, what-if, and batch predictions with explainability and actionable recommendations.

---

## ✨ Key Features

| Module | Capabilities |
|--------|--------------|
| **📊 Dashboard** | Live cohort filters (search by ID/name, tier multiselect, attendance & study-hour ranges), 5 KPI cards, performance donut, tier-wise marks & study-hours charts, performance-score histogram with tier thresholds (50 / 75), dynamically computed insights, Top Performers & At-Risk tabs, full 145-student sortable table, and CSV / formatted XLSX exports |
| **🎯 Student Prediction** | Real ML predictions powered by trained scikit-learn pipelines across 4 tabs: **Single Prediction** (model selector, load any real student STU001–STU145 or tier median presets, persistent results across downloads, HTML-safe rendering, class probabilities, radar vs cohort average, verified **Path to Next Tier** study plan, recommendations, TXT/CSV/XLSX exports), **What-If Simulator** (live reactive sliders, gauge & study plan), **Compare Students** (side-by-side radar, bar & delta table vs another student or tier/cohort average), and **Batch Prediction** (CSV template, CSV/XLSX upload, validation, risk flags, and CSV/XLSX exports) |
| **🔬 Performance Analysis** | 5 organized tabs: **Overview & Stats** (distribution, score histogram, descriptive statistics, data quality & workbook `Dataset Notes`), **All Academic Factors** (box & histogram/violin charts for all 5 predictors), **Relationships & Scatter** (interactive X/Y explorer with OLS trendlines), **Correlations & Importance** (Pearson heatmap + ranked correlations), and **Tier Comparison & Outliers** (mean/median comparison, 1.5×IQR outlier table, interactive early-warning threshold simulator) |
| **🤖 Model Comparison** | Real evaluation metrics loaded from `models/metrics.json` (no mock data): **Logistic Regression**, **Decision Tree**, **Random Forest**, and **SVM (RBF)** with stratified 80/20 test evaluation + 5-fold Stratified CV, **Noise Sensitivity Stress Test** ($\sigma = 0..10$ pts Gaussian exam variance), confusion matrices, per-class precision/recall/F1, feature importances / LR coefficients, **interpretable Decision Tree rules**, companion **Ridge & Random Forest Regressors** ($R^2$, MAE, RMSE, learned weight comparison vs workbook formula), CSV/XLSX export, and one-click **Retrain Models** button |
| **ℹ️ About Project** | Live dataset summary, workbook `Dataset Notes`, scoring formula & thresholds, active best model summary, privacy & ethical-use guidance, tech stack, and workflow |
| **Global Controls** | Dark / Light theme toggle and **Anonymize Student Names** privacy toggle (replacing names with `Student (STUxxx)` across tables, charts, lookups, and exports) |

---

## 📁 Dataset Overview

Source file: `data/BTech_Student_Performance_Dataset.xlsx`

- **Sheets:** `Student Dataset` (145 records, `STU001`–`STU145`, 9 columns) and `Dataset Notes`
- **Columns:** `Student ID`, `Student Name`, `Attendance (%)`, `Internal Marks`, `Assignment Marks`, `Previous Marks`, `Study Hours`, `Performance Score`, `Performance`
- **Class Balance:** High **29** (20.0%) · Medium **87** (60.0%) · Low **29** (20.0%)
- **Documented Score Formula (`Dataset Notes`):**
  `0.10 × Attendance + 0.25 × Internal + 0.20 × Assignment + 0.25 × Previous + 0.20 × (Study Hours / 10 × 100)`
- **Tier Thresholds:** Low `< 50` · Medium `50 to < 75` · High `≥ 75`
- **Data Quality:** 0 missing values, 0 duplicate IDs, 0 duplicate names, 0 tier-threshold mismatches. Two names (`STU011`, `STU049`) contain visually identical Greek homoglyphs, which are normalized in memory during loading for clean display and searchability without modifying the source workbook.

> **Important Notice (from `Dataset Notes`):** All academic values in `BTech_Student_Performance_Dataset.xlsx` are **synthetically generated** for a B.Tech project/demo and do not represent actual verified student records. Because the synthetic target is linearly thresholded from the 5 predictors with clean margins between tiers, linear/margin classifiers achieve very high scores; real-world institutional data will exhibit lower accuracy due to unmeasured noise.

---

## 🛠️ Technology Stack

- **Python** 3.11+
- **Streamlit** — Interactive multi-page web dashboard
- **Scikit-learn** & **Joblib** — ML pipelines, cross-validation, calibration, and persistence
- **Pandas** & **NumPy** — Data loading, validation, and numerical computing
- **OpenPyXL** — Excel `.xlsx` engine (with a built-in pure-stdlib XML fallback so loading works even without `openpyxl`)
- **Plotly** & **Statsmodels** — Interactive charts and OLS trendlines

---

## 📂 Project Structure

```text
Student_Performance_Prediction_System/
│
├── app.py                          # Main Streamlit app shell, sidebar & theming
├── train_models.py                 # Standalone CLI to train & persist ML models
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── data/
│   └── BTech_Student_Performance_Dataset.xlsx   # Source Excel dataset (2 sheets)
│
├── models/
│   ├── trained_bundle.joblib       # Persisted sklearn classifiers & regressors
│   └── metrics.json                # Evaluation metrics, CV folds & diagnostics
│
├── pages/
│   ├── __init__.py
│   ├── dashboard.py                # Cohort KPIs, charts, insights & explorer
│   ├── prediction.py               # Single, What-If & Batch ML prediction
│   ├── analysis.py                 # Multi-tab EDA, quality checks & outliers
│   ├── model_comparison.py         # Real ML comparison & retraining UI
│   └── about.py                    # Project overview, notes & ethics
│
├── utils/
│   ├── __init__.py
│   ├── data_processing.py          # Excel loader (openpyxl + stdlib fallback)
│   ├── ml_pipeline.py              # Training, CV, artifact & fingerprint manager
│   ├── prediction.py               # Single/batch inference & recommendations
│   └── theme.py                    # Shared constants & Dark/Light chart styling
│
└── assets/
    └── style.css                   # Custom responsive CSS
```

---

## ⚙️ Installation & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Train or retrain the ML models via CLI:**
   ```bash
   python train_models.py
   ```
   *(The Streamlit app also auto-trains and caches models automatically if `models/` is missing or if the Excel workbook changes.)*

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   The dashboard opens at `http://localhost:8501`.

---

## 📄 License

Developed as an academic capstone project for B.Tech Computer Science & Engineering.
