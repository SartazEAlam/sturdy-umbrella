"""
Standalone Model Training CLI
==============================
Trains and evaluates all classification and regression models on
`data/BTech_Student_Performance_Dataset.xlsx`, saving artifacts to `models/`.

Usage:
    python train_models.py
"""

from utils.data_processing import DEFAULT_DATA_PATH
from utils.ml_pipeline import BUNDLE_PATH, METRICS_PATH, train_and_evaluate


def main():
    print(f"Loading dataset: {DEFAULT_DATA_PATH}")
    _, metrics = train_and_evaluate(filepath=DEFAULT_DATA_PATH, save_artifacts=True)

    print(
        f"\nDataset: {metrics['n_samples']} records "
        f"(Train: {metrics['n_train']}, Test: {metrics['n_test']}, {metrics['cv_folds']}-fold Stratified CV)"
    )
    print(f"Features: {', '.join(metrics['features'])}")
    print(f"Excluded (leakage/ID): {', '.join(metrics['excluded_columns'])}")

    print("\n--- Classification Results ---")
    header = f"{'Model':22s} | {'Test Acc':>8s} | {'Test F1':>8s} | {'CV Acc (mean±std)':>18s} | {'CV F1 (mean±std)':>18s}"
    print(header)
    print("-" * len(header))
    for name, m in metrics["classifiers"].items():
        mark = " *" if name == metrics["best_classifier"] else ""
        print(
            f"{name + mark:22s} | {m['test_accuracy']:8.3f} | {m['test_f1_weighted']:8.3f} | "
            f"{m['cv_accuracy_mean']:.3f} ± {m['cv_accuracy_std']:.3f}      | "
            f"{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}"
        )

    print(f"\nBest Classifier (by CV Weighted F1): {metrics['best_classifier']}")

    print("\n--- Companion Regression Results (Performance Score 0–100) ---")
    for name, r in metrics["regressors"].items():
        mark = " *" if name == metrics["best_regressor"] else ""
        print(
            f"{name + mark:24s} | Test R²={r['test_r2']:.5f} | MAE={r['test_mae']:.4f} | "
            f"RMSE={r['test_rmse']:.4f} | CV R²={r['cv_r2_mean']:.5f}"
        )

    ridge = metrics["regressors"].get("Ridge Regression", {})
    if "learned_weights" in ridge:
        print("\nRidge learned unstandardized weights (compare with Dataset Notes):")
        print(" ", ridge["learned_weights"], "intercept:", ridge["learned_intercept"])

    print(f"\nSaved model bundle -> {BUNDLE_PATH}")
    print(f"Saved metrics JSON -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
