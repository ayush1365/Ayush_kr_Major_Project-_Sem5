"""
feature_analysis.py

STAGE 4: Feature analysis (correlation, mutual information, model-based
importance), performed SEPARATELY for each dataset.

IMPORTANT ON LEAKAGE / TEST-SET CONTAMINATION:
The project brief says feature analysis must not be done using the test
set. To honor that literally, this script performs its OWN train/test
split (same test_size and random_state that will be reused for the
official Stage 5 split), and computes every statistic below --
correlations, mutual information, and Random Forest importances -- using
ONLY the training fold. The preprocessing pipelines from Stage 2 are
fit on X_train only (never on X_test), exactly as they will be in
Stage 5/6.

This is a purely diagnostic/interpretability step. No features are
dropped from the modeling feature set based on this analysis -- given
the modest dimensionality of all three datasets (11-17 columns after
encoding), we retain the full cleaned feature set for modeling and use
this analysis for interpretation and reporting in the paper, rather
than risk discarding a weakly-univariate-correlated but jointly useful
feature. This decision is documented in the printed output below.

Run from the project root:
    python src/feature_analysis.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

from preprocessing import (
    clean_dataset1, build_pipeline_dataset1,
    clean_dataset2, build_pipeline_dataset2,
    clean_dataset3, build_pipeline_dataset3,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

RANDOM_STATE = 42          # reused identically in Stage 5 for consistency
TEST_SIZE = 0.20

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def analyze_dataset(dataset_tag, dataset_title, X, y, preprocessor, numeric_features):
    print("=" * 90)
    print(f"FEATURE ANALYSIS -- {dataset_title}")
    print("=" * 90)

    # --- Train/test split (TRAIN ONLY used below) --------------------------
    stratify_arg = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify_arg
    )
    print(f"Internal split for feature analysis: X_train={X_train.shape}, X_test={X_test.shape}")
    print("(Test fold is set aside and NOT used anywhere in this script.)")

    # --- 1) Raw Pearson correlation (numeric features, TRAIN only) --------
    print("\n--- (1) Pearson correlation of numeric features with target (TRAIN fold only) ---")
    train_df = X_train[numeric_features].copy()
    train_df["_target_"] = y_train.values
    corr_with_target = train_df.corr()["_target_"].drop("_target_")
    corr_with_target = corr_with_target.sort_values(key=lambda s: s.abs(), ascending=False)
    print(corr_with_target)

    # --- Fit preprocessing pipeline on TRAIN only, transform train ---------
    X_train_transformed = preprocessor.fit_transform(X_train, y_train)
    if hasattr(X_train_transformed, "toarray"):
        X_train_transformed = X_train_transformed.toarray()
    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_transformed, columns=feature_names)

    # --- 2) Mutual information (TRAIN only, after encoding/scaling) --------
    print("\n--- (2) Mutual information with target (TRAIN fold, encoded features) ---")
    mi_scores = mutual_info_classif(X_train_df, y_train, random_state=RANDOM_STATE)
    mi_series = pd.Series(mi_scores, index=feature_names).sort_values(ascending=False)
    print(mi_series)

    # --- 3) Model-based importance: Random Forest (TRAIN only) -----------
    print("\n--- (3) Random Forest feature importance (TRAIN fold, encoded features) ---")
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train_df, y_train)
    rf_importance = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
    print(rf_importance)

    # --- Combine into one summary table ------------------------------
    summary = pd.DataFrame({
        "mutual_information": mi_series,
        "rf_importance": rf_importance,
    }).sort_values("rf_importance", ascending=False)
    summary_path = f"{TABLES_DIR}/{dataset_tag}_feature_importance.csv"
    summary.to_csv(summary_path)
    print(f"\nSaved combined feature-importance table to: {summary_path}")

    # --- Plot top features by RF importance -----------------------------
    top_n = min(15, len(rf_importance))
    plt.figure(figsize=(7, 0.4 * top_n + 1.5))
    top_feats = rf_importance.head(top_n)
    sns.barplot(x=top_feats.values, y=top_feats.index, hue=top_feats.index,
                palette="crest", legend=False)
    plt.title(f"{dataset_title}\nTop {top_n} Features by Random Forest Importance (train fold)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_feature_importance.png", dpi=120)
    plt.close()
    print(f"Saved: {PLOTS_DIR}/{dataset_tag}_feature_importance.png")

    # --- Feature selection decision (documented, not applied) -----------
    print(f"\nFEATURE SELECTION DECISION for {dataset_title}:")
    print(f"  Total encoded features: {len(feature_names)}.")
    print("  Given the modest dimensionality of this dataset, NO features are dropped")
    print("  for modeling based on this analysis. All cleaned features from Stage 2 are")
    print("  retained. This ranking is reported for interpretability/discussion in the")
    print("  paper (e.g. to discuss clinically plausible top predictors), not used to")
    print("  prune the model's input space.")
    print("\n")

    return summary


def main():
    # ---------------- Dataset 1 ----------------
    X1, y1, num1, cat1, pass1 = clean_dataset1()
    pre1 = build_pipeline_dataset1(num1, cat1, pass1)
    analyze_dataset("ds1", "Dataset 1 (heart.csv)", X1, y1, pre1, num1)

    # ---------------- Dataset 2 ----------------
    X2, y2, num2, cat2, pass2 = clean_dataset2()
    pre2 = build_pipeline_dataset2(num2, cat2, pass2)
    analyze_dataset("ds2", "Dataset 2 (Cardiovascular_Disease_Dataset.csv)", X2, y2, pre2, num2)

    # ---------------- Dataset 3 ----------------
    X3, y3, num3, nomcat3, ordcat3 = clean_dataset3()
    pre3 = build_pipeline_dataset3(num3, nomcat3, ordcat3)
    analyze_dataset("ds3", "Dataset 3 (CVD Dataset.csv)", X3, y3, pre3, num3)

    print("=" * 90)
    print("STAGE 4 (FEATURE ANALYSIS) COMPLETE.")
    print("Tables saved under results/tables/, plots under results/plots/.")
    print("=" * 90)


if __name__ == "__main__":
    main()
