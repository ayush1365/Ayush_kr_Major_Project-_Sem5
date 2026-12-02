"""
eda.py

STAGE 3: Exploratory Data Analysis (EDA), performed SEPARATELY for each
of the three datasets.

This script reuses the cleaning functions from preprocessing.py (Stage 2)
so that EDA is run on the SAME cleaned feature set that will later be fed
into modeling -- not on the raw, un-cleaned files.

IMPORTANT ON LEAKAGE:
EDA here is purely descriptive/visual (plots, summary stats). No model
parameters, imputation statistics, or scaler statistics are learned or
reused from this step. Looking at distributions/correlations on the full
dataset before splitting is standard, accepted EDA practice and is NOT
the same as fitting a transformer on the full dataset -- no information
computed here (e.g. a median or mean) is later injected into the
train/test pipeline. Actual imputation/scaling fitting happens on the
TRAIN split only, in Stage 5/6.

All plots are saved to results/plots/ with a dataset-specific prefix.
Run from the project root:
    python src/eda.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import clean_dataset1, clean_dataset2, clean_dataset3

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

PLOTS_DIR = "results/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_style("whitegrid")


def outlier_iqr_report(df: pd.DataFrame, numeric_features: list) -> pd.DataFrame:
    """Count outliers per numeric feature using the 1.5*IQR rule."""
    rows = []
    for col in numeric_features:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_outliers = ((series < lower) | (series > upper)).sum()
        rows.append({
            "feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "n_outliers": n_outliers,
            "pct_outliers": round(n_outliers / len(series) * 100, 2),
        })
    return pd.DataFrame(rows)


def run_eda(dataset_tag: str, dataset_title: str, X: pd.DataFrame, y: pd.Series,
            numeric_features: list, categorical_features: list, target_name: str,
            class_labels: dict = None):
    """
    Run full EDA for one dataset.
    dataset_tag   : short prefix used for saved plot filenames, e.g. 'ds1'
    dataset_title : human-readable title for print headers
    X, y          : cleaned feature matrix and target series (from Stage 2)
    numeric_features, categorical_features : column name lists
    target_name   : display name of the target for plot titles
    class_labels  : optional dict mapping encoded target values -> label strings
    """
    print("=" * 90)
    print(f"EDA -- {dataset_title}")
    print("=" * 90)

    df = X.copy()
    df[target_name] = y.values

    # --- Shape -----------------------------------------------------------
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns (features + target)")

    # --- Descriptive statistics --------------------------------------------
    print("\nDescriptive statistics (numeric features):")
    print(df[numeric_features].describe().T)

    # --- Missing value summary ---------------------------------------------
    print("\nMissing value summary:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(missing if not missing.empty else "  None (already handled structurally in Stage 2;")
    print("  remaining NaNs shown above, if any, will be imputed on the train fold in Stage 5/6).")

    # --- Duplicate summary ---------------------------------------------
    n_dupes = df.duplicated().sum()
    print(f"\nDuplicate rows in this cleaned feature+target frame: {n_dupes}")

    # --- Target / class distribution ----------------------------------------
    print(f"\nTarget distribution for '{target_name}':")
    counts = df[target_name].value_counts().sort_index()
    pct = (df[target_name].value_counts(normalize=True).sort_index() * 100).round(2)
    dist_table = pd.DataFrame({"count": counts, "pct": pct})
    if class_labels:
        dist_table.index = [class_labels.get(i, i) for i in dist_table.index]
    print(dist_table)

    # Class imbalance ratio (majority / minority)
    imbalance_ratio = counts.max() / counts.min()
    print(f"\nClass imbalance ratio (majority:minority) = {imbalance_ratio:.2f} : 1")
    if imbalance_ratio >= 3:
        print("  -> Notable class imbalance. Consider stratified splitting (already planned)")
        print("     and possibly class-weighting in later modeling stages.")
    else:
        print("  -> Classes are reasonably balanced.")

    plt.figure(figsize=(5, 4))
    labels_for_plot = [class_labels.get(i, i) for i in counts.index] if class_labels else counts.index
    sns.barplot(x=[str(l) for l in labels_for_plot], y=counts.values, hue=[str(l) for l in labels_for_plot],
                palette="viridis", legend=False)
    plt.title(f"{dataset_title}\nTarget Distribution ({target_name})")
    plt.ylabel("Count")
    plt.xlabel(target_name)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_target_distribution.png", dpi=120)
    plt.close()
    print(f"Saved: {PLOTS_DIR}/{dataset_tag}_target_distribution.png")

    # --- Histograms for numerical variables ------------------------------
    n_num = len(numeric_features)
    n_cols = 3
    n_rows = int(np.ceil(n_num / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric_features):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="steelblue")
        axes[i].set_title(col)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.suptitle(f"{dataset_title} -- Histograms of Numerical Features", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_histograms.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {PLOTS_DIR}/{dataset_tag}_histograms.png")

    # --- Boxplots for numerical variables --------------------------------
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric_features):
        sns.boxplot(y=df[col].dropna(), ax=axes[i], color="lightcoral")
        axes[i].set_title(col)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.suptitle(f"{dataset_title} -- Boxplots of Numerical Features", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_boxplots.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved: {PLOTS_DIR}/{dataset_tag}_boxplots.png")

    # --- Outlier analysis (IQR method) ------------------------------------
    outlier_table = outlier_iqr_report(df, numeric_features)
    print("\nOutlier analysis (1.5*IQR rule):")
    print(outlier_table.to_string(index=False))

    # --- Correlation heatmap ------------------------------------------
    corr_cols = numeric_features + [target_name]
    corr_matrix = df[corr_cols].corr()
    plt.figure(figsize=(0.9 * len(corr_cols) + 2, 0.8 * len(corr_cols) + 2))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title(f"{dataset_title} -- Correlation Heatmap (numeric features + target)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_correlation_heatmap.png", dpi=120)
    plt.close()
    print(f"Saved: {PLOTS_DIR}/{dataset_tag}_correlation_heatmap.png")

    print("\nCorrelation of each numeric feature with target (sorted by |corr|):")
    target_corr = corr_matrix[target_name].drop(target_name).sort_values(key=lambda s: s.abs(), ascending=False)
    print(target_corr)

    # --- Categorical feature distributions --------------------------------
    if categorical_features:
        n_cat = len(categorical_features)
        n_cols_c = 3
        n_rows_c = int(np.ceil(n_cat / n_cols_c))
        fig, axes = plt.subplots(n_rows_c, n_cols_c, figsize=(5 * n_cols_c, 4 * n_rows_c))
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(categorical_features):
            order = df[col].value_counts().index
            sns.countplot(x=df[col], order=order, ax=axes[i], hue=df[col], palette="Set2",
                          legend=False)
            axes[i].set_title(col)
            axes[i].tick_params(axis="x", rotation=30)
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        plt.suptitle(f"{dataset_title} -- Categorical Feature Distributions", y=1.02)
        plt.tight_layout()
        plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_categorical_distributions.png", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved: {PLOTS_DIR}/{dataset_tag}_categorical_distributions.png")

    print("\n")


def main():
    # ---------------- Dataset 1 ----------------
    X1, y1, num1, cat1, pass1 = clean_dataset1()
    run_eda(
        dataset_tag="ds1",
        dataset_title="Dataset 1 (heart.csv)",
        X=X1, y=y1,
        numeric_features=num1,
        categorical_features=cat1 + pass1,
        target_name="HeartDisease",
        class_labels={0: "No Disease", 1: "Disease"},
    )

    # ---------------- Dataset 2 ----------------
    X2, y2, num2, cat2, pass2 = clean_dataset2()
    run_eda(
        dataset_tag="ds2",
        dataset_title="Dataset 2 (Cardiovascular_Disease_Dataset.csv)",
        X=X2, y=y2,
        numeric_features=num2,
        categorical_features=cat2 + pass2,
        target_name="target",
        class_labels={0: "No Disease", 1: "Disease"},
    )

    # ---------------- Dataset 3 ----------------
    X3, y3, num3, nomcat3, ordcat3 = clean_dataset3()
    run_eda(
        dataset_tag="ds3",
        dataset_title="Dataset 3 (CVD Dataset.csv)",
        X=X3, y=y3,
        numeric_features=num3,
        categorical_features=nomcat3 + ordcat3,
        target_name="CVD_Risk_Level_Encoded",
        class_labels={0: "LOW", 1: "INTERMEDIARY", 2: "HIGH"},
    )

    print("=" * 90)
    print("STAGE 3 (EDA) COMPLETE. All plots saved under results/plots/")
    print("=" * 90)


if __name__ == "__main__":
    main()
