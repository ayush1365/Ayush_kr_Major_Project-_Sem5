"""
data_loading.py

STAGE 1: Dataset inspection.

This script ONLY loads and inspects the three raw datasets. It does NOT
clean, encode, scale, or train anything. The goal is to understand exactly
what we are working with before making any preprocessing decisions.

Run from the project root:
    python src/data_loading.py
"""

import pandas as pd
import numpy as np
import os

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

# ---------------------------------------------------------------------------
# Paths (relative to project root "heart-disease-risk-prediction/")
# ---------------------------------------------------------------------------
DATA_DIR = "data"

DATASET_PATHS = {
    "Dataset 1 (heart.csv)": os.path.join(DATA_DIR, "heart(1).csv"),
    "Dataset 2 (Cardiovascular_Disease_Dataset.csv)": os.path.join(
        DATA_DIR, "Cardiovascular_Disease_Dataset(2).csv"
    ),
    "Dataset 3 (CVD Dataset.csv)": os.path.join(DATA_DIR, "CVD Dataset(1).csv"),
}

# The target column name given for each dataset in the project brief.
# We will VERIFY these actually exist in the file rather than assuming.
EXPECTED_TARGETS = {
    "Dataset 1 (heart.csv)": "HeartDisease",
    "Dataset 2 (Cardiovascular_Disease_Dataset.csv)": "target",
    "Dataset 3 (CVD Dataset.csv)": "CVD Risk Level",
}


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find file at: {path}")
    df = pd.read_csv(path)
    return df


def infer_feature_types(df: pd.DataFrame, target_col: str):
    """
    Split columns into numerical vs categorical based on dtype and
    number of unique values. This is a heuristic first pass -- final
    decisions are documented per-dataset in the printed output below.
    """
    numerical_cols = []
    categorical_cols = []

    for col in df.columns:
        if col == target_col:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            n_unique = df[col].nunique(dropna=True)
            # Heuristic: numeric column with very few unique values is
            # likely a coded categorical variable (e.g. sex encoded 0/1,
            # chest pain type encoded 0-3). We flag it but keep the
            # final call to be made explicitly per dataset later.
            if n_unique <= 10:
                categorical_cols.append((col, "numeric-coded categorical (<=10 unique values)"))
            else:
                numerical_cols.append(col)
        else:
            categorical_cols.append((col, "object/string dtype"))

    return numerical_cols, categorical_cols


def inspect_dataset(name: str, path: str, expected_target: str):
    print("=" * 90)
    print(name)
    print("=" * 90)
    print(f"File path: {path}")

    df = load_dataset(path)

    # --- Shape -------------------------------------------------------
    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")

    # --- Column names --------------------------------------------------
    print(f"\nColumn names ({len(df.columns)}):")
    for c in df.columns:
        print(f"  - {c!r}")

    # --- Verify target column exists -----------------------------------
    if expected_target in df.columns:
        print(f"\nTarget column '{expected_target}' FOUND in this dataset. Good.")
    else:
        print(f"\nWARNING: Expected target column '{expected_target}' was NOT found.")
        print("Actual columns are listed above -- inspect manually before proceeding.")

    # --- Data types ------------------------------------------------------
    print("\nData types:")
    print(df.dtypes)

    # --- Missing values ----------------------------------------------------
    print("\nMissing values per column:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_report = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    missing_report = missing_report[missing_report["missing_count"] > 0]
    if missing_report.empty:
        print("  No missing values (NaN) detected in any column.")
    else:
        print(missing_report)

    # --- Duplicate rows ------------------------------------------------
    n_dupes = df.duplicated().sum()
    print(f"\nDuplicate rows (fully identical rows): {n_dupes}")

    # --- Unique values per column (helps spot categorical vs numeric,
    #     and spot placeholder/invalid values like -1, 999, '?') --------
    print("\nUnique value counts per column (and sample values):")
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        sample_vals = df[col].dropna().unique()
        sample_vals = sample_vals[:8]
        print(f"  - {col!r}: {n_unique} unique values. Sample: {list(sample_vals)}")

    # --- Target distribution --------------------------------------------
    if expected_target in df.columns:
        print(f"\nTarget distribution for '{expected_target}':")
        print(df[expected_target].value_counts(dropna=False))
        print("\nTarget distribution (normalized %):")
        print((df[expected_target].value_counts(normalize=True, dropna=False) * 100).round(2))

    # --- Numerical vs categorical features (heuristic) --------------------
    num_cols, cat_cols = infer_feature_types(df, expected_target)
    print(f"\nLikely NUMERICAL features ({len(num_cols)}):")
    for c in num_cols:
        print(f"  - {c}")
    print(f"\nLikely CATEGORICAL features ({len(cat_cols)}):")
    for c, reason in cat_cols:
        print(f"  - {c}  [{reason}]")

    # --- Descriptive stats for numeric columns -----------------------
    print("\nDescriptive statistics (numeric columns):")
    print(df.describe().T)

    print("\n")
    return df


def main():
    dataframes = {}
    for name, path in DATASET_PATHS.items():
        target = EXPECTED_TARGETS[name]
        df = inspect_dataset(name, path, target)
        dataframes[name] = df

    # -----------------------------------------------------------------
    # Cross-dataset column comparison -- helps with common-feature
    # identification required later for the federated learning stage.
    # No feature mapping is invented here; this is purely descriptive.
    # -----------------------------------------------------------------
    print("=" * 90)
    print("CROSS-DATASET COLUMN OVERVIEW (raw column names, no mapping applied)")
    print("=" * 90)
    for name, df in dataframes.items():
        print(f"\n{name}: {list(df.columns)}")

    return dataframes


if __name__ == "__main__":
    main()
