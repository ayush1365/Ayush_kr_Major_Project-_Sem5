"""
data_split.py

STAGE 5: Train/Test split, performed SEPARATELY for each dataset.

This module is the SINGLE SOURCE OF TRUTH for train/test splitting.
Every downstream script (traditional_ml.py, dnn_model.py,
federated_learning.py, evaluation.py) imports get_split() from here
instead of re-splitting the data itself. This guarantees:
  - The exact same rows end up in train/test for every model and every
    experiment on a given dataset (fair, apples-to-apples comparison).
  - The split is done ONCE, BEFORE any preprocessing statistic
    (imputation median, scaler mean/std, encoder categories) is learned,
    so no information from the test set leaks into training.

Split configuration (fixed, reproducible):
  - test_size = 0.20
  - random_state = 42
  - stratify = y (stratified split, since ALL three targets are
    classification problems -- HeartDisease binary, target binary,
    CVD Risk Level 3-class -- and Dataset 3 in particular is imbalanced,
    see Stage 3 EDA, so stratification is important there).

Preprocessing pipelines (imputer/scaler/encoder) are returned UNFIT.
Callers MUST do:
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_test_t  = preprocessor.transform(X_test)
i.e. fit on train, transform test -- never fit on test or on the full
dataset.

Run from the project root to see the split report for all 3 datasets:
    python src/data_split.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import (
    clean_dataset1, build_pipeline_dataset1,
    clean_dataset2, build_pipeline_dataset2,
    clean_dataset3, build_pipeline_dataset3,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

TABLES_DIR = "results/tables"
os.makedirs(TABLES_DIR, exist_ok=True)


def get_split(dataset_name: str):
    """
    dataset_name: one of 'dataset1', 'dataset2', 'dataset3'

    Returns a dict with:
      X_train, X_test, y_train, y_test : pandas objects, raw cleaned
                                          features (NOT yet imputed/
                                          scaled/encoded)
      preprocessor : an UNFIT sklearn ColumnTransformer for this dataset
      feature_info : dict describing numeric/categorical column lists
                      (useful for feature-name bookkeeping downstream)
    """
    if dataset_name == "dataset1":
        X, y, num, cat, passthrough = clean_dataset1()
        preprocessor = build_pipeline_dataset1(num, cat, passthrough)
        feature_info = {"numeric": num, "categorical": cat, "passthrough": passthrough}
    elif dataset_name == "dataset2":
        X, y, num, cat, passthrough = clean_dataset2()
        preprocessor = build_pipeline_dataset2(num, cat, passthrough)
        feature_info = {"numeric": num, "categorical": cat, "passthrough": passthrough}
    elif dataset_name == "dataset3":
        X, y, num, nomcat, ordcat = clean_dataset3()
        preprocessor = build_pipeline_dataset3(num, nomcat, ordcat)
        feature_info = {"numeric": num, "nominal_categorical": nomcat, "ordinal_categorical": ordcat}
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name!r}. "
                          f"Expected 'dataset1', 'dataset2', or 'dataset3'.")

    stratify_arg = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_arg,
    )

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "preprocessor": preprocessor,
        "feature_info": feature_info,
    }


def report_split(dataset_tag: str, dataset_title: str, split: dict):
    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]

    print("=" * 90)
    print(f"TRAIN/TEST SPLIT -- {dataset_title}")
    print("=" * 90)
    print(f"Split config: test_size={TEST_SIZE}, random_state={RANDOM_STATE}, stratify=y")
    print(f"\nTotal rows: {len(X_train) + len(X_test)}")
    print(f"Train rows: {len(X_train)}  ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)")
    print(f"Test rows:  {len(X_test)}  ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)")

    print("\nTrain target distribution:")
    train_dist = pd.DataFrame({
        "count": y_train.value_counts().sort_index(),
        "pct": (y_train.value_counts(normalize=True).sort_index() * 100).round(2),
    })
    print(train_dist)

    print("\nTest target distribution:")
    test_dist = pd.DataFrame({
        "count": y_test.value_counts().sort_index(),
        "pct": (y_test.value_counts(normalize=True).sort_index() * 100).round(2),
    })
    print(test_dist)

    # Verify stratification worked: train/test class proportions should be close
    max_pct_diff = (train_dist["pct"] - test_dist["pct"]).abs().max()
    print(f"\nMax |train_pct - test_pct| across classes: {max_pct_diff:.2f} percentage points")
    if max_pct_diff < 2.0:
        print("  -> Stratification confirmed: class proportions are well-preserved between splits.")
    else:
        print("  -> WARNING: class proportions differ more than expected; re-check stratify arg.")

    # Save the row indices used, for full reproducibility / audit trail.
    idx_path_train = f"{TABLES_DIR}/{dataset_tag}_train_indices.csv"
    idx_path_test = f"{TABLES_DIR}/{dataset_tag}_test_indices.csv"
    pd.Series(X_train.index, name="row_index").to_csv(idx_path_train, index=False)
    pd.Series(X_test.index, name="row_index").to_csv(idx_path_test, index=False)
    print(f"\nSaved train row indices to: {idx_path_train}")
    print(f"Saved test row indices to:  {idx_path_test}")
    print("\n")


def main():
    split1 = get_split("dataset1")
    report_split("ds1", "Dataset 1 (heart.csv)", split1)

    split2 = get_split("dataset2")
    report_split("ds2", "Dataset 2 (Cardiovascular_Disease_Dataset.csv)", split2)

    split3 = get_split("dataset3")
    report_split("ds3", "Dataset 3 (CVD Dataset.csv)", split3)

    print("=" * 90)
    print("STAGE 5 (TRAIN/TEST SPLIT) COMPLETE.")
    print("All downstream modeling scripts will import get_split() from this file")
    print("to guarantee identical, leakage-free splits across every experiment.")
    print("=" * 90)


if __name__ == "__main__":
    main()
