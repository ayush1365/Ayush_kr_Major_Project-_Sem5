"""
cross_dataset_generalization.py

STAGE 9 / EXPERIMENT H: Cross-Dataset Generalization.

GOAL: investigate whether a model trained ONLY on Dataset 1 can
generalize to Dataset 2 and Dataset 3 WITHOUT any retraining, using the
common/compatible feature space identified in Stage 8
(Age, Sex, BP, Cholesterol, FastingBS).

METHODOLOGY (as required by the brief):
- Train a SINGLE selected model on Dataset 1's TRAIN split only.
- Fit the feature preprocessing (imputer + scaler) on Dataset 1's TRAIN
  split ONLY. This is important: Datasets 2 and 3 are transformed using
  DATASET 1's statistics, not their own -- this is what makes it a fair
  test of "does a model trained elsewhere still work here", rather than
  quietly re-adapting to each new dataset's distribution (which would
  defeat the purpose of a generalization test).
- The model is evaluated on Dataset 1's own TEST split (reference,
  in-domain performance) and on Dataset 2's and Dataset 3's TEST splits
  (out-of-domain / cross-dataset performance) -- the SAME test splits
  used throughout this entire project (Stage 5), so results are
  comparable with every other experiment.
- The model is NEVER retrained or re-fit on Dataset 2 or Dataset 3 data.

MODEL CHOICE:
We select Logistic Regression as the "selected model" for this
experiment. Rationale: it is a simple, well-calibrated, interpretable
baseline. Using a more complex/high-capacity model here would risk
overfitting to Dataset-1-specific idiosyncrasies unrelated to genuine
cross-population signal, which would confound the generalization
question this experiment is designed to answer. A simple linear
decision boundary over 5 harmonized clinical features is also easier
to reason about when performance changes across datasets.

LIMITATIONS (also printed at the end of this script's output):
- Dataset 3's target was harmonized to binary (see Stage 8 docstring)
  to allow a single shared label definition -- this is a different
  clinical question than Datasets 1/2's binary label.
- Dataset 2's Sex encoding (gender=1 assumed Male) is an unverified
  assumption (see Stage 8 docstring).
- The three datasets almost certainly come from different underlying
  patient populations (different countries/health systems/eras), which
  is itself a source of expected performance degradation independent of
  the modeling choices made here.

Run from the project root:
    python src/cross_dataset_generalization.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from data_split import get_split
from traditional_ml import evaluate_predictions, plot_confusion_matrix, plot_roc_curve
from federated_learning import COMMON_COLUMNS

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

RANDOM_STATE = 42


def extract_raw_common(X: pd.DataFrame, dataset_key: str) -> pd.DataFrame:
    """
    Extract the 5 common columns in RAW (unimputed, unscaled) form, with
    only the necessary encoding harmonization (Sex to 0/1, FastingBS
    threshold for Dataset 3). No imputation or scaling is applied here
    -- that is done afterward using Dataset 1's fitted statistics only.
    """
    if dataset_key == "dataset1":
        return pd.DataFrame({
            "Age": X["Age"].astype(float).values,
            "Sex": (X["Sex"] == "M").astype(float).values,
            "BP": X["RestingBP"].astype(float).values,
            "Cholesterol": X["Cholesterol"].astype(float).values,
            "FastingBS": X["FastingBS"].astype(float).values,
        }, index=X.index)
    elif dataset_key == "dataset2":
        return pd.DataFrame({
            "Age": X["age"].astype(float).values,
            "Sex": X["gender"].astype(float).values,  # assumed 1=Male, see docstring
            "BP": X["restingBP"].astype(float).values,
            "Cholesterol": X["serumcholestrol"].astype(float).values,
            "FastingBS": X["fastingbloodsugar"].astype(float).values,
        }, index=X.index)
    elif dataset_key == "dataset3":
        fbs_cont = X["Fasting Blood Sugar (mg/dL)"].astype(float)
        # Median used only to fill isolated NaNs before thresholding;
        # the >=120 mg/dL cutoff itself is the fixed clinical convention
        # (same one used to derive FastingBS in Datasets 1/2).
        fbs_filled = fbs_cont.fillna(fbs_cont.median())
        return pd.DataFrame({
            "Age": X["Age"].astype(float).values,
            "Sex": (X["Sex"] == "M").astype(float).values,
            "BP": X["Systolic BP"].astype(float).values,
            "Cholesterol": X["Total Cholesterol (mg/dL)"].astype(float).values,
            "FastingBS": (fbs_filled >= 120).astype(float).values,
        }, index=X.index)
    else:
        raise ValueError(f"Unknown dataset_key: {dataset_key!r}")


def harmonize_target(y: pd.Series, dataset_key: str) -> pd.Series:
    """Dataset 3's 3-class target -> binary elevated-risk label. Others unchanged."""
    if dataset_key == "dataset3":
        return (y >= 1).astype(int)
    return y.astype(int)


def run_experiment_h():
    print("=" * 90)
    print("EXPERIMENT H -- CROSS-DATASET GENERALIZATION")
    print("=" * 90)
    print("Model is trained ONLY on Dataset 1. It is NEVER retrained on Dataset 2 or 3.")
    print("Preprocessing (imputer+scaler) is fit ONLY on Dataset 1's training split.\n")

    # --- Load Dataset 1 train/test (the ONLY data used for fitting anything) --
    split1 = get_split("dataset1")
    X1_train_raw, X1_test_raw = split1["X_train"], split1["X_test"]
    y1_train_raw, y1_test_raw = split1["y_train"], split1["y_test"]

    common_train1 = extract_raw_common(X1_train_raw, "dataset1")
    common_test1 = extract_raw_common(X1_test_raw, "dataset1")
    y1_train = harmonize_target(y1_train_raw, "dataset1")
    y1_test = harmonize_target(y1_test_raw, "dataset1")

    # --- Fit imputer + scaler on DATASET 1 TRAIN ONLY -----------------
    numeric_cols = ["Age", "BP", "Cholesterol"]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    common_train1[numeric_cols] = imputer.fit_transform(common_train1[numeric_cols])
    common_train1[numeric_cols] = scaler.fit_transform(common_train1[numeric_cols])
    common_test1[numeric_cols] = imputer.transform(common_test1[numeric_cols])
    common_test1[numeric_cols] = scaler.transform(common_test1[numeric_cols])

    X1_train_final = common_train1[COMMON_COLUMNS].values
    X1_test_final = common_test1[COMMON_COLUMNS].values

    print(f"Dataset 1 (source domain) train shape: {X1_train_final.shape}, "
          f"test shape: {X1_test_final.shape}")

    # --- Train the SELECTED model on Dataset 1 ONLY ----------------------
    print("\nSelected model: Logistic Regression (see module docstring for rationale).")
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(X1_train_final, y1_train)
    print("Model trained on Dataset 1 train split. This exact fitted model (and the exact")
    print("imputer/scaler fit on Dataset 1) will now be applied, UNCHANGED, to Datasets 2 and 3.\n")

    # --- Prepare Dataset 2 and Dataset 3 TEST splits using DATASET-1's stats --
    results_rows = []
    labels = [0, 1]
    label_names = ["No/Low Risk", "Elevated Risk"]

    eval_targets = {
        "Dataset 1 (in-domain, reference)": (X1_test_final, y1_test.values),
    }

    for key, title in [("dataset2", "Dataset 2 (cross-dataset)"), ("dataset3", "Dataset 3 (cross-dataset)")]:
        split = get_split(key)
        X_test_raw = split["X_test"]
        y_test_raw = split["y_test"]

        common_test = extract_raw_common(X_test_raw, key)
        # Apply DATASET 1's imputer/scaler -- NOT fit again here.
        common_test[numeric_cols] = imputer.transform(common_test[numeric_cols])
        common_test[numeric_cols] = scaler.transform(common_test[numeric_cols])
        X_test_final = common_test[COMMON_COLUMNS].values
        y_test_final = harmonize_target(y_test_raw, key).values

        eval_targets[title] = (X_test_final, y_test_final)

    # --- Evaluate the Dataset-1-trained model on all three test sets ------
    for title, (X_eval, y_eval) in eval_targets.items():
        y_pred = model.predict(X_eval)
        y_proba = model.predict_proba(X_eval)

        metrics = evaluate_predictions(y_eval, y_pred, y_proba, labels, 2)
        results_rows.append({"Evaluated_On": title, **metrics})

        print(f"\n{title}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        safe_name = title.split(" ")[0].lower() + "_" + title.split(" ")[1].strip("(),")
        plot_confusion_matrix(y_eval, y_pred, labels, label_names,
                               f"Experiment H: Dataset-1-trained model\nEvaluated on {title}",
                               f"{PLOTS_DIR}/exp_h_{safe_name}_confusion_matrix.png")
        plot_roc_curve(y_eval, y_proba, labels, label_names, 2,
                        f"Experiment H: Dataset-1-trained model\nEvaluated on {title}",
                        f"{PLOTS_DIR}/exp_h_{safe_name}_roc_curve.png")

    results_df = pd.DataFrame(results_rows)
    table_path = f"{TABLES_DIR}/experiment_h_cross_dataset_results.csv"
    results_df.to_csv(table_path, index=False)
    print(f"\nSaved Experiment H results table to: {table_path}")
    print("\nFull table:")
    print(results_df.round(4).to_string(index=False))

    # --- Comparison bar chart -----------------------------------------
    plt.figure(figsize=(9, 5))
    plot_df = results_df.set_index("Evaluated_On")[["Accuracy", "F1", "ROC_AUC"]]
    plot_df.plot(kind="bar", ax=plt.gca(), colormap="cool")
    plt.title("Experiment H: Cross-Dataset Generalization\n(Model trained ONLY on Dataset 1)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    chart_path = f"{PLOTS_DIR}/experiment_h_comparison.png"
    plt.savefig(chart_path, dpi=120)
    plt.close()
    print(f"Saved: {chart_path}")

    # --- Print performance drop-off (generalization gap) -----------------
    ref_row = results_df[results_df["Evaluated_On"] == "Dataset 1 (in-domain, reference)"].iloc[0]
    print("\nGeneralization gap (in-domain reference vs cross-dataset performance):")
    for _, row in results_df.iterrows():
        if row["Evaluated_On"] == "Dataset 1 (in-domain, reference)":
            continue
        acc_drop = ref_row["Accuracy"] - row["Accuracy"]
        auc_drop = ref_row["ROC_AUC"] - row["ROC_AUC"]
        print(f"  {row['Evaluated_On']}: Accuracy drop = {acc_drop:+.4f}, ROC-AUC drop = {auc_drop:+.4f}")

    # --- Documented limitations (printed explicitly, not silently assumed) --
    print("\n" + "=" * 90)
    print("LIMITATIONS OF EXPERIMENT H (documented explicitly)")
    print("=" * 90)
    print("""
1. Dataset 3's target was harmonized from a 3-class risk category
   (LOW/INTERMEDIARY/HIGH) into a binary 'elevated risk' label. This is
   a DIFFERENT clinical question than Datasets 1/2's 'diagnosed disease
   presence' label, so cross-dataset performance on Dataset 3 partly
   reflects this label-definition mismatch, not only population shift.

2. Dataset 2's Sex feature (gender=0/1) encoding direction (which value
   means Male) is an UNVERIFIED ASSUMPTION carried over from Stage 8.
   If this assumption is incorrect, Sex's contribution to predictions
   on Dataset 2 would be systematically inverted.

3. 'BP' is treated as systolic blood pressure for all three datasets,
   and 'FastingBS' relies on the same >=120 mg/dL clinical threshold
   applied consistently -- but the underlying MEASUREMENT PROCESS,
   equipment, and clinical protocols behind these numbers likely differ
   across the three original data sources (different countries/studies),
   which is a standard, expected limitation of any cross-dataset
   clinical ML evaluation.

4. The three datasets almost certainly represent different, non-
   overlapping patient populations. Any accuracy/AUC drop observed
   here reflects a MIX of (a) genuine distributional/population shift,
   which is exactly what this experiment is designed to reveal, and
   (b) the label/encoding limitations above, which are artifacts of
   this specific harmonization exercise rather than genuine clinical
   non-generalizability.
""")

    print("=" * 90)
    print("STAGE 9 (EXPERIMENT H) COMPLETE.")
    print("=" * 90)

    return results_df


if __name__ == "__main__":
    run_experiment_h()
