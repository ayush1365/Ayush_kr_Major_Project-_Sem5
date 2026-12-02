"""
evaluation.py

STAGE 10 (Section 11 - RESULTS), STAGE 11 (Section 12 - MODEL SELECTION),
and STAGE 12 (Section 13 - MODEL SAVING VERIFICATION).

This script does NOT re-run any experiments. It consolidates the result
tables already produced by traditional_ml.py (Stage 6), dnn_model.py
(Stage 7), federated_learning.py (Stage 8), and
cross_dataset_generalization.py (Stage 9) into:
  - One master results table: Dataset | Model | Accuracy | Precision |
    Recall | F1 | Specificity | ROC-AUC (Experiments A-F).
  - Consolidated comparison graphs (accuracy / F1 / ROC-AUC across every
    dataset and model).
  - A documented model-selection discussion (Section 12) that weighs
    Recall/Sensitivity and ROC-AUC alongside accuracy, as required for
    a healthcare risk-prediction task, and explicitly does NOT declare
    a single "best model overall" across fundamentally different
    datasets/tasks -- only per-dataset recommendations, since Dataset 3
    is a different (3-class, harder, more realistic) problem than
    Datasets 1-2.
  - A model-saving manifest (Section 13) verifying that every saved
    model file has its required companion preprocessing artifact.

IMPORTANT: every number here was already computed by actually running
the experiments in Stages 6-9; nothing here is fabricated or invented.

Run from the project root (AFTER traditional_ml.py, dnn_model.py,
federated_learning.py, and cross_dataset_generalization.py have all
been run at least once, since this script reads their output CSVs):
    python src/evaluation.py
"""

import os
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
MODELS_DIR = "models"
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_required_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required results file not found: {path}\n"
            f"Make sure you have run the corresponding stage script first."
        )
    return pd.read_csv(path)


# =============================================================================
# SECTION 11: RESULTS -- master table + comparison graphs (Experiments A-F)
# =============================================================================

def build_master_results_table():
    print("=" * 90)
    print("SECTION 11 -- CONSOLIDATED RESULTS (Experiments A-F: Traditional ML + DNN)")
    print("=" * 90)

    trad = load_required_csv(f"{TABLES_DIR}/all_traditional_ml_results.csv")
    dnn = load_required_csv(f"{TABLES_DIR}/all_dnn_results.csv")
    dnn = dnn.drop(columns=[c for c in dnn.columns if c == "Epochs_Trained"])

    master = pd.concat([trad, dnn], ignore_index=True)
    master = master[["Dataset", "Model", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]]
    master_path = f"{TABLES_DIR}/master_results_table.csv"
    master.to_csv(master_path, index=False)

    print(f"\nMaster results table (Dataset | Model | Accuracy | Precision | Recall | F1 | "
          f"Specificity | ROC-AUC) saved to: {master_path}\n")
    print(master.round(4).to_string(index=False))

    return master


def plot_master_comparisons(master: pd.DataFrame):
    datasets = master["Dataset"].unique()

    for metric in ["Accuracy", "F1", "ROC_AUC"]:
        fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 5), sharey=True)
        if len(datasets) == 1:
            axes = [axes]
        for ax, ds in zip(axes, datasets):
            sub = master[master["Dataset"] == ds].set_index("Model")[metric].sort_values()
            sub.plot(kind="barh", ax=ax, color="teal")
            ax.set_title(ds, fontsize=10)
            ax.set_xlabel(metric)
            ax.set_xlim(0, 1.05)
        plt.suptitle(f"{metric} Comparison Across All Models and Datasets (Experiments A-F)")
        plt.tight_layout()
        out_path = f"{PLOTS_DIR}/master_{metric.lower()}_comparison.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")


# =============================================================================
# SECTION 11 (continued): DNN vs Federated vs Centralized, cross-dataset
# =============================================================================

def summarize_federated_and_generalization():
    print("\n" + "=" * 90)
    print("SECTION 11 (continued) -- Federated/Centralized DNN and Cross-Dataset Generalization")
    print("=" * 90)

    fed_path = f"{TABLES_DIR}/federated_vs_centralized_results.csv"
    exp_h_path = f"{TABLES_DIR}/experiment_h_cross_dataset_results.csv"

    if os.path.exists(fed_path):
        fed = pd.read_csv(fed_path)
        combined_only = fed[fed["Test_Set"] == "Combined (all clients)"]
        print("\nFederated DNN vs Centralized DNN (combined test set, common feature space):")
        print(combined_only[["Model", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]]
              .round(4).to_string(index=False))
    else:
        print(f"\n(Skipped: {fed_path} not found -- run federated_learning.py first.)")

    if os.path.exists(exp_h_path):
        exp_h = pd.read_csv(exp_h_path)
        print("\nExperiment H -- Cross-Dataset Generalization (model trained ONLY on Dataset 1):")
        print(exp_h.round(4).to_string(index=False))
    else:
        print(f"\n(Skipped: {exp_h_path} not found -- run cross_dataset_generalization.py first.)")


# =============================================================================
# SECTION 12: MODEL SELECTION
# =============================================================================

def model_selection_discussion(master: pd.DataFrame):
    print("\n" + "=" * 90)
    print("SECTION 12 -- MODEL SELECTION")
    print("=" * 90)
    print("""
Because this is a healthcare risk-prediction research project, model
selection below weighs Recall/Sensitivity and ROC-AUC alongside
Accuracy -- NOT accuracy alone. A high-accuracy model that misses many
true positive (disease-present / elevated-risk) cases is of limited
value in a screening context, so Recall and ROC-AUC are given equal or
greater weight than Accuracy in the discussion below.

IMPORTANT: We do NOT declare one single "best model overall" across all
three datasets, because Dataset 3 is a fundamentally different, harder,
more realistic problem (3-class, imbalanced, genuine missingness, weak
univariate signal -- see Stages 3-4) than Datasets 1-2 (binary, cleaner,
smaller). A per-dataset recommendation is the scientifically honest
approach.
""")

    for ds in master["Dataset"].unique():
        sub = master[master["Dataset"] == ds].copy()
        # Rank primarily by Recall, tie-break by ROC-AUC, as justified above.
        sub_sorted = sub.sort_values(["Recall", "ROC_AUC"], ascending=False)
        top = sub_sorted.iloc[0]
        best_f1_row = sub.sort_values("F1", ascending=False).iloc[0]
        best_auc_row = sub.sort_values("ROC_AUC", ascending=False).iloc[0]

        print(f"\n--- {ds} ---")
        print(f"Highest Recall/Sensitivity: {top['Model']} (Recall={top['Recall']:.4f}, "
              f"ROC-AUC={top['ROC_AUC']:.4f}, Accuracy={top['Accuracy']:.4f})")
        print(f"Highest F1 (balance of Precision/Recall): {best_f1_row['Model']} "
              f"(F1={best_f1_row['F1']:.4f})")
        print(f"Highest ROC-AUC (overall discriminative ability): {best_auc_row['Model']} "
              f"(ROC-AUC={best_auc_row['ROC_AUC']:.4f})")

        if top["Model"] == best_f1_row["Model"] == best_auc_row["Model"]:
            print(f"=> RECOMMENDATION for {ds}: {top['Model']} "
                  f"(agrees across Recall, F1, and ROC-AUC).")
        else:
            print(f"=> RECOMMENDATION for {ds}: no single model dominates every metric. "
                  f"For a screening-oriented use case prioritizing not missing true "
                  f"positive cases, {top['Model']} is preferred for its higher Recall; "
                  f"if a better Precision/Recall balance is desired, {best_f1_row['Model']} "
                  f"is the alternative.")

    print("\n" + "-" * 90)
    print("REMINDER (also displayed in the Streamlit app): this system is an academic")
    print("decision-support prototype. It has NOT undergone clinical validation and must")
    print("NOT be presented, marketed, or used as a medical diagnostic tool.")
    print("-" * 90)


# =============================================================================
# SECTION 13: MODEL SAVING VERIFICATION
# =============================================================================

def verify_model_saving():
    print("\n" + "=" * 90)
    print("SECTION 13 -- MODEL SAVING VERIFICATION")
    print("=" * 90)

    all_files = sorted(glob.glob(f"{MODELS_DIR}/*"))
    print(f"\nFiles currently present in {MODELS_DIR}/:")
    manifest_rows = []
    for f in all_files:
        size_kb = os.path.getsize(f) / 1024
        manifest_rows.append({"file": os.path.basename(f), "size_KB": round(size_kb, 1)})
        print(f"  {os.path.basename(f):45s} ({size_kb:8.1f} KB)")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = f"{TABLES_DIR}/model_saving_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"\nSaved model-saving manifest to: {manifest_path}")

    # --- Verify traditional ML models each carry their preprocessing pipeline --
    print("\nVerifying traditional ML models include their preprocessing pipeline...")
    import joblib
    trad_model_files = glob.glob(f"{MODELS_DIR}/ds*_*.joblib")
    trad_model_files = [f for f in trad_model_files if "preprocessor" not in f]
    all_ok = True
    for f in trad_model_files:
        try:
            obj = joblib.load(f)
            has_preprocessor = hasattr(obj, "named_steps") and "preprocessor" in obj.named_steps
            status = "OK (pipeline includes preprocessor)" if has_preprocessor else "WARNING: no preprocessor step found"
            if not has_preprocessor:
                all_ok = False
            print(f"  {os.path.basename(f):45s} -> {status}")
        except Exception as e:
            print(f"  {os.path.basename(f):45s} -> ERROR loading: {e}")
            all_ok = False

    # --- Verify DNN models have a companion preprocessor file --------------
    print("\nVerifying DNN models have a companion saved preprocessing pipeline...")
    dnn_model_files = glob.glob(f"{MODELS_DIR}/ds*_dnn.keras")
    for f in dnn_model_files:
        tag = os.path.basename(f).replace("_dnn.keras", "")
        companion = f"{MODELS_DIR}/{tag}_dnn_preprocessor.joblib"
        status = "OK (preprocessor found)" if os.path.exists(companion) else "WARNING: missing preprocessor"
        if not os.path.exists(companion):
            all_ok = False
        print(f"  {os.path.basename(f):45s} -> {status}")

    # --- Verify federated/centralized models have the common preprocessor --
    print("\nVerifying federated/centralized models have their common-feature preprocessor...")
    for name in ["federated_global_dnn.keras", "centralized_common_dnn.keras"]:
        f = f"{MODELS_DIR}/{name}"
        companion = f"{MODELS_DIR}/common_features_preprocessor.joblib"
        if os.path.exists(f):
            status = "OK (shared common preprocessor found)" if os.path.exists(companion) else "WARNING: missing preprocessor"
            if not os.path.exists(companion):
                all_ok = False
            print(f"  {name:45s} -> {status}")
        else:
            print(f"  {name:45s} -> NOT FOUND (run federated_learning.py)")

    print(f"\nOverall model-saving check: {'ALL OK' if all_ok else 'SOME WARNINGS -- see above'}")
    return manifest_df


def main():
    master = build_master_results_table()
    plot_master_comparisons(master)
    summarize_federated_and_generalization()
    model_selection_discussion(master)
    verify_model_saving()

    print("\n" + "=" * 90)
    print("STAGE 10-12 (RESULTS, MODEL SELECTION, MODEL SAVING VERIFICATION) COMPLETE.")
    print("=" * 90)


if __name__ == "__main__":
    main()
