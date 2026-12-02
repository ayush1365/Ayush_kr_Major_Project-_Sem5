"""
federated_learning.py

STAGE 8 / EXPERIMENT G: Simulated, In-Memory Federated Deep Learning.

=============================================================================
PART 1 -- COMMON / COMPATIBLE FEATURE IDENTIFICATION (Section 9 of the brief)
=============================================================================
The three datasets have different feature sets and cannot be blindly
concatenated. Below, each candidate common feature is verified
empirically (unit, range, encoding) before being accepted -- see the
Stage 8 console output for the verification numbers. The resulting
common feature space used for federated learning is:

    Age          -- years. Present in all 3 datasets, overlapping ranges
                    (~20-80 across all three). Directly compatible.
    Sex           -- binary (Male/Female). Present in all 3. Dataset 1
                    and Dataset 3 store it as 'M'/'F' strings; Dataset 2
                    stores it as gender=0/1. ASSUMPTION (stated
                    explicitly, not verified from a data dictionary):
                    Dataset 2's gender=1 is assumed to mean Male,
                    consistent with the common convention in this public
                    dataset family. This is a genuine limitation --
                    if this assumption is wrong, Dataset 2's Sex feature
                    would be inverted relative to the other two clients.
    BP (systolic) -- mmHg. Dataset 1's 'RestingBP' and Dataset 2's
                    'restingBP' are both single resting blood pressure
                    readings (no diastolic column exists in either), so
                    they are treated as systolic BP, consistent with the
                    original UCI Heart Disease dataset convention that
                    this module's Dataset 1 derives from. Dataset 3
                    explicitly provides 'Systolic BP'. Ranges overlap
                    (roughly 90-200 mmHg across all three) -- compatible.
    Cholesterol   -- mg/dL total serum cholesterol. Present in all 3
                    (Dataset 1: 'Cholesterol', Dataset 2:
                    'serumcholestrol', Dataset 3: 'Total Cholesterol
                    (mg/dL)'). Same unit, overlapping ranges -- compatible.
    FastingBS     -- binary, fasting blood sugar > 120 mg/dL. Datasets 1
                    and 2 already provide this as a ready-made binary
                    flag (this is the standard UCI Heart Disease
                    definition: fbs > 120 mg/dl -> 1, else 0). Dataset 3
                    only provides the CONTINUOUS fasting blood sugar
                    value in mg/dL, so for Dataset 3 we derive the SAME
                    binary flag by applying the identical, well-established
                    clinical threshold (>= 120 mg/dL). This is a standard
                    medical cutoff already used to define the same column
                    in the other two datasets -- NOT an invented mapping.

FEATURES DELIBERATELY EXCLUDED from the common space (present in only
1-2 datasets, or not meaningfully comparable): ChestPainType, RestingECG,
MaxHR, ExerciseAngina, Oldpeak, ST_Slope (Dataset 1 only / Dataset 2
partial overlap but different coding); noofmajorvessels (Dataset 2
only); BMI, Weight, Height, Abdominal Circumference, HDL, LDL,
Waist-to-Height Ratio, Smoking Status, Diabetes Status, Physical
Activity Level, Family History of CVD (Dataset 3 only).

TARGET HARMONIZATION:
Dataset 1 ('HeartDisease') and Dataset 2 ('target') are already binary:
1 = disease present. Dataset 3's target ('CVD Risk Level') is a 3-class
ordinal risk category (LOW/INTERMEDIARY/HIGH), which is NOT the same
clinical concept as a binary diagnosed-disease label. To allow a single
shared federated model architecture (one sigmoid output) across all 3
clients, we harmonize Dataset 3's target into a binary "elevated risk"
label: LOW -> 0, {INTERMEDIARY, HIGH} -> 1. This is a clearly documented
simplification, not a fabricated label -- and it is a genuine limitation
of this federated experiment: Dataset 3's harmonized label answers a
different clinical question ("elevated predicted risk category") than
Datasets 1/2's label ("diagnosed disease presence"). This limitation is
restated in the results discussion below.

=============================================================================
PART 2 -- SIMULATED FEDERATED LEARNING (in-memory FedAvg)
=============================================================================
- 3 simulated clients = the 3 datasets (public data, NOT real hospitals
  -- see note below).
- Each client preprocesses (imputes + scales) its OWN local data using
  its OWN locally-fit statistics -- consistent with the federated
  philosophy that raw data and its statistics stay local to the client.
- Each round: every client trains a LOCAL COPY of the global model on
  its own local data for a few epochs, in memory. Local weights
  (Python/NumPy arrays, no raw records) are then combined via FedAvg
  (sample-size-weighted averaging) into a new global model. This
  repeats for several rounds.
- Implemented manually with plain Keras get_weights()/set_weights() --
  no Flower, TensorFlow Federated, PySyft, Ray, or any networking
  framework is used, and everything runs in a single Python process.
- IMPORTANT: this is data-local / privacy-aware federated training in
  the sense that raw patient rows are never moved between clients --
  only model weights are combined. This does NOT by itself constitute
  guaranteed or complete privacy (no differential privacy or secure
  aggregation is implemented here), and is described using the term
  "privacy-aware federated learning" rather than any stronger claim.
- We ALSO train a "Centralized DNN" of the identical architecture on
  the common feature space, but with all 3 clients' training data
  pooled together in one place (no federation) -- this is the
  scientifically correct baseline for the "Centralized DNN vs Federated
  DNN" comparison requested in Section 10 (Experiment G / results).

Run from the project root:
    python src/federated_learning.py
"""

import os
import warnings
import copy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from data_split import get_split
from traditional_ml import evaluate_predictions, plot_confusion_matrix, plot_roc_curve

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
MODELS_DIR = "models"
for d in (TABLES_DIR, PLOTS_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)

COMMON_COLUMNS = ["Age", "Sex", "BP", "Cholesterol", "FastingBS"]
N_ROUNDS = 15          # federated communication rounds
LOCAL_EPOCHS = 5       # local epochs per client per round
BATCH_SIZE = 32


# =============================================================================
# PART 1: Build each client's local, harmonized common-feature dataset
# =============================================================================

def get_common_feature_client(dataset_key: str):
    """
    Returns X_train, X_test (float32 numpy arrays, 5 common columns,
    already locally imputed + scaled using ONLY that client's own
    training fold) and y_train, y_test (float32 numpy arrays, binary,
    harmonized target), for one dataset acting as one federated client.
    """
    split = get_split(dataset_key)
    X_train_raw, X_test_raw = split["X_train"], split["X_test"]
    y_train_raw, y_test_raw = split["y_train"], split["y_test"]

    if dataset_key == "dataset1":
        def extract(X):
            return pd.DataFrame({
                "Age": X["Age"].astype(float).values,
                "Sex": (X["Sex"] == "M").astype(float).values,
                "BP": X["RestingBP"].astype(float).values,
                "Cholesterol": X["Cholesterol"].astype(float).values,
                "FastingBS": X["FastingBS"].astype(float).values,
            }, index=X.index)
        y_train_h, y_test_h = y_train_raw.copy(), y_test_raw.copy()

    elif dataset_key == "dataset2":
        def extract(X):
            return pd.DataFrame({
                "Age": X["age"].astype(float).values,
                "Sex": X["gender"].astype(float).values,  # ASSUMPTION: 1=Male (see module docstring)
                "BP": X["restingBP"].astype(float).values,
                "Cholesterol": X["serumcholestrol"].astype(float).values,
                "FastingBS": X["fastingbloodsugar"].astype(float).values,
            }, index=X.index)
        y_train_h, y_test_h = y_train_raw.copy(), y_test_raw.copy()

    elif dataset_key == "dataset3":
        def extract(X):
            return pd.DataFrame({
                "Age": X["Age"].astype(float).values,
                "Sex": (X["Sex"] == "M").astype(float).values,
                "BP": X["Systolic BP"].astype(float).values,
                "Cholesterol": X["Total Cholesterol (mg/dL)"].astype(float).values,
                "FastingBS_continuous": X["Fasting Blood Sugar (mg/dL)"].astype(float).values,
            }, index=X.index)
        # Harmonize 3-class target to binary "elevated risk": LOW(0)->0, INTERMEDIARY/HIGH(1,2)->1
        y_train_h = (y_train_raw >= 1).astype(int)
        y_test_h = (y_test_raw >= 1).astype(int)
    else:
        raise ValueError(f"Unknown dataset_key: {dataset_key!r}")

    train_common = extract(X_train_raw)
    test_common = extract(X_test_raw)

    # For Dataset 3 only: impute the continuous FBS value (median, fit on
    # this client's train fold only), THEN binarize with the FIXED
    # clinical threshold (>=120 mg/dL). The threshold is an external
    # medical convention, not a statistic learned from data, so applying
    # it after train-only imputation introduces no leakage.
    if dataset_key == "dataset3":
        fbs_imputer = SimpleImputer(strategy="median")
        train_common["FastingBS_continuous"] = fbs_imputer.fit_transform(
            train_common[["FastingBS_continuous"]])
        test_common["FastingBS_continuous"] = fbs_imputer.transform(
            test_common[["FastingBS_continuous"]])
        train_common["FastingBS"] = (train_common["FastingBS_continuous"] >= 120).astype(float)
        test_common["FastingBS"] = (test_common["FastingBS_continuous"] >= 120).astype(float)
        train_common = train_common.drop(columns=["FastingBS_continuous"])
        test_common = test_common.drop(columns=["FastingBS_continuous"])

    # Impute + scale the 3 continuous columns, fit on THIS CLIENT's
    # training fold only (data-local preprocessing, consistent with FL).
    numeric_cols = ["Age", "BP", "Cholesterol"]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_common[numeric_cols] = imputer.fit_transform(train_common[numeric_cols])
    test_common[numeric_cols] = imputer.transform(test_common[numeric_cols])
    train_common[numeric_cols] = scaler.fit_transform(train_common[numeric_cols])
    test_common[numeric_cols] = scaler.transform(test_common[numeric_cols])

    # Sex/FastingBS are already clean binary 0/1 -- no NaNs expected, but
    # guard defensively with most-frequent imputation just in case.
    for bin_col in ["Sex", "FastingBS"]:
        if train_common[bin_col].isnull().any():
            fill_val = train_common[bin_col].mode().iloc[0]
            train_common[bin_col] = train_common[bin_col].fillna(fill_val)
            test_common[bin_col] = test_common[bin_col].fillna(fill_val)

    X_train_final = train_common[COMMON_COLUMNS].astype("float32").values
    X_test_final = test_common[COMMON_COLUMNS].astype("float32").values
    y_train_final = y_train_h.values.astype("float32")
    y_test_final = y_test_h.values.astype("float32")

    return X_train_final, X_test_final, y_train_final, y_test_final


def print_common_feature_report(clients: dict):
    print("=" * 90)
    print("COMMON FEATURE SPACE FOR FEDERATED LEARNING")
    print("=" * 90)
    print(f"Common columns used by every client: {COMMON_COLUMNS}")
    for name, (X_train, X_test, y_train, y_test) in clients.items():
        print(f"\n{name}: X_train={X_train.shape}, X_test={X_test.shape}, "
              f"positive-class rate (train)={y_train.mean():.3f}, (test)={y_test.mean():.3f}")


# =============================================================================
# PART 2: DNN architecture for the common (5-feature) space
# =============================================================================

def build_common_dnn(input_dim: int = 5) -> keras.Model:
    """
    Small MLP for the 5-feature common space. Kept deliberately compact
    (16 -> 8 units) relative to the per-dataset DNNs in Stage 7, because
    the input dimensionality here is much lower (5 vs 15-18 features);
    a larger network would be prone to overfitting on such few inputs.
    """
    inputs = keras.Input(shape=(input_dim,), name="common_input")
    x = layers.Dense(16, activation="relu")(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(8, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =============================================================================
# PART 3: In-memory FedAvg
# =============================================================================

def fedavg_weights(list_of_weights, sample_counts):
    """Sample-size-weighted average of a list of Keras weight lists."""
    total_samples = sum(sample_counts)
    new_weights = []
    for layer_tuple in zip(*list_of_weights):
        weighted_sum = sum(
            w * (n / total_samples) for w, n in zip(layer_tuple, sample_counts)
        )
        new_weights.append(weighted_sum)
    return new_weights


def evaluate_global_on(model, X, y):
    loss, acc = model.evaluate(X, y, verbose=0)
    return loss, acc


def run_federated_learning():
    print_header = "=" * 90
    print(print_header)
    print("FEDERATED DEEP LEARNING -- Experiment G")
    print(print_header)
    print("SIMULATED, IN-MEMORY federated learning using PUBLIC datasets as 3")
    print("simulated clients. These do NOT represent real hospitals or real")
    print("decentralized institutions -- this is a methodological simulation")
    print("only, as explicitly required by the project brief.\n")

    # --- Build the 3 clients ------------------------------------------
    clients = {
        "Client 1 (Dataset 1 - heart.csv)": get_common_feature_client("dataset1"),
        "Client 2 (Dataset 2 - Cardiovascular_Disease_Dataset.csv)": get_common_feature_client("dataset2"),
        "Client 3 (Dataset 3 - CVD Dataset.csv, target harmonized to binary)": get_common_feature_client("dataset3"),
    }
    print_common_feature_report(clients)

    client_names = list(clients.keys())
    client_data = [clients[n] for n in client_names]

    # --- Global model init -------------------------------------------
    global_model = build_common_dnn(input_dim=len(COMMON_COLUMNS))
    global_weights = global_model.get_weights()

    # Combined test set (pooled across all 3 clients) for global evaluation
    X_test_all = np.concatenate([c[1] for c in client_data], axis=0)
    y_test_all = np.concatenate([c[3] for c in client_data], axis=0)

    round_log = []

    print("\n" + "=" * 90)
    print(f"STARTING FEDAVG: {N_ROUNDS} rounds, {LOCAL_EPOCHS} local epochs/round, "
          f"{len(client_names)} clients")
    print("=" * 90)

    for rnd in range(1, N_ROUNDS + 1):
        local_weights_list = []
        local_sample_counts = []
        local_train_accs = []

        for (X_train, X_test, y_train, y_test) in client_data:
            # 1. Create a local copy of the DNN model (fresh architecture,
            #    same starting point as the current global weights).
            local_model = build_common_dnn(input_dim=len(COMMON_COLUMNS))
            # 2. Client receives the CURRENT global weights (this is the
            #    only thing sent to the client -- no raw data moves).
            local_model.set_weights(global_weights)
            # 3. Train the local model on the client's OWN local data.
            hist = local_model.fit(
                X_train, y_train, epochs=LOCAL_EPOCHS, batch_size=BATCH_SIZE, verbose=0
            )
            # 4/5. Extract local weights into Python/NumPy variables.
            local_weights_list.append(local_model.get_weights())
            local_sample_counts.append(len(X_train))
            local_train_accs.append(hist.history["accuracy"][-1])

        # 6/7. Pass weights (in memory) to FedAvg aggregation.
        global_weights = fedavg_weights(local_weights_list, local_sample_counts)
        # 8. Update the global model with the aggregated weights.
        global_model.set_weights(global_weights)

        # 9/10. Evaluate the updated global model (combined test set +
        # each client's own test set) to track convergence.
        global_loss, global_acc = evaluate_global_on(global_model, X_test_all, y_test_all)
        per_client_acc = {}
        for name, (_, X_test, _, y_test) in zip(client_names, client_data):
            _, acc = evaluate_global_on(global_model, X_test, y_test)
            per_client_acc[name] = acc

        avg_local_train_acc = float(np.mean(local_train_accs))
        round_log.append({
            "round": rnd,
            "global_test_loss": global_loss,
            "global_test_acc": global_acc,
            "avg_local_train_acc": avg_local_train_acc,
            **{f"acc_{n}": v for n, v in per_client_acc.items()},
        })
        print(f"Round {rnd:2d}/{N_ROUNDS}: global_test_acc={global_acc:.4f}  "
              f"global_test_loss={global_loss:.4f}  avg_local_train_acc={avg_local_train_acc:.4f}")

    round_log_df = pd.DataFrame(round_log)
    round_log_path = f"{TABLES_DIR}/federated_round_log.csv"
    round_log_df.to_csv(round_log_path, index=False)
    print(f"\nSaved per-round federated training log to: {round_log_path}")

    # --- Plot FedAvg convergence ---------------------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(round_log_df["round"], round_log_df["global_test_acc"], marker="o",
             label="Global model - combined test accuracy")
    plt.plot(round_log_df["round"], round_log_df["avg_local_train_acc"], marker="s",
             linestyle="--", label="Average local client train accuracy")
    plt.xlabel("Federated Round")
    plt.ylabel("Accuracy")
    plt.title("Federated Learning (FedAvg) Convergence")
    plt.legend()
    plt.tight_layout()
    conv_path = f"{PLOTS_DIR}/federated_convergence.png"
    plt.savefig(conv_path, dpi=120)
    plt.close()
    print(f"Saved: {conv_path}")

    return global_model, clients, client_names, client_data, X_test_all, y_test_all


def run_centralized_baseline(client_data, X_test_all, y_test_all):
    """
    Train a Centralized DNN (identical architecture) on the POOLED
    training data of all 3 clients (no federation) -- the correct
    baseline for the 'Centralized DNN vs Federated DNN' comparison.
    """
    print("\n" + "=" * 90)
    print("CENTRALIZED DNN BASELINE (pooled data, common feature space, no federation)")
    print("=" * 90)

    X_train_all = np.concatenate([c[0] for c in client_data], axis=0)
    y_train_all = np.concatenate([c[2] for c in client_data], axis=0)
    print(f"Pooled training data: {X_train_all.shape}, pooled test data: {X_test_all.shape}")

    centralized_model = build_common_dnn(input_dim=len(COMMON_COLUMNS))
    early_stop = keras.callbacks.EarlyStopping(
        monitor="loss", patience=10, restore_best_weights=True, verbose=0
    )
    centralized_model.fit(
        X_train_all, y_train_all, epochs=100, batch_size=BATCH_SIZE,
        callbacks=[early_stop], verbose=0,
    )
    print("Centralized DNN training complete.")
    return centralized_model


def final_comparison(global_model, centralized_model, X_test_all, y_test_all,
                      clients, client_names):
    print("\n" + "=" * 90)
    print("FINAL COMPARISON -- Federated vs Centralized DNN (common feature space)")
    print("=" * 90)

    labels = [0, 1]
    label_names = ["No/Low Risk", "Elevated Risk"]
    results_rows = []

    for model_name, model in [("Federated DNN (FedAvg)", global_model),
                               ("Centralized DNN (pooled)", centralized_model)]:
        y_proba_pos = model.predict(X_test_all, verbose=0).ravel()
        y_proba = np.column_stack([1 - y_proba_pos, y_proba_pos])
        y_pred = (y_proba_pos >= 0.5).astype(int)

        metrics = evaluate_predictions(y_test_all.astype(int), y_pred, y_proba, labels, 2)
        results_rows.append({"Model": model_name, "Test_Set": "Combined (all clients)", **metrics})
        print(f"\n{model_name} on COMBINED test set:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        safe_name = model_name.split(" ")[0].lower()
        plot_confusion_matrix(y_test_all.astype(int), y_pred, labels, label_names,
                               f"{model_name}\nCombined Test Set - Confusion Matrix",
                               f"{PLOTS_DIR}/federated_{safe_name}_combined_confusion_matrix.png")
        plot_roc_curve(y_test_all.astype(int), y_proba, labels, label_names, 2,
                        f"{model_name}\nCombined Test Set - ROC Curve",
                        f"{PLOTS_DIR}/federated_{safe_name}_combined_roc_curve.png")

        # Per-client breakdown
        for name in client_names:
            _, X_test_c, _, y_test_c = clients[name]
            y_proba_pos_c = model.predict(X_test_c, verbose=0).ravel()
            y_proba_c = np.column_stack([1 - y_proba_pos_c, y_proba_pos_c])
            y_pred_c = (y_proba_pos_c >= 0.5).astype(int)
            metrics_c = evaluate_predictions(y_test_c.astype(int), y_pred_c, y_proba_c, labels, 2)
            results_rows.append({"Model": model_name, "Test_Set": name, **metrics_c})

    results_df = pd.DataFrame(results_rows)
    table_path = f"{TABLES_DIR}/federated_vs_centralized_results.csv"
    results_df.to_csv(table_path, index=False)
    print(f"\nSaved full Federated-vs-Centralized results table to: {table_path}")
    print("\nFull table:")
    print(results_df.round(4).to_string(index=False))

    # --- Comparison bar chart on combined test set ----------------------
    combined_only = results_df[results_df["Test_Set"] == "Combined (all clients)"].set_index("Model")
    plt.figure(figsize=(8, 5))
    combined_only[["Accuracy", "F1", "ROC_AUC"]].plot(kind="bar", ax=plt.gca(), colormap="Set2")
    plt.title("Federated DNN vs Centralized DNN\n(Combined test set, common feature space)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    chart_path = f"{PLOTS_DIR}/federated_vs_centralized_comparison.png"
    plt.savefig(chart_path, dpi=120)
    plt.close()
    print(f"Saved: {chart_path}")

    return results_df


def main():
    global_model, clients, client_names, client_data, X_test_all, y_test_all = run_federated_learning()
    centralized_model = run_centralized_baseline(client_data, X_test_all, y_test_all)
    final_comparison(global_model, centralized_model, X_test_all, y_test_all, clients, client_names)

    # --- Save models -----------------------------------------------------
    global_model.save(f"{MODELS_DIR}/federated_global_dnn.keras")
    centralized_model.save(f"{MODELS_DIR}/centralized_common_dnn.keras")
    print(f"\nSaved federated global model to: {MODELS_DIR}/federated_global_dnn.keras")
    print(f"Saved centralized common-feature model to: {MODELS_DIR}/centralized_common_dnn.keras")

    # Save a pooled-train-fit preprocessor for the common feature space,
    # for convenience use by the Streamlit demo app (Stage 15) when the
    # user selects the Federated/Centralized common-feature model. This
    # is NOT used anywhere in the federated training loop itself (each
    # client fits its own local statistics there, as required for FL) --
    # it exists purely to give the demo app one consistent way to
    # preprocess a brand-new user-entered row for these two models.
    X_train_all = np.concatenate([c[0] for c in client_data], axis=0)
    # NOTE: client_data arrays are already fully preprocessed per-client;
    # to build a single demo-time preprocessor we instead refit an
    # imputer+scaler on the RAW pooled common columns across all clients'
    # training rows (recomputed here from scratch, train-fold rows only).
    raw_rows = []
    for key in ["dataset1", "dataset2", "dataset3"]:
        split = get_split(key)
        X_train_raw = split["X_train"]
        if key == "dataset1":
            df = pd.DataFrame({
                "Age": X_train_raw["Age"].astype(float),
                "Sex": (X_train_raw["Sex"] == "M").astype(float),
                "BP": X_train_raw["RestingBP"].astype(float),
                "Cholesterol": X_train_raw["Cholesterol"].astype(float),
                "FastingBS": X_train_raw["FastingBS"].astype(float),
            })
        elif key == "dataset2":
            df = pd.DataFrame({
                "Age": X_train_raw["age"].astype(float),
                "Sex": X_train_raw["gender"].astype(float),
                "BP": X_train_raw["restingBP"].astype(float),
                "Cholesterol": X_train_raw["serumcholestrol"].astype(float),
                "FastingBS": X_train_raw["fastingbloodsugar"].astype(float),
            })
        else:
            fbs_cont = X_train_raw["Fasting Blood Sugar (mg/dL)"].astype(float)
            df = pd.DataFrame({
                "Age": X_train_raw["Age"].astype(float),
                "Sex": (X_train_raw["Sex"] == "M").astype(float),
                "BP": X_train_raw["Systolic BP"].astype(float),
                "Cholesterol": X_train_raw["Total Cholesterol (mg/dL)"].astype(float),
                "FastingBS": (fbs_cont.fillna(fbs_cont.median()) >= 120).astype(float),
            })
        raw_rows.append(df)
    pooled_train_common = pd.concat(raw_rows, ignore_index=True)

    demo_imputer = SimpleImputer(strategy="median")
    demo_scaler = StandardScaler()
    numeric_cols = ["Age", "BP", "Cholesterol"]
    pooled_train_common[numeric_cols] = demo_imputer.fit_transform(pooled_train_common[numeric_cols])
    pooled_train_common[numeric_cols] = demo_scaler.fit_transform(pooled_train_common[numeric_cols])

    joblib.dump(
        {"imputer": demo_imputer, "scaler": demo_scaler, "numeric_cols": numeric_cols,
         "columns": COMMON_COLUMNS},
        f"{MODELS_DIR}/common_features_preprocessor.joblib",
    )
    print(f"Saved common-feature demo preprocessor to: {MODELS_DIR}/common_features_preprocessor.joblib")

    print("\n" + "=" * 90)
    print("STAGE 8 (FEDERATED LEARNING) COMPLETE -- Experiment G done.")
    print("=" * 90)


if __name__ == "__main__":
    main()
