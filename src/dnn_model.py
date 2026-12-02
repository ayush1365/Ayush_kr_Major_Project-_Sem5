"""
dnn_model.py

STAGE 7 / EXPERIMENTS D, E, F: Deep Learning (tabular DNN / MLP).

Builds and trains a Multi-Layer Perceptron for EACH dataset separately:

    Input layer
      |
    Dense (ReLU)
      |
    Dropout
      |
    Dense (ReLU)
      |
    Dropout
      |
    Output layer (sigmoid for binary, softmax for 3-class)

A CNN or LSTM is deliberately NOT used, because all three datasets are
structured/tabular healthcare records with no spatial or sequential
structure for a CNN/LSTM to exploit.

LEAKAGE / METHODOLOGY NOTES:
- Uses the SAME data_split.get_split() train/test rows as Stage 6, so
  the DNN is compared fairly against traditional ML on identical splits.
- The dataset's Stage-2 preprocessing ColumnTransformer is cloned and
  fit on X_train ONLY, then used to transform X_train/X_test into dense
  numeric arrays for Keras. No test-set statistics leak into
  imputation/scaling/encoding.
- A further internal split carves a VALIDATION set out of the training
  data only (never touching the test set) for early stopping and
  learning-curve monitoring.
- Reuses the exact same metric functions (evaluate_predictions,
  specificity_score) and plotting functions (confusion matrix, ROC
  curve) from traditional_ml.py, so DNN results are computed identically
  to the traditional ML results and are directly comparable.

Run from the project root:
    python src/dnn_model.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

from data_split import get_split
from traditional_ml import (
    evaluate_predictions, plot_confusion_matrix, plot_roc_curve,
)

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
MODELS_DIR = "models"
for d in (TABLES_DIR, PLOTS_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)


def build_dnn(input_dim: int, n_classes: int) -> keras.Model:
    """
    Build a tabular MLP.

    Architecture rationale (documented, not arbitrary):
    - Two hidden Dense blocks (64 -> 32 units) is a standard, modest
      capacity choice for tabular data with only ~1000-1500 rows and
      ~15-20 input features -- large enough to learn non-linear
      interactions, small enough to avoid severe overfitting.
    - Dropout (0.3, then 0.2) is used after each hidden layer as
      regularization, justified because these datasets are small
      relative to typical deep learning use-cases and are prone to
      overfitting without it.
    - ReLU activation in hidden layers (standard, avoids vanishing
      gradients versus sigmoid/tanh).
    - Output: sigmoid (binary) or softmax (3-class), matching the loss
      function used at compile time.
    """
    inputs = keras.Input(shape=(input_dim,), name="input_features")
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)

    if n_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(n_classes, activation="softmax", name="output")(x)
        loss = "sparse_categorical_crossentropy"

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def plot_learning_curves(history, dataset_tag, dataset_title):
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(hist["loss"], label="Train Loss")
    axes[0].plot(hist["val_loss"], label="Validation Loss")
    axes[0].set_title(f"{dataset_title}\nDNN Training/Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(hist["accuracy"], label="Train Accuracy")
    axes[1].plot(hist["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title(f"{dataset_title}\nDNN Training/Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    save_path = f"{PLOTS_DIR}/{dataset_tag}_dnn_learning_curves.png"
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Saved: {save_path}")


def run_dnn(dataset_tag: str, dataset_title: str, dataset_key: str, label_names: list):
    print("=" * 90)
    print(f"DEEP LEARNING (DNN/MLP) -- {dataset_title}")
    print("=" * 90)

    split = get_split(dataset_key)
    X_train_full, X_test = split["X_train"], split["X_test"]
    y_train_full, y_test = split["y_train"], split["y_test"]
    preprocessor = clone(split["preprocessor"])

    labels = sorted(y_train_full.unique().tolist())
    n_classes = len(labels)
    print(f"Classes: {labels}  (n_classes={n_classes})")

    # --- Carve a validation set OUT OF THE TRAINING DATA ONLY --------
    # The test set from Stage 5 is never touched until final evaluation.
    stratify_arg = y_train_full if y_train_full.nunique() > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15,
        random_state=RANDOM_STATE, stratify=stratify_arg,
    )
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    # --- Fit preprocessor on TRAIN ONLY, transform train/val/test ----
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    if hasattr(X_train_t, "toarray"):
        X_train_t = X_train_t.toarray()
        X_val_t = X_val_t.toarray()
        X_test_t = X_test_t.toarray()
    X_train_t = np.asarray(X_train_t, dtype="float32")
    X_val_t = np.asarray(X_val_t, dtype="float32")
    X_test_t = np.asarray(X_test_t, dtype="float32")

    input_dim = X_train_t.shape[1]
    print(f"Input feature dimension after preprocessing: {input_dim}")

    y_train_arr = y_train.values.astype("float32" if n_classes == 2 else "int32")
    y_val_arr = y_val.values.astype("float32" if n_classes == 2 else "int32")
    y_test_arr = y_test.values

    # --- Build and train the DNN --------------------------------------
    model = build_dnn(input_dim, n_classes)
    model.summary(print_fn=lambda line: print("  " + line))

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        X_train_t, y_train_arr,
        validation_data=(X_val_t, y_val_arr),
        epochs=150,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )
    n_epochs_trained = len(history.history["loss"])
    print(f"\nTraining stopped after {n_epochs_trained} epochs (early stopping monitored val_loss).")

    plot_learning_curves(history, dataset_tag, dataset_title)

    # --- Evaluate on the TEST set (never seen during training) ----------
    if n_classes == 2:
        y_proba_pos = model.predict(X_test_t, verbose=0).ravel()
        y_proba = np.column_stack([1 - y_proba_pos, y_proba_pos])
        y_pred = (y_proba_pos >= 0.5).astype(int)
    else:
        y_proba = model.predict(X_test_t, verbose=0)
        y_pred = np.argmax(y_proba, axis=1)

    metrics = evaluate_predictions(y_test_arr, y_pred, y_proba, labels, n_classes)
    print(f"\nDNN Test Metrics -- {dataset_title}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # --- Plots: confusion matrix + ROC curve (reusing Stage 6 functions) --
    cm_path = f"{PLOTS_DIR}/{dataset_tag}_DNN_confusion_matrix.png"
    plot_confusion_matrix(y_test_arr, y_pred, labels, label_names,
                           f"{dataset_title}\nDNN - Confusion Matrix", cm_path)
    print(f"Saved: {cm_path}")

    roc_path = f"{PLOTS_DIR}/{dataset_tag}_DNN_roc_curve.png"
    plot_roc_curve(y_test_arr, y_proba, labels, label_names, n_classes,
                    f"{dataset_title}\nDNN - ROC Curve", roc_path)
    print(f"Saved: {roc_path}")

    # --- Save model + preprocessing pipeline TOGETHER (as a pair) ------
    model_path = f"{MODELS_DIR}/{dataset_tag}_dnn.keras"
    preproc_path = f"{MODELS_DIR}/{dataset_tag}_dnn_preprocessor.joblib"
    model.save(model_path)
    joblib.dump(preprocessor, preproc_path)
    print(f"Saved DNN model to: {model_path}")
    print(f"Saved fitted preprocessing pipeline to: {preproc_path}")
    print("(Both files are required together to run inference on new raw data.)")

    result_row = {"Dataset": dataset_title, "Model": "DNN (MLP)", **metrics,
                  "Epochs_Trained": n_epochs_trained}
    print("\n")
    return pd.DataFrame([result_row])


def main():
    all_results = []

    # EXPERIMENT D: DNN on Dataset 1
    res1 = run_dnn("ds1", "Dataset 1 (heart.csv)", "dataset1",
                    label_names=["No Disease", "Disease"])
    all_results.append(res1)

    # EXPERIMENT E: DNN on Dataset 2
    res2 = run_dnn("ds2", "Dataset 2 (Cardiovascular_Disease_Dataset.csv)", "dataset2",
                    label_names=["No Disease", "Disease"])
    all_results.append(res2)

    # EXPERIMENT F: DNN on Dataset 3
    res3 = run_dnn("ds3", "Dataset 3 (CVD Dataset.csv)", "dataset3",
                    label_names=["LOW", "INTERMEDIARY", "HIGH"])
    all_results.append(res3)

    combined = pd.concat(all_results, ignore_index=True)
    combined_path = f"{TABLES_DIR}/all_dnn_results.csv"
    combined.to_csv(combined_path, index=False)

    print("=" * 90)
    print("STAGE 7 (DEEP LEARNING) COMPLETE -- Experiments D, E, F done.")
    print(f"Combined DNN results saved to: {combined_path}")
    print("=" * 90)
    print("\nDNN results summary:")
    print(combined.round(4).to_string(index=False))

    # --- Compare against traditional ML (Stage 6) results, if available --
    trad_path = f"{TABLES_DIR}/all_traditional_ml_results.csv"
    if os.path.exists(trad_path):
        trad = pd.read_csv(trad_path)
        merged = pd.concat([trad, combined.drop(columns=["Epochs_Trained"])], ignore_index=True)
        merged_path = f"{TABLES_DIR}/traditional_vs_dnn_results.csv"
        merged.to_csv(merged_path, index=False)
        print(f"\nSaved combined Traditional-ML-vs-DNN comparison table to: {merged_path}")

        for ds_title in combined["Dataset"].unique():
            sub = merged[merged["Dataset"] == ds_title].set_index("Model")[
                ["Accuracy", "F1", "ROC_AUC"]]
            plt.figure(figsize=(9, 5))
            sub.plot(kind="bar", ax=plt.gca(), colormap="plasma")
            plt.title(f"{ds_title}\nTraditional ML vs DNN")
            plt.ylabel("Score")
            plt.ylim(0, 1.05)
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            safe_name = ds_title.split(" (")[0].replace(" ", "_").lower()
            out_path = f"{PLOTS_DIR}/{safe_name}_traditional_vs_dnn.png"
            plt.savefig(out_path, dpi=120)
            plt.close()
            print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
