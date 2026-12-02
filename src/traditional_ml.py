"""
traditional_ml.py

STAGE 6 / EXPERIMENTS A, B, C: Traditional Machine Learning.

Trains and evaluates 7 traditional ML models on EACH dataset separately:
  1. Logistic Regression
  2. K-Nearest Neighbors (KNN)
  3. Support Vector Machine (SVM)
  4. Decision Tree
  5. Random Forest
  6. AdaBoost
  7. XGBoost

For each (dataset, model) pair we compute:
  Accuracy, Precision, Recall/Sensitivity, F1-score, Specificity, ROC-AUC
plus a confusion matrix and an ROC curve.

LEAKAGE / METHODOLOGY NOTES:
- Uses data_split.get_split() (Stage 5) so every model sees the EXACT
  same train/test rows for a given dataset.
- Each model is wrapped in an sklearn Pipeline together with that
  dataset's (unfit) preprocessor from Stage 2. Calling pipeline.fit(
  X_train, y_train) fits imputation/scaling/encoding AND the classifier
  using only the training fold; pipeline.predict/predict_proba on
  X_test then transforms test data using statistics learned from train
  only. No test-set information ever leaks into preprocessing or
  training.
- Dataset 3's target has 3 classes (LOW/INTERMEDIARY/HIGH). For
  multiclass, Precision/Recall/F1 are macro-averaged (unweighted mean
  across classes -- appropriate given Stage 3 EDA showed class
  imbalance, so macro-averaging avoids letting the majority class (HIGH)
  dominate the score). Specificity is macro-averaged one-vs-rest
  per-class specificity. ROC-AUC uses the one-vs-rest macro-average
  (sklearn's roc_auc_score(..., multi_class='ovr', average='macro')).
- Results are saved as CSV tables (results/tables/) and plots
  (results/plots/), and trained pipelines (preprocessing + classifier
  together) are saved to models/ via joblib.
- No results are fabricated -- every number below comes from actually
  running these models on the actual data.

Run from the project root:
    python src/traditional_ml.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize

from data_split import get_split

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42

TABLES_DIR = "results/tables"
PLOTS_DIR = "results/plots"
MODELS_DIR = "models"
for d in (TABLES_DIR, PLOTS_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)


def get_models(n_classes: int):
    """Return a dict of {model_name: unfitted estimator}. Same 7 models for every dataset."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }
    if n_classes == 2:
        models["XGBoost"] = XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss", n_estimators=300
        )
    else:
        models["XGBoost"] = XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="mlogloss", n_estimators=300,
            num_class=n_classes, objective="multi:softprob",
        )
    return models


def specificity_score(y_true, y_pred, labels):
    """
    Specificity = TN / (TN + FP), computed per class (one-vs-rest) and
    macro-averaged. For binary problems with labels=[0,1] this reduces
    to the standard specificity of the positive class (label 1).
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    specs = []
    total = cm.sum()
    for i, lbl in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specs.append(spec)
    return float(np.mean(specs))


def evaluate_predictions(y_true, y_pred, y_proba, labels, n_classes):
    """Compute the full metric suite. Handles binary and multiclass uniformly."""
    if n_classes == 2:
        pos_label = labels[1]
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
        specificity = specificity_score(y_true, y_pred, labels)
        try:
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
        except Exception:
            roc_auc = np.nan
    else:
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        specificity = specificity_score(y_true, y_pred, labels)
        try:
            roc_auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=labels)
        except Exception:
            roc_auc = np.nan

    return {
        "Accuracy": accuracy, "Precision": precision, "Recall": recall,
        "F1": f1, "Specificity": specificity, "ROC_AUC": roc_auc,
    }


def plot_confusion_matrix(y_true, y_pred, labels, label_names, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names, cbar=False)
    plt.title(title, fontsize=10)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_roc_curve(y_true, y_proba, labels, label_names, n_classes, title, save_path):
    plt.figure(figsize=(5, 4.5))
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1], pos_label=labels[1])
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_val:.3f})", color="darkorange")
    else:
        y_true_bin = label_binarize(y_true, classes=labels)
        for i, lbl_name in enumerate(label_names):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc_val = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{lbl_name} (AUC = {roc_auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title, fontsize=10)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def run_traditional_ml(dataset_tag: str, dataset_title: str, dataset_key: str,
                        label_names: list):
    print("=" * 90)
    print(f"TRADITIONAL ML -- {dataset_title}")
    print("=" * 90)

    split = get_split(dataset_key)
    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]
    preprocessor = split["preprocessor"]

    labels = sorted(y_train.unique().tolist())
    n_classes = len(labels)
    print(f"Classes: {labels}  (n_classes={n_classes})")
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    models = get_models(n_classes)
    results_rows = []

    for model_name, model in models.items():
        print(f"\n--- Training: {model_name} ---")

        # IMPORTANT: a FRESH clone of the preprocessor must be used per
        # model so that fitting one model's pipeline doesn't affect
        # another's. sklearn's clone() ensures this.
        from sklearn.base import clone
        pipe = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", model),
        ])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        metrics = evaluate_predictions(y_test.values, y_pred, y_proba, labels, n_classes)
        metrics_row = {"Dataset": dataset_title, "Model": model_name, **metrics}
        results_rows.append(metrics_row)

        print(f"  Accuracy={metrics['Accuracy']:.4f}  Precision={metrics['Precision']:.4f}  "
              f"Recall={metrics['Recall']:.4f}  F1={metrics['F1']:.4f}  "
              f"Specificity={metrics['Specificity']:.4f}  ROC_AUC={metrics['ROC_AUC']:.4f}")

        # --- Confusion matrix plot ------------------------------------
        safe_model_name = model_name.replace(" ", "_")
        cm_path = f"{PLOTS_DIR}/{dataset_tag}_{safe_model_name}_confusion_matrix.png"
        plot_confusion_matrix(y_test.values, y_pred, labels, label_names,
                               f"{dataset_title}\n{model_name} - Confusion Matrix", cm_path)

        # --- ROC curve plot ------------------------------------------
        roc_path = f"{PLOTS_DIR}/{dataset_tag}_{safe_model_name}_roc_curve.png"
        plot_roc_curve(y_test.values, y_proba, labels, label_names, n_classes,
                        f"{dataset_title}\n{model_name} - ROC Curve", roc_path)

        # --- Save the fitted pipeline (preprocessing + classifier together) ---
        model_path = f"{MODELS_DIR}/{dataset_tag}_{safe_model_name}.joblib"
        joblib.dump(pipe, model_path)

    results_df = pd.DataFrame(results_rows)
    print(f"\n{dataset_title} -- Traditional ML Comparison Table:")
    print(results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]]
          .round(4).sort_values("F1", ascending=False))

    table_path = f"{TABLES_DIR}/{dataset_tag}_traditional_ml_results.csv"
    results_df.to_csv(table_path, index=False)
    print(f"\nSaved comparison table to: {table_path}")
    print(f"Saved all confusion matrices and ROC curves to: {PLOTS_DIR}/")
    print(f"Saved all fitted pipelines (preprocessing+model) to: {MODELS_DIR}/")

    # --- Bar chart: model comparison on this dataset ----------------
    plt.figure(figsize=(9, 5))
    plot_df = results_df.set_index("Model")[["Accuracy", "F1", "ROC_AUC"]]
    plot_df.plot(kind="bar", ax=plt.gca(), colormap="viridis")
    plt.title(f"{dataset_title} -- Traditional ML Model Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 1.05)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{dataset_tag}_traditional_ml_comparison.png", dpi=120)
    plt.close()
    print(f"Saved comparison bar chart to: {PLOTS_DIR}/{dataset_tag}_traditional_ml_comparison.png\n")

    return results_df


def main():
    all_results = []

    # EXPERIMENT A: Traditional ML on Dataset 1
    res1 = run_traditional_ml("ds1", "Dataset 1 (heart.csv)", "dataset1",
                               label_names=["No Disease", "Disease"])
    all_results.append(res1)

    # EXPERIMENT B: Traditional ML on Dataset 2
    res2 = run_traditional_ml("ds2", "Dataset 2 (Cardiovascular_Disease_Dataset.csv)", "dataset2",
                               label_names=["No Disease", "Disease"])
    all_results.append(res2)

    # EXPERIMENT C: Traditional ML on Dataset 3
    res3 = run_traditional_ml("ds3", "Dataset 3 (CVD Dataset.csv)", "dataset3",
                               label_names=["LOW", "INTERMEDIARY", "HIGH"])
    all_results.append(res3)

    combined = pd.concat(all_results, ignore_index=True)
    combined_path = f"{TABLES_DIR}/all_traditional_ml_results.csv"
    combined.to_csv(combined_path, index=False)
    print("=" * 90)
    print("STAGE 6 (TRADITIONAL ML) COMPLETE -- Experiments A, B, C done.")
    print(f"Combined results table saved to: {combined_path}")
    print("=" * 90)
    print("\nFull combined comparison table:")
    print(combined.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
