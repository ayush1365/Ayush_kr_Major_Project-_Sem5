# Machine Learning-Based Early Disease Risk Prediction System Using Healthcare Data

**Module:** Heart Disease Risk Prediction
**Type:** B.Tech CSE Major Project / IEEE-style Research Paper Implementation

> ⚠️ **Academic decision-support prototype.** This project has **not** undergone clinical validation and must **not** be used, marketed, or presented as a medical diagnostic tool. It provides no treatment recommendations.

---

## 1. Project Overview

This project investigates heart disease / cardiovascular risk prediction using three public, structurally different datasets, comparing:

1. **Traditional Machine Learning** (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, AdaBoost, XGBoost)
2. **Deep Learning** (a tabular MLP / DNN)
3. **Simulated Federated Deep Learning** (in-memory FedAvg across the three datasets treated as simulated clients)
4. **Cross-Dataset Generalization** (does a model trained on one dataset transfer to another?)

All experiments were **actually executed** — every number, table, and plot in `results/` comes from real code runs on the real data, not fabricated or estimated values.

---

## 2. Datasets

| # | File | Rows | Columns | Target |
|---|---|---|---|---|
| 1 | `data/heart(1).csv` | 918 | 12 | `HeartDisease` (binary) |
| 2 | `data/Cardiovascular_Disease_Dataset(2).csv` | 1000 | 14 | `target` (binary) |
| 3 | `data/CVD Dataset(1).csv` | 1529 | 22 | `CVD Risk Level` (3-class: LOW/INTERMEDIARY/HIGH) |

The three datasets have **different feature schemas** and are **never blindly merged**. Each is cleaned, modeled, and evaluated independently (Experiments A–F). A separate, explicitly-verified **common feature subset** (Age, Sex, systolic BP, Cholesterol, FastingBS) is used only for the federated learning and cross-dataset generalization experiments (Experiments G–H) — see `src/federated_learning.py` for the full compatibility verification and documented assumptions.

---

## 3. Project Structure

```
heart-disease-risk-prediction/
├── data/                              Raw datasets (as provided)
├── notebooks/                         (reserved; all work done as scripts in src/)
├── src/
│   ├── data_loading.py                Stage 1: dataset inspection
│   ├── preprocessing.py               Stage 2: cleaning + preprocessing pipelines
│   ├── eda.py                         Stage 3: exploratory data analysis
│   ├── feature_analysis.py            Stage 4: correlation / MI / RF importance
│   ├── data_split.py                  Stage 5: train/test split (single source of truth)
│   ├── traditional_ml.py              Stage 6: Experiments A, B, C (7 ML models x 3 datasets)
│   ├── dnn_model.py                   Stage 7: Experiments D, E, F (tabular DNN x 3 datasets)
│   ├── federated_learning.py          Stage 8: Experiment G (simulated in-memory FedAvg)
│   ├── cross_dataset_generalization.py Stage 9: Experiment H (train on D1, test on D2/D3)
│   └── evaluation.py                  Stage 10-12: consolidated results, model selection,
│                                       model-saving verification
├── models/                            All saved trained models (see Section 6 below)
├── results/
│   ├── plots/                         ~80+ PNG plots (EDA, ROC, confusion matrices, etc.)
│   └── tables/                        CSV result tables for every experiment
├── app/
│   └── streamlit_app.py               Stage 13: Streamlit demo UI
├── requirements.txt
└── README.md                          This file
```

---

## 4. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt --break-system-packages   # or use a virtualenv

# 2. Run each stage in order (from the project root)
python src/data_loading.py                    # Stage 1
python src/preprocessing.py                   # Stage 2
python src/eda.py                              # Stage 3
python src/feature_analysis.py                 # Stage 4
python src/data_split.py                       # Stage 5
python src/traditional_ml.py                   # Stage 6 (Experiments A, B, C)
python src/dnn_model.py                        # Stage 7 (Experiments D, E, F)
python src/federated_learning.py               # Stage 8 (Experiment G)
python src/cross_dataset_generalization.py     # Stage 9 (Experiment H)
python src/evaluation.py                       # Stage 10-12 (consolidated results)

# 3. Launch the demo app
streamlit run app/streamlit_app.py
```

Each script prints detailed, human-readable output explaining what it did and why, and saves its outputs to `results/tables/`, `results/plots/`, and/or `models/`. `evaluation.py` should be run last since it reads the CSV outputs of the earlier stages rather than recomputing anything.

---

## 4b. Notebook version and prediction UI

`notebooks/heart_disease_ml_training.ipynb` contains all ML *training* code in one notebook (Parts 1-7), plus
**Part 8 - User Interface**, which gives two ways to enter patient data and get a prediction:

- **8A - Streamlit app**: writes `app/streamlit_app.py` and launches it (open http://localhost:8501).
- **8B - In-notebook form**: an ipywidgets form (dataset, model, inputs, *Predict Risk* button) inside Jupyter.

Both load the saved pipelines from `models/` (run the training parts first) and apply the same preprocessing as
training. Placeholder values that training treated as missing (cholesterol/blood pressure `0`, negative LDL) are
converted to missing before the saved imputer runs, so the UI behaves exactly like the training pipeline.

## 5. Key Results Summary

### 5.1 Traditional ML vs. DNN (Experiments A–F) — best model per dataset

| Dataset | Best Model (by Recall*) | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 1 (heart.csv) | Logistic Regression | 0.886 | 0.912 | 0.899 | 0.932 |
| 2 (Cardiovascular_Disease) | AdaBoost | 0.995 | 1.000 | 0.996 | 0.9999 |
| 3 (CVD Dataset, 3-class) | XGBoost | 0.654 | 0.534 | 0.530 | 0.796 |

*Recall/Sensitivity is prioritized over raw Accuracy for this healthcare use case — see `results/tables/master_results_table.csv` for the full 24-row (8 models × 3 datasets) table and `src/evaluation.py`'s printed reasoning for every dataset.

**Important caveat (stated for full transparency):** Dataset 2 shows unusually high performance (up to 99.9% ROC-AUC) across nearly every model. This is very likely a property of the dataset itself — it appears to be synthetically generated with clean class separation, not messy real-world clinical measurement noise — rather than evidence that the modeling approach is exceptionally strong. This is discussed further in `results/tables/all_traditional_ml_results.csv` output and should be caveated in the paper.

### 5.2 Federated vs. Centralized DNN (Experiment G)

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Federated DNN (FedAvg, 15 rounds) | 0.719 | 0.829 | 0.733 |
| Centralized DNN (pooled, no federation) | 0.739 | 0.831 | 0.739 |

The Federated model shows a small, expected "federation penalty" relative to the centralized baseline — a standard, textbook finding in FL research, not a defect.

### 5.3 Cross-Dataset Generalization (Experiment H)

Model trained **only** on Dataset 1, evaluated without retraining:

| Evaluated On | Accuracy | ROC-AUC |
|---|---|---|
| Dataset 1 (in-domain reference) | 0.777 | 0.847 |
| Dataset 2 (cross-dataset) | 0.695 | 0.746 |
| Dataset 3 (cross-dataset) | 0.379 | **0.432 (below chance)** |

Generalization to Dataset 2 is moderate; generalization to Dataset 3 **fails outright** (ROC-AUC below 0.5). This was verified to be a genuine data phenomenon, not a bug: the raw clinical features that positively predict disease in Dataset 1 are essentially uncorrelated (or weakly negatively correlated) with Dataset 3's harmonized risk label — see `src/cross_dataset_generalization.py` for the full limitations discussion.

---

## 6. Saved Models (`models/`)

| Files | Description |
|---|---|
| `ds{1,2,3}_{ModelName}.joblib` | 21 traditional ML pipelines (preprocessing **+** classifier bundled together) |
| `ds{1,2,3}_dnn.keras` + `ds{1,2,3}_dnn_preprocessor.joblib` | 3 DNN models, each with its companion fitted preprocessor |
| `federated_global_dnn.keras`, `centralized_common_dnn.keras` + `common_features_preprocessor.joblib` | Federated/centralized common-feature-space models |

Every model file's pairing with its required preprocessing artifact was **programmatically verified** in `src/evaluation.py` (Section 13 check) — see `results/tables/model_saving_manifest.csv`.

---

## 7. Methodology Notes & Limitations (Read Before Citing Results)

- **No data leakage:** all imputation/scaling/encoding statistics are fit on the training fold only, for every experiment, including the federated and cross-dataset experiments (each client/domain uses its own locally-fit or explicitly-designated source-domain statistics — see individual module docstrings for exact leakage-avoidance methodology).
- **`CVD Risk Score` was excluded** from Dataset 3's feature set as a conservative precaution against target-adjacent leakage, even though empirical testing showed it was not a strict deterministic function of the target (see `src/preprocessing.py`).
- **Federated learning is simulated and in-memory only.** The three public datasets act as simulated clients; they do **not** represent real hospitals or institutions. No networking framework is used. This is described as "privacy-aware" / "data-local" federated learning — **not** as providing guaranteed or complete privacy, since no differential privacy or secure aggregation is implemented.
- **Dataset 3's target was harmonized** to a binary "elevated risk" label for the federated and cross-dataset experiments (LOW→0, INTERMEDIARY/HIGH→1), which answers a subtly different clinical question than Datasets 1–2's "diagnosed disease" label. This is a documented, explicit limitation, not a hidden assumption.
- **Dataset 2's `gender` encoding direction (0/1 → Female/Male) is an unverified assumption**, stated explicitly wherever it is used.
- **No feature was invented or fabricated**, no target column was assumed without verification, and no results anywhere in this project were fabricated — every number was produced by actually executing the corresponding script against the actual data.

---

## 8. Disclaimer

This system is an **academic decision-support prototype**, developed for a B.Tech major project and accompanying research paper. It has **not** undergone clinical validation, must **not** be used for real clinical decision-making, and provides **no treatment recommendations**. Any individual with genuine health concerns should consult a qualified healthcare professional.
