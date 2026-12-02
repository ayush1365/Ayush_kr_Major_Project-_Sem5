"""
preprocessing.py

STAGE 2: Data cleaning + preprocessing pipeline definitions.

This script performs, SEPARATELY for each dataset:
  1. Structural cleaning (drop identifiers/redundant columns, convert
     known invalid placeholder values to NaN, drop true duplicate rows).
  2. Explicit numeric / categorical column bookkeeping.
  3. Definition (NOT fitting) of an sklearn ColumnTransformer pipeline
     that performs imputation + scaling (numeric) and imputation +
     encoding (categorical).

IMPORTANT ON LEAKAGE:
Imputation statistics (e.g. median values) and scaler statistics
(mean/std) must be learned ONLY from the training fold, never from
the full dataset. Therefore this script only BUILDS the
ColumnTransformer objects (via functions below); they are fit later,
in src/traditional_ml.py / src/dnn_model.py, AFTER the train/test
split (Stage 5), using pipeline.fit(X_train) only.

Converting known invalid placeholder codes (e.g. Cholesterol == 0) into
NaN here is a structural/definitional cleaning step, not a
statistic learned from the data, so it is safe to do before the split.

Run from the project root:
    python src/preprocessing.py
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


# =============================================================================
# DATASET 1: heart.csv  (target: HeartDisease)
# =============================================================================

def clean_dataset1(path="data/heart(1).csv"):
    print("=" * 90)
    print("DATASET 1 (heart.csv) -- CLEANING")
    print("=" * 90)

    df = pd.read_csv(path)
    print(f"Loaded shape: {df.shape}")

    # --- Duplicate rows -------------------------------------------------
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Dropped {n_dupes} exact duplicate rows.")
    else:
        print("No duplicate rows found. Nothing dropped.")

    # --- Invalid placeholder values -> NaN -------------------------------
    # Cholesterol == 0 and RestingBP == 0 are physiologically impossible.
    # In this well-known dataset, 0 is used as a placeholder for
    # "not recorded", not a genuine reading of zero. We convert these to
    # NaN so they can be properly imputed (median, learned on TRAIN only)
    # instead of being silently treated as real low values.
    n_chol_zero = (df["Cholesterol"] == 0).sum()
    n_bp_zero = (df["RestingBP"] == 0).sum()
    df.loc[df["Cholesterol"] == 0, "Cholesterol"] = np.nan
    df.loc[df["RestingBP"] == 0, "RestingBP"] = np.nan
    print(f"Converted {n_chol_zero} invalid 'Cholesterol'==0 values to NaN "
          f"({n_chol_zero/len(df)*100:.2f}% of rows).")
    print(f"Converted {n_bp_zero} invalid 'RestingBP'==0 values to NaN "
          f"({n_bp_zero/len(df)*100:.2f}% of rows).")

    print("\nMissing values AFTER structural cleaning (before imputation):")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # --- Final feature typing --------------------------------------------
    target_col = "HeartDisease"
    numeric_features = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    categorical_features = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
    # FastingBS is already a clean binary 0/1 flag -- no encoding needed,
    # we pass it through unscaled/unencoded.
    passthrough_features = ["FastingBS"]

    print(f"\nFinal numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Final categorical features to one-hot encode ({len(categorical_features)}): {categorical_features}")
    print(f"Passthrough binary feature ({len(passthrough_features)}): {passthrough_features}")
    print(f"Target column: {target_col} (already binary 0/1, no encoding needed)")

    feature_cols = numeric_features + categorical_features + passthrough_features
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    return X, y, numeric_features, categorical_features, passthrough_features


def build_pipeline_dataset1(numeric_features, categorical_features, passthrough_features):
    """Build (but do not fit) the preprocessing ColumnTransformer for Dataset 1."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
        ("pass", "passthrough", passthrough_features),
    ])
    return preprocessor


# =============================================================================
# DATASET 2: Cardiovascular_Disease_Dataset.csv  (target: target)
# =============================================================================

def clean_dataset2(path="data/Cardiovascular_Disease_Dataset(2).csv"):
    print("\n" + "=" * 90)
    print("DATASET 2 (Cardiovascular_Disease_Dataset.csv) -- CLEANING")
    print("=" * 90)

    df = pd.read_csv(path)
    print(f"Loaded shape: {df.shape}")

    # --- Drop identifier column -------------------------------------------
    # 'patientid' is a unique row identifier, not a clinical feature.
    # Keeping it would add noise/overfitting risk and is not scientifically
    # meaningful as a predictor.
    if "patientid" in df.columns:
        df = df.drop(columns=["patientid"])
        print("Dropped 'patientid' column (unique identifier, not a clinical feature).")

    # --- Duplicate rows -------------------------------------------------
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Dropped {n_dupes} exact duplicate rows.")
    else:
        print("No duplicate rows found (after dropping patientid). Nothing dropped.")

    # --- Invalid placeholder values -> NaN -------------------------------
    n_chol_zero = (df["serumcholestrol"] == 0).sum()
    df.loc[df["serumcholestrol"] == 0, "serumcholestrol"] = np.nan
    print(f"Converted {n_chol_zero} invalid 'serumcholestrol'==0 values to NaN "
          f"({n_chol_zero/len(df)*100:.2f}% of rows).")

    print("\nMissing values AFTER structural cleaning (before imputation):")
    missing = df.isnull().sum()
    print(missing[missing > 0] if (missing > 0).any() else "  None.")

    # --- Final feature typing --------------------------------------------
    target_col = "target"
    numeric_features = ["age", "restingBP", "serumcholestrol", "maxheartrate", "oldpeak"]
    # chestpain and restingrelectro are NOMINAL codes (no inherent order) -> one-hot.
    nominal_categorical_features = ["chestpain", "restingrelectro"]
    # slope and noofmajorvessels are ORDINAL counts/stages -> kept as ordered
    # numeric values (also scaled, since models like LR/SVM/KNN benefit).
    ordinal_numeric_features = ["slope", "noofmajorvessels"]
    # Already-clean binary 0/1 flags -- passthrough, no encoding needed.
    passthrough_features = ["gender", "fastingbloodsugar", "exerciseangia"]

    print(f"\nFinal continuous numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Ordinal numeric features (kept numeric, scaled) ({len(ordinal_numeric_features)}): {ordinal_numeric_features}")
    print(f"Nominal categorical features to one-hot encode ({len(nominal_categorical_features)}): {nominal_categorical_features}")
    print(f"Passthrough binary features ({len(passthrough_features)}): {passthrough_features}")
    print(f"Target column: {target_col} (already binary 0/1, no encoding needed)")

    all_numeric_for_scaling = numeric_features + ordinal_numeric_features
    feature_cols = all_numeric_for_scaling + nominal_categorical_features + passthrough_features
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    return X, y, all_numeric_for_scaling, nominal_categorical_features, passthrough_features


def build_pipeline_dataset2(numeric_features, categorical_features, passthrough_features):
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
        ("pass", "passthrough", passthrough_features),
    ])
    return preprocessor


# =============================================================================
# DATASET 3: CVD Dataset.csv  (target: CVD Risk Level)
# =============================================================================

def clean_dataset3(path="data/CVD Dataset(1).csv"):
    print("\n" + "=" * 90)
    print("DATASET 3 (CVD Dataset.csv) -- CLEANING")
    print("=" * 90)

    df = pd.read_csv(path)
    print(f"Loaded shape: {df.shape}")

    # --- Drop redundant / leakage-risk columns -----------------------------
    # 'Height (m)' duplicates 'Height (cm)' (verified correlation ~0.999998,
    # essentially identical measurement in two units) -> keep cm version,
    # which has fewer missing values in this file, drop the meters version.
    # 'Blood Pressure (mmHg)' is the string "systolic/diastolic" and was
    # verified to match 'Systolic BP' / 'Diastolic BP' 100% of the time
    # -> fully redundant, drop the string version, keep the numeric split.
    # 'Blood Pressure Category' is a categorical bucket clearly derived
    # from Systolic/Diastolic BP (clinical staging) -> redundant with the
    # raw BP values already present as numeric features, drop it.
    # 'CVD Risk Score' -- per user confirmation, EXCLUDED as a conservative
    # precaution. Empirical test in Stage 1 showed weak (~55% vs 48%
    # baseline) predictive power on CVD Risk Level, i.e. NOT strict
    # deterministic leakage, but it is still an aggregate risk indicator
    # conceptually adjacent to the target, so we exclude it rather than
    # risk a scientifically indefensible feature in a healthcare paper.
    cols_to_drop = ["Height (m)", "Blood Pressure (mmHg)", "Blood Pressure Category", "CVD Risk Score"]
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped redundant/excluded columns: {cols_to_drop}")
    print("  Reasons:")
    print("   - 'Height (m)': duplicate of 'Height (cm)' (correlation ~0.999998).")
    print("   - 'Blood Pressure (mmHg)': string form of Systolic/Diastolic BP, 100% match verified.")
    print("   - 'Blood Pressure Category': categorical bucket derived from Systolic/Diastolic BP.")
    print("   - 'CVD Risk Score': excluded as a conservative precaution against target-adjacent leakage")
    print("     (empirically NOT a deterministic function of the target, see Stage 1 leakage test,")
    print("     but conceptually an aggregate risk indicator -- excluded per user confirmation).")

    # --- Duplicate rows -------------------------------------------------
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"\nDropped {n_dupes} exact duplicate rows.")
    else:
        print("\nNo duplicate rows found. Nothing dropped.")

    # --- Invalid values -> NaN --------------------------------------------
    # Estimated LDL has 13 negative values (min -18), which is
    # physiologically impossible -> treat as invalid, convert to NaN.
    n_neg_ldl = (df["Estimated LDL (mg/dL)"] < 0).sum()
    df.loc[df["Estimated LDL (mg/dL)"] < 0, "Estimated LDL (mg/dL)"] = np.nan
    print(f"\nConverted {n_neg_ldl} invalid negative 'Estimated LDL (mg/dL)' values to NaN "
          f"({n_neg_ldl/len(df)*100:.2f}% of rows).")

    print("\nMissing values AFTER structural cleaning (before imputation):")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    print(missing)
    print(f"\nNote: most of this missingness is GENUINE (pre-existing NaNs in the raw file,")
    print(f"~4-5.4% per column), unlike Datasets 1-2 where missingness came from placeholder")
    print(f"zeros. This will be imputed via median (numeric) / most-frequent (categorical),")
    print(f"fit on the TRAINING fold only (Stage 5) to avoid leakage.")

    # --- Target encoding ----------------------------------------------
    # CVD Risk Level is ordinal (LOW < INTERMEDIARY < HIGH). We encode it
    # as an ordinal integer label for modeling purposes. This mapping is
    # applied to the LABEL only (not a feature), so it does not leak
    # information between train/test rows.
    target_col = "CVD Risk Level"
    risk_order = {"LOW": 0, "INTERMEDIARY": 1, "HIGH": 2}
    df["CVD_Risk_Level_Encoded"] = df[target_col].map(risk_order)
    print(f"\nTarget '{target_col}' encoded as ordinal integers: {risk_order}")
    print("Encoded target distribution:")
    print(df["CVD_Risk_Level_Encoded"].value_counts().sort_index())

    # --- Final feature typing --------------------------------------------
    numeric_features = [
        "Age", "Weight (kg)", "BMI", "Abdominal Circumference (cm)",
        "Total Cholesterol (mg/dL)", "HDL (mg/dL)", "Fasting Blood Sugar (mg/dL)",
        "Height (cm)", "Waist-to-Height Ratio", "Systolic BP", "Diastolic BP",
        "Estimated LDL (mg/dL)",
    ]
    nominal_categorical_features = ["Sex", "Smoking Status", "Diabetes Status", "Family History of CVD"]
    # Physical Activity Level is ORDINAL (Low < Moderate < High) -> ordinal-encode.
    ordinal_categorical_features = ["Physical Activity Level"]

    print(f"\nFinal numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Nominal categorical features to one-hot encode ({len(nominal_categorical_features)}): {nominal_categorical_features}")
    print(f"Ordinal categorical feature to ordinal-encode ({len(ordinal_categorical_features)}): {ordinal_categorical_features}")
    print(f"Target column: '{target_col}' -> 'CVD_Risk_Level_Encoded' (0=LOW, 1=INTERMEDIARY, 2=HIGH)")

    feature_cols = numeric_features + nominal_categorical_features + ordinal_categorical_features
    X = df[feature_cols].copy()
    y = df["CVD_Risk_Level_Encoded"].copy()

    return X, y, numeric_features, nominal_categorical_features, ordinal_categorical_features


def build_pipeline_dataset3(numeric_features, nominal_categorical_features, ordinal_categorical_features):
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    nominal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    ordinal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[["Low", "Moderate", "High"]])),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("nom", nominal_pipeline, nominal_categorical_features),
        ("ord", ordinal_pipeline, ordinal_categorical_features),
    ])
    return preprocessor


# =============================================================================
# MAIN -- run cleaning for all three datasets and report
# =============================================================================

def main():
    X1, y1, num1, cat1, pass1 = clean_dataset1()
    pre1 = build_pipeline_dataset1(num1, cat1, pass1)
    print(f"\nDataset 1 final X shape (pre-encoding): {X1.shape}, y shape: {y1.shape}")

    X2, y2, num2, cat2, pass2 = clean_dataset2()
    pre2 = build_pipeline_dataset2(num2, cat2, pass2)
    print(f"\nDataset 2 final X shape (pre-encoding): {X2.shape}, y shape: {y2.shape}")

    X3, y3, num3, nomcat3, ordcat3 = clean_dataset3()
    pre3 = build_pipeline_dataset3(num3, nomcat3, ordcat3)
    print(f"\nDataset 3 final X shape (pre-encoding): {X3.shape}, y shape: {y3.shape}")

    print("\n" + "=" * 90)
    print("STAGE 2 COMPLETE. Pipelines are DEFINED but NOT FIT.")
    print("They will be fit on X_train only in Stage 5/6 to avoid data leakage.")
    print("=" * 90)

    return {
        "dataset1": (X1, y1, pre1),
        "dataset2": (X2, y2, pre2),
        "dataset3": (X3, y3, pre3),
    }


if __name__ == "__main__":
    main()
