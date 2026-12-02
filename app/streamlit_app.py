"""
app/streamlit_app.py

STAGE 13 (Section 15): Streamlit demonstration application.

This app lets a reviewer:
  - Choose which dataset/model to use (Dataset 1, 2, or 3, each with its
    own set of trained models -- they have different feature sets and
    CANNOT share a single model, as documented throughout this project).
  - Enter the relevant raw clinical inputs for that dataset.
  - Get a prediction using the EXACT SAME preprocessing pipeline that
    was fit during training (loaded from the saved .joblib / .keras +
    companion preprocessor files -- nothing is refit here).
  - See the predicted class and, where supported, a probability/
    confidence value.

IMPORTANT: This app is a DEMONSTRATION of the trained models for
academic review purposes. It is NOT a medical device and must not be
used for real clinical decisions. It provides NO treatment
recommendations of any kind.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# Make sure TensorFlow/Keras models can be loaded even though this file
# lives in app/ rather than src/.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

st.set_page_config(page_title="Heart Disease Risk Prediction (Academic Prototype)", layout="centered")


# =============================================================================
# Disclaimer (shown at the very top, and repeated with every result)
# =============================================================================
DISCLAIMER = (
    "Academic decision-support prototype only. This project has not undergone clinical "
    "validation and must not be used for medical diagnosis or treatment decisions. "
    "It does not provide treatment recommendations."
)


@st.cache_resource
def load_traditional_model(dataset_tag: str, model_name: str):
    safe_name = model_name.replace(" ", "_")
    path = os.path.join(MODELS_DIR, f"{dataset_tag}_{safe_name}.joblib")
    return joblib.load(path)


@st.cache_resource
def load_dnn_model_and_preprocessor(dataset_tag: str):
    import tensorflow as tf
    from tensorflow import keras
    model_path = os.path.join(MODELS_DIR, f"{dataset_tag}_dnn.keras")
    preproc_path = os.path.join(MODELS_DIR, f"{dataset_tag}_dnn_preprocessor.joblib")
    model = keras.models.load_model(model_path)
    preprocessor = joblib.load(preproc_path)
    return model, preprocessor


TRADITIONAL_MODEL_NAMES = [
    "Logistic Regression", "KNN", "SVM", "Decision Tree",
    "Random Forest", "AdaBoost", "XGBoost",
]
ALL_MODEL_NAMES = TRADITIONAL_MODEL_NAMES + ["DNN (MLP)"]


# =============================================================================
# Dataset-specific input forms
# =============================================================================

def dataset1_input_form():
    st.subheader("Patient Inputs -- Dataset 1 (heart.csv style features)")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=50)
        resting_bp = st.number_input("Resting Blood Pressure (mmHg)", min_value=60, max_value=220, value=130)
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=650, value=220,
                                       help="Enter 0 only if genuinely unknown -- it will be treated as missing and imputed.")
        max_hr = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=220, value=150)
        oldpeak = st.number_input("Oldpeak (ST depression)", min_value=-3.0, max_value=7.0, value=1.0, step=0.1)
    with col2:
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain = st.selectbox("Chest Pain Type", ["ASY", "ATA", "NAP", "TA"],
                                   help="ASY=Asymptomatic, ATA=Atypical Angina, NAP=Non-Anginal Pain, TA=Typical Angina")
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL?", ["No", "Yes"])

    input_df = pd.DataFrame([{
        "Age": age, "RestingBP": resting_bp, "Cholesterol": cholesterol,
        "MaxHR": max_hr, "Oldpeak": oldpeak,
        "Sex": sex, "ChestPainType": chest_pain, "RestingECG": resting_ecg,
        "ExerciseAngina": exercise_angina, "ST_Slope": st_slope,
        "FastingBS": 1 if fasting_bs == "Yes" else 0,
    }])
    return input_df, ["No Disease", "Disease"]


def dataset2_input_form():
    st.subheader("Patient Inputs -- Dataset 2 (Cardiovascular_Disease_Dataset style features)")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=50, key="ds2_age")
        resting_bp = st.number_input("Resting Blood Pressure (mmHg)", min_value=80, max_value=220, value=140, key="ds2_bp")
        chol = st.number_input("Serum Cholesterol (mg/dL)", min_value=0, max_value=650, value=250, key="ds2_chol",
                                help="Enter 0 only if genuinely unknown -- it will be treated as missing and imputed.")
        max_hr = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=220, value=140, key="ds2_mhr")
        oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=7.0, value=1.0, step=0.1, key="ds2_op")
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"], key="ds2_gender")
        chest_pain = st.selectbox("Chest Pain Type (0-3 clinical code)", [0, 1, 2, 3], key="ds2_cp")
        resting_ecg = st.selectbox("Resting Electrocardiogram (0-2 clinical code)", [0, 1, 2], key="ds2_ecg")
        slope = st.selectbox("Slope of Peak Exercise ST Segment (0-3 code)", [0, 1, 2, 3], key="ds2_slope")
        n_vessels = st.selectbox("Number of Major Vessels (0-3)", [0, 1, 2, 3], key="ds2_vessels")
        exercise_angina = st.selectbox("Exercise-Induced Angina?", ["No", "Yes"], key="ds2_ea")
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL?", ["No", "Yes"], key="ds2_fbs")

    input_df = pd.DataFrame([{
        "age": age, "restingBP": resting_bp, "serumcholestrol": chol,
        "maxheartrate": max_hr, "oldpeak": oldpeak,
        "slope": slope, "noofmajorvessels": n_vessels,
        "chestpain": chest_pain, "restingrelectro": resting_ecg,
        "gender": 1 if gender == "Male" else 0,
        "fastingbloodsugar": 1 if fasting_bs == "Yes" else 0,
        "exerciseangia": 1 if exercise_angina == "Yes" else 0,
    }])
    return input_df, ["No Disease", "Disease"]


def dataset3_input_form():
    st.subheader("Patient Inputs -- Dataset 3 (CVD Dataset style features)")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=50, key="ds3_age")
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=180.0, value=75.0, key="ds3_wt")
        height_cm = st.number_input("Height (cm)", min_value=130.0, max_value=210.0, value=170.0, key="ds3_ht")
        bmi = st.number_input("BMI", min_value=12.0, max_value=55.0, value=25.0, key="ds3_bmi")
        abdominal = st.number_input("Abdominal Circumference (cm)", min_value=60.0, max_value=140.0, value=90.0, key="ds3_ab")
        waist_height_ratio = st.number_input("Waist-to-Height Ratio", min_value=0.3, max_value=0.9, value=0.5,
                                              step=0.01, key="ds3_whr")
    with col2:
        total_chol = st.number_input("Total Cholesterol (mg/dL)", min_value=80.0, max_value=350.0, value=200.0, key="ds3_tc")
        hdl = st.number_input("HDL (mg/dL)", min_value=20.0, max_value=100.0, value=50.0, key="ds3_hdl")
        ldl = st.number_input("Estimated LDL (mg/dL)", min_value=0.0, max_value=260.0, value=120.0, key="ds3_ldl")
        fbs = st.number_input("Fasting Blood Sugar (mg/dL)", min_value=60.0, max_value=220.0, value=100.0, key="ds3_fbs")
        systolic = st.number_input("Systolic BP (mmHg)", min_value=80.0, max_value=200.0, value=125.0, key="ds3_sbp")
        diastolic = st.number_input("Diastolic BP (mmHg)", min_value=50.0, max_value=130.0, value=80.0, key="ds3_dbp")

    col3, col4 = st.columns(2)
    with col3:
        sex = st.selectbox("Sex", ["M", "F"], key="ds3_sex")
        smoking = st.selectbox("Smoking Status", ["N", "Y"], key="ds3_smoke")
    with col4:
        diabetes = st.selectbox("Diabetes Status", ["N", "Y"], key="ds3_diab")
        family_hist = st.selectbox("Family History of CVD", ["N", "Y"], key="ds3_fam")
    activity = st.selectbox("Physical Activity Level", ["Low", "Moderate", "High"], key="ds3_act")

    input_df = pd.DataFrame([{
        "Age": age, "Weight (kg)": weight, "BMI": bmi,
        "Abdominal Circumference (cm)": abdominal,
        "Total Cholesterol (mg/dL)": total_chol, "HDL (mg/dL)": hdl,
        "Fasting Blood Sugar (mg/dL)": fbs, "Height (cm)": height_cm,
        "Waist-to-Height Ratio": waist_height_ratio,
        "Systolic BP": systolic, "Diastolic BP": diastolic,
        "Estimated LDL (mg/dL)": ldl,
        "Sex": sex, "Smoking Status": smoking, "Diabetes Status": diabetes,
        "Family History of CVD": family_hist, "Physical Activity Level": activity,
    }])
    return input_df, ["LOW", "INTERMEDIARY", "HIGH"]


# =============================================================================
# Prediction logic
# =============================================================================

def apply_training_time_cleaning(dataset_tag: str, input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Repeat the SAME structural cleaning that src/preprocessing.py applied to
    the training data BEFORE the sklearn pipeline: physiologically impossible
    placeholder values become NaN, so the saved pipeline's imputer (median,
    fit on the training fold) handles them exactly as it did during training.
    Without this step, a typed 0 would be scaled as a real measurement.
    """
    df = input_df.copy()
    if dataset_tag == "ds1":
        for col in ["Cholesterol", "RestingBP"]:
            df.loc[df[col] == 0, col] = np.nan
    elif dataset_tag == "ds2":
        df.loc[df["serumcholestrol"] == 0, "serumcholestrol"] = np.nan
    elif dataset_tag == "ds3":
        df.loc[df["Estimated LDL (mg/dL)"] < 0, "Estimated LDL (mg/dL)"] = np.nan
    return df


def predict(dataset_tag, model_name, input_df, class_names):
    input_df = apply_training_time_cleaning(dataset_tag, input_df)
    if model_name == "DNN (MLP)":
        model, preprocessor = load_dnn_model_and_preprocessor(dataset_tag)
        X_transformed = preprocessor.transform(input_df)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        X_transformed = np.asarray(X_transformed, dtype="float32")
        proba_raw = model.predict(X_transformed, verbose=0)
        if len(class_names) == 2:
            p1 = float(proba_raw.ravel()[0])
            proba = np.array([1 - p1, p1])
        else:
            proba = proba_raw.ravel()
    else:
        pipe = load_traditional_model(dataset_tag, model_name)
        proba = pipe.predict_proba(input_df)[0]

    pred_idx = int(np.argmax(proba))
    return class_names[pred_idx], proba


# =============================================================================
# Main app layout
# =============================================================================

def main():
    st.title("Heart / Cardiovascular Disease Risk Prediction")
    st.warning(DISCLAIMER)

    st.markdown(
        "This demo showcases models trained as part of the research project "
        "*\"Machine Learning-Based Early Disease Risk Prediction System Using "
        "Healthcare Data.\"* Choose a dataset and a model below, enter values, "
        "and click **Predict**."
    )

    st.header("1. Choose Dataset and Model")
    dataset_choice = st.selectbox(
        "Dataset",
        [
            "Dataset 1: heart.csv (binary heart disease)",
            "Dataset 2: Cardiovascular_Disease_Dataset (binary heart disease)",
            "Dataset 3: CVD Dataset (3-class CVD risk level)",
        ],
    )
    model_choice = st.selectbox("Model", ALL_MODEL_NAMES)

    st.header("2. Enter Patient Values")
    if dataset_choice.startswith("Dataset 1"):
        dataset_tag = "ds1"
        input_df, class_names = dataset1_input_form()
    elif dataset_choice.startswith("Dataset 2"):
        dataset_tag = "ds2"
        input_df, class_names = dataset2_input_form()
    else:
        dataset_tag = "ds3"
        input_df, class_names = dataset3_input_form()

    st.header("3. Predict")
    if st.button("Predict Risk", type="primary"):
        try:
            pred_label, proba = predict(dataset_tag, model_choice, input_df, class_names)
        except FileNotFoundError:
            st.error(
                f"Could not find a saved model for '{model_choice}' on this dataset. "
                f"Make sure you have run the corresponding training script "
                f"(src/traditional_ml.py or src/dnn_model.py) first."
            )
            return

        st.subheader("Result")
        if len(class_names) == 2:
            positive_idx = class_names.index("Disease")
            risk_pct = proba[positive_idx] * 100
            if pred_label == "Disease":
                st.error(f"Prediction: **{pred_label}** (elevated likelihood)")
            else:
                st.success(f"Prediction: **{pred_label}** (lower likelihood)")
            st.metric("Predicted probability of disease", f"{risk_pct:.1f}%")
            st.progress(min(max(proba[positive_idx], 0.0), 1.0))
        else:
            st.info(f"Predicted CVD Risk Level: **{pred_label}**")
            proba_df = pd.DataFrame({"Risk Level": class_names, "Probability": proba})
            st.bar_chart(proba_df.set_index("Risk Level"))

        st.caption(f"Model used: {model_choice}  |  Dataset: {dataset_choice}")
        st.warning(DISCLAIMER)
        

    st.divider()
    


if __name__ == "__main__":
    main()
