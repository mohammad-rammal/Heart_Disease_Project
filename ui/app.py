# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# --- Page Configuration ---
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Model and Scaler ---
@st.cache_resource
def load_pipeline():
    return joblib.load('../models/final_model.pkl')

@st.cache_resource
def load_scaler():
    return joblib.load('../models/scaler.pkl')

pipeline = load_pipeline()
scaler = load_scaler()

# --- Mapping Dictionaries ---
cp_map = {"Typical Angina": 1, "Atypical Angina": 2, "Non-anginal Pain": 3, "Asymptomatic": 4}
restecg_map = {"Normal": 0, "ST-T Wave Abnormality": 1, "Left Ventricular Hypertrophy": 2}
slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
thal_map = {"Normal": 3, "Fixed Defect": 6, "Reversible Defect": 7, "Other": 0}

# --- Helper Function ---
def preprocess_input(input_data, pipeline, scaler):
    """
    Preprocess user input to match model features including one-hot encoded columns.
    """
    # Base DataFrame
    df = pd.DataFrame([input_data])

    # One-hot encode categorical variables
    df = pd.get_dummies(df, columns=['cp', 'restecg', 'slope', 'thal'])

    # Ensure all expected columns exist
    model_cols = pipeline.feature_names_in_
    for col in model_cols:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match the model
    df = df[model_cols]

    # Scale numeric columns
    numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    return df

# --- Main App ---
def main():
    st.title("❤️ Heart Disease Risk Predictor")
    st.markdown("""
    This app predicts the risk of heart disease based on clinical parameters.
    Please fill in the details below to get a prediction.
    """)

    with st.form("prediction_form"):
        st.header("Patient Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age", 20, 100, 50)
            sex = st.radio("Sex", ["Male", "Female"])
            cp = st.selectbox("Chest Pain Type",
                              ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
        with col2:
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120)
            chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
            fbs = st.radio("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        with col3:
            restecg = st.selectbox("Resting Electrocardiographic Results",
                                   ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
            thalach = st.slider("Maximum Heart Rate Achieved", 60, 220, 150)
            exang = st.radio("Exercise Induced Angina", ["No", "Yes"])

        oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.0, 1.0, 0.1)
        slope = st.selectbox("Slope of the Peak Exercise ST Segment",
                             ["Upsloping", "Flat", "Downsloping"])
        ca = st.slider("Number of Major Vessels Colored by Fluoroscopy", 0, 3, 0)
        thal = st.selectbox("Thalassemia",
                            ["Normal", "Fixed Defect", "Reversible Defect", "Other"])

        submitted = st.form_submit_button("Predict Heart Disease Risk")

    if submitted:
        # Map input to numeric
        input_data = {
            'age': age,
            'sex': 1 if sex == "Male" else 0,
            'trestbps': trestbps,
            'chol': chol,
            'fbs': 1 if fbs == "Yes" else 0,
            'thalach': thalach,
            'exang': 1 if exang == "Yes" else 0,
            'oldpeak': oldpeak,
            'ca': ca,
            'cp': cp_map[cp],
            'restecg': restecg_map[restecg],
            'slope': slope_map[slope],
            'thal': thal_map[thal]
        }

        try:
            input_df = preprocess_input(input_data, pipeline, scaler)
            prediction = pipeline.predict(input_df)[0]
            probability = pipeline.predict_proba(input_df)[0]

            st.header("Prediction Results")
            severity_map = {
                0: "No Heart Disease",
                1: "Mild Heart Disease",
                2: "Moderate Heart Disease",
                3: "Severe Heart Disease",
                4: "Very Severe Heart Disease"
            }

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Risk Level")
                risk_level = severity_map.get(prediction, "Unknown")
                st.markdown(f"## {risk_level}")
                st.progress(prediction / 4)

            with col2:
                st.subheader("Probability Distribution")
                prob_df = pd.DataFrame({
                    'Severity': [severity_map.get(i, f"Class {i}") for i in range(len(probability))],
                    'Probability': probability
                })
                st.bar_chart(prob_df.set_index('Severity'))

            
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")

# --- Sidebar ---
def sidebar_info():
    st.sidebar.title("About")
    st.sidebar.info("""
    This Heart Disease Risk Predictor uses a machine learning model trained on 
    clinical data from the UCI Heart Disease dataset.

    The model considers factors like:
    - Age, Sex
    - Blood pressure and cholesterol levels
    - ECG results
    - Exercise-induced symptoms

    **Disclaimer:** This tool is for educational purposes only and should not 
    be used as a substitute for professional medical advice.
    """)

    st.sidebar.title("Developer Information")
    st.sidebar.text("Built with Streamlit")
    st.sidebar.text("Model trained using scikit-learn")


if __name__ == "__main__":
    sidebar_info()
    main()
