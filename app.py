from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Heart Disease Predictor",
    layout="centered",
)


@st.cache_resource
def load_model():
    with open(BASE_DIR / "model.pkl", "rb") as file:
        return pickle.load(file)


model = load_model()

st.title("Heart Disease Prediction App")
st.write("Enter patient details to predict heart disease risk.")

with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", 20, 100, 50)
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        chol = st.number_input("Cholesterol", 100, 600, 200)
        thalach = st.number_input("Max Heart Rate", 60, 220, 150)
        slope = st.selectbox("Slope", [0, 1, 2])
        thal = st.selectbox("Thal", [0, 1, 2, 3])

    with c2:
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "1 = male" if x == 1 else "0 = female")
        trestbps = st.number_input("Resting Blood Pressure", 80, 200, 120)
        fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        restecg = st.selectbox("Rest ECG", [0, 1, 2])
        exang = st.selectbox("Exercise Induced Angina", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        ca = st.selectbox("Major Vessels", [0, 1, 2, 3])
        oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.0)

    submitted = st.form_submit_button("Predict Heart Disease Risk")

feature_names = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

input_values = {
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal,
}

if submitted:
    expected_features = list(getattr(model, "feature_names_in_", feature_names))
    input_data = pd.DataFrame([{name: input_values[name] for name in expected_features}])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"High risk detected. Estimated probability: {probability:.1%}")
    else:
        st.success(f"Low risk detected. Estimated probability: {probability:.1%}")
