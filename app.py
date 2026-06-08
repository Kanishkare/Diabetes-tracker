import streamlit as st
import joblib
import numpy as np

model = joblib.load("diabetes_model.pkl")

st.title("Diabetes Risk Prediction System")

pregnancies = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose", 0, 300)
bp = st.number_input("Blood Pressure", 0, 200)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
pedigree = st.number_input(
    "Diabetes Pedigree Function",
    0.0,
    3.0
)
age = st.number_input("Age", 1, 120)

if st.button("Predict"):

    data = np.array([
        [
            pregnancies,
            glucose,
            bp,
            skin,
            insulin,
            bmi,
            pedigree,
            age
        ]
    ])

    prediction = model.predict(data)

    probability = model.predict_proba(data)

    risk = probability[0][1] * 100

    if prediction[0] == 1:
        st.error(
            f"High Diabetes Risk ({risk:.2f}%)"
        )
    else:
        st.success(
            f"Low Diabetes Risk ({risk:.2f}%)"
        )
st.sidebar.title("About")

st.sidebar.info(
    """
    Dataset: Pima Indians Diabetes Dataset

    Model: Logistic Regression

    Accuracy: 74.67%
    """
)