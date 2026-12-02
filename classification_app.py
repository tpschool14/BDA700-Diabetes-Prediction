
import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('classification_model.joblib')

st.title("Diabetes Prediction Application")

st.write("Enter the clinical information below to generate a diabetes prediction.")

st.subheader("Patient Information")

pregnancies = st.number_input("Number of Pregnancies", min_value=0)
glucose = st.number_input("Glucose (mg/dL)", min_value=0)
blood_pressure = st.number_input("Diastolic Blood Pressure (mmHg)", min_value=0)
skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0)
insulin = st.number_input("Insulin (µU/mL)", min_value=0)
bmi = st.number_input("BMI (kg/m²)", min_value=0.0)
pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0)
age = st.number_input("Age", min_value=21)

if st.button("Generate Prediction"):

    patient = pd.DataFrame({
        'pregnancies': [pregnancies],
        'glucose': [glucose],
        'blood_pressure': [blood_pressure],
        'skin_thickness': [skin_thickness],
        'insulin': [insulin],
        'bmi': [bmi],
        'diabetes_pedigree_function': [pedigree],
        'age': [age]
    })

    zero_columns = [
        'glucose', 'blood_pressure',
        'skin_thickness', 'insulin', 'bmi'
    ]

    patient[zero_columns] = patient[zero_columns].replace(0, np.nan)

    prediction = model.predict(patient)[0]

    if prediction == 1:
        st.warning("Predicted Outcome: Diabetes")
    else:
        st.success("Predicted Outcome: No Diabetes")

st.caption("Enter 0 for unavailable clinical measurements, except age.")
st.caption("For educational purposes only. Not a medical diagnosis.")
