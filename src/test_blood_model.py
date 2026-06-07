import pandas as pd
import joblib

# Load Model
model = joblib.load("models/blood_model.pkl")

# Example input (change these values)
sample = {
    "glucose": 0.8,
    "cholesterol": 0.6,
    "hemoglobin": 0.4,
    "platelets": 0.5,
    "white_blood_cells": 0.3,
    "red_blood_cells": 0.5,
    "hematocrit": 0.4,
    "mean_corpuscular_volume": 0.6,
    "mean_corpuscular_hemoglobin": 0.5,
    "mean_corpuscular_hemoglobin_concentration": 0.6,
    "insulin": 0.7,
    "bmi": 0.5,
    "systolic_blood_pressure": 0.6,
    "diastolic_blood_pressure": 0.5,
    "triglycerides": 0.6,
    "hba1c": 0.9,
    "ldl_cholesterol": 0.4,
    "hdl_cholesterol": 0.3,
    "alt": 0.5,
    "ast": 0.5,
    "heart_rate": 0.6,
    "creatinine": 0.4,
    "troponin": 0.3,
    "c-reactive_protein": 0.4
}


df = pd.DataFrame([sample])

# Predict
pred = model.predict(df)[0]

disease_map = {
    0: "Anemia",
    1: "Diabetes",
    2: "Healthy",
    3: "Heart Disease",
    4: "Thalassemia",
    5: "Thrombocytopenia"
}

print("\n🧪 Predicted Disease:", disease_map[pred])
