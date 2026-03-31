from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json


# LOAD ENSEMBLE HEALTH MODEL V2

ensemble_models = joblib.load("diabetes_ensemble_health_v2.pkl")
xgb = ensemble_models['xgb']
lgbm = ensemble_models['lgbm']

with open("feature_names.json") as f:
    features = json.load(f)

with open("threshold.json") as f:
    threshold = json.load(f)["threshold"]


# FASTAPI SETUP

app = FastAPI(title="Diabetes Health Screening API")


# INPUT DATA MODEL

class PatientData(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


# FEATURE ENGINEERING FUNCTION

def engineer_features(patient_dict):
    df = pd.DataFrame([patient_dict])
    df['Glucose_BMI'] = df['Glucose'] * df['BMI']
    df['Age_BMI'] = df['Age'] * df['BMI']
    df['Glucose_Insulin'] = df['Glucose'] * df['Insulin']
    df['Log_BMI'] = np.log1p(df['BMI'])
    df['Sqrt_Insulin'] = np.sqrt(df['Insulin'])
    df['Glucose_Age_Ratio'] = df['Glucose'] / (df['Age'] + 1)
    df['BMI_Age_Ratio'] = df['BMI'] / (df['Age'] + 1)
    df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1)
    df['Pregnancy_Age_Ratio'] = df['Pregnancies'] / (df['Age'] + 1)
    df['Glucose_BMI_Ratio'] = df['Glucose'] / (df['BMI'] + 1)
    df = df[features]  
    return df


# PREDICTION FUNCTION WITH CONFIDENCE

def predict_diabetes(patient_dict):
    try:
        df_features = engineer_features(patient_dict)
        xgb_prob = xgb.predict_proba(df_features)[:,1]
        lgbm_prob = lgbm.predict_proba(df_features)[:,1]
        avg_prob = xgb_prob*0.55 + lgbm_prob*0.45  

        # Determine prediction
        pred = int(avg_prob >= threshold)
        diagnosis = "Diabetic" if pred == 1 else "Non-Diabetic"
        risk_level = (
            "High Risk" if avg_prob > 0.7 else
            "Moderate Risk" if avg_prob >= threshold else
            "Low Risk"
        )

        # Confidence score
        if pred == 1:
            confidence = float(avg_prob[0])  # probability of being diabetic
        else:
            confidence = float(1 - avg_prob[0])  # probability of being non-diabetic

        return {
            "prediction": pred,
            "probability": float(avg_prob[0]),
            "confidence": round(confidence, 3),
            "diagnosis": diagnosis,
            "risk_level": risk_level
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# API ENDPOINT

@app.post("/predict")
def predict(patient: PatientData):
    patient_dict = patient.dict()
    result = predict_diabetes(patient_dict)
    return result

@app.get("/")
def root():
    return {"message": "Diabetes Health Screening API is running with confidence score"}