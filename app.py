from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
import os


# LOAD MODEL + FILE PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "diabetes_ensemble_health_v2.pkl")
feature_path = os.path.join(BASE_DIR, "feature_names.json")
threshold_path = os.path.join(BASE_DIR, "threshold.json")

ensemble_models = joblib.load(model_path)
xgb = ensemble_models['xgb']
lgbm = ensemble_models['lgbm']

with open(feature_path) as f:
    features = json.load(f)

with open(threshold_path) as f:
    threshold = json.load(f)["threshold"]


# FASTAPI INIT

app = FastAPI(title="Diabetes Health Screening API")


# INPUT MODEL

class PatientData(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


# FEATURE ENGINEERING

def engineer_features(data):
    df = pd.DataFrame([data])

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


# PREDICTION FUNCTION

def predict_diabetes(data):
    try:
        df = engineer_features(data)

        # Model predictions
        xgb_prob = xgb.predict_proba(df)[:, 1]
        lgbm_prob = lgbm.predict_proba(df)[:, 1]

        # Weighted ensemble
        avg_prob = (xgb_prob * 0.55 + lgbm_prob * 0.45)

        # ✅ FIX: Convert array → scalar
        prob = float(avg_prob[0])

        # Prediction
        pred = int(prob >= threshold)

        # Diagnosis
        diagnosis = "Diabetic" if pred == 1 else "Non-Diabetic"

        # Risk level
        if prob > 0.7:
            risk_level = "High Risk"
        elif prob >= threshold:
            risk_level = "Moderate Risk"
        else:
            risk_level = "Low Risk"

        # Confidence
        confidence = prob if pred == 1 else (1 - prob)

        return {
            "prediction": pred,
            "probability": round(prob, 4),
            "confidence": round(confidence, 4),
            "diagnosis": diagnosis,
            "risk_level": risk_level
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ROUTES

@app.get("/")
def home():
    return {"message": "Diabetes Health Screening API running"}

@app.post("/predict")
def predict(patient: PatientData):
    return predict_diabetes(patient.dict())
