import numpy as np
import pandas as pd
import joblib
import warnings
import json

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, classification_report, confusion_matrix

warnings.filterwarnings('ignore')


# LOAD DATA

df = pd.read_csv("diabetes.csv")


# CLEAN DATA

zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in zero_cols:
    df[col] = df[col].replace(0, np.nan)
df.replace([np.inf,-np.inf], np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)


# FEATURE ENGINEERING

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

X = df.drop('Outcome', axis=1)
y = df['Outcome']


# TRAIN/TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# DEFINE ENSEMBLE MODELS

# Aggressive weighting for diabetics
scale_pos_weight = (y_train==0).sum() / (y_train==1).sum() * 1.4

xgb = XGBClassifier(
    n_estimators=800,
    max_depth=6,
    learning_rate=0.025,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=3,
    gamma=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)

lgbm = LGBMClassifier(
    n_estimators=800,
    max_depth=6,
    learning_rate=0.025,
    subsample=0.9,
    colsample_bytree=0.9,
    scale_pos_weight=scale_pos_weight,
    random_state=42
)


# TRAIN MODELS

print("Training XGBoost...")
xgb.fit(X_train, y_train)

print("Training LightGBM...")
lgbm.fit(X_train, y_train)


# ENSEMBLE PREDICTIONS

xgb_prob = xgb.predict_proba(X_test)[:,1]
lgbm_prob = lgbm.predict_proba(X_test)[:,1]
avg_prob = (xgb_prob*0.55 + lgbm_prob*0.45)  

# Lower threshold to prioritize recall
threshold = 0.33
y_pred = (avg_prob >= threshold).astype(int)


# EVALUATION

accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
print("\nEnhanced Health-Screening Ensemble Performance")
print("="*50)
print(f"Accuracy: {accuracy:.4f}")
print(f"Recall (Diabetic): {recall:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# SAVE MODEL AND CONFIG

joblib.dump({'xgb': xgb,'lgbm': lgbm}, "diabetes_ensemble_health_v2.pkl")
with open("feature_names.json","w") as f:
    json.dump(X.columns.tolist(), f)
with open("threshold.json","w") as f:
    json.dump({"threshold": threshold}, f)

print("\n Enhanced health-focused ensemble model saved successfully!")