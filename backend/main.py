from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import numpy as np
import pandas as pd
import os

app = FastAPI(
    title="ChurnGuard API",
    description="Bank Customer Churn Prediction Engine — by ChurnGuard",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model artifacts
BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, "../model")

model    = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))


class CustomerInput(BaseModel):
    Customer_Age: int = Field(..., ge=18, le=100, example=45)
    Gender: Literal["M", "F"] = Field(..., example="M")
    Dependent_count: int = Field(..., ge=0, le=10, example=2)
    Education_Level: Literal["Uneducated","High School","College","Graduate","Post-Graduate","Doctorate","Unknown"] = Field(..., example="Graduate")
    Marital_Status: Literal["Single","Married","Divorced","Unknown"] = Field(..., example="Married")
    Income_Category: Literal["Less than $40K","$40K - $60K","$60K - $80K","$80K - $120K","$120K +","Unknown"] = Field(..., example="$60K - $80K")
    Card_Category: Literal["Blue","Silver","Gold","Platinum"] = Field(..., example="Blue")
    Months_on_book: int = Field(..., ge=1, le=60, example=36)
    Total_Relationship_Count: int = Field(..., ge=1, le=6, example=4)
    Months_Inactive_12_mon: int = Field(..., ge=0, le=6, example=2)
    Contacts_Count_12_mon: int = Field(..., ge=0, le=6, example=2)
    Credit_Limit: float = Field(..., ge=0, example=12000.0)
    Total_Revolving_Bal: float = Field(..., ge=0, example=1500.0)
    Avg_Open_To_Buy: float = Field(..., ge=0, example=10500.0)
    Total_Amt_Chng_Q4_Q1: float = Field(..., ge=0, example=0.76)
    Total_Trans_Amt: float = Field(..., ge=0, example=4500.0)
    Total_Trans_Ct: int = Field(..., ge=0, example=60)
    Total_Ct_Chng_Q4_Q1: float = Field(..., ge=0, example=0.71)
    Avg_Utilization_Ratio: float = Field(..., ge=0, le=1, example=0.25)


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_risk: Literal["Low", "Medium", "High", "Critical"]
    will_churn: bool
    risk_score: int  # 0-100
    top_risk_factors: list[str]
    recommendation: str


def get_risk_level(prob: float) -> str:
    if prob < 0.25:   return "Low"
    if prob < 0.50:   return "Medium"
    if prob < 0.75:   return "High"
    return "Critical"


def get_recommendation(risk: str, factors: list[str]) -> str:
    recs = {
        "Low":      "Customer appears stable. Maintain standard engagement. Consider loyalty rewards.",
        "Medium":   "Moderate churn risk detected. Reach out proactively with a personalised offer or check-in call.",
        "High":     "High churn risk! Escalate to retention team immediately. Offer fee waivers or product upgrades.",
        "Critical": "URGENT: Customer is almost certain to leave. Assign dedicated relationship manager NOW."
    }
    return recs[risk]


@app.get("/")
async def root():
    return {"product": "ChurnGuard", "status": "operational", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerInput):
    try:
        data = customer.model_dump()

        # Encode categoricals
        cat_cols = ['Gender','Education_Level','Marital_Status','Income_Category','Card_Category']
        for col in cat_cols:
            le = encoders[col]
            val = data[col]
            if val not in le.classes_:
                val = le.classes_[0]
            data[col] = int(le.transform([val])[0])

        # Build feature vector in correct order
        row = pd.DataFrame([[data[f] for f in feature_names]], columns=feature_names)
        row_scaled = scaler.transform(row)

        prob = float(model.predict_proba(row_scaled)[0][1])
        will_churn = prob >= 0.5
        risk = get_risk_level(prob)
        risk_score = int(round(prob * 100))

        # Feature importance for top risk factors
        importances = model.feature_importances_
        feat_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)

        # Human-readable factor names
        label_map = {
            "Total_Trans_Ct": "Low transaction count",
            "Total_Trans_Amt": "Low transaction amount",
            "Total_Revolving_Bal": "Low revolving balance",
            "Avg_Utilization_Ratio": "Card underutilisation",
            "Total_Ct_Chng_Q4_Q1": "Declining transaction frequency",
            "Total_Amt_Chng_Q4_Q1": "Declining spend",
            "Months_Inactive_12_mon": "Extended inactivity",
            "Total_Relationship_Count": "Few products held",
            "Contacts_Count_12_mon": "High contact frequency (friction)",
            "Credit_Limit": "Credit limit exposure",
            "Customer_Age": "Customer age profile",
            "Months_on_book": "Short tenure",
        }
        top_factors = [label_map.get(f, f) for f in feat_series.head(5).index.tolist()]

        return PredictionResponse(
            churn_probability=round(prob, 4),
            churn_risk=risk,
            will_churn=will_churn,
            risk_score=risk_score,
            top_risk_factors=top_factors,
            recommendation=get_recommendation(risk, top_factors)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "n_estimators": 100,
        "features": feature_names,
        "feature_count": len(feature_names),
        "target": "Attrition_Flag (1 = Churned, 0 = Existing)"
    }
