from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import sys

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import feature_engineering
from src.decision_engine import (
    predict_with_decision_engine,
    THRESHOLD,
)


MODEL_PATH = PROJECT_ROOT / "model" / "best_fraud_pipeline.pkl"


REQUIRED_COLUMNS = [
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "gender",
    "lat",
    "long",
    "job",
    "dob",
    "merch_lat",
    "merch_long",
]


OPTIONAL_DROP_COLUMNS = [
    "first",
    "last",
    "city",
    "street",
    "city_pop",
    "Unnamed: 0",
]


class BatchPredictionRequest(BaseModel):
    transactions: list[dict[str, Any]] = Field(
        ...,
        description="List of raw transaction records."
    )


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    threshold: float
    predictions: list[dict[str, Any]]


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Batch fraud prediction API using trained ML pipeline and decision engine.",
    version="1.0.0",
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://192.168.1.136:3000",
        "https://samsid1402.com",
        "https://www.samsid1402.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



try:
    best_pipeline = joblib.load(MODEL_PATH)
except FileNotFoundError:
    best_pipeline = None


def prepare_raw_dataframe(transactions: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert raw API input into a cleaned dataframe before feature engineering.
    """

    if not transactions:
        raise HTTPException(
            status_code=400,
            detail="No transactions provided."
        )

    df = pd.DataFrame(transactions)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Missing required columns.",
                "missing_columns": missing_columns,
            }
        )

    df = df.copy()

    if "trans_num" in df.columns:
        df = df.drop_duplicates(subset="trans_num")

    df = df.dropna()

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="No valid rows left after cleaning."
        )

    df = df.drop(
        columns=OPTIONAL_DROP_COLUMNS,
        errors="ignore"
    )

    return df


def make_json_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Convert dataframe to JSON-safe records.
    """

    df = df.replace({np.nan: None})

    return df.to_dict(orient="records")


@app.get("/")
def root():
    return {
        "message": "Fraud Detection API is running.",
        "model_loaded": best_pipeline is not None,
        "threshold": THRESHOLD,
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": best_pipeline is not None,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict_batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """
    Predict fraud probabilities and business actions for a batch of transactions.
    """

    if best_pipeline is None:
        raise HTTPException(
            status_code=500,
            detail=f"Model file not found: {MODEL_PATH}"
        )

    raw_df = prepare_raw_dataframe(request.transactions)
    raw_output_df = raw_df.copy()
    X_raw = raw_df.drop(
        columns=["is_fraud"],
        errors="ignore"
    )

    try:
        X = feature_engineering(X_raw)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Feature engineering failed.",
                "error": str(error),
            }
        )

    try:
        prediction_df = predict_with_decision_engine(
            raw_df=raw_output_df,
            X=X,
            pipeline=best_pipeline,
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Prediction failed.",
                "error": str(error),
            }
        )

    preferred_columns = [
        "trans_num",
        "trans_date_trans_time",
        "cc_num",
        "merchant",
        "category",
        "amt",
        "is_fraud",
        "fraud_probability",
        "prediction",
        "risk_score",
        "risk_level",
        "action",
    ]

    available_columns = [
        col for col in preferred_columns
        if col in prediction_df.columns
    ]

    prediction_df = prediction_df[available_columns]

    return {
        "total_transactions": len(prediction_df),
        "threshold": THRESHOLD,
        "predictions": make_json_safe(prediction_df),
    }