"""Prediction API.

    uvicorn churn.serve:app --reload
Then open http://localhost:8000/docs
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .schema import FEATURES

YesNo = Literal["No", "Yes"]
YesNoInternet = Literal["No", "No internet service", "Yes"]


class Customer(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 99.65,
                "TotalCharges": 199.3,
            }
        }
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoInternet
    OnlineBackup: YesNoInternet
    DeviceProtection: YesNoInternet
    TechSupport: YesNoInternet
    StreamingTV: YesNoInternet
    StreamingMovies: YesNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: float = Field(ge=0, le=50_000)


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk: Literal["low", "medium", "high"]


class PredictionResponse(Prediction):
    threshold: float
    model: str
    model_version: str


class BatchIn(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class BatchOut(BaseModel):
    threshold: float
    model: str
    model_version: str
    predictions: list[Prediction]


def risk_band(p: float, threshold: float) -> str:
    return "high" if p >= threshold else "medium" if p >= threshold / 2 else "low"


def create_app(model_path: str | None = None, prediction_log: str | None = None) -> FastAPI:
    model_path = Path(model_path or os.getenv("MODEL_PATH", "models/model.joblib"))
    prediction_log = prediction_log or os.getenv("PREDICTION_LOG")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = joblib.load(model_path) if model_path.exists() else None
        yield

    app = FastAPI(title="Customer churn prediction", version="1.0.0", lifespan=lifespan)

    def bundle() -> dict:
        if app.state.bundle is None:
            raise HTTPException(503, f"No model at {model_path}. Run `make train` first.")
        return app.state.bundle

    def score(customers: list[Customer]) -> tuple[dict, list[Prediction]]:
        b = bundle()
        frame = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
        probs = b["pipeline"].predict_proba(frame)[:, 1]
        preds = [
            Prediction(
                churn_probability=round(float(p), 4), will_churn=bool(p >= b["threshold"]), risk=risk_band(p, b["threshold"])
            )
            for p in probs
        ]
        if prediction_log:  # keep inputs and outputs, to check drift later
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with open(prediction_log, "a") as f:
                for c, p in zip(customers, preds, strict=True):
                    f.write(json.dumps({"ts": stamp, **c.model_dump(), "churn_probability": p.churn_probability}) + "\n")
        return b, preds

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": app.state.bundle is not None}

    @app.get("/model")
    def model_info():
        b = bundle()
        return {
            "model": b["model"],
            "trained_at": b["trained_at"],
            "threshold": round(b["threshold"], 4),
            "registered_version": b.get("registered_version"),
            "test_metrics": b["metrics"],
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(customer: Customer):
        b, [p] = score([customer])
        return PredictionResponse(
            **p.model_dump(), threshold=round(b["threshold"], 4), model=b["model"], model_version=b["trained_at"]
        )

    @app.post("/predict/batch", response_model=BatchOut)
    def predict_batch(body: BatchIn):
        b, preds = score(body.customers)
        return BatchOut(threshold=round(b["threshold"], 4), model=b["model"], model_version=b["trained_at"], predictions=preds)

    return app


app = create_app()
