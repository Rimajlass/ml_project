"""API REST exposant la fonction predict_churn() du pipeline."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict_churn

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"

app = FastAPI(title="API prédiction du churn", version="0.1.0")
model = load_model(MODEL_PATH)


class Customer(BaseModel):
    """Caractéristiques brutes d'un client, au même format que le CSV."""

    CreditScore: int = Field(..., ge=300, le=850)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int = Field(..., ge=18, le=100)
    Tenure: int = Field(..., ge=0, le=10)
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1, le=4)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0)


@app.get("/health")
def health():
    """Indique que le service est en ligne."""
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    """Renvoie la prédiction de churn et sa probabilité pour un client."""
    try:
        prediction, probability = predict_churn(model, customer.model_dump())
    except ValueError as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur de prédiction : {exc}"
        ) from exc
    return {"prediction": prediction, "probability": round(probability, 3)}
