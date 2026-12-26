"""Serve the trained GlucoGuard network without loading executable artifacts."""
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from inference import infer

MODEL = json.loads(Path(__file__).with_name("model.json").read_text())
app = FastAPI(title="GlucoGuard", description="Educational model. Use test inputs only.")


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    gender: Literal["Female", "Male", "Other"]
    age: float = Field(ge=0)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    smoking_history: Literal["never", "former", "current", "No Info", "ever", "not current"]
    bmi: float = Field(gt=0)
    HbA1c_level: float = Field(ge=0)
    blood_glucose_level: int = Field(gt=0)


@app.get("/health")
def health():
    return {"ready": True, "model": "original-csv-mlp"}


@app.post("/predict")
def predict(features: Features):
    row = {k.lower(): v for k, v in features.model_dump().items()}
    score = float(infer(MODEL, [row])[0])
    threshold = MODEL["threshold"]
    return {"score": score, "threshold": threshold, "prediction": int(score >= threshold)}
