"""Educational inference API. All training examples are synthetic."""
from typing import Literal
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    gender: Literal["Female", "Male", "Other"]
    age: float = Field(ge=0)
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    smoking_history: Literal["never", "former", "current", "unknown"]
    bmi: float = Field(gt=0)
    HbA1c_level: float = Field(ge=0)
    blood_glucose_level: int = Field(gt=0)


def train():
    rng = np.random.default_rng(42)
    rows = [dict(gender=str(rng.choice(["Female", "Male", "Other"])),
                 age=float(rng.integers(20, 80)), hypertension=int(rng.integers(2)),
                 heart_disease=int(rng.integers(2)),
                 smoking_history=str(rng.choice(["never", "former", "current", "unknown"])),
                 bmi=float(rng.uniform(18, 40)), HbA1c_level=float(rng.uniform(4, 9)),
                 blood_glucose_level=int(rng.integers(70, 200))) for _ in range(800)]
    # Arbitrary software fixture, intentionally unrelated to a clinical definition.
    labels = np.array([int(r["bmi"] + r["age"] / 3 + rng.normal(0, 4) > 50) for r in rows])
    x, val, y, truth = train_test_split(rows, labels, stratify=labels, random_state=42)
    pipeline = make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
                             MLPClassifier(random_state=42, early_stopping=True, max_iter=400))
    search = GridSearchCV(pipeline, {"mlpclassifier__hidden_layer_sizes": [(16,), (32,)]},
                          scoring="f1", cv=3)
    search.fit(x, y)
    scores = search.predict_proba(val)[:, 1]
    threshold = max([i / 20 for i in range(1, 20)], key=lambda t: f1_score(truth, scores >= t))
    return search.best_estimator_, threshold


@asynccontextmanager
async def lifespan(app):
    app.state.model, app.state.threshold = train()
    yield


app = FastAPI(title="GlucoGuard · Synthetic demonstration", lifespan=lifespan)


@app.get("/health")
def health():
    return {"mode": "synthetic", "ready": True}


@app.post("/predict")
def predict(features: Features):
    score = float(app.state.model.predict_proba([features.model_dump()])[0, 1])
    threshold = app.state.threshold
    return {"synthetic": True, "score": score, "threshold": threshold,
            "prediction": int(score >= threshold)}
