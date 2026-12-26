# GlucoGuard · ML inference API

How do you keep the feature encoding used during training consistent with the API that serves predictions? This public edition of GlucoGuard puts both paths through the same scikit-learn pipeline.

[Interactive threshold example](https://22muppasa.github.io/smportfolio/#glucoguard) · [Implementation](app.py) · [Tests](test_app.py)

**Educational demonstration only.** The service trains on made-up rows with arbitrary labels. It cannot estimate diabetes risk. Never submit personal or patient information.

## Design

- Generate 800 fixtures locally at startup. The label is an artificial function of two fields and random noise.
- Reserve 25% for threshold selection. On the other rows, three-fold cross-validation compares networks with 16 and 32 hidden units. Each fold fits its own dictionary encoder and scaler.
- Select a cutoff by validation F1. Return the score, cutoff and binary label separately. The score has no clinical interpretation.
- Rebuild in memory at startup to avoid distributing serialized models or training records.

The original private prototype used a React form and separately exported preprocessing artifacts. This standalone backend revises that design. It omits upsampling before cross-validation and makes no accuracy claim because there is no independent test cohort.

## Run locally

Use Python 3.11 in a fresh virtual environment.

```sh
git clone https://github.com/22muppasa/GlucoGuard-ML.git
cd GlucoGuard-ML
python -m pip install -r requirements.txt
python -m unittest -v
python -m uvicorn app:app --host 127.0.0.1 --port 8010
```

## Try the [local API explorer](http://127.0.0.1:8010/docs)

Open GET /health, then try POST /predict with the following synthetic request.

```json
{"gender":"Other","age":45,"hypertension":0,"heart_disease":0,"smoking_history":"unknown","bmi":25,"HbA1c_level":5,"blood_glucose_level":100}
```

The tests check readiness, threshold consistency, invariance to input key order and rejection of malformed or unexpected fields.
