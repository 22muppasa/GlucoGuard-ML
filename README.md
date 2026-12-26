# GlucoGuard · Diabetes classification

A FastAPI service backed by a neural network trained from the original **100,000-row diabetes prediction CSV**. The API loads [trained weights](model.json) directly. It requires no dataset download or retraining to start.

[Interactive validation results](https://22muppasa.github.io/smportfolio/#glucoguard) · [Training pipeline](train.py) · [Held-out report](original-results.json) · [Data sources](data/README.md)

## What the model learned

The model classifies the dataset’s diabetes label from eight fields including age, BMI, HbA1c and blood glucose. The measurements may already reflect the condition. This is a retrospective classification exercise with no clinical validation or evidence of future risk prediction.

| Original CSV evaluation | Result |
| --- | ---: |
| Raw rows | 100,000 |
| Unique input combinations | 96,055 |
| Conflicting combinations excluded | 91 |
| Training / validation / test | 57,578 / 19,193 / 19,193 |
| Positive-class precision | 94.2% |
| Positive-class recall | 68.8% |
| Positive-class F1 | 0.795 |
| ROC AUC | 0.973 |

The test set contained 1,678 positive labels. The model identified 1,154 and missed 524, with 71 false positives and 17,444 true negatives. A classifier that always chooses the majority label has positive-class F1 of zero.

## Experiment design

1. Verify the source file’s SHA-256. Collapse repeated feature vectors and exclude vectors with conflicting labels before a stratified split. Matching feature values cannot establish patient identity.
2. Compare two logistic regression settings and two neural networks with three-fold cross-validation on training rows. Each fold fits its own encoder and scaler. The winning model has a single hidden layer with 32 units.
3. Select the threshold using validation F1. The selected cutoff is 0.42. The [threshold explorer data](validation.json) lists true positives, false positives and false negatives at each validation cutoff.
4. Score the held-out rows. Export numeric weights, column order and scaling parameters as JSON. The exporter checks every test score against scikit-learn to an absolute tolerance of 1e-10.

This revision replaces the earlier generated fixture. Compared with the private training script, it moves encoding inside the folds, removes pre-validation oversampling and optimizes F1 instead of precision alone.

## Run locally

Use a fresh Python 3.11 environment.

```sh
git clone https://github.com/22muppasa/GlucoGuard-ML.git
cd GlucoGuard-ML
python -m pip install -r requirements.txt
python -m unittest -v
python -m uvicorn app:app --host 127.0.0.1 --port 8010
```

Open [the local API explorer](http://127.0.0.1:8010/docs). GET /health identifies the loaded model. POST /predict returns a score, decision threshold and binary label. Use the [contract tests](test_app.py) for request examples. Do not submit personal health records or use outputs for medical decisions. The scores have not been calibrated as individual probabilities.

## Reproduce the runs

For the main model, obtain an authorized copy of the [matching CSV on Hugging Face](https://huggingface.co/datasets/GB2024/diabetes/blob/main/diabetes_prediction_dataset.csv). Run the following from the project directory.

```sh
python train.py --original /path/to/diabetes_prediction_dataset.csv
```

For a separate experiment on openly licensed hospital questionnaire data, run `python train.py`. It uses the [included UCI CSV](data/diabetes_data_upload.csv) and writes [a separate report](uci-results.json). The inputs differ, so this experiment does not validate or replace the deployed network. Results can vary with numerical libraries and hardware.
