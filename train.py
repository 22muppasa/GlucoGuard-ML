"""Reproducible training. Neither run downloads data or reads saved model objects."""
import csv
import json
import hashlib
import argparse
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
UCI = HERE / "data" / "diabetes_data_upload.csv"
DIGEST = {"uci": "7889d9d0beb7dd1ccc58da99f72763f16afb259b5dbbaa086f8195366ff66137",
          "original": "f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b"}


def load(path, source):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST[source]:
        raise ValueError("Unexpected file contents. Check SHA-256 and line endings.")
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    fields = reader.fieldnames[:-1]
    examples = {}
    counts = [0, 0]
    for row in reader:
        label = int(row[reader.fieldnames[-1]] in ("Positive", "1"))
        counts[label] += 1
        features = {}
        for field in fields:
            key = field.lower().replace(" ", "_")
            value = row[field]
            if key in ("gender", "smoking_history"):
                features[key] = value
            elif source == "uci" and key != "age":
                features[key] = int(value == "Yes")
            else:
                features[key] = float(value)
        examples.setdefault(tuple(features.items()), set()).add(label)
    # Keep one copy of each feature vector. Exclude conflicting labels symmetrically.
    clean = [(dict(x), next(iter(y))) for x, y in examples.items() if len(y) == 1]
    info = dict(source=source, sha256=DIGEST[source], raw_counts_0_1=counts,
                unique_vectors=len(examples), conflicting_vectors=len(examples)-len(clean))
    return [x for x, _ in clean], np.array([y for _, y in clean]), info


def train(path=UCI, source="uci"):
    x, y, report = load(path, source)
    a, test, ya, yt = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    fit, val, yf, yv = train_test_split(a, ya, test_size=.25, stratify=ya, random_state=42)
    report["split_counts_0_1"] = {k: np.bincount(z).tolist() for k, z in
                                  zip(("train", "validation", "test"), (yf, yv, yt))}
    candidates = [
        {"model": [LogisticRegression(max_iter=500)], "model__C": [.1, 1.]},
        {"model": [MLPClassifier(random_state=42, early_stopping=True, max_iter=300)],
         "model__hidden_layer_sizes": [(16,), (32,)]}]
    pipeline = Pipeline([("encode", DictVectorizer(sparse=False)), ("scale", StandardScaler()),
                         ("model", LogisticRegression())])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid = GridSearchCV(pipeline, candidates, scoring="f1", cv=cv, error_score="raise")
    grid.fit(fit, yf)
    scores = grid.predict_proba(val)[:, 1]
    threshold = max([i/100 for i in range(5, 96)],
                    key=lambda t: (f1_score(yv, scores >= t), -abs(t-.5)))
    probs = grid.predict_proba(test)[:, 1]
    pred = probs >= threshold
    report.update(model=str(grid.best_estimator_["model"]), threshold=threshold,
                  cv_f1=[round(float(v), 5) for v in grid.cv_results_["mean_test_score"]],
                  confusion_matrix=confusion_matrix(yt, pred).tolist(),
                  precision=float(precision_score(yt, pred)), recall=float(recall_score(yt, pred)),
                  f1=float(f1_score(yt, pred)), roc_auc=float(roc_auc_score(yt, probs)),
                  majority_f1=float(f1_score(yt, np.full_like(yt, np.bincount(yf).argmax()))))
    if source == "original":
        model = grid.best_estimator_
        net = model["model"]
        if not isinstance(net, MLPClassifier):
            raise ValueError("Selected architecture changed. Review the inference adapter.")
        curve = {}
        for i in range(5, 96):
            mask = scores >= i / 100
            tp = int(yv[mask].sum())
            curve[i] = [tp, int(mask.sum()) - tp, int(yv.sum()) - tp]
        (HERE / "validation.json").write_text(json.dumps(curve, indent=2) + "\n")
        payload = dict(features=model["encode"].get_feature_names_out().tolist(),
                       mean=model["scale"].mean_.tolist(), scale=model["scale"].scale_.tolist(),
                       weights=[v.tolist() for v in net.coefs_],
                       biases=[v.tolist() for v in net.intercepts_], threshold=threshold)
        from inference import infer
        np.testing.assert_allclose(infer(payload, test), probs, atol=1e-10, rtol=0)
        report["verified_inference_rows"] = len(test)
        (HERE / "model.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    return grid.best_estimator_, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, help="Local authorized original CSV")
    args = parser.parse_args()
    source = "original" if args.original else "uci"
    _, report = train(args.original or UCI, source)
    output = json.dumps(report, indent=2)
    (HERE / (source + "-results.json")).write_text(output + "\n", encoding="utf8")
    print(output)
