"""Offline evaluation only. This script never updates the served model."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inference import infer
from train import load, HERE


def metrics(y, scores):
    return {name: round(float(fn(y, scores)), 5) for name, fn in (
        ("brier", brier_score_loss), ("average_precision", average_precision_score),
        ("roc_auc", roc_auc_score))}


def evaluate(path):
    x, y, info = load(path, "original")
    a, test, ya, yt = train_test_split(x, y, test_size=.2, stratify=y, random_state=42)
    fit, _, yf, _ = train_test_split(a, ya, test_size=.25, stratify=ya, random_state=42)
    model = json.loads((HERE / "model.json").read_text())
    scores = infer(model, test)
    report = dict(sha256=info["sha256"], test_rows=len(yt),
                  constant=metrics(yt, np.full(len(yt), yf.mean())),
                  exported_network=metrics(yt, scores))
    for key, omit in [("logistic", set()), ("logistic_without_labs", {"hba1c_level", "blood_glucose_level"})]:
        assert omit <= fit[0].keys()

        def project(rows):
            return [{k: v for k, v in row.items() if k not in omit} for row in rows]

        pipeline = make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
                                 LogisticRegression(max_iter=1000, C=1.0))
        pipeline.fit(project(fit), yf)
        report[key] = metrics(yt, pipeline.predict_proba(project(test))[:, 1])

    bins = []
    for i in range(10):
        mask = np.minimum((scores * 10).astype(int), 9) == i
        if mask.any():
            bins.append(dict(lower=i / 10, n=int(mask.sum()),
                             predicted=round(float(scores[mask].mean()), 5),
                             observed=round(float(yt[mask].mean()), 5)))
    assert sum(b["n"] for b in bins) == len(yt)
    report["network_bins"] = bins
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
