"""Inference for the exported one-hidden-layer ReLU network."""
import numpy as np
from scipy.special import expit


def infer(model, rows):
    keys = model["features"]
    vectors = []
    for row in rows:
        encoded = {}
        for name, value in row.items():
            if isinstance(value, str):
                encoded[name + "=" + value] = 1
            else:
                encoded[name] = value
        if encoded.keys() - set(keys):
            raise ValueError("Unknown input feature")
        vectors.append([encoded.get(k, 0) for k in keys])
    x = (np.asarray(vectors) - model["mean"]) / model["scale"]
    w1, w2 = model["weights"]
    b1, b2 = model["biases"]
    hidden = np.maximum(0, x @ w1 + b1)
    return expit(hidden @ w2 + b2).ravel()
