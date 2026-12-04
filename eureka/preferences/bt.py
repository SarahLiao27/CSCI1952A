"""Linear BT on fixed trajectory summaries, independent of candidate identities."""
import json
import numpy as np

from .tasks import schema_for_task


def fit(store, task):
    rows = store.training_rows(task)
    if not rows:
        return None
    a = np.asarray([json.loads(row["fa"]) for row in rows], dtype=float)
    b = np.asarray([json.loads(row["fb"]) for row in rows], dtype=float)
    features = np.concatenate([a, b])
    mean, scale = features.mean(0), features.std(0)
    scale = np.maximum(scale, 0.01)
    x = (a - b) / scale
    y = np.asarray([{"a": 1.0, "b": 0.0, "tie": 0.5}[row["choice"]] for row in rows])
    weights = np.zeros(x.shape[1])
    # Convex, L2-regularized logistic fit. Step bounded by the Hessian norm.
    regularization = 0.1
    rate = 1.0 / (0.25 * np.linalg.norm(x, ord=2) ** 2 / len(x) + regularization)
    for _ in range(1500):
        probability = 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -40, 40)))
        gradient = x.T @ (probability - y) / len(x) + regularization * weights
        weights -= rate * gradient
        if np.linalg.norm(gradient) < 1e-7:
            break
    payload = {"schema": schema_for_task(task), "mean": mean.tolist(),
               "scale": scale.tolist(), "weights": weights.tolist(), "labels": len(rows)}
    with store.connect() as db:
        cursor = db.execute("INSERT INTO models(task,payload) VALUES (?,?)",
                            (task, json.dumps(payload)))
        return cursor.lastrowid


def score(model, features):
    x = (np.asarray(features) - model["mean"]) / model["scale"]
    return float(x @ np.asarray(model["weights"]))
