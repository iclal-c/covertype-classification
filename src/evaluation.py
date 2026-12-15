"""Shared helpers to save and load test predictions in ONE format.

Every model (Perceptron, CatBoost, TabNet) x every training variant
(original, smotenc, ctgan) writes one CSV:

    results/preds/{model}_{variant}_test.csv
    columns: row_id, y_true, y_pred, score_0 ... score_6, score_type

score_type = "proba"    -> predict_proba output (rows sum to 1)
score_type = "decision" -> decision_function output (e.g. Perceptron)
"""
import numpy as np
import pandas as pd

from src.config import MODELS, N_CLASSES, PATHS, VARIANTS


def save_predictions(model, variant, row_id, y_true, y_pred, scores, score_type):
    """Check the inputs and write the prediction CSV. Returns the file path."""
    assert model in MODELS, f"model must be one of {MODELS}"
    assert variant in VARIANTS, f"variant must be one of {VARIANTS}"
    assert score_type in ("proba", "decision"), "score_type: 'proba' or 'decision'"
    scores = np.asarray(scores, dtype=float)
    n = len(row_id)
    assert scores.shape == (n, N_CLASSES), f"scores must be ({n}, {N_CLASSES}), got {scores.shape}"
    assert len(y_true) == n and len(y_pred) == n, "row_id, y_true, y_pred must have same length"
    assert set(np.unique(y_true)) <= set(range(N_CLASSES)), "labels must be 0-6"
    if score_type == "proba":
        assert np.allclose(scores.sum(axis=1), 1, atol=1e-4), "proba rows must sum to 1"

    df = pd.DataFrame({"row_id": row_id, "y_true": y_true, "y_pred": y_pred})
    for k in range(N_CLASSES):
        df[f"score_{k}"] = scores[:, k]
    df["score_type"] = score_type

    PATHS["preds"].mkdir(parents=True, exist_ok=True)
    path = PATHS["preds"] / f"{model}_{variant}_test.csv"
    df.to_csv(path, index=False)
    return path


def load_predictions(model, variant):
    """Read one prediction CSV written by save_predictions."""
    return pd.read_csv(PATHS["preds"] / f"{model}_{variant}_test.csv")
