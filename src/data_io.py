"""Load the shared 50k data files the same way everywhere.

Usage in a notebook (notebooks/ folder):
    import sys; sys.path.append("..")
    from src.data_io import load_processed, load_synthetic
    d = load_processed(scaled=True)
    X_train, y_train = d["X_train"], d["y_train"]
    s = load_synthetic("smotenc", scaled=True)   # augmented train; val/test from d
"""
import warnings

import numpy as np

from src.config import FEATURES, FILES, NUMERIC_FEATURES

PARTS = ("train", "val", "test")
N_NUMERIC = len(NUMERIC_FEATURES)   # first 10 columns are numeric


def _feature_names(z):
    """Read feature_names without pickle; fall back to config.FEATURES."""
    try:
        names = [str(n) for n in z["feature_names"]]
    except (KeyError, ValueError):
        warnings.warn("feature_names missing or saved as object array; using config.FEATURES")
        return list(FEATURES)
    assert names == FEATURES, "feature order differs from src/config.py FEATURES"
    return names


def load_split(which="50k"):
    """Row numbers (in the original 581,012-row file) of each partition.

    which: "50k" (working split, default) or "full".
    Returns {"train": array, "val": array, "test": array}.
    """
    z = np.load(FILES[f"split_{which}"], allow_pickle=False)
    return {p: z[f"{p}_idx"] for p in PARTS}


def load_processed(scaled=True):
    """Imputed 50k data.

    scaled=True  -> StandardScaler on the 10 numeric columns (Perceptron, TabNet)
    scaled=False -> original units (CatBoost, synthetic data, plots)
    Returns dict with X_train, X_val, X_test, y_train, y_val, y_test,
    train_idx, val_idx, test_idx, feature_names.
    """
    z = np.load(FILES["processed_50k"], allow_pickle=False)
    kind = "scaled" if scaled else "unscaled"
    out = {"feature_names": _feature_names(z)}
    for p in PARTS:
        out[f"X_{p}"] = z[f"X_{p}_{kind}"]
        out[f"y_{p}"] = z[f"y_{p}"]
        out[f"{p}_idx"] = z[f"{p}_idx"]
        assert out[f"X_{p}"].shape[1] == len(FEATURES), "expected 54 feature columns"
        assert not np.isnan(out[f"X_{p}"]).any(), f"NaN found in X_{p}"
    return out


def _train_scaler():
    """StandardScaler fitted on the real (imputed, unscaled) train numeric columns.

    This is the same scaler Student 1 used for covtype_processed_50k.npz,
    so synthetic rows are scaled exactly like the real data.
    """
    from sklearn.preprocessing import StandardScaler

    z = np.load(FILES["processed_50k"], allow_pickle=False)
    return StandardScaler().fit(z["X_train_unscaled"][:, :N_NUMERIC])


def load_synthetic(method, scaled=True, synthetic_only=False):
    """Augmented train set: 35,000 real rows first, then synthetic rows.

    method: "smotenc" or "ctgan"
    scaled=True  -> numeric columns scaled with the real-train scaler (Perceptron, TabNet)
    scaled=False -> original units (CatBoost, plots, KS)
    synthetic_only=True -> only the generated rows (TSTR, real-vs-synthetic plots)
    Returns dict with X_train, y_train, is_synthetic, feature_names.
    Validation and test sets are NOT here: always use load_processed() for them.
    """
    assert method in ("smotenc", "ctgan"), "method: 'smotenc' or 'ctgan'"
    z = np.load(FILES[f"{method}_50k"], allow_pickle=False)
    X = z["X_train_unscaled"].astype(np.float32).copy()
    y = z["y_train"].astype(np.int64)
    is_syn = z["is_synthetic"].astype(bool)
    assert X.shape[1] == len(FEATURES), "expected 54 feature columns"
    if scaled:
        X[:, :N_NUMERIC] = _train_scaler().transform(X[:, :N_NUMERIC])
    if synthetic_only:
        X, y, is_syn = X[is_syn], y[is_syn], is_syn[is_syn]
    return {"X_train": X, "y_train": y, "is_synthetic": is_syn,
            "feature_names": _feature_names(z)}


def load_missing():
    """NaN-injected (not imputed) 50k data, for the missingness plots."""
    z = np.load(FILES["missing_50k"], allow_pickle=False)
    out = {"feature_names": _feature_names(z)}
    for p in PARTS:
        out[f"X_{p}"] = z[f"X_{p}_missing"]
    return out
