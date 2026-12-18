"""Load the shared 50k data files the same way everywhere.

Usage in a notebook (notebooks/ folder):
    import sys; sys.path.append("..")
    from src.data_io import load_processed
    d = load_processed(scaled=True)
    X_train, y_train = d["X_train"], d["y_train"]
"""
import warnings

import numpy as np

from src.config import FEATURES, FILES

PARTS = ("train", "val", "test")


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


def load_missing():
    """NaN-injected (not imputed) 50k data, for the missingness plots."""
    z = np.load(FILES["missing_50k"], allow_pickle=False)
    out = {"feature_names": _feature_names(z)}
    for p in PARTS:
        out[f"X_{p}"] = z[f"X_{p}_missing"]
    return out
