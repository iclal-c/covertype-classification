"""Shared project settings. Import from here instead of re-typing values.

Usage in a notebook (notebooks/ folder):
    import sys; sys.path.append("..")
    from src.config import RANDOM_STATE, PATHS, CLASS_NAMES
"""
from pathlib import Path

# Project root = folder that contains src/
ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42

PATHS = {
    "raw": ROOT / "data" / "raw",
    "splits": ROOT / "data" / "splits",
    "missing": ROOT / "data" / "missing",
    "processed": ROOT / "data" / "processed",
    "synthetic": ROOT / "data" / "synthetic",
    "preds": ROOT / "results" / "preds",
    "importance": ROOT / "results" / "importance",
    "tabnet": ROOT / "results" / "tabnet",
    "metrics": ROOT / "results" / "metrics",
    "figures": ROOT / "figures",
    "models": ROOT / "models",
}

TARGET = "label"          # 0-6 (original Cover_Type 1-7 minus 1)
ID_COL = "row_id"         # row index in the original 581,012-row file

# Shared data files (Student 1). Keys inside each .npz are listed in src/data_io.py
FILES = {
    "split_full": PATHS["splits"] / "covtype_split_indices.npz",        # 581,012 rows, 70/15/15
    "split_50k": PATHS["splits"] / "covtype_working_50k_indices.npz",   # 35,000 / 7,500 / 7,500
    "missing_50k": PATHS["missing"] / "covtype_missing_50k.npz",        # NaN-injected, not imputed
    "processed_50k": PATHS["processed"] / "covtype_processed_50k.npz",  # imputed (+ scaled)
    "smotenc_50k": PATHS["synthetic"] / "covtype_smotenc_50k.npz",      # real train + SMOTENC rows
    "ctgan_50k": PATHS["synthetic"] / "covtype_ctgan_50k.npz",          # real train + CTGAN rows
}

CLASS_NAMES = [
    "Spruce/Fir",          # 0
    "Lodgepole Pine",      # 1
    "Ponderosa Pine",      # 2
    "Cottonwood/Willow",   # 3
    "Aspen",               # 4
    "Douglas-fir",         # 5
    "Krummholz",           # 6
]
N_CLASSES = len(CLASS_NAMES)

NUMERIC_FEATURES = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
WILDERNESS_FEATURES = [f"Wilderness_Area_{i}" for i in range(4)]
SOIL_FEATURES = [f"Soil_Type_{i}" for i in range(40)]
FEATURES = NUMERIC_FEATURES + WILDERNESS_FEATURES + SOIL_FEATURES   # 54 columns, fixed order

MODELS = ["perceptron", "catboost", "tabnet"]
VARIANTS = ["original", "smotenc", "ctgan"]
