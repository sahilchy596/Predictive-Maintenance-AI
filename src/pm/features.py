"""Data loading and feature engineering shared by training, API and dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
TARGET = "Machine failure"

# CSV column -> code-friendly name. Failure-mode flags (TWF, HDF, ...) are
# deliberately excluded: they are only known after a failure (target leakage).
COLUMNS = {
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
RAW_FEATURES = list(COLUMNS.values())


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df.rename(columns=COLUMNS)[RAW_FEATURES], df[TARGET]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add physics-based features and encode product quality (L < M < H)."""
    X = X[RAW_FEATURES].copy()
    X["type"] = X["type"].map({"L": 0, "M": 1, "H": 2})
    X["temp_diff_k"] = X["process_temp_k"] - X["air_temp_k"]
    X["power_w"] = X["torque_nm"] * X["speed_rpm"] * 2 * np.pi / 60
    X["strain"] = X["tool_wear_min"] * X["torque_nm"]
    return X
