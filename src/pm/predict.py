"""Load the trained model and score machine readings."""
from functools import lru_cache

import joblib
import pandas as pd

from pm.features import MODEL_PATH, RAW_FEATURES


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No model found. Run: python -m pm.train")
    return joblib.load(MODEL_PATH)


def predict(readings: pd.DataFrame) -> pd.DataFrame:
    missing = set(RAW_FEATURES) - set(readings.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not readings["type"].isin(["L", "M", "H"]).all():
        raise ValueError("type must be L, M or H")
    bundle = load_model()
    proba = bundle["model"].predict_proba(readings[RAW_FEATURES])[:, 1]
    return pd.DataFrame({"failure_probability": proba,
                         "alert": proba >= bundle["threshold"]}, index=readings.index)
