"""Prediction helpers for saved models."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def load_model(model_path: str | Path):
    """Load a serialized sklearn pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    return joblib.load(path)


def predict_from_dataframe(model_path: str | Path, features: pd.DataFrame):
    """Run batch predictions from a pandas DataFrame."""
    model = load_model(model_path)
    return model.predict(features)
