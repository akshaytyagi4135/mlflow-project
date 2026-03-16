"""Dataset loading and train/test split helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load the local CSV dataset and return a DataFrame."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def split_dataset(
    dataframe: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split the dataset into train/test features and targets."""
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    features = dataframe.drop(columns=[target_column])
    target = dataframe[target_column]

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
