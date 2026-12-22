"""Data loading, leakage-safe feature definition and split helpers.

Dataset: AI4I 2020 Predictive Maintenance Dataset (UCI, id=601).
The raw CSV is expected at ``data/raw/ai4i2020.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"

TARGET = "Machine failure"

# Columns that are deliberately NOT model inputs.
ID_COLUMNS = ["UDI", "Product ID"]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
LEAKAGE_COLUMNS = ID_COLUMNS + FAILURE_MODE_COLUMNS

LEAKAGE_REASONS = {
    "UDI": "Row identifier (1..10000); carries row order/identity, not a physical sensor reading.",
    "Product ID": "Product identifier composed of the Type letter plus a serial number; identifier leakage/redundant with Type.",
    "TWF": "Failure-mode label; only non-zero after/at the tool-wear failure event; directly defines the target.",
    "HDF": "Failure-mode label; only non-zero after/at the heat-dissipation failure event; directly defines the target.",
    "PWF": "Failure-mode label; only non-zero after/at the power failure event; directly defines the target.",
    "OSF": "Failure-mode label; only non-zero after/at the overstrain failure event; directly defines the target.",
    "RNF": "Failure-mode label for random failures; event outcome, not an available sensor reading.",
}

# Six leakage-safe raw sensor/process inputs.
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURES = ["Type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    TARGET,
    *FAILURE_MODE_COLUMNS,
]


def load_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw AI4I 2020 CSV and validate its basic schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Download the AI4I 2020 dataset from UCI (id=601) into data/raw/."
        )
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected dataset schema; missing columns: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains null labels")
    return df


def get_feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    """Return the leakage-safe model feature columns in a fixed order.

    Identifiers, failure-mode labels and the target are explicitly excluded.
    """
    features = list(FEATURE_COLUMNS)
    forbidden = set(LEAKAGE_COLUMNS) | {TARGET}
    overlap = forbidden.intersection(features)
    if overlap:
        raise AssertionError(f"Leaky columns found in feature set: {sorted(overlap)}")
    if df is not None:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns missing from dataframe: {missing}")
    return features


def split_indices(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    target: str = TARGET,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stratified train/test positional indices into ``df``."""
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target],
    )
    return train_idx, test_idx


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into stratified train/test feature frames and labels."""
    features = get_feature_columns(df)
    train_idx, test_idx = split_indices(df, test_size=test_size, random_state=random_state)
    X_train = df.iloc[train_idx][features].copy()
    X_test = df.iloc[test_idx][features].copy()
    y_train = df.iloc[train_idx][TARGET].copy()
    y_test = df.iloc[test_idx][TARGET].copy()
    return X_train, X_test, y_train, y_test
