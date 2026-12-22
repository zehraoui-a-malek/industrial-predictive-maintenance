"""Tests for leakage-safe features, data integrity and the stratified split."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    EXPECTED_COLUMNS,
    FAILURE_MODE_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET,
    get_feature_columns,
    load_data,
    split_data,
    split_indices,
)


def test_expected_schema_and_actual_columns():
    df = load_data()
    assert len(df) == 10_000
    assert list(df.columns) == EXPECTED_COLUMNS
    assert df[TARGET].isin([0, 1]).all()


def test_no_null_labels_or_failure_modes():
    df = load_data()
    assert not bool(df[TARGET].isna().any())
    assert not bool(df[FAILURE_MODE_COLUMNS].isna().any().any())
    assert not bool(df[list(FEATURE_COLUMNS)].isna().any().any())


def test_leakage_columns_never_enter_feature_set():
    df = load_data()
    features = get_feature_columns(df)
    for col in ID_COLUMNS + FAILURE_MODE_COLUMNS + [TARGET]:
        assert col not in features, f"Leaky column {col!r} entered feature set"
    assert not set(features).intersection(LEAKAGE_COLUMNS)
    assert TARGET not in features
    assert features == FEATURE_COLUMNS
    assert len(features) == 6


def test_leakage_column_list_is_complete():
    df = load_data()
    features = get_feature_columns(df)
    assert set(features).union(set(LEAKAGE_COLUMNS), {TARGET}) == set(df.columns)
    assert "Type" in features
    assert "Product ID" not in features
    assert "UDI" not in features


def test_get_feature_columns_validates_missing_columns():
    df = load_data().drop(columns=["Torque [Nm]"])
    try:
        get_feature_columns(df)
    except ValueError as exc:
        assert "Torque [Nm]" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing feature column")


def test_stratified_split_is_disjoint_and_preserves_positive_rate():
    df = load_data()
    train_idx, test_idx = split_indices(df)
    assert len(train_idx) == 8_000
    assert len(test_idx) == 2_000
    assert len(set(train_idx).intersection(set(test_idx))) == 0
    assert len(set(train_idx).union(set(test_idx))) == len(df)

    train_rate = df.iloc[train_idx][TARGET].mean()
    test_rate = df.iloc[test_idx][TARGET].mean()
    overall_rate = df[TARGET].mean()
    assert abs(train_rate - overall_rate) < 0.002
    assert abs(test_rate - overall_rate) < 0.002
    assert df.iloc[train_idx][TARGET].sum() == 271
    assert df.iloc[test_idx][TARGET].sum() == 68

    X_train, X_test, y_train, y_test = split_data(df)
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert list(X_test.columns) == FEATURE_COLUMNS
    assert len(X_train) + len(X_test) == len(df)
    assert y_train.sum() == 271
    assert y_test.sum() == 68
    assert np.isfinite(X_train.select_dtypes("number").to_numpy()).all()
    assert np.isfinite(X_test.select_dtypes("number").to_numpy()).all()
