"""Tests for the single ColumnTransformer + model Pipeline contract."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import LEAKAGE_COLUMNS, TARGET, load_data, split_data  # noqa: E402
from src.pipeline import build_pipeline, build_rf  # noqa: E402


def test_build_pipeline_wraps_single_column_transformer():
    pipe = build_pipeline(build_rf(balanced=False))
    assert isinstance(pipe, Pipeline)
    assert [name for name, _ in pipe.steps] == ["preprocessor", "model"]
    pre = pipe.named_steps["preprocessor"]
    assert isinstance(pre, ColumnTransformer)
    used = {col for _, _, cols in pre.transformers for col in cols}
    assert not used.intersection(LEAKAGE_COLUMNS)
    assert TARGET not in used
    assert len(pre.transformers) == 2


def test_pipeline_fit_predict_proba_shape():
    df = load_data()
    X_train, X_test, y_train, _ = split_data(df)
    pipe = build_pipeline(build_rf(balanced=False))
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)
    assert prob.shape == (len(X_test), 2)
    assert np.all((prob >= 0) & (prob <= 1))
    assert not np.isnan(prob).any()
    assert set(pipe.named_steps["preprocessor"].get_feature_names_out()) >= {
        "Type_H",
        "Type_L",
        "Type_M",
        "Torque [Nm]",
        "Tool wear [min]",
    }
