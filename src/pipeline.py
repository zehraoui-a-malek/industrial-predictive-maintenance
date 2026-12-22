"""Preprocessing and model pipeline builders.

``build_pipeline(model)`` returns a single sklearn Pipeline combining one
ColumnTransformer (numeric scaling + categorical encoding) with the estimator.
The fitted Pipeline is the exact object serialized to models/pipeline.joblib.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, get_feature_columns

RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    """Single ColumnTransformer for the leakage-safe raw input columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model) -> Pipeline:
    """Wrap the single ColumnTransformer and a model in one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def build_rf(*, balanced: bool = False) -> RandomForestClassifier:
    """Final-family Random Forest configuration."""
    return RandomForestClassifier(
        n_estimators=500,
        max_features=0.5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced" if balanced else None,
    )


def build_xgb(*, scale_pos_weight: float = 1.0) -> XGBClassifier:
    """Gradient boosting comparison configuration (XGBoost only)."""
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
    )


def get_candidate_models(y_train: pd.Series) -> dict[str, object]:
    """Unweighted vs. balanced/weighted candidates on the identical train split."""
    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    neg_pos_ratio = negatives / positives
    return {
        "Random Forest (unweighted)": build_rf(balanced=False),
        "Random Forest (class_weight=balanced)": build_rf(balanced=True),
        "XGBoost (unweighted)": build_xgb(scale_pos_weight=1.0),
        "XGBoost (scale_pos_weight=neg/pos)": build_xgb(scale_pos_weight=neg_pos_ratio),
    }


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Feature names produced by the fitted ColumnTransformer."""
    return list(pipeline.named_steps["preprocessor"].get_feature_names_out())
