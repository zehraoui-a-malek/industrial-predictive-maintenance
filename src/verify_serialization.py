"""Reload models/pipeline.joblib and confirm predictions match the
reference predictions saved when the pipeline was trained.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .data import FEATURE_COLUMNS, TARGET, load_data, split_indices
from .evaluate import METADATA_PATH, PIPELINE_PATH, REFERENCE_PREDICTIONS_PATH


def main() -> None:
    pipeline = joblib.load(PIPELINE_PATH)
    with open(METADATA_PATH) as fh:
        metadata = json.load(fh)
    threshold = float(metadata["threshold"])

    df = load_data()
    _, test_idx = split_indices(
        df, test_size=metadata["test_size"], random_state=metadata["random_state"]
    )
    df_test = df.iloc[test_idx]
    X_test = df_test[FEATURE_COLUMNS]

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Reloaded object is not an sklearn Pipeline")
    steps = [name for name, _ in pipeline.steps]
    if steps != ["preprocessor", "model"]:
        raise AssertionError(f"Unexpected pipeline steps: {steps}")

    prob = pipeline.predict_proba(X_test)[:, 1]
    pred_tuned = (prob >= threshold).astype(int)
    pred_default = pipeline.predict(X_test).astype(int)

    reference = pd.read_csv(REFERENCE_PREDICTIONS_PATH)
    if not np.array_equal(reference["row_index"].to_numpy(), test_idx):
        raise AssertionError("Reference rows do not match the deterministic test split")
    if not np.array_equal(reference["y_true"].to_numpy(), df_test[TARGET].to_numpy()):
        raise AssertionError("Reference labels do not match the test split")

    max_prob_diff = float(
        np.max(np.abs(reference["y_prob"].to_numpy() - prob))
    )
    probs_match = np.allclose(reference["y_prob"], prob, rtol=0, atol=1e-12)
    tuned_match = np.array_equal(
        reference["pred_at_selected_threshold"].to_numpy(), pred_tuned
    )
    default_match = np.array_equal(reference["pred_at_0_5"].to_numpy(), pred_default)

    print(f"Reloaded pipeline steps: {steps}")
    print(f"Test rows compared: {len(prob)}")
    print(f"Max absolute probability difference: {max_prob_diff:.3e}")
    print(f"Probabilities match: {probs_match}")
    print(f"Predictions at threshold {threshold:.3f} match: {tuned_match}")
    print(f"Default 0.5 predictions match: {default_match}")

    if not (probs_match and tuned_match and default_match):
        raise AssertionError("Reloaded pipeline predictions do not match reference")
    print("Serialization check PASSED.")


if __name__ == "__main__":
    main()
