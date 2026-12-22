"""Fit the final pipeline, select the operating threshold on out-of-fold
training predictions, save the fitted Pipeline with joblib and write
reference predictions for reload verification.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .data import (
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    LEAKAGE_REASONS,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    TARGET,
    load_data,
    split_indices,
)
from .evaluate import (
    METADATA_PATH,
    MODELS_DIR,
    PIPELINE_PATH,
    REFERENCE_PREDICTIONS_PATH,
    REPORTS_DIR,
    compute_metrics,
    select_cost_optimal_threshold,
    threshold_sweep,
)
from .pipeline import build_pipeline, build_rf, transformed_feature_names

# Cost assumption (relative units, NOT a measured fact).
FN_COST = 10.0  # assumed cost of one missed failure (false negative)
FP_COST = 1.0  # assumed cost of one false alarm (false positive)
RANDOM_STATE = 42
TEST_SIZE = 0.2
OOF_SPLITS = 5


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = load_data()
    train_idx, test_idx = split_indices(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()
    X_train = df_train[FEATURE_COLUMNS]
    y_train = df_train[TARGET]
    X_test = df_test[FEATURE_COLUMNS]
    y_test = df_test[TARGET]

    # Out-of-fold probabilities on the training split only: used for threshold
    # selection so the test split is not used to tune the operating point.
    cv = StratifiedKFold(n_splits=OOF_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_pipeline = build_pipeline(build_rf(balanced=False))
    oof_prob = cross_val_predict(
        oof_pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    sweep = threshold_sweep(
        y_train,
        oof_prob,
        fn_cost=FN_COST,
        fp_cost=FP_COST,
    )
    threshold, chosen_row = select_cost_optimal_threshold(sweep)
    oof_metrics = compute_metrics(y_train, oof_prob, threshold=threshold)

    # Fit the exact final Pipeline (preprocessing + model) and serialize it.
    final_pipeline = build_pipeline(build_rf(balanced=False))
    final_pipeline.fit(X_train, y_train)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, PIPELINE_PATH, compress=3)

    test_prob = final_pipeline.predict_proba(X_test)[:, 1]
    test_pred_tuned = (test_prob >= threshold).astype(int)
    test_pred_default = (test_prob >= 0.5).astype(int)
    test_metrics_tuned = compute_metrics(y_test, test_prob, threshold=threshold)
    test_metrics_default = compute_metrics(y_test, test_prob, threshold=0.5)

    reference = pd.DataFrame(
        {
            "row_index": df_test.index.to_numpy(),
            "y_true": y_test.to_numpy(),
            "y_prob": test_prob,
            "pred_at_selected_threshold": test_pred_tuned,
            "pred_at_0_5": test_pred_default,
        }
    )
    reference.to_csv(REFERENCE_PREDICTIONS_PATH, index=False)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(REPORTS_DIR / "threshold_sweep_oof.csv", index=False)

    metadata = {
        "dataset": "AI4I 2020 Predictive Maintenance Dataset (UCI id=601, synthetic)",
        "raw_data_path": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
        "raw_data_md5": md5sum(RAW_DATA_PATH),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "train_positives": int(y_train.sum()),
        "test_positives": int(y_test.sum()),
        "feature_columns": FEATURE_COLUMNS,
        "excluded_columns": LEAKAGE_COLUMNS + [TARGET],
        "leakage_reasons": LEAKAGE_REASONS,
        "final_model": "RandomForestClassifier (unweighted)",
        "model_params": build_rf(balanced=False).get_params(),
        "transformed_feature_names": transformed_feature_names(final_pipeline),
        "threshold": threshold,
        "threshold_selection": {
            "method": "minimize expected cost on 5-fold out-of-fold train predictions",
            "fn_cost": FN_COST,
            "fp_cost": FP_COST,
            "cost_ratio_fn_to_fp": FN_COST / FP_COST,
            "cost_assumption_note": (
                "ASSUMPTION (not measured): a missed failure costs 10x a false alarm."
            ),
            "chosen_threshold_sweep_row": {
                k: float(v) for k, v in chosen_row.items()
            },
        },
        "oof_pr_auc": float(oof_metrics["pr_auc"]),
        "test_metrics_default_0.5": test_metrics_default,
        "test_metrics_selected_threshold": test_metrics_tuned,
    }
    with open(METADATA_PATH, "w") as fh:
        json.dump(metadata, fh, indent=2, default=str)

    print(f"Saved fitted pipeline: {PIPELINE_PATH}")
    print(f"Saved metadata:        {METADATA_PATH}")
    print(f"Saved reference preds: {REFERENCE_PREDICTIONS_PATH}")
    print(f"OOF PR-AUC:            {metadata['oof_pr_auc']:.4f}")
    print(
        f"Selected threshold:    {threshold:.3f} "
        f"(ASSUMED FN:FP cost ratio {FN_COST:g}:{FP_COST:g})"
    )
    print("Test metrics at selected threshold:", test_metrics_tuned)
    print("Test metrics at default 0.5:      ", test_metrics_default)


if __name__ == "__main__":
    main()
