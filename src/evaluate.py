"""Evaluation helpers: metrics, PR-AUC, confusion matrix, threshold sweep,
per-failure-type breakdown and plotting utilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from .data import (
    FAILURE_MODE_COLUMNS,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET,
    load_data,
    split_indices,
)

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
PIPELINE_PATH = MODELS_DIR / "pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
REFERENCE_PREDICTIONS_PATH = MODELS_DIR / "reference_predictions.csv"


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """Return named confusion-matrix counts with labels [0=no failure, 1=failure]."""
    tn, fp, fn, tp = confusion_matrix(
        np.asarray(y_true), np.asarray(y_pred), labels=[0, 1]
    ).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def compute_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Failure-class metrics: precision, recall, F1, PR-AUC, confusion counts.

    Accuracy is intentionally not the headline metric (and is not computed here).
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)
    counts = confusion_counts(y_true_arr, y_pred)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        **counts,
        "predicted_positives": int(y_pred.sum()),
        "n_samples": int(len(y_true_arr)),
        "n_positives": int(y_true_arr.sum()),
        "prevalence": float(y_true_arr.mean()),
    }


def classification_report(y_true, y_prob, threshold: float = 0.5) -> str:
    """Text classification report for the failure class (and non-failure class)."""
    from sklearn.metrics import classification_report as sk_report

    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return sk_report(
        np.asarray(y_true).astype(int),
        y_pred,
        labels=[0, 1],
        target_names=["no failure (0)", "failure (1)"],
        digits=4,
        zero_division=0,
    )


def threshold_sweep(
    y_true,
    y_prob,
    *,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep thresholds and record precision/recall/F1, FP/FN and expected cost.

    Cost is expressed in relative units:
    ``expected_cost = fn_cost * false_negatives + fp_cost * false_positives``.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.001, 0.9991, 0.001), 3)

    rows = []
    pos = y_true_arr == 1
    neg = ~pos
    for threshold in thresholds:
        pred_pos = y_prob_arr >= threshold
        tp = int((pred_pos & pos).sum())
        fn = int((~pred_pos & pos).sum())
        fp = int((pred_pos & neg).sum())
        tn = int((~pred_pos & neg).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "expected_cost": fn_cost * fn + fp_cost * fp,
            }
        )
    return pd.DataFrame(rows)


def select_cost_optimal_threshold(
    sweep: pd.DataFrame,
) -> tuple[float, pd.Series]:
    """Return the threshold row minimizing expected cost (first minimum)."""
    idx = sweep["expected_cost"].idxmin()
    row = sweep.loc[idx]
    return float(row["threshold"]), row


def _align_test_frame(df_test: pd.DataFrame, y_true) -> pd.DataFrame:
    """Align df_test rows with y_true (index alignment when y_true is a Series)."""
    y_true_arr = np.asarray(y_true).astype(int)
    if len(df_test) != len(y_true_arr):
        raise ValueError("df_test and y_true must have the same number of rows")
    aligned = df_test
    if isinstance(y_true, pd.Series) and not df_test.index.equals(y_true.index):
        aligned = df_test.loc[y_true.index]
    if not np.array_equal(aligned[TARGET].to_numpy().astype(int), y_true_arr):
        raise ValueError("df_test[TARGET] does not match y_true after alignment")
    return aligned


def per_failure_type_breakdown(
    df_test: pd.DataFrame,
    y_true,
    y_prob,
    threshold: float,
) -> pd.DataFrame:
    """Error breakdown by actual failure mode among confirmed failures.

    For each failure mode, rows are restricted to ``Machine failure == 1`` AND
    ``mode == 1`` because in the raw file 18 ``RNF``-flagged rows have
    ``Machine failure == 0``. A failure with multiple active mode flags is
    counted under each active mode, so mode counts may overlap.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)
    aligned = _align_test_frame(df_test, y_true)
    confirmed_failure = aligned[TARGET].to_numpy().astype(int) == 1

    rows = []
    for mode in FAILURE_MODE_COLUMNS:
        mode_flag = aligned[mode].to_numpy() == 1
        mask = confirmed_failure & mode_flag
        n = int(mask.sum())
        tp = int((y_pred[mask] == 1).sum())
        fn = int((y_pred[mask] == 0).sum())
        flagged_no_failure = int((mode_flag & ~confirmed_failure).sum())
        rows.append(
            {
                "failure_mode": mode,
                "n_confirmed_failures_with_mode": n,
                "true_positives": tp,
                "false_negatives": fn,
                "recall": (tp / n) if n else np.nan,
                "mean_predicted_probability": (
                    float(y_prob_arr[mask].mean()) if n else np.nan
                ),
                "flagged_but_labeled_no_failure": flagged_no_failure,
            }
        )
    return pd.DataFrame(rows).set_index("failure_mode")


def failure_signature_breakdown(
    df_test: pd.DataFrame,
    y_true,
    y_prob,
    threshold: float,
) -> pd.DataFrame:
    """Breakdown of actual failures by their exact active failure-mode signature."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)
    aligned = _align_test_frame(df_test, y_true)

    failing = aligned.loc[y_true_arr == 1].copy()
    failing["_pred"] = y_pred[y_true_arr == 1]
    failing["_prob"] = y_prob_arr[y_true_arr == 1]
    failing["failure_signature"] = failing[FAILURE_MODE_COLUMNS].apply(
        lambda row: "+".join(m for m in FAILURE_MODE_COLUMNS if row[m] == 1)
        or "no mode flag",
        axis=1,
    )
    grouped = (
        failing.groupby("failure_signature")
        .agg(
            n_rows=("_pred", "size"),
            true_positives=("_pred", "sum"),
            mean_predicted_probability=("_prob", "mean"),
        )
        .sort_values("n_rows", ascending=False)
    )
    grouped["false_negatives"] = grouped["n_rows"] - grouped["true_positives"]
    grouped["recall"] = grouped["true_positives"] / grouped["n_rows"]
    return grouped[
        [
            "n_rows",
            "true_positives",
            "false_negatives",
            "recall",
            "mean_predicted_probability",
        ]
    ]


def plot_pr_curve(
    y_true,
    y_prob,
    *,
    threshold: float | None = None,
    title: str = "Precision-Recall curve — failure class",
    label: str | None = None,
    save_path: str | Path | None = None,
    ax=None,
):
    """Plot precision vs. recall for the failure class and mark an operating point."""
    import matplotlib.pyplot as plt

    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    precision, recall, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    ap = average_precision_score(y_true_arr, y_prob_arr)
    prevalence = y_true_arr.mean()

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"{label + ' — ' if label else ''}AP = {ap:.3f}",
    )
    ax.axhline(
        prevalence,
        color="grey",
        linestyle="--",
        linewidth=1,
        label=f"Prevalence / majority baseline = {prevalence:.3f}",
    )
    if threshold is not None:
        pred = y_prob_arr >= threshold
        tp = int((pred & (y_true_arr == 1)).sum())
        fp = int((pred & (y_true_arr == 0)).sum())
        fn = int((~pred & (y_true_arr == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        ax.scatter([r], [p], color="crimson", s=70, zorder=5)
        ax.annotate(
            f"threshold={threshold:.3f}\nP={p:.3f}, R={r:.3f}\nFP={fp}, FN={fn}",
            xy=(r, p),
            xytext=(max(r - 0.35, 0.02), max(p - 0.28, 0.08)),
            arrowprops={"arrowstyle": "->", "color": "crimson"},
            fontsize=9,
            color="crimson",
        )
    ax.set_xlabel("Recall (failure class)")
    ax.set_ylabel("Precision (failure class)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    if created:
        fig.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig, ax
    return ax


def plot_confusion_matrix(
    counts: dict[str, int],
    *,
    title: str = "Confusion matrix",
    save_path: str | Path | None = None,
):
    """Heatmap of TN/FP/FN/TP counts with a failure/no-failure axis."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    matrix = np.array(
        [[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted no failure", "Predicted failure"],
        yticklabels=["Actual no failure", "Actual failure"],
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, ax


def plot_threshold_sweep(
    sweep: pd.DataFrame,
    chosen_threshold: float,
    *,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    save_path: str | Path | None = None,
):
    """Plot precision/recall/F1 and expected cost vs. threshold."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(sweep["threshold"], sweep["precision"], label="Precision")
    ax.plot(sweep["threshold"], sweep["recall"], label="Recall")
    ax.plot(sweep["threshold"], sweep["f1"], label="F1")
    ax.axvline(chosen_threshold, color="crimson", linestyle="--", label=f"Chosen t={chosen_threshold:.3f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score (failure class)")
    ax.set_title("Precision / Recall / F1 vs. threshold (OOF train)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(sweep["threshold"], sweep["expected_cost"], color="darkorange")
    ax.axvline(chosen_threshold, color="crimson", linestyle="--", label=f"Chosen t={chosen_threshold:.3f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel(f"Expected cost ({fn_cost:g}*FN + {fp_cost:g}*FP)")
    ax.set_title("Cost vs. threshold (ASSUMED cost ratio)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, axes


def main() -> None:
    """Evaluate the serialized final pipeline on the fixed test split."""
    import joblib

    data = load_data()
    _, test_idx = split_indices(data)
    df_test = data.iloc[test_idx].copy()
    X_test = df_test[FEATURE_COLUMNS]
    y_test = df_test[TARGET]

    pipeline = joblib.load(PIPELINE_PATH)
    with open(METADATA_PATH) as fh:
        metadata = json.load(fh)
    threshold = float(metadata["threshold"])

    prob = pipeline.predict_proba(X_test)[:, 1]
    metrics_default = compute_metrics(y_test, prob, threshold=0.5)
    metrics_tuned = compute_metrics(y_test, prob, threshold=threshold)

    print(f"Final pipeline: {PIPELINE_PATH}")
    print(f"Tuned threshold: {threshold:.3f}")
    print("\n--- Test metrics at default threshold 0.5 ---")
    print(json.dumps(metrics_default, indent=2))
    print("\n--- Test metrics at tuned threshold ---")
    print(json.dumps(metrics_tuned, indent=2))
    print("\nClassification report (tuned threshold):")
    print(classification_report(y_test, prob, threshold=threshold))

    breakdown = per_failure_type_breakdown(df_test, y_test, prob, threshold)
    print("\nPer-failure-type breakdown (tuned threshold):")
    print(breakdown.to_string())
    print("\nFailure signature breakdown (tuned threshold):")
    signatures = failure_signature_breakdown(df_test, y_test, prob, threshold)
    print(signatures.to_string())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    breakdown.to_csv(REPORTS_DIR / "per_failure_type_breakdown.csv")
    signatures.to_csv(REPORTS_DIR / "failure_signature_breakdown.csv")
    with open(REPORTS_DIR / "evaluation_summary.json", "w") as fh:
        json.dump(
            {
                "threshold": threshold,
                "test_metrics_default_0.5": metrics_default,
                "test_metrics_tuned": metrics_tuned,
            },
            fh,
            indent=2,
        )


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
