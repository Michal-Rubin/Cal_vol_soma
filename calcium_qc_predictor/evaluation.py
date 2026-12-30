from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 3 or np.nanstd(x[ok]) <= 0 or np.nanstd(y[ok]) <= 0:
        return np.nan
    if method == "spearman":
        return float(stats.spearmanr(x[ok], y[ok]).correlation)
    return float(stats.pearsonr(x[ok], y[ok]).statistic)


def _metrics_for_group(df: pd.DataFrame) -> dict[str, float]:
    q = df["true_Q"].to_numpy(float)
    pred = df["predicted_Q"].to_numpy(float)
    base = df["outer_train_mean_Q"].to_numpy(float)
    denom = float(np.nansum((q - base) ** 2))
    return {
        "n": int(len(df)),
        "mae_Q": float(np.nanmean(np.abs(q - pred))),
        "rmse_Q": float(np.sqrt(np.nanmean((q - pred) ** 2))),
        "spearman_Q": _safe_corr(q, pred, "spearman"),
        "pearson_Q": _safe_corr(q, pred, "pearson"),
        "R2_CV": float(1.0 - np.nansum((q - pred) ** 2) / denom) if denom > 0 else np.nan,
    }


def evaluate_outer_predictions(prediction_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, group in prediction_table.groupby("model_name"):
        row = {"model_name": model_name, "scope": "pooled"}
        row.update(_metrics_for_group(group))
        rows.append(row)
        for fold, fold_group in group.groupby("outer_fold"):
            row = {"model_name": model_name, "scope": f"fold_{fold}", "outer_fold": int(fold)}
            row.update(_metrics_for_group(fold_group))
            rows.append(row)
    return pd.DataFrame(rows)


def grouped_bootstrap_metric_ci(
    prediction_table: pd.DataFrame,
    metric: str = "mae_Q",
    config: Config | None = None,
) -> pd.DataFrame:
    config = config or Config()
    rng = np.random.default_rng(config.random_state)
    group_col = "animal_id" if prediction_table["animal_id"].nunique() >= 3 else "cell_id"
    rows = []
    for model_name, df in prediction_table.groupby("model_name"):
        groups = np.array(sorted(df[group_col].astype(str).unique()))
        values = []
        for _ in range(config.n_bootstrap):
            sampled = rng.choice(groups, size=groups.size, replace=True)
            boot = pd.concat([df[df[group_col].astype(str) == group] for group in sampled], ignore_index=True)
            values.append(_metrics_for_group(boot)[metric])
        rows.append(
            {
                "model_name": model_name,
                "metric": metric,
                "bootstrap_group": group_col,
                "ci_low": float(np.nanpercentile(values, 2.5)),
                "ci_high": float(np.nanpercentile(values, 97.5)),
            }
        )
    return pd.DataFrame(rows)


def psd_incremental_value(prediction_table: pd.DataFrame, config: Config | None = None) -> pd.DataFrame:
    config = config or Config()
    a = prediction_table[prediction_table["model_name"] == "model_3A_combined_summary_ridge"]
    b = prediction_table[prediction_table["model_name"] == "model_1A_time_ridge_psd_supported_subset"]
    merged = a.merge(b, on="recording_id", suffixes=("_3A", "_1A"))
    if len(merged) == 0:
        return pd.DataFrame()
    merged["paired_error_difference"] = (
        np.abs(merged["true_Q_3A"] - merged["predicted_Q_3A"])
        - np.abs(merged["true_Q_1A"] - merged["predicted_Q_1A"])
    )
    return merged[
        [
            "recording_id",
            "cell_id_3A",
            "animal_id_3A",
            "paired_error_difference",
            "true_Q_3A",
            "predicted_Q_3A",
            "predicted_Q_1A",
            "outer_fold_3A",
            "outer_fold_1A",
        ]
    ].rename(columns={"cell_id_3A": "cell_id", "animal_id_3A": "animal_id", "true_Q_3A": "true_Q"})
