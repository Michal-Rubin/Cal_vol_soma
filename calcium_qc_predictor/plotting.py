from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None


def _save(fig: plt.Figure, output_dir: str | Path, stem: str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_observed_vs_predicted(prediction_table: pd.DataFrame, model_name: str, output_dir: str | Path) -> None:
    df = prediction_table[prediction_table["model_name"] == model_name]
    fig, ax = plt.subplots(figsize=(5, 5))
    if sns is not None:
        sns.scatterplot(data=df, x="predicted_Q", y="true_Q", ax=ax)
    else:
        ax.scatter(df["predicted_Q"], df["true_Q"])
    lo, hi = -1, 1
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set(xlabel="Predicted Q", ylabel="Observed Q", title=model_name)
    _save(fig, output_dir, f"observed_vs_predicted_{model_name}")


def plot_observed_vs_predicted_all_models(prediction_table: pd.DataFrame, output_dir: str | Path) -> None:
    models = list(prediction_table["model_name"].dropna().unique())
    if not models:
        return
    n_models = len(models)
    n_cols = min(3, n_models)
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows), squeeze=False)
    for ax, model_name in zip(axes.ravel(), models):
        df = prediction_table[prediction_table["model_name"] == model_name]
        if sns is not None:
            sns.scatterplot(data=df, x="true_Q", y="predicted_Q", ax=ax, s=28, color="0.2")
        else:
            ax.scatter(df["true_Q"], df["predicted_Q"], s=28, color="0.2")
        ax.plot([-1, 1], [-1, 1], color="black", linewidth=1)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_title(str(model_name), fontsize=9)
        ax.set_xlabel("Measured Q")
        ax.set_ylabel("Predicted Q")
    for ax in axes.ravel()[n_models:]:
        ax.axis("off")
    fig.tight_layout()
    _save(fig, output_dir, "observed_vs_predicted_all_models_subplots")


def plot_calibration(prediction_table: pd.DataFrame, model_name: str, output_dir: str | Path = "figures") -> None:
    df = prediction_table[prediction_table["model_name"] == model_name].copy()
    if len(df) == 0:
        return
    df["bin"] = pd.qcut(df["predicted_Q"], q=min(5, len(df)), duplicates="drop")
    cal = df.groupby("bin", observed=True).agg(pred=("predicted_Q", "mean"), obs=("true_Q", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(cal["pred"], cal["obs"], marker="o")
    ax.plot([-1, 1], [-1, 1], color="black", linewidth=1)
    ax.set(xlabel="Mean predicted Q", ylabel="Mean observed Q", title=f"Calibration: {model_name}")
    _save(fig, output_dir, f"calibration_{model_name}")


def plot_model_comparison(
    metrics_table: pd.DataFrame,
    output_dir: str | Path = "figures",
    ci_table: pd.DataFrame | None = None,
) -> None:
    pooled = metrics_table[metrics_table["scope"] == "pooled"].copy().sort_values("mae_Q")
    fig, ax = plt.subplots(figsize=(8, 4))
    if sns is not None:
        sns.barplot(data=pooled, x="model_name", y="mae_Q", ax=ax, color="0.4")
    else:
        ax.bar(pooled["model_name"], pooled["mae_Q"], color="0.4")
    if ci_table is not None and len(ci_table):
        ci_lookup = ci_table.set_index("model_name")
        for xpos, (_, row) in enumerate(pooled.reset_index(drop=True).iterrows()):
            if row["model_name"] not in ci_lookup.index:
                continue
            ci = ci_lookup.loc[row["model_name"]]
            ax.errorbar(
                xpos,
                row["mae_Q"],
                yerr=[[row["mae_Q"] - ci["ci_low"]], [ci["ci_high"] - row["mae_Q"]]],
                color="black",
                capsize=3,
                linewidth=1,
            )
    ax.tick_params(axis="x", rotation=45)
    ax.set(xlabel="", ylabel="MAE on Q")
    _save(fig, output_dir, "mae_model_comparison")


def plot_error_difference(psd_delta_table: pd.DataFrame, output_dir: str | Path) -> None:
    if len(psd_delta_table) == 0:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    if sns is not None:
        sns.stripplot(data=psd_delta_table, y="paired_error_difference", ax=ax, color="0.2")
    else:
        ax.scatter(np.zeros(len(psd_delta_table)), psd_delta_table["paired_error_difference"], color="0.2")
    ax.axhline(0, color="black", linewidth=1)
    ax.set(ylabel="|err 3A| - |err 1A|")
    _save(fig, output_dir, "paired_error_difference_model3A_minus_model1A")


def plot_final_model_coefficients(bundle: dict[str, object], output_dir: str | Path) -> pd.DataFrame:
    model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
    if not hasattr(model, "named_steps") or "model" not in model.named_steps:
        return pd.DataFrame()
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "coef_"):
        return pd.DataFrame()
    coef = np.asarray(estimator.coef_, dtype=float).ravel()
    if coef.size != len(feature_columns):
        return pd.DataFrame()
    table = pd.DataFrame({"feature": feature_columns, "coefficient": coef})
    table["abs_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("abs_coefficient", ascending=False)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.22 * len(table))))
    if sns is not None:
        sns.barplot(data=table, y="feature", x="coefficient", ax=ax, color="0.35")
    else:
        ax.barh(table["feature"], table["coefficient"], color="0.35")
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="Coefficient on scaled feature", ylabel="")
    _save(fig, output_dir, "selected_model_ridge_coefficients")
    return table


def plot_final_model_permutation_importance(bundle: dict[str, object], output_dir: str | Path) -> pd.DataFrame:
    config = bundle["config"]
    model = bundle["model"]
    feature_columns = list(bundle["feature_columns"])
    table = bundle["training_feature_table"]
    X = table[feature_columns].copy()
    q = table["Q"].to_numpy(float)
    rng = np.random.default_rng(config.random_state)
    base_mae = float(np.nanmean(np.abs(q - np.tanh(model.predict(X)))))
    rows = []
    for feature in feature_columns:
        values = []
        for _ in range(20):
            X_perm = X.copy()
            X_perm[feature] = rng.permutation(X_perm[feature].to_numpy())
            mae = float(np.nanmean(np.abs(q - np.tanh(model.predict(X_perm)))))
            values.append(mae - base_mae)
        rows.append(
            {
                "feature": feature,
                "importance_delta_mae": float(np.nanmean(values)),
                "importance_sd": float(np.nanstd(values, ddof=1)),
            }
        )
    importance = pd.DataFrame(rows).sort_values("importance_delta_mae", ascending=False)
    top = importance.head(20)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.25 * len(top))))
    if sns is not None:
        sns.barplot(data=top, y="feature", x="importance_delta_mae", ax=ax, color="0.35")
    else:
        ax.barh(top["feature"], top["importance_delta_mae"], color="0.35")
    ax.axvline(0, color="black", linewidth=1)
    ax.set(xlabel="Permutation increase in MAE on Q", ylabel="")
    _save(fig, output_dir, "selected_model_permutation_importance")
    return importance
