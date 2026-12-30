"""Slope comparisons involving pyramidal traces after complex-window removal.

This module uses the already-saved Cell 27 model tables. It does not reload or
recalculate traces. Two planned comparisons are fitted for every FR feature:

1. The same Pyr cells, full trace versus complex-window removed.
2. SST full traces versus complex-window-removed Pyr traces.

The outcome is Fisher z(calcium-FR Pearson r). The group-by-feature interaction
is the slope-difference test. Covariance is clustered by mouse; for comparison
1 this also keeps the two observations from each cell in the same cluster.
"""
from __future__ import annotations

from pathlib import Path, PureWindowsPath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


BASE_DIR = Path(
    r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr"
    r"\model_compare\allC_complex_windows_removed"
)
REMOVED_CSV = BASE_DIR / "v9" / "model_compare" / "bias_metrics_model_compare.csv"
FULL_CSV = BASE_DIR / "original" / "v9" / "model_compare" / "bias_metrics_model_compare.csv"
SST_PYR_CSV = Path(
    r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026"
    r"\SST_Pyr_compare\all_recordings\all_cell_metrics.csv"
)
DEFAULT_OUTPUT_DIR = BASE_DIR / "slope_interaction_comparisons"

FEATURES = {
    "mean_fr": "Mean FR (Hz)",
    "fr_sd": "FR STD (Hz)",
    "fr_cv": "FR CV",
    "cv_isi": "ISI CV",
}
COLORS = {
    "Pyr full": "#d62728",
    "Pyr complex removed": "#222222",
    "SST": "#1f77b4",
}


def _normalise_path(value):
    return str(value).replace("/", "\\").rstrip("\\").lower()


def _mouse_from_path(value):
    parts = PureWindowsPath(str(value)).parts
    lower = [part.lower() for part in parts]
    try:
        i = lower.index("michal_rubin")
        return f"{lower[i + 1]}/{lower[i + 2]}"
    except (ValueError, IndexError):
        return np.nan


def _load_pyr(csv_path, group):
    d = pd.read_csv(csv_path, low_memory=False)
    if "ok" in d:
        d = d[d["ok"].fillna(False).astype(bool)]
    if "model" in d:
        d = d[d["model"].astype(str).str.lower().eq("suite2p")]
    if "calibration_mode" in d:
        mode = d["calibration_mode"].fillna("").astype(str).str.lower()
        d = d[mode.isin(["", "nan", "unscaled"])]
    rename = {
        "pearson_corr_calcium_vs_true_fr": "correlation_r",
        "mean_true_fr_hz": "mean_fr",
        "std_true_fr_hz": "fr_sd",
        "cv_true_fr": "fr_cv",
        "isi_cv": "cv_isi",
    }
    d = d.rename(columns=rename)
    needed = ["cell_path", "state", "correlation_r", *FEATURES]
    missing = [column for column in needed if column not in d]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")
    d = d[needed].copy()
    d["path_key"] = d["cell_path"].map(_normalise_path)
    d["recording_id"] = d["path_key"] + "|" + d["state"].astype(str).str.lower()
    d["mouse_id"] = d["cell_path"].map(_mouse_from_path)
    d["group"] = group
    return d.sort_values("recording_id").drop_duplicates("recording_id")


def _load_sst(csv_path):
    d = pd.read_csv(csv_path, low_memory=False)
    d = d[d["cell_type"].astype(str).str.upper().eq("SST")].copy()
    if {"sigma_fr", "sigma_cal"}.issubset(d.columns):
        target = np.isclose(pd.to_numeric(d["sigma_fr"], errors="coerce"), 0.5)
        target &= np.isclose(pd.to_numeric(d["sigma_cal"], errors="coerce"), 0.5)
        if target.any():
            d = d[target].copy()
    d = d.rename(columns={
        "folder": "cell_path", "correlation": "correlation_r", "std_fr": "fr_sd",
        "cv_fr": "fr_cv",
    })
    needed = ["cell_path", "correlation_r", *FEATURES]
    missing = [column for column in needed if column not in d]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")
    d = d[needed + (["mouse"] if "mouse" in d else [])].copy()
    d["path_key"] = d["cell_path"].map(_normalise_path)
    d["recording_id"] = d["path_key"]
    d["mouse_id"] = d["mouse"].astype(str) if "mouse" in d else d["cell_path"].map(_mouse_from_path)
    d["group"] = "SST"
    return d.sort_values("recording_id").drop_duplicates("recording_id")


def _load_full_population(csv_path, cell_type):
    """Load full-trace SST or Pyr rows from the shared comparison table."""
    d = pd.read_csv(csv_path, low_memory=False)
    d = d[d["cell_type"].astype(str).str.upper().eq(cell_type.upper())].copy()
    if {"sigma_fr", "sigma_cal"}.issubset(d.columns):
        target = np.isclose(pd.to_numeric(d["sigma_fr"], errors="coerce"), 0.5)
        target &= np.isclose(pd.to_numeric(d["sigma_cal"], errors="coerce"), 0.5)
        if target.any():
            d = d[target].copy()
    d = d.rename(columns={
        "folder": "cell_path", "correlation": "correlation_r", "std_fr": "fr_sd",
        "cv_fr": "fr_cv",
    })
    needed = ["cell_path", "correlation_r", *FEATURES]
    missing = [column for column in needed if column not in d]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")
    d = d[needed + (["mouse"] if "mouse" in d else [])].copy()
    d["path_key"] = d["cell_path"].map(_normalise_path)
    d["recording_id"] = d["path_key"]
    d["mouse_id"] = d["mouse"].astype(str) if "mouse" in d else d["cell_path"].map(_mouse_from_path)
    d["group"] = "SST" if cell_type.upper() == "SST" else "Pyr full"
    return d.sort_values("recording_id").drop_duplicates("recording_id")


def _pearson_feature_outcome(d, feature):
    x = pd.to_numeric(d[feature], errors="coerce").to_numpy(float)
    r = pd.to_numeric(d["correlation_r"], errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(r) & (np.abs(r) < 1)
    if ok.sum() < 3 or np.std(x[ok]) == 0:
        return np.nan
    return float(stats.pearsonr(x[ok], np.arctanh(r[ok])).statistic)


def _resample_group_by_mouse(d, rng):
    """Resample mice, then recordings within each sampled mouse."""
    mice = d["mouse_id"].dropna().unique()
    sampled = []
    for mouse in rng.choice(mice, size=len(mice), replace=True):
        rows = d[d["mouse_id"] == mouse]
        sampled.append(rows.iloc[rng.integers(0, len(rows), size=len(rows))])
    return pd.concat(sampled, ignore_index=True)


def _resample_paired_by_mouse(full, removed, rng):
    """Resample mice and paired recordings without breaking full/removed pairs."""
    pairs = full.merge(
        removed, on="recording_id", suffixes=("_full", "_removed"), validate="one_to_one"
    )
    mice = pairs["mouse_id_full"].dropna().unique()
    sampled = []
    for mouse in rng.choice(mice, size=len(mice), replace=True):
        rows = pairs[pairs["mouse_id_full"] == mouse]
        sampled.append(rows.iloc[rng.integers(0, len(rows), size=len(rows))])
    boot = pd.concat(sampled, ignore_index=True)
    full_out = pd.DataFrame({
        "mouse_id": boot["mouse_id_full"], "correlation_r": boot["correlation_r_full"]
    })
    removed_out = pd.DataFrame({
        "mouse_id": boot["mouse_id_removed"], "correlation_r": boot["correlation_r_removed"]
    })
    for feature in FEATURES:
        full_out[feature] = boot[f"{feature}_full"].to_numpy()
        removed_out[feature] = boot[f"{feature}_removed"].to_numpy()
    return full_out, removed_out


def _bootstrap_correlation_difference(group_a, group_b, feature, paired, draws, seed):
    """Return r(feature, Fisher-z calcium-FR r) difference B minus A."""
    observed_a = _pearson_feature_outcome(group_a, feature)
    observed_b = _pearson_feature_outcome(group_b, feature)
    observed_delta = observed_b - observed_a
    def arrays_by_mouse(frame, mouse_order=None):
        clusters = []
        grouped = frame.groupby("mouse_id", sort=False)
        iterator = ((mouse, grouped.get_group(mouse)) for mouse in mouse_order) if mouse_order is not None else grouped
        for _, rows in iterator:
            x = pd.to_numeric(rows[feature], errors="coerce").to_numpy(float)
            r = pd.to_numeric(rows["correlation_r"], errors="coerce").to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(r) & (np.abs(r) < 1)
            clusters.append((x[ok], np.arctanh(r[ok])))
        return clusters

    def corr_from_clusters(clusters, indices):
        x = np.concatenate([clusters[i][0] for i in indices])
        y = np.concatenate([clusters[i][1] for i in indices])
        if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])

    if paired:
        common_mice = sorted(set(group_a["mouse_id"].dropna()) & set(group_b["mouse_id"].dropna()))
        a_clusters = arrays_by_mouse(group_a, common_mice)
        b_clusters = arrays_by_mouse(group_b, common_mice)
        if len(a_clusters) != len(b_clusters):
            raise AssertionError("Paired comparison has inconsistent mouse clusters")
    else:
        a_clusters = arrays_by_mouse(group_a)
        b_clusters = arrays_by_mouse(group_b)

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(draws)):
        ia = rng.integers(0, len(a_clusters), size=len(a_clusters))
        ib = ia if paired else rng.integers(0, len(b_clusters), size=len(b_clusters))
        delta = corr_from_clusters(b_clusters, ib) - corr_from_clusters(a_clusters, ia)
        if np.isfinite(delta):
            values.append(delta)
    values = np.asarray(values, dtype=float)
    if values.size < draws * .9:
        raise RuntimeError(f"Too many invalid bootstrap draws for {feature}: {values.size}/{draws}")
    low, high = np.percentile(values, [2.5, 97.5])
    null_values = values - observed_delta
    p = (1 + np.count_nonzero(np.abs(null_values) >= abs(observed_delta))) / (values.size + 1)
    return observed_a, observed_b, observed_delta, float(low), float(high), float(p), values


def _fit_one(data, feature, reference, comparison):
    columns = ["recording_id", "cell_path", "mouse_id", "group", "correlation_r", feature]
    d = data[columns].copy()
    for column in ["correlation_r", feature]:
        d[column] = pd.to_numeric(d[column], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["mouse_id", "correlation_r", feature])
    d = d[d["correlation_r"].abs().lt(1)].copy()
    if d["group"].nunique() != 2 or d["mouse_id"].nunique() < 2:
        raise ValueError(f"{comparison}/{feature}: need two groups and at least two mice")
    d["fisher_z"] = np.arctanh(d["correlation_r"])
    d["x_primary"] = d[feature] - d[feature].mean()
    d["group"] = pd.Categorical(d["group"], categories=[reference, next(g for g in d.group.unique() if g != reference)])
    formula = "fisher_z ~ C(group, Treatment(reference=reference)) * x_primary"
    model = smf.ols(formula, data=d, missing="raise", eval_env=1)
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise ValueError(f"{comparison}/{feature}: rank-deficient model")
    fit = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": d["mouse_id"], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    interaction = next(name for name in fit.params.index if ":x_primary" in name)
    group_term = next(name for name in fit.params.index if "C(group" in name and ":" not in name)
    other = next(group for group in d["group"].cat.categories if group != reference)
    ci = fit.conf_int().loc[interaction]
    result = {
        "comparison": comparison,
        "feature": feature,
        "reference_group": reference,
        "other_group": other,
        "n_rows": len(d),
        "n_reference": int((d["group"] == reference).sum()),
        "n_other": int((d["group"] == other).sum()),
        "n_mice": d["mouse_id"].nunique(),
        "reference_slope_fisher_z": float(fit.params["x_primary"]),
        "other_slope_fisher_z": float(fit.params["x_primary"] + fit.params[interaction]),
        "slope_difference_other_minus_reference": float(fit.params[interaction]),
        "interaction_SE": float(fit.bse[interaction]),
        "interaction_CI95_low": float(ci.iloc[0]),
        "interaction_CI95_high": float(ci.iloc[1]),
        "interaction_p_raw": float(fit.pvalues[interaction]),
        "group_main_effect": float(fit.params[group_term]),
        "formula": formula,
        "covariance": "mouse-clustered CR1-style; t reference with G-1 df",
    }
    return d, fit, result


def _plot(d, fit, result, output_dir):
    feature = result["feature"]
    reference = result["reference_group"]
    other = result["other_group"]
    fig, ax = plt.subplots(figsize=(6 / 2.54, 6 / 2.54))
    for group in [reference, other]:
        g = d[d["group"] == group]
        color = COLORS[group]
        ax.scatter(g[feature], g["correlation_r"], s=13, color=color, alpha=.75, linewidths=0)
        x = np.linspace(g[feature].min(), g[feature].max(), 100)
        centered = x - d[feature].mean()
        indicator = float(group != reference)
        names = fit.params.index
        interaction = next(name for name in names if ":x_primary" in name)
        group_term = next(name for name in names if "C(group" in name and ":" not in name)
        z = fit.params["Intercept"] + fit.params["x_primary"] * centered
        z += indicator * (fit.params[group_term] + fit.params[interaction] * centered)
        ax.plot(x, np.tanh(z), color=color, lw=1.4, ls="--" if group == "SST" else "-")
    ax.set_xlabel(FEATURES[feature])
    ax.set_ylabel("Calcium-FR Pearson r")
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(.03, .97, f'interaction p={result["interaction_p_raw"]:.3g}', transform=ax.transAxes,
            ha="left", va="top", fontsize=7)
    fig.tight_layout()
    stem = output_dir / feature
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_slope_comparisons(
    full_csv=FULL_CSV,
    removed_csv=REMOVED_CSV,
    sst_csv=SST_PYR_CSV,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Run both planned comparison families and save tables and figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    full = _load_pyr(full_csv, "Pyr full")
    removed = _load_pyr(removed_csv, "Pyr complex removed")
    sst = _load_sst(sst_csv)
    full_all = _load_full_population(sst_csv, "Pyr")

    paired_ids = sorted(set(full["recording_id"]) & set(removed["recording_id"]))
    if not paired_ids:
        raise ValueError("No matching full/removed Pyr recording IDs")
    full_paired = full[full["recording_id"].isin(paired_ids)].copy()
    removed_paired = removed[removed["recording_id"].isin(paired_ids)].copy()
    paired_counts = pd.concat([full_paired, removed_paired]).groupby("recording_id").size()
    if not paired_counts.eq(2).all():
        raise AssertionError("Every paired Pyr recording must have exactly two rows")

    comparisons = {
        "pyr_full_vs_complex_removed": (pd.concat([full_paired, removed_paired], ignore_index=True), "Pyr full"),
        "sst_vs_pyr_full": (pd.concat([full_all, sst], ignore_index=True), "Pyr full"),
        "sst_vs_pyr_complex_removed": (pd.concat([removed_paired, sst], ignore_index=True), "Pyr complex removed"),
    }
    all_results = []
    for comparison, (data, reference) in comparisons.items():
        comparison_dir = output_dir / comparison
        comparison_dir.mkdir(parents=True, exist_ok=True)
        data.to_csv(comparison_dir / "exact_model_input_all_features.csv", index=False)
        fitted = []
        for feature in FEATURES:
            d, fit, result = _fit_one(data, feature, reference, comparison)
            d.to_csv(comparison_dir / f"{feature}_model_input.csv", index=False)
            (comparison_dir / f"{feature}_model_summary.txt").write_text(fit.summary().as_text(), encoding="utf-8")
            fitted.append((d, fit, result))
        adjusted = multipletests([item[2]["interaction_p_raw"] for item in fitted], method="holm")[1]
        for (d, fit, result), p_holm in zip(fitted, adjusted):
            result["interaction_p_holm"] = float(p_holm)
            all_results.append(result)
            _plot(d, fit, result, comparison_dir)
        pd.DataFrame([item[2] for item in fitted]).assign(
            interaction_p_holm=adjusted
        ).to_csv(comparison_dir / "slope_interaction_results.csv", index=False)

    results = pd.DataFrame(all_results)
    results.to_csv(output_dir / "all_slope_interaction_results.csv", index=False)
    results.to_csv(output_dir / "all_slope_difference_results.csv", index=False)
    print(f"Saved slope comparisons to: {output_dir}")
    return results


def run_correlation_difference_comparisons(
    full_csv=FULL_CSV,
    removed_csv=REMOVED_CSV,
    sst_csv=SST_PYR_CSV,
    output_dir=DEFAULT_OUTPUT_DIR / "feature_correlation_differences",
    bootstrap_draws=10_000,
    seed=20261022,
):
    """Compare feature/outcome correlations for all three requested group pairs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    full_subset = _load_pyr(full_csv, "Pyr full")
    removed = _load_pyr(removed_csv, "Pyr complex removed")
    sst = _load_full_population(sst_csv, "SST")
    full_all = _load_full_population(sst_csv, "Pyr")

    paired_ids = sorted(set(full_subset["recording_id"]) & set(removed["recording_id"]))
    full_paired = full_subset[full_subset["recording_id"].isin(paired_ids)].copy()
    removed_paired = removed[removed["recording_id"].isin(paired_ids)].copy()
    comparisons = {
        "pyr_full_vs_complex_removed": (full_paired, removed_paired, True),
        "sst_vs_pyr_full": (full_all, sst, False),
        "sst_vs_pyr_complex_removed": (removed_paired, sst, False),
    }

    full_paired.to_csv(output_dir / "input_pyr_full_paired_subset.csv", index=False)
    removed_paired.to_csv(output_dir / "input_pyr_complex_removed.csv", index=False)
    full_all.to_csv(output_dir / "input_pyr_full_all.csv", index=False)
    sst.to_csv(output_dir / "input_sst_full.csv", index=False)
    (output_dir / "methods.txt").write_text(
        "For each FR feature, Pearson r is calculated across recordings between the feature "
        "and Fisher-z-transformed cell-wise calcium-FR Pearson r. The reported difference is "
        "r(group B) - r(group A). Mice are resampled with replacement and all recordings from "
        "each sampled mouse are retained. For full versus complex-removed Pyr, the same mouse "
        "draw is used for both conditions and only exactly paired recordings enter. The 95% CI "
        "is the percentile cluster-bootstrap interval. The two-sided p-value uses the bootstrap "
        "distribution centered on the observed difference, with a +1 correction. Holm correction "
        "is applied across the four FR features separately within each comparison family.\n",
        encoding="utf-8",
    )

    rows = []
    for comparison_index, (comparison, (group_a, group_b, paired)) in enumerate(comparisons.items()):
        comparison_dir = output_dir / comparison
        comparison_dir.mkdir(parents=True, exist_ok=True)
        names = (str(group_a["group"].iloc[0]), str(group_b["group"].iloc[0]))
        local_rows = []
        for feature_index, feature in enumerate(FEATURES):
            result = _bootstrap_correlation_difference(
                group_a, group_b, feature, paired, bootstrap_draws,
                seed + comparison_index * 100 + feature_index,
            )
            r_a, r_b, delta, low, high, p_raw, boot = result
            row = {
                "comparison": comparison,
                "feature": feature,
                "group_a": names[0],
                "group_b": names[1],
                "difference_definition": "r_group_b_minus_r_group_a",
                "n_group_a": len(group_a),
                "n_group_b": len(group_b),
                "n_mice_group_a": group_a["mouse_id"].nunique(),
                "n_mice_group_b": group_b["mouse_id"].nunique(),
                "paired_recordings": paired,
                "r_group_a": r_a,
                "r_group_b": r_b,
                "r_difference": delta,
                "bootstrap_CI95_low": low,
                "bootstrap_CI95_high": high,
                "bootstrap_p_raw": p_raw,
                "bootstrap_draws_requested": int(bootstrap_draws),
                "bootstrap_draws_valid": len(boot),
                "outcome": "Fisher-z transformed cell-wise calcium-FR Pearson r",
            }
            rows.append(row)
            local_rows.append(row)

            fig, ax = plt.subplots(figsize=(6 / 2.54, 6 / 2.54))
            ax.hist(boot, bins=35, color="#808080", edgecolor="white", linewidth=.4)
            ax.axvline(delta, color="#d62728", lw=1.4)
            ax.axvline(0, color="black", lw=.8, ls="--")
            ax.set_xlabel(f"Difference in feature association r\n({names[1]} - {names[0]})")
            ax.set_ylabel("Bootstrap iterations")
            ax.set_title(FEATURES[feature], fontsize=9)
            ax.text(.03, .97, f"p={p_raw:.3g}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(comparison_dir / f"{feature}_correlation_difference.svg", bbox_inches="tight")
            fig.savefig(comparison_dir / f"{feature}_correlation_difference.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        adjusted = multipletests([row["bootstrap_p_raw"] for row in local_rows], method="holm")[1]
        for row, p_holm in zip(local_rows, adjusted):
            row["bootstrap_p_holm"] = float(p_holm)
        pd.DataFrame(local_rows).to_csv(comparison_dir / "correlation_difference_results.csv", index=False)

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "all_correlation_difference_results.csv", index=False)
    print(f"Saved feature-correlation difference comparisons to: {output_dir}")
    return results


if __name__ == "__main__":
    print(run_slope_comparisons().to_string(index=False))
    print(run_correlation_difference_comparisons().to_string(index=False))
