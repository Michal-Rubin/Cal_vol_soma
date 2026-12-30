"""Sensitivity analysis: repeat SST/Pyr comparisons using physical-cell clusters."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

import pyr_removed_slope_interactions as base


OUT_DIR = base.DEFAULT_OUTPUT_DIR / "cell_clustered_sensitivity"


def physical_cell_id(path):
    parts = re.split(r"[\\/]+", str(path))
    lower = [part.lower() for part in parts]
    try:
        idx = lower.index("michal_rubin")
        animal, hemi = lower[idx + 1], lower[idx + 2]
    except (ValueError, IndexError):
        animal, hemi = "animal?", "hemi?"
    fov = re.search(r"fov[\s_-]*(\d+)", str(path), re.I)
    cell = re.search(r"cell[\s_-]*(\d+)", str(path), re.I)
    return f"{animal}__{hemi}__fov{fov.group(1) if fov else '?'}__cell{cell.group(1) if cell else '?'}"


def add_cells(frame):
    out = frame.copy()
    out["cell_id"] = out["cell_path"].map(physical_cell_id)
    return out


def slope_test(data, feature, reference, comparison):
    d = data[["cell_id", "group", "correlation_r", feature]].copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d["correlation_r"].abs() < 1].copy()
    d["fisher_z"] = np.arctanh(d["correlation_r"])
    d["x_primary"] = d[feature] - d[feature].mean()
    other = next(group for group in d["group"].unique() if group != reference)
    d["group"] = pd.Categorical(d["group"], categories=[reference, other])
    fit = smf.ols(
        "fisher_z ~ C(group, Treatment(reference=reference)) * x_primary",
        data=d,
        eval_env=1,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": d["cell_id"], "use_correction": True, "df_correction": True},
        use_t=True,
    )
    term = next(name for name in fit.params.index if ":x_primary" in name)
    ci = fit.conf_int().loc[term]
    return {
        "comparison": comparison, "feature": feature,
        "n_recordings": len(d), "n_cell_clusters": d["cell_id"].nunique(),
        "slope_difference_other_minus_reference": float(fit.params[term]),
        "CI95_low": float(ci.iloc[0]), "CI95_high": float(ci.iloc[1]),
        "p_raw": float(fit.pvalues[term]),
    }


def correlation_bootstrap(a, b, feature, paired, draws=10_000, seed=20261104):
    def corr(d):
        x = d[feature].to_numpy(float)
        y = np.arctanh(d["correlation_r"].to_numpy(float))
        return stats.pearsonr(x, y).statistic

    observed = corr(b) - corr(a)
    def clusters(frame, order=None):
        grouped = frame.groupby("cell_id", sort=False)
        ids = list(order) if order is not None else list(grouped.groups)
        return [(grouped.get_group(cell)[feature].to_numpy(float),
                 np.arctanh(grouped.get_group(cell)["correlation_r"].to_numpy(float))) for cell in ids]

    def cluster_corr(items, indices):
        x = np.concatenate([items[i][0] for i in indices])
        y = np.concatenate([items[i][1] for i in indices])
        return np.corrcoef(x, y)[0, 1]

    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=float)
    if paired:
        common = sorted(set(a.cell_id) & set(b.cell_id))
        aa, bb = clusters(a, common), clusters(b, common)
        for draw in range(draws):
            idx = rng.integers(0, len(common), len(common))
            values[draw] = cluster_corr(bb, idx) - cluster_corr(aa, idx)
    else:
        aa, bb = clusters(a), clusters(b)
        for draw in range(draws):
            ia = rng.integers(0, len(aa), len(aa))
            ib = rng.integers(0, len(bb), len(bb))
            values[draw] = cluster_corr(bb, ib) - cluster_corr(aa, ia)
    lo, hi = np.percentile(values, [2.5, 97.5])
    null = values - observed
    p = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (len(values) + 1)
    return observed, lo, hi, p


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full = add_cells(base._load_pyr(base.FULL_CSV, "Pyr full"))
    removed = add_cells(base._load_pyr(base.REMOVED_CSV, "Pyr complex removed"))
    sst = add_cells(base._load_full_population(base.SST_PYR_CSV, "SST"))
    full_all = add_cells(base._load_full_population(base.SST_PYR_CSV, "Pyr"))
    paired = sorted(set(full.recording_id) & set(removed.recording_id))
    full_paired = full[full.recording_id.isin(paired)]
    removed_paired = removed[removed.recording_id.isin(paired)]
    comparisons = {
        "pyr_full_vs_complex_removed": (full_paired, removed_paired, "Pyr full", True),
        "sst_vs_pyr_full": (full_all, sst, "Pyr full", False),
        "sst_vs_pyr_complex_removed": (removed_paired, sst, "Pyr complex removed", False),
    }
    slope_rows, corr_rows = [], []
    for ci, (name, (a, b, reference, is_paired)) in enumerate(comparisons.items()):
        local_s, local_c = [], []
        for fi, feature in enumerate(base.FEATURES):
            sr = slope_test(pd.concat([a, b]), feature, reference, name)
            cr = correlation_bootstrap(a, b, feature, is_paired, seed=20261104 + ci * 100 + fi)
            local_s.append(sr)
            local_c.append({
                "comparison": name, "feature": feature,
                "n_recordings_a": len(a), "n_recordings_b": len(b),
                "n_cells_a": a.cell_id.nunique(), "n_cells_b": b.cell_id.nunique(),
                "r_difference_b_minus_a": cr[0], "CI95_low": cr[1], "CI95_high": cr[2],
                "p_raw": cr[3],
            })
        s_adj = multipletests([row["p_raw"] for row in local_s], method="holm")[1]
        c_adj = multipletests([row["p_raw"] for row in local_c], method="holm")[1]
        for row, p in zip(local_s, s_adj): row["p_holm"] = float(p)
        for row, p in zip(local_c, c_adj): row["p_holm"] = float(p)
        slope_rows.extend(local_s); corr_rows.extend(local_c)
    pd.DataFrame(slope_rows).to_csv(OUT_DIR / "cell_clustered_slope_results.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "cell_clustered_correlation_results.csv", index=False)
    print(pd.DataFrame(slope_rows).to_string(index=False))
    print(pd.DataFrame(corr_rows).to_string(index=False))


if __name__ == "__main__":
    main()
