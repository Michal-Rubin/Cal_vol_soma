# Cleaned export of SST_FR_calcium_per_cell_response.ipynb (code cells [15, 16]; outputs stripped). Original notebook unchanged.
# Fig4_SST_dFR_windows

# %% ---- SST_FR_calcium_per_cell_response cell 15 ----
import statsmodels.formula.api as smf
from scipy.stats import linregress

# ---------------- Part 13: calcium (and FR) change relative to the 2 s just before the window ----------------
PRE_BASE_S = 2.0
PRE_SLOPE_STABLE_Z = 1.0   # "stable" pre-baseline: |linear drift over the 2 s| < 1 z
PRE2_DIR = OUT_DIR / "baseline_pre2s"
PRE2_PER_CELL_DIR = PRE2_DIR / "per_cell_scatter_pre2s_hz"
PRE2_DIR.mkdir(parents=True, exist_ok=True)
PRE2_PER_CELL_DIR.mkdir(parents=True, exist_ok=True)


def compute_pre2s_metrics(folder, window_start_time_s, D):
    data = cell_data.get(folder)
    nan = (np.nan,) * 5
    if data is None:
        return nan
    t_ca, z, fr, fs = data["t_ca"], data["z"], data["fr"], data["fs"]
    n_d = max(1, int(round(D * fs)))
    n_pre = max(2, int(round(PRE_BASE_S * fs)))
    s = int(np.searchsorted(t_ca, window_start_time_s))  # same anchor as compute_auc_diff
    if s - n_pre < 0 or s + n_d > len(z):
        return nan
    z_pre, z_cur, fr_pre = z[s - n_pre:s], z[s:s + n_d], fr[s - n_pre:s]
    if not (np.all(np.isfinite(z_pre)) and np.all(np.isfinite(z_cur)) and np.all(np.isfinite(fr_pre))):
        return nan
    ca_pre = float(np.mean(z_pre))
    slope = float(np.polyfit(np.arange(n_pre) / fs, z_pre, 1)[0])  # z per s
    return float(np.mean(z_cur)) - ca_pre, ca_pre, slope, float(np.mean(fr_pre)), float(np.mean(z_cur))


print(f"Computing {PRE_BASE_S:g}-s pre-window baseline for every window...")
vals = np.array([compute_pre2s_metrics(r.folder, r.window_start_time_s, r.duration_s)
                 for r in events_df[["folder", "window_start_time_s", "duration_s"]].itertuples(index=False)])
events_df["delta_ca_pre2s_z"] = vals[:, 0]       # mean z(current window) - mean z(2 s before)
events_df["ca_pre2s_z"] = vals[:, 1]
events_df["ca_pre2s_slope_z_per_s"] = vals[:, 2]
events_df["fr_pre2s_hz"] = vals[:, 3]
events_df["dFR_pre2s_hz"] = events_df["event_FR_hz"] - events_df["fr_pre2s_hz"]
events_df["pct_change_pre2s"] = np.where(events_df["fr_pre2s_hz"] >= MIN_BASELINE_FR_HZ,
                                         100.0 * events_df["dFR_pre2s_hz"] / events_df["fr_pre2s_hz"], np.nan)
events_df["pre2s_stable"] = (events_df["ca_pre2s_slope_z_per_s"].abs() * PRE_BASE_S < PRE_SLOPE_STABLE_Z)
n_ok = int(events_df["delta_ca_pre2s_z"].notna().sum())
print(f"pre-2s metrics for {n_ok}/{len(events_df)} windows; stable pre-baseline: "
      f"{int((events_df['pre2s_stable'] & events_df['delta_ca_pre2s_z'].notna()).sum())}")

# view where the FR axis is ALSO referenced to the same 2 s (so the plot helpers' dFR bins/colours follow it)
ev_pre2 = events_df[events_df["delta_ca_pre2s_z"].notna()].copy()
ev_pre2["dFR_hz"] = ev_pre2["dFR_pre2s_hz"]
ev_pre2["abs_dfr_bin"] = pd.cut(ev_pre2["dFR_hz"], bins=ABS_DFR_BIN_EDGES, labels=ABS_DFR_BIN_LABELS)
ev_pre2["pct_change"] = ev_pre2["pct_change_pre2s"]
ev_pre2["pct_dfr_bin"] = pd.cut(ev_pre2["pct_change"], bins=PCT_BIN_EDGES, labels=PCT_BIN_LABELS)
ev_pre2_stable = ev_pre2[ev_pre2["pre2s_stable"]]

PRE2_Y_LABEL = "mean z(window) - mean z(2 s before)\n[z]"
PRE2_X_LABEL = "dFR vs. 2 s before (Hz)"
PRE2_PCT_X_LABEL = "FR change (% of 2 s before)"

# --- 1. population scatters ---
plot_change_vs_y_scatter(ev_pre2, "dFR_hz", "delta_ca_pre2s_z", PRE2_X_LABEL, PRE2_Y_LABEL,
                         PRE2_DIR / "fig_population_scatter_pre2s_ca_vs_pre2s_dfr_hz",
                         "Population: calcium change vs. FR change, both relative to the 2 s before the window",
                         point_size=8, alpha=0.3)
plot_change_vs_y_scatter(ev_pre2[ev_pre2["pct_change"].notna()], "pct_change", "delta_ca_pre2s_z", PRE2_PCT_X_LABEL,
                         PRE2_Y_LABEL, PRE2_DIR / "fig_population_scatter_pre2s_ca_vs_pre2s_dfr_pct",
                         "Population: calcium change vs. % FR change, both relative to the 2 s before the window",
                         point_size=8, alpha=0.3)
plot_change_vs_y_scatter(ev_pre2_stable, "dFR_hz", "delta_ca_pre2s_z", PRE2_X_LABEL, PRE2_Y_LABEL,
                         PRE2_DIR / "fig_population_scatter_pre2s_hz_stable_pre",
                         f"Population, stable pre-baseline only (|drift| < {PRE_SLOPE_STABLE_Z:g} z over 2 s)",
                         point_size=8, alpha=0.3)
# calcium on the new baseline, FR still vs. previous window (isolates the effect of the calcium reference only)
plot_change_vs_y_scatter(events_df[events_df["delta_ca_pre2s_z"].notna()], "dFR_hz", "delta_ca_pre2s_z",
                         "dFR vs. previous window (Hz)", PRE2_Y_LABEL,
                         PRE2_DIR / "fig_population_scatter_pre2s_ca_vs_prevwin_dfr_hz",
                         "Population: calcium vs. 2 s before, FR vs. previous window (calcium reference changed only)",
                         point_size=8, alpha=0.3)

# --- 2. linear fits by window length ---
fit_tables = []
for sub, x_col, x_label, stem, title, tag in (
        (ev_pre2, "dFR_hz", PRE2_X_LABEL, "fig_linear_fits_pre2s_hz", "pre-2s calcium vs. pre-2s dFR", "pre2s_both_hz"),
        (ev_pre2[ev_pre2["pct_change"].notna()], "pct_change", PRE2_PCT_X_LABEL, "fig_linear_fits_pre2s_pct",
         "pre-2s calcium vs. pre-2s % FR change", "pre2s_both_pct"),
        (ev_pre2_stable, "dFR_hz", PRE2_X_LABEL, "fig_linear_fits_pre2s_hz_stable_pre",
         "pre-2s calcium vs. pre-2s dFR, stable pre-baseline", "pre2s_both_hz_stable")):
    t = fit_lines_per_duration(sub, x_col, x_label, PRE2_DIR / stem, f"Linear fit: {title}, by window length",
                               y_col="delta_ca_pre2s_z", y_label=PRE2_Y_LABEL)
    fit_tables.append(t.assign(version=tag))
    print(f"=== {title} ===")
    print(t.to_string(index=False))

# --- 3. old vs new calcium measure, per window length ---
fig, axes = duration_subplots(figsize=(16, 8))
for ax, D in zip(axes.ravel(), CANDIDATE_DURATIONS_S):
    sub = events_df[(events_df["duration_s"] == D)][["auc_diff_per_s", "delta_ca_pre2s_z"]].dropna()
    ax.scatter(sub["auc_diff_per_s"], sub["delta_ca_pre2s_z"], s=4, color="0.3", alpha=0.3, linewidth=0)
    lim = np.nanpercentile(np.r_[sub.iloc[:, 0], sub.iloc[:, 1]], [0.5, 99.5]) if len(sub) else (-1, 1)
    ax.plot(lim, lim, color="#b2182b", lw=1, linestyle="--")
    r = np.corrcoef(sub.iloc[:, 0], sub.iloc[:, 1])[0, 1] if len(sub) > 2 else np.nan
    ax.set_title(f"window length = {D:g} s (n={len(sub)})\nr={r:.2f}", fontsize=12)
    ax.set_xlabel("[AUC(cur) - AUC(prev)] / D [z]")
axes[0, 0].set_ylabel(PRE2_Y_LABEL)
fig.suptitle("Old (previous-window) vs. new (2 s before) calcium change, every window", y=0.97, fontsize=14)
save_plot(fig, PRE2_DIR / "fig_old_vs_new_calcium_measure")

# --- 4. r per window length: old pairing vs new pairing ---
r_rows = []
for D in CANDIDATE_DURATIONS_S:
    for name, sub, xc, yc in (
            ("old: prev-window Ca vs prev-window dFR", events_df, "dFR_hz", "auc_diff_per_s"),
            ("Ca vs 2 s before, dFR vs prev window", events_df, "dFR_hz", "delta_ca_pre2s_z"),
            ("new: both vs 2 s before", ev_pre2, "dFR_hz", "delta_ca_pre2s_z"),
            ("new, stable pre-baseline", ev_pre2_stable, "dFR_hz", "delta_ca_pre2s_z")):
        s = sub[sub["duration_s"] == D][[xc, yc]].dropna()
        if len(s) >= 3:
            res = linregress(s[xc], s[yc])
            r_rows.append({"duration_s": D, "pairing": name, "n": len(s), "r": res.rvalue,
                           "slope_z_per_hz": res.slope, "p_value": res.pvalue})
r_df = pd.DataFrame(r_rows)
pairings = list(dict.fromkeys(r_df["pairing"]))
pair_colors = ["#999999", "#92c5de", "#2166ac", "#08306b"]
fig, ax = plt.subplots(figsize=(8, 6))
w = 0.8 / len(pairings)
for k, (pname, col) in enumerate(zip(pairings, pair_colors)):
    s = r_df[r_df["pairing"] == pname].set_index("duration_s").reindex(CANDIDATE_DURATIONS_S)
    ax.bar(np.arange(len(CANDIDATE_DURATIONS_S)) + (k - (len(pairings) - 1) / 2) * w, s["r"], w, color=col, label=pname)
ax.set_xticks(np.arange(len(CANDIDATE_DURATIONS_S)))
ax.set_xticklabels([f"{D:g}" for D in CANDIDATE_DURATIONS_S])
ax.set_xlabel("window length (s)")
ax.set_ylabel("Pearson r (calcium change vs. dFR)")
ax.legend(frameon=False, fontsize=9)
ax.set_title("How well calcium change tracks dFR, by baseline definition")
fig.tight_layout()
save_plot(fig, PRE2_DIR / "fig_r_by_baseline_definition")

# --- 5. covariate model: does the pre-window calcium level / drift explain part of the change? ---
cov_rows = []
for D in CANDIDATE_DURATIONS_S:
    for tag, sub in (("all", ev_pre2), ("stable_pre", ev_pre2_stable)):
        s = sub[sub["duration_s"] == D].dropna(subset=["delta_ca_pre2s_z", "dFR_hz", "ca_pre2s_z",
                                                       "ca_pre2s_slope_z_per_s"])
        if len(s) < 20 or s["canonical_cell_id"].nunique() < 3:
            continue
        for model, formula in (("dFR only", "delta_ca_pre2s_z ~ dFR_hz"),
                               ("dFR + pre level + pre drift",
                                "delta_ca_pre2s_z ~ dFR_hz + ca_pre2s_z + ca_pre2s_slope_z_per_s")):
            fit = smf.ols(formula, data=s).fit(cov_type="cluster",
                                                cov_kwds={"groups": pd.factorize(s["canonical_cell_id"])[0]})
            row = {"duration_s": D, "subset": tag, "model": model, "n": len(s),
                   "n_cells": s["canonical_cell_id"].nunique(), "r_squared": fit.rsquared}
            for p in fit.params.index:
                row[f"b_{p}"], row[f"p_{p}"] = fit.params[p], fit.pvalues[p]
            cov_rows.append(row)
cov_df = pd.DataFrame(cov_rows)
print("\n=== delta_ca_pre2s_z regression (OLS, cluster-robust by cell) ===")
print(cov_df[["duration_s", "subset", "model", "n", "r_squared", "b_dFR_hz", "p_dFR_hz"] +
             [c for c in ("b_ca_pre2s_z", "p_ca_pre2s_z", "b_ca_pre2s_slope_z_per_s") if c in cov_df]]
      .round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (ycol, ylab) in zip(axes, (("b_dFR_hz", "dFR slope (z per Hz)"), ("r_squared", "R²"))):
    for (tag, model), col, ls in zip([("all", "dFR only"), ("all", "dFR + pre level + pre drift"),
                                      ("stable_pre", "dFR only"), ("stable_pre", "dFR + pre level + pre drift")],
                                     ["#92c5de", "#2166ac", "#f4a582", "#b2182b"], ["-", "-", "--", "--"]):
        s = cov_df[(cov_df["subset"] == tag) & (cov_df["model"] == model)]
        ax.plot(s["duration_s"], s[ycol], marker="o", color=col, linestyle=ls, label=f"{tag}: {model}")
    ax.set_xlabel("window length (s)")
    ax.set_ylabel(ylab)
axes[0].axhline(0, color="black", lw=0.5, linestyle=":")
axes[1].legend(frameon=False, fontsize=9)
fig.suptitle("Calcium change vs. 2 s before: effect of controlling for pre-window level and drift", fontsize=12)
fig.tight_layout()
save_plot(fig, PRE2_DIR / "fig_covariate_model_pre_level_drift")

# --- 6. per-cell scatters (both references = 2 s before) ---
n_pc = 0
for row_idx, folder in enumerate(sorted(cell_data.keys())):
    sub = ev_pre2[ev_pre2["folder"] == folder]
    if sub.empty:
        continue
    name_stem = f"{row_idx:03d}_{sub['canonical_cell_id'].iloc[0]}"
    n_pc += int(plot_change_vs_y_scatter(sub, "dFR_hz", "delta_ca_pre2s_z", PRE2_X_LABEL, PRE2_Y_LABEL,
                                         PRE2_PER_CELL_DIR / name_stem,
                                         f"{name_stem}\ncalcium vs. FR change, both relative to 2 s before"))
print(f"Wrote {n_pc} per-cell pre-2s scatter plots to {PRE2_PER_CELL_DIR}")

# --- tables ---
pd.concat(fit_tables).to_csv(PRE2_DIR / "linear_fits_pre2s_by_duration.csv", index=False)
r_df.to_csv(PRE2_DIR / "r_by_baseline_definition.csv", index=False)
cov_df.to_csv(PRE2_DIR / "covariate_model_pre_level_drift.csv", index=False)
events_df.to_csv(PRE2_DIR / "sst_fr_calcium_windows_with_pre2s.csv", index=False)
print("\n=== r by baseline definition ===")
print(r_df.pivot_table(index="duration_s", columns="pairing", values="r").round(3).to_string())
print("[SAVED] all Part 13 outputs in", PRE2_DIR)

# %% ---- SST_FR_calcium_per_cell_response cell 16 ----
import statsmodels.formula.api as smf
from scipy.stats import linregress, wilcoxon, ttest_1samp

# ---------------- Part 14: overlap-free inference (non-overlapping windows + cell as the unit) ----------------
# Windows step by D/2, so each sample sits in ~4 rows (twice as "current", twice as "reference") and one burst
# appears once as a positive and once as a mirrored negative point. Here:
#   (a) per recording and D, greedily keep windows whose [start - ref_len, start + D) span shares no samples
#       with any other kept window (ref_len = D for the previous-window measure, 2 s for the pre-2s measure);
#       repeated for EVERY possible layout (start offset k * window step, k = 0..n_layouts-1, where
#       n_layouts = ceil(span / step)); together the layouts contain every window exactly once, and results are
#       AVERAGED over layouts (per-cell slopes are averaged per cell across layouts before testing);
#   (b) slope per recording -> averaged per physical cell -> tested across cells (cell = unit);
#   (c) mixed model on non-overlapping windows: random intercept + dFR slope per physical cell.
STEP_FRAC = globals().get("WINDOW_STEP_FRACTION", 0.5)
MIN_WIN_PER_REC = 8
NONOV_DIR = OUT_DIR / "nonoverlap_stats"
NONOV_DIR.mkdir(parents=True, exist_ok=True)
PHASE_RNG = np.random.default_rng(1)  # only used for plot jitter

# both versions; x/y columns and the length of the reference period
VERSIONS = {
    "old_prev_window": dict(x="dFR_hz", y="auc_diff_per_s", ref_len=lambda D: D,
                            label="old: both vs. previous window",
                            y_label="[AUC(cur) - AUC(prev)] / D [z]", x_label="dFR vs. previous window (Hz)"),
    "new_pre2s": dict(x="dFR_pre2s_hz", y="delta_ca_pre2s_z", ref_len=lambda D: PRE_BASE_S,
                      label="new: both vs. 2 s before",
                      y_label="mean z(window) - mean z(2 s before) [z]", x_label="dFR vs. 2 s before (Hz)"),
}
VERSION_COLORS = {"old_prev_window": "#999999", "new_pre2s": "#2166ac"}


def nonoverlap_subsample(df, D, ref_len, offset):
    """Greedy, per recording: keep a window if its [start-ref_len, start+D) span starts at/after the end of the
    last kept span. `offset` (s) drops windows that start before recording-start + offset (phase jitter)."""
    keep = []
    for folder, g in df.groupby("folder", sort=False):
        g = g.sort_values("window_start_time_s")
        t_first = g["window_start_time_s"].iloc[0]
        last_end = -np.inf
        for idx, t in zip(g.index, g["window_start_time_s"].to_numpy()):
            if t < t_first + offset:
                continue
            if t - ref_len >= last_end - 1e-9:
                keep.append(idx)
                last_end = t + D
    return df.loc[keep]


def per_cell_slopes(df, x, y):
    rows = []
    for folder, g in df.groupby("folder"):
        g = g[[x, y]].dropna()
        if len(g) < MIN_WIN_PER_REC or np.ptp(g[x]) == 0:
            continue
        rows.append({"folder": folder, "canonical_cell_id": df.loc[df["folder"] == folder, "canonical_cell_id"].iloc[0],
                     "slope": linregress(g[x], g[y]).slope, "n": len(g)})
    rec = pd.DataFrame(rows)
    if rec.empty:
        return rec
    return rec.groupby("canonical_cell_id").agg(slope=("slope", "mean"), n_windows=("n", "sum"),
                                                n_recordings=("slope", "size")).reset_index()


def mixed_slope(df, x, y):
    d = df[[x, y, "canonical_cell_id"]].dropna().rename(columns={x: "xx", y: "yy"})
    for re_formula in ("~xx", "1"):
        try:
            fit = smf.mixedlm("yy ~ xx", d, groups=d["canonical_cell_id"], re_formula=re_formula).fit(reml=False)
            return fit.params["xx"], fit.bse["xx"], fit.pvalues["xx"], ("slope+intercept" if re_formula == "~xx" else "intercept")
        except Exception:
            continue
    return np.nan, np.nan, np.nan, "failed"


summary_rows, phase_rows, cell_slope_tables = [], [], []
layout_r = {}
example_nonov = {}
for vname, v in VERSIONS.items():
    base = events_df.dropna(subset=[v["x"], v["y"]])
    for D in CANDIDATE_DURATIONS_S:
        allw = base[base["duration_s"] == D]
        if len(allw) < 10:
            continue
        ref_len = v["ref_len"](D)
        res_all = linregress(allw[v["x"]], allw[v["y"]])
        # (a) non-overlapping subsamples: every possible layout (each window belongs to exactly one layout)
        step = D * STEP_FRAC
        n_layouts = int(np.ceil((D + ref_len) / step - 1e-9))
        offsets = [k * step for k in range(n_layouts)]
        layout_subs = []
        for k, off in enumerate(offsets):
            sub = nonoverlap_subsample(allw, D, ref_len, off)
            if len(sub) < 10:
                continue
            r = linregress(sub[v["x"]], sub[v["y"]])
            ols = smf.ols(f"{v['y']} ~ {v['x']}", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(sub["canonical_cell_id"])[0]})
            phase_rows.append({"version": vname, "duration_s": D, "layout": k, "n_layouts": n_layouts,
                               "offset_s": off, "n": len(sub),
                               "slope": r.slope, "r": r.rvalue, "p_cluster": ols.pvalues[v["x"]]})
            layout_subs.append(sub)
            if k == 0:
                example_nonov[(vname, D)] = sub
        ph = pd.DataFrame([p for p in phase_rows if p["version"] == vname and p["duration_s"] == D])
        layout_r[(vname, D)] = (float(ph["r"].mean()), float(ph["r"].min()), float(ph["r"].max()), len(ph))
        # mixed model in every layout, averaged (p: most conservative layout)
        mm = [mixed_slope(s_, v["x"], v["y"]) for s_ in layout_subs]
        mm_b = float(np.nanmean([m[0] for m in mm]))
        mm_se = float(np.nanmean([m[1] for m in mm]))
        mm_p = float(np.nanmax([m[2] for m in mm]))
        mm_kind = "/".join(sorted({m[3] for m in mm}))
        # (b) per-cell slopes: all windows; non-overlapping = slope per cell in each layout, averaged per cell
        cs_all = per_cell_slopes(allw, v["x"], v["y"]).assign(version=vname, duration_s=D, windows="all")
        per_layout = [t for t in (per_cell_slopes(s_, v["x"], v["y"]) for s_ in layout_subs) if len(t)]
        if per_layout:
            cs_non = (pd.concat(per_layout).groupby("canonical_cell_id")
                      .agg(slope=("slope", "mean"), n_windows=("n_windows", "sum"), n_layouts=("slope", "size"))
                      .reset_index().assign(version=vname, duration_s=D, windows="non-overlapping"))
        else:
            cs_non = pd.DataFrame()
        cell_slope_tables += [cs_all, cs_non]

        def _cell_test(cs):
            s = cs["slope"].dropna() if len(cs) else pd.Series(dtype=float)
            if len(s) < 5:
                return len(s), np.nan, np.nan, np.nan
            return len(s), float(s.median()), float(wilcoxon(s).pvalue), float(ttest_1samp(s, 0).pvalue)

        n_c_all, med_all, pw_all, _ = _cell_test(cs_all)
        n_c_non, med_non, pw_non, pt_non = _cell_test(cs_non)
        summary_rows.append({
            "version": vname, "duration_s": D,
            "n_all": len(allw), "slope_all": res_all.slope, "r_all": res_all.rvalue,
            "n_layouts": len(ph),
            "n_nonoverlap_mean": float(ph["n"].mean()),
            "slope_nonoverlap_mean": float(ph["slope"].mean()),
            "slope_nonoverlap_min": float(ph["slope"].min()),
            "slope_nonoverlap_max": float(ph["slope"].max()),
            "r_nonoverlap_mean": float(ph["r"].mean()),
            "r_nonoverlap_min": float(ph["r"].min()),
            "r_nonoverlap_max": float(ph["r"].max()),
            "p_cluster_nonoverlap_median": float(ph["p_cluster"].median()),
            "p_cluster_nonoverlap_max": float(ph["p_cluster"].max()),
            "mixed_slope": mm_b, "mixed_se": mm_se, "mixed_p": mm_p, "mixed_random_effects": mm_kind,
            "n_cells_slope_all": n_c_all, "cell_slope_median_all": med_all, "cell_wilcoxon_p_all": pw_all,
            "n_cells_slope_nonoverlap": n_c_non, "cell_slope_median_nonoverlap": med_non,
            "cell_wilcoxon_p_nonoverlap": pw_non, "cell_ttest_p_nonoverlap": pt_non,
            "slope_ratio_nonoverlap_vs_all": float(ph["slope"].mean()) / res_all.slope if res_all.slope else np.nan,
        })

summary_df = pd.DataFrame(summary_rows)
phase_df = pd.DataFrame(phase_rows)
cell_slopes_df = pd.concat(cell_slope_tables, ignore_index=True) if cell_slope_tables else pd.DataFrame()
summary_df.to_csv(NONOV_DIR / "nonoverlap_summary.csv", index=False)
phase_df.to_csv(NONOV_DIR / "nonoverlap_per_layout.csv", index=False)
cell_slopes_df.to_csv(NONOV_DIR / "per_cell_slopes.csv", index=False)
print("=== Overlapping vs. non-overlapping windows ===")
print(summary_df[["version", "duration_s", "n_all", "slope_all", "r_all", "n_layouts", "n_nonoverlap_mean",
                  "slope_nonoverlap_mean", "r_nonoverlap_mean", "slope_ratio_nonoverlap_vs_all",
                  "p_cluster_nonoverlap_max", "mixed_slope", "mixed_p", "mixed_random_effects"]].round(4).to_string(index=False))
print("\n=== Cell as the unit (slope per recording, averaged per physical cell) ===")
print(summary_df[["version", "duration_s", "n_cells_slope_all", "cell_slope_median_all", "cell_wilcoxon_p_all",
                  "n_cells_slope_nonoverlap", "cell_slope_median_nonoverlap", "cell_wilcoxon_p_nonoverlap"]]
      .to_string(index=False))

# --- Fig 1: slope and r, all windows vs non-overlapping (mean + min-max over layouts) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
xpos = np.arange(len(CANDIDATE_DURATIONS_S))
w = 0.2
for j, (vname, v) in enumerate(VERSIONS.items()):
    s = summary_df[summary_df["version"] == vname].set_index("duration_s").reindex(CANDIDATE_DURATIONS_S)
    col = VERSION_COLORS[vname]
    for ax, all_col, non_col in ((axes[0], "slope_all", "slope_nonoverlap_mean"), (axes[1], "r_all", "r_nonoverlap_mean")):
        o = (j * 2 - 1.5) * w
        ax.bar(xpos + o, s[all_col], w, color=col, alpha=0.45, label=f"{v['label']}, all windows")
        ax.bar(xpos + o + w, s[non_col], w, color=col, label=f"{v['label']}, non-overlapping")
        if non_col.startswith("slope"):
            ax.errorbar(xpos + o + w, s[non_col], yerr=[s[non_col] - s["slope_nonoverlap_min"],
                                                         s["slope_nonoverlap_max"] - s[non_col]],
                        fmt="none", ecolor="black", lw=1)
for ax, yl in zip(axes, ("slope (z per Hz)", "Pearson r")):
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{D:g}" for D in CANDIDATE_DURATIONS_S])
    ax.set_xlabel("window length (s)")
    ax.set_ylabel(yl)
axes[1].legend(frameon=False, fontsize=9)
fig.suptitle("Overlapping vs. non-overlapping windows (mean and min-max over all non-overlapping layouts)",
             fontsize=12)
fig.tight_layout()
save_plot(fig, NONOV_DIR / "fig_slope_r_all_vs_nonoverlap")

# --- Fig 2: per-cell slopes (cell = unit) ---
fig, axes = plt.subplots(1, len(VERSIONS), figsize=(6 * len(VERSIONS), 5), sharey=False)
axes = np.atleast_1d(axes)
for ax, (vname, v) in zip(axes, VERSIONS.items()):
    for i, D in enumerate(CANDIDATE_DURATIONS_S):
        for k, (wtype, alpha) in enumerate((("all", 0.45), ("non-overlapping", 1.0))):
            s = cell_slopes_df[(cell_slopes_df["version"] == vname) & (cell_slopes_df["duration_s"] == D)
                               & (cell_slopes_df["windows"] == wtype)]["slope"].dropna()
            xx = i + (k - 0.5) * 0.35
            ax.scatter(np.full(len(s), xx) + PHASE_RNG.uniform(-0.07, 0.07, len(s)), s, s=10,
                       color=VERSION_COLORS[vname], alpha=alpha, linewidth=0)
            if len(s):
                ax.plot([xx - 0.12, xx + 0.12], [s.median()] * 2, color="black", lw=2)
        row = summary_df[(summary_df["version"] == vname) & (summary_df["duration_s"] == D)]
        if len(row):
            p = row["cell_wilcoxon_p_nonoverlap"].iloc[0]
            ax.text(i, 1.0, f"p={p:.2g}" if np.isfinite(p) else "", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color="black", lw=0.6, linestyle=":")
    ax.set_xticks(range(len(CANDIDATE_DURATIONS_S)))
    ax.set_xticklabels([f"{D:g}" for D in CANDIDATE_DURATIONS_S])
    ax.set_xlabel("window length (s)")
    ax.set_ylabel("per-cell slope (z per Hz)")
    ax.set_title(f"{v['label']}\n(faint = all windows, solid = non-overlapping averaged over layouts; p = Wilcoxon)")
fig.tight_layout()
save_plot(fig, NONOV_DIR / "fig_per_cell_slopes")

# --- Fig 3: population scatter of one non-overlapping subsample, per version ---
for vname, v in VERSIONS.items():
    parts = [example_nonov[(vname, D)] for D in CANDIDATE_DURATIONS_S if (vname, D) in example_nonov]
    if not parts:
        continue
    sub = pd.concat(parts).copy()
    sub["dFR_hz"] = sub[v["x"]]  # plot helper colours by dFR_hz bins
    sub["abs_dfr_bin"] = pd.cut(sub["dFR_hz"], bins=ABS_DFR_BIN_EDGES, labels=ABS_DFR_BIN_LABELS)
    plot_change_vs_y_scatter(sub, "dFR_hz", v["y"], v["x_label"], v["y_label"],
                             NONOV_DIR / f"fig_population_scatter_nonoverlap_{vname}",
                             f"Non-overlapping windows ({v['label']}); layout 1 shown. Mean r over layouts: "
                             + ", ".join(f"{D:g} s = {layout_r[(vname, D)][0]:.2f} "
                                         f"[{layout_r[(vname, D)][1]:.2f}-{layout_r[(vname, D)][2]:.2f}, "
                                         f"{layout_r[(vname, D)][3]} layouts]"
                                         for D in CANDIDATE_DURATIONS_S if (vname, D) in layout_r),
                             point_size=10, alpha=0.4)

print("[SAVED] all Part 14 outputs in", NONOV_DIR)
