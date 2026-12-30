"""Does the smoother 2-s baseline make FR-change bins look significant / detectable when they are not better than noise?
Null control, applied identically to both baselines. Read-only on data. Output: BASE/baseline_null_check.

Measures (recomputed from the z trace, same frame rules as Part 13; checked against the stored values):
  old: dCa = mean z(window [s, s+D)) - mean z(previous window [s-D, s));  bins from dFR_hz / pct_change
  new: dCa = mean z(window)            - mean z(2 s before [s-2 s, s));    bins from dFR_pre2s_hz / pct_change_pre2s
Null: each recording's calcium z trace is circularly shifted by a random lag (10 s .. T-10 s) relative to its FR;
windows, FR values and bins stay the same. This keeps each method's own noise level and smoothness but removes any
real FR-calcium coupling. N_SHIFT shifts per recording.
For each D x method x bin type x bin:
  * bin effect: per-cell mean dCa in the bin (cells with >= MIN_PER_CELL windows), mean over cells, Wilcoxon vs 0
    (cell = unit). Null false-positive rate = fraction of shifts with p < 0.05. Real effect is expressed in null SDs.
  * detection: up/down event = dCa z-scored within recording x D >= 2 / <= -2. P(event) per bin, real vs null.
  * 4D model: logit(up-event) ~ dFR + FR_pre; real dFR coefficient vs its null distribution.
"""
import json
import os
from pathlib import Path
import warnings

os.environ["SST_DURATIONS"] = "0.5,2,5"
os.environ["SST_OUT_SUBDIR"] = "windows_0.5_2_5"
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import statsmodels.api as sm

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "SST_FR_calcium_per_cell_response.ipynb", encoding="utf-8"))
g = {"__name__": "__main__"}
exec(compile("".join(nb["cells"][1]["source"]), "nb_cell1", "exec"), g)   # loads cell_data (read-only)
cell_data = g["cell_data"]
import matplotlib.pyplot as plt

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "baseline_null_check"
OUT.mkdir(parents=True, exist_ok=True)
DURS, PRE = [0.5, 2.0, 5.0], 2.0
N_SHIFT = int(os.environ.get("NULL_N_SHIFT", 200))
MIN_SHIFT_S, MIN_PER_CELL, EVENT_SD, MIN_WIN = 10.0, 2, 2.0, 10
RNG = np.random.default_rng(11)
HZ_EDGES = [-np.inf, -17.5, -10.0, -2.5, 2.5, 10.0, 17.5, np.inf]
HZ_LAB = ["<=-17.5", "-17.5..-10", "-10..-2.5", "-2.5..2.5", "2.5..10", "10..17.5", ">17.5"]
PCT_EDGES = [-100.0, -50.0, -20.0, -10.0, 10.0, 20.0, 50.0, np.inf]
PCT_LAB = ["<=-50%", "-50..-20%", "-20..-10%", "-10..10%", "10..20%", "20..50%", ">=50%"]
METHODS = {"old": {"hz": "dFR_hz", "pct": "pct_change", "fr_pre": "baseline_FR_hz", "col": "#e08214",
                   "lab": "previous window"},
           "new": {"hz": "dFR_pre2s_hz", "pct": "pct_change_pre2s", "fr_pre": "fr_pre2s_hz", "col": "#1f4e8c",
                   "lab": "2-s baseline"}}

# ---------------- windows and frame indices ----------------
ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["folder"].isin(cell_data)].reset_index(drop=True)
ev["s"] = [int(np.searchsorted(cell_data[f]["t_ca"], t)) for f, t in zip(ev["folder"], ev["window_start_time_s"])]
ev["nD"] = [max(1, int(round(D * cell_data[f]["fs"]))) for f, D in zip(ev["folder"], ev["duration_s"])]
ev["nP"] = [max(1, int(round(PRE * cell_data[f]["fs"]))) for f in ev["folder"]]
for m, v in METHODS.items():
    ev[f"{m}_hzbin"] = pd.cut(ev[v["hz"]], HZ_EDGES, labels=HZ_LAB).astype(object)
    ev[f"{m}_pctbin"] = pd.cut(ev[v["pct"]], PCT_EDGES, labels=PCT_LAB).astype(object)
rec_rows = {f: np.flatnonzero(ev["folder"].to_numpy() == f) for f in ev["folder"].unique()}


def range_mean(C, N, a, b):
    ok = (a >= 0) & (b <= len(C) - 1) & (b > a)
    a2, b2 = np.clip(a, 0, len(C) - 1), np.clip(b, 0, len(C) - 1)
    out = (C[b2] - C[a2]) / np.maximum(b2 - a2, 1)
    out[~ok | ((N[b2] - N[a2]) > 0)] = np.nan
    return out


def compute_dca(shifts):
    """dCa old/new for every window; shifts = {folder: lag in frames} (0 = real data)."""
    old = np.full(len(ev), np.nan)
    new = np.full(len(ev), np.nan)
    for f, idx in rec_rows.items():
        z = np.roll(cell_data[f]["z"], shifts.get(f, 0))
        C = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(z), z, 0.0))])
        N = np.concatenate([[0], np.cumsum(~np.isfinite(z))])
        s, nD, nP = ev["s"].to_numpy()[idx], ev["nD"].to_numpy()[idx], ev["nP"].to_numpy()[idx]
        w = range_mean(C, N, s, s + nD)
        old[idx] = w - range_mean(C, N, s - nD, s)
        new[idx] = w - range_mean(C, N, s - nP, s)
    return old, new


def stats_for(dca_old, dca_new):
    """Bin effects, event probabilities and 4D-model dFR coefficients for one (real or null) data set."""
    rows, coefs = [], []
    for m, dca in (("old", dca_old), ("new", dca_new)):
        v = METHODS[m]
        df = ev[["folder", "canonical_cell_id", "duration_s", v["hz"], v["fr_pre"], f"{m}_hzbin", f"{m}_pctbin"]].copy()
        df["y"] = dca
        df = df[df["y"].notna()]
        gg = df.groupby(["folder", "duration_s"])["y"]
        n, mu, sd = gg.transform("size"), gg.transform("mean"), gg.transform("std")
        df = df[(n >= MIN_WIN) & (sd > 0)].copy()
        zz = (df["y"] - mu[df.index]) / sd[df.index]
        df["up"], df["down"] = (zz >= EVENT_SD).astype(int), (zz <= -EVENT_SD).astype(int)
        for D in DURS:
            d = df[df["duration_s"] == D]
            for bt in ("hzbin", "pctbin"):
                for b, bb in d.groupby(f"{m}_{bt}"):
                    pc = bb.groupby("canonical_cell_id")["y"].agg(["mean", "size"])
                    pc = pc[pc["size"] >= MIN_PER_CELL]["mean"]
                    p = wilcoxon(pc).pvalue if len(pc) >= 5 and np.any(pc != 0) else np.nan
                    rows.append({"method": m, "duration_s": D, "bins": bt, "bin": b, "n_windows": len(bb),
                                 "n_cells": len(pc), "mean_dCa": pc.mean() if len(pc) else np.nan, "p": p,
                                 "P_up": bb["up"].mean(), "P_down": bb["down"].mean()})
            dd = d[[v["hz"], v["fr_pre"], "up"]].dropna()
            try:
                X = sm.add_constant(dd[[v["hz"], v["fr_pre"]]].to_numpy())
                r = sm.Logit(dd["up"].to_numpy(), X).fit(disp=0)
                coefs.append({"method": m, "duration_s": D, "coef_dFR": r.params[1]})
            except Exception:
                coefs.append({"method": m, "duration_s": D, "coef_dFR": np.nan})
    return pd.DataFrame(rows), pd.DataFrame(coefs)


# ---------------- real data ----------------
real_old, real_new = compute_dca({})
ok_o = np.isfinite(real_old) & ev["auc_diff_per_s"].notna().to_numpy()
ok_n = np.isfinite(real_new) & ev["delta_ca_pre2s_z"].notna().to_numpy()
print(f"check: r(recomputed old, stored auc_diff_per_s) = {np.corrcoef(real_old[ok_o], ev['auc_diff_per_s'][ok_o])[0, 1]:.3f}; "
      f"r(recomputed new, stored delta_ca_pre2s_z) = {np.corrcoef(real_new[ok_n], ev['delta_ca_pre2s_z'][ok_n])[0, 1]:.3f}")
real_bins, real_coef = stats_for(real_old, real_new)

# ---------------- null: circular shifts ----------------
null_bins, null_coef = [], []
for k in range(N_SHIFT):
    shifts = {}
    for f in rec_rows:
        nfr, fs = len(cell_data[f]["z"]), cell_data[f]["fs"]
        lo = int(MIN_SHIFT_S * fs)
        shifts[f] = int(RNG.integers(lo, max(lo + 1, nfr - lo)))
    o, n = compute_dca(shifts)
    b, c = stats_for(o, n)
    null_bins.append(b.assign(shift=k))
    null_coef.append(c.assign(shift=k))
    if (k + 1) % 25 == 0:
        print(f"null shift {k + 1}/{N_SHIFT}")
null_bins = pd.concat(null_bins, ignore_index=True)
null_coef = pd.concat(null_coef, ignore_index=True)
null_bins.to_csv(OUT / "null_bins_all_shifts.csv", index=False)

# ---------------- compare ----------------
key = ["method", "duration_s", "bins", "bin"]
ns = null_bins.groupby(key).agg(null_mean=("mean_dCa", "mean"), null_sd=("mean_dCa", "std"),
                                null_lo=("mean_dCa", lambda x: np.nanpercentile(x, 2.5)),
                                null_hi=("mean_dCa", lambda x: np.nanpercentile(x, 97.5)),
                                false_pos_rate=("p", lambda x: np.mean(x < 0.05)),
                                null_P_up=("P_up", "mean"), null_P_up_hi=("P_up", lambda x: np.nanpercentile(x, 97.5)),
                                null_P_down=("P_down", "mean"),
                                null_P_down_hi=("P_down", lambda x: np.nanpercentile(x, 97.5))).reset_index()
cmp = real_bins.merge(ns, on=key)
cmp["effect_in_null_SD"] = (cmp["mean_dCa"] - cmp["null_mean"]) / cmp["null_sd"]
cmp["p_perm"] = [np.mean(np.abs(null_bins.loc[(null_bins[key[0]] == r.method) & (null_bins.duration_s == r.duration_s)
                                              & (null_bins.bins == r.bins) & (null_bins.bin == r.bin), "mean_dCa"]
                                - r.null_mean) >= abs(r.mean_dCa - r.null_mean)) for r in cmp.itertuples()]
order = {b: i for i, b in enumerate(HZ_LAB + PCT_LAB)}
cmp = cmp.sort_values(["duration_s", "bins", "method"], kind="stable")
cmp["o"] = cmp["bin"].map(order)
cmp = cmp.sort_values(["duration_s", "bins", "o", "method"]).drop(columns="o")
cmp.to_csv(OUT / "real_vs_null_bins.csv", index=False)

cc = real_coef.merge(null_coef.groupby(["method", "duration_s"])["coef_dFR"]
                     .agg(null_mean="mean", null_sd="std", null_hi=lambda x: np.nanpercentile(x, 97.5)).reset_index(),
                     on=["method", "duration_s"])
cc["coef_in_null_SD"] = (cc["coef_dFR"] - cc["null_mean"]) / cc["null_sd"]
cc["p_perm"] = [np.mean(null_coef.loc[(null_coef.method == r.method) & (null_coef.duration_s == r.duration_s),
                                      "coef_dFR"] >= r.coef_dFR) for r in cc.itertuples()]
cc.to_csv(OUT / "real_vs_null_detection_coef.csv", index=False)
fpr = null_bins.groupby(["method", "duration_s"])["p"].apply(lambda x: np.mean(x < 0.05)).unstack()
fpr.to_csv(OUT / "false_positive_rate_overall.csv")
pd.set_option("display.width", 250)
print("\nFalse-positive rate (null, p<0.05, all bins):\n", fpr.round(3))
print(cc.round(3).to_string(index=False))
print(cmp[["method", "duration_s", "bins", "bin", "n_cells", "mean_dCa", "p", "null_lo", "null_hi", "false_pos_rate",
           "effect_in_null_SD", "p_perm", "P_up", "null_P_up_hi", "P_down", "null_P_down_hi"]].round(3).to_string(index=False))

# ---------------- figures ----------------
INK, MUTED = "#222222", "#8c8c8c"
plt.rcdefaults()
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")


def panel(ax, D, bt, ycol, lo_col, hi_col, ylabel, title):
    labs = HZ_LAB if bt == "hzbin" else PCT_LAB
    x = np.arange(len(labs))
    for j, (m, v) in enumerate(METHODS.items()):
        s = cmp[(cmp.method == m) & (cmp.duration_s == D) & (cmp.bins == bt)].set_index("bin").reindex(labs)
        off = -0.17 if j == 0 else 0.17
        lo = s[lo_col] if lo_col else 0 * s[hi_col]
        ax.bar(x + off, (s[hi_col] - lo).to_numpy(), 0.3, bottom=lo.to_numpy(), color=v["col"], alpha=0.2, lw=0,
               label=f"null 95% ({v['lab']})")
        ax.plot(x + off, s[ycol], "o", color=v["col"], ms=3, mec="white", mew=0.4, label=f"real ({v['lab']})")
    if lo_col:
        ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=45, ha="right")
    ax.set_xlabel("ΔFR bin (Hz)" if bt == "hzbin" else "ΔFR bin (%)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


for D in DURS:
    for bt in ("hzbin", "pctbin"):
        for name, args in (("dCa", ("mean_dCa", "null_lo", "null_hi", "Mean ΔCa per cell (z)", f"ΔCa per bin, {D:g} s")),
                           ("Pup", ("P_up", None, "null_P_up_hi", "P(up-event)", f"Up-events per bin, {D:g} s")),
                           ("Pdown", ("P_down", None, "null_P_down_hi", "P(down-event)", f"Down-events per bin, {D:g} s"))):
            fig, ax = plt.subplots(figsize=(2.4, 2.0))
            panel(ax, D, bt, *args)
            if name == "dCa":
                ax.legend(frameon=False, loc="upper left", handlelength=1.0)
            fig.tight_layout()
            save(fig, f"real_vs_null_{name}_{bt}_D{D:g}s")
            plt.close(fig)

# summary: real effect in units of null SD, old vs new (if new inflated significance, its points would sit above old)
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.1))
for ax, bt, lab in ((axes[0], "hzbin", "Hz bins"), (axes[1], "pctbin", "% bins")):
    w = cmp[cmp.bins == bt].pivot_table(index=["duration_s", "bin"], columns="method", values="effect_in_null_SD").dropna()
    for D, mk in zip(DURS, ("o", "s", "^")):
        s = w.loc[D]
        ax.plot(s["old"], s["new"], mk, ms=3, color=INK, mfc="none", mew=0.6, label=f"{D:g} s")
    lim = np.nanmax(np.abs(w.to_numpy())) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.5, ls=":")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Real effect, previous-window baseline\n(in SDs of its own null)")
    ax.set_ylabel("Real effect, 2-s baseline\n(in SDs of its own null)")
    ax.set_title(lab)
axes[0].legend(frameon=False, loc="upper left", handlelength=0.8)
fig.tight_layout()
save(fig, "effect_in_null_SD_old_vs_new")
plt.close(fig)
print("[SAVED]", OUT)
