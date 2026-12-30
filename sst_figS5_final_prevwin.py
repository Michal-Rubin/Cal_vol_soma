"""Final Fig. S5 set, previous-window baseline, non-overlapping windows (all layouts averaged). Read-only on data.
Output: BASE/figS5_final_prevwin (one SVG per panel + PDF/PNG, Arial: titles 8 pt, all other text 6 pt).

A  P(calcium event) vs dFR (Part 10 model): fitted in each layout, curve and binned rates averaged over layouts;
   95% CI = cell bootstrap, random layout per resample. Baseline (FR_prev) coefficient: layout mean + bootstrap CI.
B/C matched pairs (Part 9, cross-cell, matched on Hz / on %): per low-FR cell, mean dCa of its low and high partner
   windows per layout, averaged over layouts; Wilcoxon on the per-cell difference (same numbers as
   matched_prevwin/C_nonoverlap_all_layouts/combined_over_layouts_summary.csv).
D  circular-shift null (baseline_null_check, previous-window rows): real dFR coefficient in null SDs; false-positive rate.
E  all windows vs non-overlapping (nonoverlap_stats/nonoverlap_summary.csv, old_prev_window rows): slope and r.
F  baseline robustness: r(Hz) - r(%) and dAIC(Hz vs %) for previous-window vs 2-s baseline (figS5_* CSVs).
G  schematic of the non-overlap layouts (copy of nonoverlap_layouts_diagram.svg).
"""
from pathlib import Path
import os
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"   # tiled: only windows must not overlap
SUF = "_tiled" if TILED else ""
SEL = (lambda D: 0.0) if TILED else (lambda D: D)   # length before the window that must not overlap
N_LAY = 2 if TILED else 4
OUT = BASE / ("figS5_final_prevwin" + SUF)
OUT.mkdir(parents=True, exist_ok=True)
DURS = [0.5, 2.0, 5.0]
EVENT_SD, MIN_WIN, N_BOOT, MIN_BIN = 2.0, 10, 500, 20
RNG = np.random.default_rng(0)
UP, DOWN, INK, MUTED = "#b2182b", "#2166ac", "#222222", "#8c8c8c"
HZ, PCT, PRE2S = "#1f4e8c", "#e08214", "#7fa3d1"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


PANEL = (37.988 / 25.4, 31.868 / 25.4)   # A, B/C and H panels: 37.988 x 31.868 mm
FIXED = dict(left=0.36 / PANEL[0], right=1 - 0.10 / PANEL[0], bottom=0.30 / PANEL[1], top=1 - 0.21 / PANEL[1])   # B/C and H panels: identical canvas and axes box


def save(fig, name, fixed=False):
    if fixed:
        fig.subplots_adjust(**FIXED)
    else:
        fig.tight_layout()
    bb = None if fixed else "tight"
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches=bb)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches=bb)
    plt.close(fig)


def nonoverlap_subsample(df, D, ref_len, offset):
    """Identical to Part 14 (notebook)."""
    keep = []
    for _, g in df.groupby("folder", sort=False):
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


# ======================= A: P(event) vs dFR =======================
ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["auc_diff_per_s"].notna()].copy()
g = ev.groupby(["folder", "duration_s"])["auc_diff_per_s"]
ev["n_rec"], ev["mu"], ev["sd"] = g.transform("size"), g.transform("mean"), g.transform("std")
ev = ev[(ev["n_rec"] >= MIN_WIN) & (ev["sd"] > 0)].copy()
zz = (ev["auc_diff_per_s"] - ev["mu"]) / ev["sd"]
ev["up"], ev["down"] = (zz >= EVENT_SD).astype(int), (zz <= -EVENT_SD).astype(int)
ev["dFR"], ev["fr_pre"] = ev["dFR_hz"], ev["baseline_FR_hz"]
ev = ev[ev["pct_change"].notna() & ev["dFR"].notna()].copy()   # same sample as fig4D_prevwin_nonoverlap
YTOP = 0.6
EDGES = np.arange(-30, 32.6, 2.5)
CEN = (EDGES[:-1] + EDGES[1:]) / 2


def fit(df, y):
    try:
        return smf.logit(f"{y} ~ dFR + fr_pre", data=df).fit(disp=0).params
    except Exception:
        return None


def curve(par, xg, base_med):
    return 1 / (1 + np.exp(-(par["Intercept"] + par["dFR"] * xg + par["fr_pre"] * base_med)))


def bin_rate(df, y):
    b = pd.cut(df["dFR"], EDGES, labels=False)
    gr = df.groupby(b)[y].agg(["mean", "size"])
    out = np.full(len(CEN), np.nan)
    ok = gr["size"] >= MIN_BIN
    out[gr.index[ok].astype(int)] = gr["mean"][ok]
    return out


a_rows = []
for D in DURS:
    allw = ev[ev["duration_s"] == D]
    base_med = float(allw["fr_pre"].median())
    L = [nonoverlap_subsample(allw, D, SEL(D), k * D * 0.5) for k in range(N_LAY)]
    by_cell = [{c: gg for c, gg in s.groupby("canonical_cell_id")} for s in L]
    xg = np.linspace(*np.nanpercentile(allw["dFR"], [1, 99]), 200)
    fig, ax = plt.subplots(figsize=PANEL)
    txt = []
    for dname, y, col in (("up", "up", UP), ("down", "down", DOWN)):
        pars = [fit(s, y) for s in L]
        curves = np.array([curve(p, xg, base_med) for p in pars if p is not None])
        rates = np.array([bin_rate(s, y) for s in L])
        bc_curve, bc_rate, bc_base = [], [], []
        for _ in range(N_BOOT):
            bc = by_cell[RNG.integers(N_LAY)]
            cells = np.array(list(bc))
            bs = pd.concat([bc[c] for c in RNG.choice(cells, len(cells), replace=True)], ignore_index=True)
            p = fit(bs, y)
            bc_rate.append(bin_rate(bs, y))
            if p is not None:
                bc_curve.append(curve(p, xg, base_med))
                bc_base.append(p["fr_pre"])
        bc_rate = np.array(bc_rate)
        m_rate = np.nanmean(rates, axis=0)
        lo, hi = np.nanpercentile(bc_rate, 2.5, axis=0), np.nanpercentile(bc_rate, 97.5, axis=0)
        ok = np.isfinite(m_rate) & (np.isfinite(rates).sum(axis=0) == N_LAY)
        band = np.minimum(np.percentile(bc_curve, [2.5, 97.5], axis=0), YTOP)   # band cut at the top tick
        hi = np.minimum(hi, YTOP)
        ax.fill_between(xg, *band, color=col, alpha=0.15, lw=0)
        line, = ax.plot(xg, curves.mean(axis=0), color=col, lw=1.0)
        ax.errorbar(CEN[ok], m_rate[ok], yerr=[np.clip(m_rate[ok] - lo[ok], 0, None),
                                               np.clip(hi[ok] - m_rate[ok], 0, None)],
                    fmt="o", color=col, ms=2.2, elinewidth=0.5, capsize=1, mec="white", mew=0.3)
        bb = np.array([p["fr_pre"] for p in pars if p is not None])
        blo, bhi = np.percentile(bc_base, [2.5, 97.5])
        txt.append((line, f"{dname}  {bb.mean():+.3f} [{blo:+.3f}, {bhi:+.3f}]"))
        a_rows.append({"duration_s": D, "direction": dname, "n_windows_per_layout": np.mean([len(s) for s in L]),
                       "n_events_per_layout": np.mean([s[y].sum() for s in L]),
                       "coef_dFR_mean": np.mean([p["dFR"] for p in pars if p is not None]),
                       "coef_baseline_mean": bb.mean(), "coef_baseline_ci_lo": blo, "coef_baseline_ci_hi": bhi,
                       "fr_pre_median_hz": base_med})
    ax.axvline(0, color=MUTED, lw=0.4, ls=":")
    ax.set_xlim(-25, 25)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_ylim(0, YTOP)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("ΔFR vs previous window (Hz)")
    ax.set_ylabel("P(calcium event)")
    ax.set_title(f"{D:g} s")
    # no legend / coefficient text in the panel (red = up, blue = down; coefficients in A_P_event_model.csv)
    save(fig, f"A_P_event_vs_dFR_D{D:g}s", fixed=True)
    print(f"A D={D}: done")
try:
    pd.DataFrame(a_rows).to_csv(OUT / "A_P_event_model.csv", index=False)
except PermissionError:   # file open elsewhere (e.g. Excel): keep the old copy, numbers are unchanged
    print("[WARN] A_P_event_model.csv is open elsewhere - not overwritten")

# ======================= B/C: matched pairs, per cell =======================
LROOT = BASE / ("matched_prevwin" + SUF) / "C_nonoverlap_all_layouts"
pairs = pd.concat([pd.read_csv(LROOT / f"layout_{k}" / "sst_fr_calcium_matched_pairs.csv").assign(layout=k)
                   for k in range(N_LAY)], ignore_index=True)
pairs = pairs[pairs["design"] == "cross_cell"]
lo_thr = pairs["trace_mean_FR_hz_low"].max()
hi_thr = pairs["trace_mean_FR_hz_high"].min()
bc_rows = []
for tag, key, title in (("B", "dFR_hz", "matched on ΔFR (Hz)"), ("C", "pct_change", "matched on ΔFR (%)")):
    for D in DURS:
        p = pairs[(pairs["match_key"] == key) & (pairs["duration_s"] == D)]
        per = (p.groupby(["layout", "folder_low"])[["auc_diff_per_s_low", "auc_diff_per_s_high"]].mean()
               .groupby("folder_low").mean())
        diff = per["auc_diff_per_s_high"] - per["auc_diff_per_s_low"]
        n = len(per)
        d = diff.mean() / diff.std(ddof=1) if n > 1 else np.nan
        pv = wilcoxon(diff).pvalue if n >= 5 else np.nan
        bc_rows.append({"panel": tag, "match_key": key, "duration_s": D, "n_cells": n,
                        "mean_pairs_per_layout": len(p) / p["layout"].nunique(), "mean_low": per.iloc[:, 0].mean(),
                        "mean_high": per.iloc[:, 1].mean(), "mean_diff": diff.mean(), "d_cells": d,
                        "wilcoxon_p_cells": pv})
        fig, ax = plt.subplots(figsize=PANEL)   # same size as the H scatter panels
        for lo_v, hi_v in per.to_numpy():
            ax.plot([0, 1], [lo_v, hi_v], color="#bdbdbd", lw=0.5)
        ax.scatter(np.zeros(n), per.iloc[:, 0], s=5, color=MUTED, lw=0, zorder=3)
        ax.scatter(np.ones(n), per.iloc[:, 1], s=5, color=MUTED, lw=0, zorder=3)
        ax.plot([0, 1], per.mean().to_numpy(), color=INK, lw=1.2, marker="o", ms=3, zorder=4)
        ax.axhline(0, color=MUTED, lw=0.4, ls=":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"low-FR cells\n(≤ {lo_thr:.1f} Hz)", f"high-FR cells\n(≥ {hi_thr:.1f} Hz)"])
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylabel("ΔCa vs previous window (z)")
        ax.set_title(f"{D:g} s")
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.7 * (y1 - y0))
        ax.text(0.02, 0.98, f"{title}\nn = {n} cells\nd = {d:.2f}, p = {pv:.3g}", transform=ax.transAxes,
                va="top", fontsize=6)
        save(fig, f"{tag}_matched_{'hz' if key == 'dFR_hz' else 'pct'}_D{D:g}s", fixed=True)
bc = pd.DataFrame(bc_rows)
bc.to_csv(OUT / "BC_matched_per_cell.csv", index=False)
print(bc.round(3).to_string(index=False))

# ======================= D: circular-shift null =======================
NULL = BASE / "baseline_null_check"
cc = pd.read_csv(NULL / "real_vs_null_detection_coef.csv")
cc = cc[cc["method"] == "old"].sort_values("duration_s")
fig, ax = plt.subplots(figsize=(1.6, 1.8))
ax.bar(range(3), cc["coef_in_null_SD"], color=HZ, width=0.55)
ax.axhline(1.96, color=MUTED, lw=0.6, ls="--")
ax.text(2.75, 1.96, "1.96", va="center", ha="left", fontsize=6, color=MUTED)
ax.set_xlim(-0.5, 2.7)
ax.text(0.5, 1.0, f"permutation p {'< 0.005' if (cc['p_perm'] == 0).all() else 'see CSV'} at every D (200 shifts)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
ax.set_xticks(range(3))
ax.set_xticklabels([f"{D:g}" for D in cc["duration_s"]])
ax.set_xlabel("Window length (s)")
ax.set_ylabel("Real ΔFR coefficient (null SDs)")
ax.set_title("Shuffled-timing null")
ax.set_ylim(0, cc["coef_in_null_SD"].max() * 1.15)
ax.set_title("Shuffled-timing null", pad=10)
save(fig, "D_null_dFR_coefficient")

nb = pd.read_csv(NULL / "null_bins_all_shifts.csv")
nb = nb[(nb["method"] == "old") & nb["p"].notna()]
fpr = nb.groupby(["duration_s", "bins", "shift"])["p"].apply(lambda x: np.mean(x < 0.05)).reset_index()
fig, ax = plt.subplots(figsize=(1.6, 1.8))
for j, (bt, col, lab) in enumerate((("hzbin", HZ, "Hz bins"), ("pctbin", PCT, "% bins"))):
    s = fpr[fpr["bins"] == bt].groupby("duration_s")["p"]
    m = s.mean()
    se = s.std(ddof=1) / np.sqrt(s.size())
    ax.errorbar(np.arange(3) + (j - 0.5) * 0.2, m.values, yerr=1.96 * se.values, fmt="o", color=col, ms=3,
                elinewidth=0.6, capsize=1.5, label=lab)
ax.axhline(0.05, color=MUTED, lw=0.6, ls="--")
ax.set_xticks(range(3))
ax.set_xticklabels([f"{D:g}" for D in DURS])
ax.set_xlabel("Window length (s)")
ax.set_ylabel("Fraction of bins with p < 0.05")
ax.set_title("False positives under null")
ax.set_ylim(0, 0.12)
ax.legend(frameon=False, loc="upper right")
save(fig, "D_null_false_positive_rate")

# ======================= E: all windows vs non-overlapping =======================
if TILED:   # computed here for the tiled layouts (strict: Part 14 summary)
    e_rows = []
    for D in DURS:
        allw = ev[ev["duration_s"] == D]
        L = [nonoverlap_subsample(allw, D, SEL(D), k * D * 0.5) for k in range(N_LAY)]
        sr = lambda d: (np.polyfit(d["dFR"], d["auc_diff_per_s"], 1)[0], np.corrcoef(d["dFR"], d["auc_diff_per_s"])[0, 1])
        a, v = sr(allw), np.array([sr(s) for s in L])
        e_rows.append({"duration_s": D, "slope_all": a[0], "r_all": a[1],
                       **{f"{w}_nonoverlap_{st}": fn(v[:, i]) for i, w in enumerate(("slope", "r"))
                          for st, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))}})
    ns = pd.DataFrame(e_rows)
    ns.to_csv(OUT / "E_all_vs_nonoverlap.csv", index=False)
else:
    ns = pd.read_csv(BASE / "nonoverlap_stats" / "nonoverlap_summary.csv")
    ns = ns[ns["version"] == "old_prev_window"].sort_values("duration_s")
for what, lab in (("slope", "Slope (z per Hz)"), ("r", "Pearson r (ΔCa vs ΔFR)")):
    fig, ax = plt.subplots(figsize=(1.6, 1.8))
    x = np.arange(3)
    ax.scatter(x - 0.1, ns[f"{what}_all"], s=12, color=MUTED, label="all windows", zorder=3)
    mn = ns[f"{what}_nonoverlap_mean"].to_numpy()
    ax.errorbar(x + 0.1, mn, yerr=[mn - ns[f"{what}_nonoverlap_min"], ns[f"{what}_nonoverlap_max"] - mn],
                fmt="o", color=HZ, ms=3, elinewidth=0.6, capsize=1.5, label="non-overlapping\n(mean, layout range)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{D:g}" for D in DURS])
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel(lab)
    ax.set_title("Overlap correction")
    ax.set_ylim(0, ns[f"{what}_nonoverlap_max"].max() * 1.6)
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"E_all_vs_nonoverlap_{what}")

# ======================= F: robustness to the baseline =======================
for kind in ("r", "dAIC"):
    fig, ax = plt.subplots(figsize=(1.6, 1.8))
    for j, (m, col, lab) in enumerate((("prevwin", HZ, "previous window"), ("pre2s", PRE2S, "2 s before"))):
        if kind == "r":
            t = pd.read_csv(BASE / f"figS5_{m}_nonoverlap{SUF}" / "panel_r_hz_vs_pct.csv").sort_values("duration_s")
            y, lo, hi = t["r_diff"].to_numpy(), t["r_diff_lo"].to_numpy(), t["r_diff_hi"].to_numpy()
        else:
            t = pd.read_csv(BASE / f"figS5_{m}_nonoverlap{SUF}" / "panel_dAIC.csv")
            t = t[t["comparison"] == "Hz vs %"].sort_values("duration_s")
            y, lo, hi = t["dAIC_mean"].to_numpy(), t["ci_lo_cell_boot"].to_numpy(), t["ci_hi_cell_boot"].to_numpy()
        ax.errorbar(np.arange(3) + (j - 0.5) * 0.2, y, yerr=[y - lo, hi - y], fmt="o", color=col, ms=3,
                    elinewidth=0.6, capsize=1.5, label=lab)
    ax.axhline(0, color=MUTED, lw=0.6, ls=":")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{D:g}" for D in DURS])
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel("r(Hz) − r(%)" if kind == "r" else "ΔAIC (% − Hz model)")
    ax.set_title("Baseline choice")
    ax.set_ylim(-0.1 * hi.max(), 1.6 * hi.max())
    ax.legend(frameon=False, loc="upper left", title="baseline", title_fontsize=6)
    save(fig, f"F_baseline_robustness_{kind}")

# ======================= G: schematic =======================
for ext in ("svg", "png") if not TILED else ():   # schematic shows the strict rule
    shutil.copy(BASE / f"nonoverlap_layouts_diagram.{ext}", OUT / f"G_nonoverlap_layouts_diagram.{ext}")
print("[SAVED]", OUT)
