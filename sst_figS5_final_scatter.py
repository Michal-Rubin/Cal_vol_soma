"""Fig. S5 final set: dCa vs dFR scatter, Hz and %, previous-window baseline, non-overlapping windows. Read-only on data.
Points: layout 1 (offset 0) of the non-overlap layouts (a scatter cannot be averaged over layouts).
r and slope written in each panel: mean over all 4 layouts [min-max]. Same windows for Hz and % (% defined).
Output: BASE/figS5_final_prevwin/H_scatter_{hz,pct}_D*.svg + H_scatter_stats.csv
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import linregress

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"   # tiled: only windows must not overlap
OUT = BASE / ("figS5_final_prevwin" + ("_tiled" if TILED else ""))
N_LAY = 2 if TILED else 4
DURS = [0.5, 2.0, 5.0]
INK, MUTED = "#222222", "#8c8c8c"
PAL = ["#2166ac", "#4393c3", "#92c5de", "#999999", "#f4a582", "#d6604d", "#b2182b"]   # same as Fig. 4c
BINS = {"hz": ("dFR_hz", [-np.inf, -17.5, -10, -2.5, 2.5, 10, 17.5, np.inf], (-60, 60), "ΔFR vs previous window (Hz)"),
        "pct": ("pct_change", [-np.inf, -50, -20, -10, 10, 20, 50, np.inf], (-100, 400),
                "ΔFR vs previous window (%)")}
YLIM = (-8, 8)
PANEL = (37.988 / 25.4, 31.868 / 25.4)   # 37.988 x 31.868 mm, same as A, B/C
FIXED = dict(left=0.36 / PANEL[0], right=1 - 0.10 / PANEL[0], bottom=0.30 / PANEL[1], top=1 - 0.21 / PANEL[1])
plt.rcParams.update({
    "font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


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


ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["auc_diff_per_s"].notna() & ev["dFR_hz"].notna()
        & ev["pct_change"].notna()].copy()
rows = []
for D in DURS:
    allw = ev[ev["duration_s"] == D]
    L = [nonoverlap_subsample(allw, D, 0.0 if TILED else D, k * D * 0.5) for k in range(N_LAY)]
    for key, (col, edges, xlim, xlab) in BINS.items():
        fits = [linregress(s[col], s["auc_diff_per_s"]) for s in L]
        r = np.array([f.rvalue for f in fits])
        sl = np.array([f.slope for f in fits])
        s0, f0 = L[0], fits[0]
        n_out = int(((s0[col] < xlim[0]) | (s0[col] > xlim[1]) | (s0["auc_diff_per_s"] < YLIM[0])
                     | (s0["auc_diff_per_s"] > YLIM[1])).sum())
        rows.append({"duration_s": D, "x": key, "n_layouts": N_LAY, "n_windows_layout1": len(s0),
                     "n_windows_per_layout": np.mean([len(s) for s in L]), "r_mean": r.mean(), "r_min": r.min(),
                     "r_max": r.max(), "slope_mean": sl.mean(), "slope_min": sl.min(), "slope_max": sl.max(),
                     "n_points_outside_axes_layout1": n_out})
        fig, ax = plt.subplots(figsize=PANEL)
        b = pd.cut(s0[col], edges, labels=False)
        for i, c in enumerate(PAL):
            m = b == i
            ax.scatter(s0.loc[m, col], s0.loc[m, "auc_diff_per_s"], s=1.5, color=c, lw=0, rasterized=True)
        xr = np.array([s0[col].min(), s0[col].max()])   # fit line over the full data range
        ax.plot(xr, f0.intercept + f0.slope * xr, color=INK, lw=0.9)
        ax.axhline(0, color=MUTED, lw=0.4, ls=":")
        ax.axvline(0, color=MUTED, lw=0.4, ls=":")
        ax.set_xlim(*xlim)
        if key == "hz":
            tk = np.arange(-60, 61, 10)   # tick every 10 Hz, number every 20 (all 13 numbers overlap at 6 pt)
            ax.set_xticks(tk)
            ax.set_xticklabels([f"{t:d}".replace("-", "−") if t % 20 == 0 else "" for t in tk])
        ax.set_ylim(YLIM[0], YLIM[1] + 1)   # no text in the panel -> no headroom needed
        ax.set_yticks([-8, -4, 0, 4, 8])
        ax.set_xlabel(xlab)
        ax.set_ylabel("ΔCa vs previous window (z)")
        ax.set_title(f"{D:g} s")
        fig.subplots_adjust(**FIXED)   # same canvas/axes box as A, B/C
        name = f"H_scatter_{key}_D{D:g}s"
        for ext in ("svg", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=600)
        fig.savefig(OUT / f"{name}.png", dpi=600)
        plt.close(fig)
st = pd.DataFrame(rows)
st.to_csv(OUT / "H_scatter_stats.csv", index=False)
print(st.round(3).to_string(index=False))
