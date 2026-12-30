"""Sanity check: does the 2-s baseline (vs the previous-window baseline) change single windows in a way that could make
noise look like signal (or hide signal)? Read-only on data. Output: BASE/baseline_check_examples.

For each window length D (0.5, 2, 5 s): diff = dCa(2-s baseline) - dCa(previous window), where
  dCa(previous window) = auc_diff_per_s = mean z(window) - mean z(previous window of length D)   [old measure]
  dCa(2-s baseline)    = delta_ca_pre2s_z = mean z(window) - mean z(2 s before window start)   [new measure]
Groups by |diff| within D: large = top 5%, medium = 45th-55th percentile, small = bottom 5%; 10 random windows each
(fixed seed) -> 90 windows. For each window: the calcium z trace and FR trace around the window with both baseline
periods and their means, plus mini dCa-vs-dFR scatters for both definitions with the window highlighted.
"""
import json
import os
from pathlib import Path

os.environ["SST_DURATIONS"] = "0.5,2,5"
os.environ["SST_OUT_SUBDIR"] = "windows_0.5_2_5"
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "SST_FR_calcium_per_cell_response.ipynb", encoding="utf-8"))
g = {"__name__": "__main__"}
exec(compile("".join(nb["cells"][1]["source"]), "nb_cell1", "exec"), g)   # loads cell_data (read-only)
cell_data = g["cell_data"]
import matplotlib.pyplot as plt

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "baseline_check_examples"
OUT.mkdir(parents=True, exist_ok=True)
DURS, PRE, N_PER = [0.5, 2.0, 5.0], 2.0, 10
GROUPS = {"large": (95, 100), "medium": (45, 55), "small": (0, 5)}
RNG = np.random.default_rng(7)
C_OLD, C_NEW, C_WIN, INK, MUTED = "#e08214", "#1f4e8c", "#f2d16b", "#222222", "#8c8c8c"
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "figure.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["delta_ca_pre2s_z"].notna() & ev["auc_diff_per_s"].notna()].copy()
ev["diff"] = ev["delta_ca_pre2s_z"] - ev["auc_diff_per_s"]
ev["absdiff"] = ev["diff"].abs()

# ---------- selection + overall summary ----------
sel, summ = [], []
for D in DURS:
    s = ev[ev["duration_s"] == D]
    q = {k: np.percentile(s["absdiff"], v) for k, v in GROUPS.items()}
    sign_flip = np.mean(np.sign(s["delta_ca_pre2s_z"]) != np.sign(s["auc_diff_per_s"]))
    summ.append({"duration_s": D, "n_windows": len(s), "absdiff_median": s["absdiff"].median(),
                 "absdiff_p95": np.percentile(s["absdiff"], 95), "r_old_new": np.corrcoef(s["auc_diff_per_s"], s["delta_ca_pre2s_z"])[0, 1],
                 "frac_sign_flip": sign_flip, "sd_old": s["auc_diff_per_s"].std(), "sd_new": s["delta_ca_pre2s_z"].std()})
    for grp, (lo, hi) in GROUPS.items():
        pool = s[(s["absdiff"] >= np.percentile(s["absdiff"], lo)) & (s["absdiff"] <= np.percentile(s["absdiff"], hi))]
        pick = pool.loc[RNG.choice(pool.index, min(N_PER, len(pool)), replace=False)]
        sel.append(pick.assign(group=grp, group_range=f"|diff| {np.percentile(s['absdiff'], lo):.3f}-{np.percentile(s['absdiff'], hi):.3f} z"))
sel = pd.concat(sel)
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "baseline_difference_summary.csv", index=False)
pd.set_option("display.width", 220)
print(summ.round(3).to_string(index=False))

scatter_bg = {D: ev[ev["duration_s"] == D].sample(min(3000, (ev["duration_s"] == D).sum()), random_state=0) for D in DURS}


def segment(folder, t0, D):
    d = cell_data[folder]
    t, z, fr, fs = d["t_ca"], d["z"], d["fr"], d["fs"]
    s = int(np.searchsorted(t, t0))
    nD, nP = max(1, int(round(D * fs))), max(1, int(round(PRE * fs)))
    m = {"win": np.nanmean(z[s:s + nD]), "prev": np.nanmean(z[max(0, s - nD):s]), "pre2": np.nanmean(z[max(0, s - nP):s]),
         "fr_win": np.nanmean(fr[s:s + nD]), "fr_prev": np.nanmean(fr[max(0, s - nD):s]), "fr_pre2": np.nanmean(fr[max(0, s - nP):s])}
    pad = 1.0
    a, b = np.searchsorted(t, t0 - max(D, PRE) - pad), np.searchsorted(t, t0 + D + pad)
    return t[a:b] - t0, z[a:b], fr[a:b], m


def draw(fig, gs, r, title=True):
    D, t0 = r["duration_s"], r["window_start_time_s"]
    tt, z, fr, m = segment(r["folder"], t0, D)
    axc = fig.add_subplot(gs[0, 0])
    axf = fig.add_subplot(gs[1, 0], sharex=axc)
    for ax in (axc, axf):
        ax.axvspan(0, D, color=C_WIN, alpha=0.35, lw=0)
        ax.axvspan(-D, 0, color=C_OLD, alpha=0.12, lw=0)
        ax.axvspan(-PRE, 0, ymin=0, ymax=0.06, color=C_NEW, alpha=0.8, lw=0)   # 2-s baseline marked as a bar
    axc.plot(tt, z, color=INK, lw=0.6)
    axc.hlines(m["prev"], -D, 0, color=C_OLD, lw=1.2)
    axc.hlines(m["pre2"], -PRE, 0, color=C_NEW, lw=1.2, ls=(0, (2, 1)))
    axc.hlines(m["win"], 0, D, color=INK, lw=1.2)
    axc.set_ylabel("Ca (z)")
    axc.tick_params(labelbottom=False)
    axf.plot(tt, fr, color=MUTED, lw=0.6)
    axf.hlines(m["fr_prev"], -D, 0, color=C_OLD, lw=1.2)
    axf.hlines(m["fr_pre2"], -PRE, 0, color=C_NEW, lw=1.2, ls=(0, (2, 1)))
    axf.hlines(m["fr_win"], 0, D, color=INK, lw=1.2)
    axf.set_ylabel("FR (Hz)")
    axf.set_xlabel("Time from window start (s)")
    if title:
        axc.set_title(f"{r['group']} | {Path(r['folder']).parts[-4]}/{Path(r['folder']).parts[-1]} t={t0:.1f}s",
                      fontsize=6, loc="left")
    bg = scatter_bg[D]
    for j, (xc, yc, col, lab) in enumerate((("dFR_hz", "auc_diff_per_s", C_OLD, "prev. window"),
                                            ("dFR_pre2s_hz", "delta_ca_pre2s_z", C_NEW, "2-s baseline"))):
        ax = fig.add_subplot(gs[:, 1 + j])
        ax.scatter(bg[xc], bg[yc], s=0.5, color=col, alpha=0.25, lw=0, rasterized=True)
        ax.scatter([r[xc]], [r[yc]], s=14, color="#d7191c", edgecolor="white", lw=0.4, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.4)
        ax.axvline(0, color=MUTED, lw=0.4)
        ax.set_xlim(-40, 40)
        ax.set_ylim(-6, 6)
        ax.set_xlabel("ΔFR (Hz)")
        if j == 0:
            ax.set_ylabel("ΔCa (z)")
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.03, 0.97, f"{lab}\nΔCa {r[yc]:+.2f}\nΔFR {r[xc]:+.1f}", transform=ax.transAxes, va="top", fontsize=6,
                color=col)


# ---------- one mini figure per window ----------
rows_out = []
for D in DURS:
    for grp in GROUPS:
        sub = sel[(sel["duration_s"] == D) & (sel["group"] == grp)].reset_index(drop=True)
        for i, r in sub.iterrows():
            fig = plt.figure(figsize=(3.6, 1.7))
            gs = fig.add_gridspec(2, 3, width_ratios=[1.6, 1, 1], height_ratios=[1.4, 1], wspace=0.6, hspace=0.12)
            draw(fig, gs, r)
            name = f"D{D:g}s_{grp}_{i + 1:02d}"
            fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
            fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
            rows_out.append({"file": name, **r[["duration_s", "group", "group_range", "folder", "canonical_cell_id",
                                                "window_start_time_s", "auc_diff_per_s", "delta_ca_pre2s_z", "diff",
                                                "dFR_hz", "dFR_pre2s_hz", "pct_change", "pct_change_pre2s",
                                                "abs_dfr_bin"]].to_dict()})
        # contact sheet for this D x group
        fig = plt.figure(figsize=(7.4, 9.0))
        outer = fig.add_gridspec(5, 2, wspace=0.25, hspace=0.55)
        for i, r in sub.iterrows():
            inner = outer[i // 2, i % 2].subgridspec(2, 3, width_ratios=[1.6, 1, 1], height_ratios=[1.4, 1],
                                                     wspace=0.6, hspace=0.12)
            draw(fig, inner, r)
        fig.suptitle(f"{D:g} s windows — {grp} difference between baselines ({sub['group_range'].iloc[0]}). "
                     "Yellow = window; orange = previous window (old baseline); blue bar/dashed = 2 s before (new)",
                     fontsize=8, y=0.995)
        fig.savefig(OUT / f"sheet_D{D:g}s_{grp}.png", dpi=200, bbox_inches="tight")
        fig.savefig(OUT / f"sheet_D{D:g}s_{grp}.svg", bbox_inches="tight")
        plt.close(fig)
    print(f"D={D}: done")
pd.DataFrame(rows_out).to_csv(OUT / "selected_windows.csv", index=False)

# group-level comparison of the selected windows (does the larger difference push windows towards / away from 0?)
gsum = sel.groupby(["duration_s", "group"]).apply(lambda s: pd.Series({
    "mean_abs_old": s["auc_diff_per_s"].abs().mean(), "mean_abs_new": s["delta_ca_pre2s_z"].abs().mean(),
    "n_new_larger": int((s["delta_ca_pre2s_z"].abs() > s["auc_diff_per_s"].abs()).sum()),
    "n_sign_flip": int((np.sign(s["delta_ca_pre2s_z"]) != np.sign(s["auc_diff_per_s"])).sum())})).reset_index()
gsum.to_csv(OUT / "selected_group_summary.csv", index=False)
print(gsum.round(2).to_string(index=False))
print("[SAVED]", OUT)


# ---------- grid figure per window length: 3 rows (large / medium / small difference) x 10 traces ----------
def grid_trace(ax, r):
    D, t0 = r["duration_s"], r["window_start_time_s"]
    tt, z, fr, m = segment(r["folder"], t0, D)
    ax.axvspan(0, D, color=C_WIN, alpha=0.45, lw=0)
    ax.axvspan(-D, 0, color=C_OLD, alpha=0.15, lw=0)
    ax.plot(tt, z, color=INK, lw=0.5)
    ax.hlines(m["prev"], -D, 0, color=C_OLD, lw=1.1)
    ax.hlines(m["pre2"], -PRE, 0, color=C_NEW, lw=1.1, ls=(0, (2, 1)))
    ax.hlines(m["win"], 0, D, color=INK, lw=1.1)
    ax.text(0.02, 0.98, f"old {r['auc_diff_per_s']:+.1f}", transform=ax.transAxes, va="top", ha="left",
            fontsize=6, color=C_OLD)
    ax.text(0.02, 0.84, f"new {r['delta_ca_pre2s_z']:+.1f}", transform=ax.transAxes, va="top", ha="left",
            fontsize=6, color=C_NEW)
    ax.set_xlim(tt[0], tt[-1])
    ax.tick_params(length=1.5, pad=1, labelsize=6)
    ylo, yhi = np.nanmin(z), np.nanmax(z)
    ax.set_ylim(ylo - 0.05 * (yhi - ylo), yhi + 0.45 * (yhi - ylo))   # headroom for the two numbers


ROW_LAB = {"large": "Large difference\n(top 5%)", "medium": "Medium difference\n(45-55th pct)",
           "small": "Small difference\n(bottom 5%)"}
for D in DURS:
    fig, axes = plt.subplots(3, 10, figsize=(8.2, 4.3), sharex=True)
    for i, grp in enumerate(GROUPS):
        sub = sel[(sel["duration_s"] == D) & (sel["group"] == grp)].reset_index(drop=True)
        for j in range(10):
            ax = axes[i, j]
            if j < len(sub):
                grid_trace(ax, sub.iloc[j])
            else:
                ax.set_axis_off()
        axes[i, 0].set_ylabel(ROW_LAB[grp] + "\nCa (z)", fontsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_WIN, alpha=0.45), plt.Line2D([], [], color=C_OLD, lw=1.1),
               plt.Line2D([], [], color=C_NEW, lw=1.1, ls=(0, (2, 1))), plt.Line2D([], [], color=INK, lw=1.1)]
    fig.legend(handles, ["window", "mean of previous window (old baseline)", "mean of 2 s before (new baseline)",
                         "mean in window"], loc="lower center", ncol=4, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{D:g} s windows: calcium traces of the 30 example windows (ΔCa old / new in z, top left)",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.6, w_pad=0.3)
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"grid_traces_D{D:g}s.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"grid_traces_D{D:g}s.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
print("[SAVED] grid figures")
