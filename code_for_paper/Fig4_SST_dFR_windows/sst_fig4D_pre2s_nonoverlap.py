"""Fig. 4D, final version: |dFR| needed for a detectable calcium change vs window length.
Same analysis as notebook Part 10, but with the 2-s baseline (mean-to-mean) and non-overlapping windows averaged over
all layouts. Read-only on data. Output: BASE/fig4D_pre2s_nonoverlap.

Event (as Part 10): dCa = mean z(window) - mean z(2 s before) is z-scored against all windows of the same recording and
window length (recordings with >= 10 windows); up-event = z >= 2, down-event = z <= -2.
Model (as Part 10): P(event) = logistic(b0 + b_dFR * dFR + b_base * FR_pre), dFR and FR_pre relative to the same 2 s.
|dFR| needed for P = 0.5 / 0.8 = (logit(P) - b0 - b_base * median FR_pre) / b_dFR (median over all windows of that D).
Windows: as Part 10, only windows where % is defined (FR_pre >= 1 Hz), so the sample is the same as in Fig. S5.
Layouts (Part 14): span [start - 2 s, start + D) must not touch the last kept span; offsets k * D/2 -> 10 / 4 / 3
layouts. The model is fitted in each layout and the |dFR| needed is averaged over layouts.
95% CI: bootstrap over cells (canonical_cell_id), each resample using a random layout.
"""
from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
METHOD = os.environ.get("BASELINE_METHOD", "pre2s")   # "pre2s" (2 s before) or "prevwin" (previous window, length D)
assert METHOD in ("pre2s", "prevwin")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"   # tiled: only windows must not overlap
OUT = BASE / (("fig4D_pre2s_nonoverlap" if METHOD == "pre2s" else "fig4D_prevwin_nonoverlap") + ("_tiled" if TILED else ""))
COL = ({"y": "delta_ca_pre2s_z", "hz": "dFR_pre2s_hz", "pct": "pct_change_pre2s", "fr_pre": "fr_pre2s_hz"}
       if METHOD == "pre2s" else
       {"y": "auc_diff_per_s", "hz": "dFR_hz", "pct": "pct_change", "fr_pre": "baseline_FR_hz"})
OUT.mkdir(parents=True, exist_ok=True)
DURS = [0.5, 2.0, 5.0]
PRE, STEP_FRAC = 2.0, 0.5
EVENT_SD, MIN_WIN = 2.0, 10
P_LEVELS = (0.5, 0.8)
N_BOOT = 500
RNG = np.random.default_rng(0)
DIRS = {"up": ("is_event_up", "#b2182b"), "down": ("is_event_down", "#2166ac")}   # same colours as Part 10
INK, MUTED = "#222222", "#8c8c8c"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 6,
    "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "figure.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")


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


def logit_p(p):
    return np.log(p / (1 - p))


def needed(df, ycol, direction, base_med):
    """|dFR| needed for each P level; NaN if the dFR coefficient has the wrong sign or the fit fails."""
    try:
        m = smf.logit(f"{ycol} ~ dFR + fr_pre", data=df).fit(disp=0)
    except Exception:
        return {p: np.nan for p in P_LEVELS}, None
    b0, b_dfr, b_base = m.params["Intercept"], m.params["dFR"], m.params["fr_pre"]
    ok = b_dfr > 0 if direction == "up" else b_dfr < 0
    return {p: abs((logit_p(p) - b0 - b_base * base_med) / b_dfr) if ok else np.nan for p in P_LEVELS}, m


# ---------------- data ----------------
ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev[COL["y"]].notna()].copy()
g = ev.groupby(["folder", "duration_s"])[COL["y"]]
ev["n_rec"], ev["mu"], ev["sd"] = g.transform("size"), g.transform("mean"), g.transform("std")
ev = ev[(ev["n_rec"] >= MIN_WIN) & (ev["sd"] > 0)].copy()
z = (ev[COL["y"]] - ev["mu"]) / ev["sd"]
ev["is_event_up"], ev["is_event_down"] = (z >= EVENT_SD).astype(int), (z <= -EVENT_SD).astype(int)
ev["dFR"], ev["fr_pre"] = ev[COL["hz"]], ev[COL["fr_pre"]]
ev = ev[ev[COL["pct"]].notna() & ev["dFR"].notna()].copy()

rows, lay_rows = [], []
for D in DURS:
    allw = ev[ev["duration_s"] == D]
    base_med = float(allw["fr_pre"].median())
    ref = 0.0 if TILED else (PRE if METHOD == "pre2s" else D)   # length before the window that must not overlap
    n_lay = int(np.ceil((D + ref) / (D * STEP_FRAC) - 1e-9))
    L = [nonoverlap_subsample(allw, D, ref, k * D * STEP_FRAC) for k in range(n_lay)]
    by_cell = [{c: gg for c, gg in s.groupby("canonical_cell_id")} for s in L]
    for direction, (ycol, _) in DIRS.items():
        per_layout = []
        for k, s in enumerate(L):
            nd, m = needed(s, ycol, direction, base_med)
            per_layout.append(nd)
            lay_rows.append({"duration_s": D, "direction": direction, "layout": k, "n_windows": len(s),
                             "n_events": int(s[ycol].sum()),
                             "coef_dFR": m.params["dFR"] if m is not None else np.nan,
                             "coef_fr_pre": m.params["fr_pre"] if m is not None else np.nan,
                             **{f"dFR_needed_P{p:.1f}": nd[p] for p in P_LEVELS}})
        nd_all, m_all = needed(allw, ycol, direction, base_med)
        boot = {p: [] for p in P_LEVELS}
        for _ in range(N_BOOT):
            bc = by_cell[RNG.integers(n_lay)]
            cells = np.array(list(bc))
            bs = pd.concat([bc[c] for c in RNG.choice(cells, len(cells), replace=True)], ignore_index=True)
            nd, _ = needed(bs, ycol, direction, base_med)
            for p in P_LEVELS:
                boot[p].append(nd[p])
        row = {"duration_s": D, "direction": direction, "n_layouts": n_lay,
               "windows_per_layout": np.mean([len(s) for s in L]),
               "events_per_layout": np.mean([s[ycol].sum() for s in L]),
               "n_cells": allw["canonical_cell_id"].nunique(), "fr_pre_median_hz": base_med}
        for p in P_LEVELS:
            v = np.array([x[p] for x in per_layout], dtype=float)
            b = np.array(boot[p], dtype=float)
            b = b[np.isfinite(b)]
            row.update({f"dFR_needed_P{p:.1f}": np.nanmean(v), f"P{p:.1f}_layouts_valid": int(np.isfinite(v).sum()),
                        f"P{p:.1f}_layout_min": np.nanmin(v) if np.isfinite(v).any() else np.nan,
                        f"P{p:.1f}_layout_max": np.nanmax(v) if np.isfinite(v).any() else np.nan,
                        f"P{p:.1f}_ci_lo": np.percentile(b, 2.5) if len(b) else np.nan,
                        f"P{p:.1f}_ci_hi": np.percentile(b, 97.5) if len(b) else np.nan,
                        f"P{p:.1f}_boot_valid": len(b),
                        f"P{p:.1f}_all_windows": nd_all[p],
                        f"extra_spikes_P{p:.1f}": np.nanmean(v) * D})
        rows.append(row)
    print(f"D={D}: done")

summ = pd.DataFrame(rows)
summ.to_csv(OUT / "fig4D_dFR_needed_summary.csv", index=False)
pd.DataFrame(lay_rows).to_csv(OUT / "fig4D_dFR_needed_per_layout.csv", index=False)
pd.set_option("display.width", 250)
print(summ.round(2).to_string(index=False))


# ---------------- figures ----------------
def plot(ax, spikes=False):
    clipped = {}
    cap = 400 if spikes else 150   # y-axis cut; whiskers beyond it are clipped and their true upper limit is written
    for j, (direction, (_, col)) in enumerate(DIRS.items()):
        s = summ[summ["direction"] == direction]
        Ds = s["duration_s"].to_numpy()
        xs = Ds + (0.07 if j else -0.07)   # small horizontal offset: up left, down right
        f = Ds if spikes else np.ones_like(Ds)
        for p, ls in zip(P_LEVELS, ("-", "--")):
            y = s[f"dFR_needed_P{p:.1f}"].to_numpy() * f
            lo, hi = s[f"P{p:.1f}_ci_lo"].to_numpy() * f, s[f"P{p:.1f}_ci_hi"].to_numpy() * f
            for xi, h in zip(xs, hi):
                if h > cap:
                    clipped.setdefault((round(xi, 3), col), []).append(h)
            hi = np.minimum(hi, cap)
            ax.errorbar(xs, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], color=col, ls=ls,
                        marker="o", ms=3, lw=0.9, elinewidth=0.6, capsize=1.5, mec="white", mew=0.4,
                        label=f"{direction}, P = {p:.0%}")
    for j, ((xi, col), hs) in enumerate(sorted(clipped.items(), key=lambda kv: kv[0][0])):
        # true upper CI limits of whiskers cut at the axis top; one line per direction, stacked
        ax.text(min(x for x, _ in clipped), cap * (1.0 + 0.07 * j), "↑" + "/".join(f"{h:.0f}" for h in sorted(hs)),
                ha="left", va="bottom", fontsize=6, color=col)
    ax.set_xticks(DURS)
    ax.set_xticklabels([f"{D:g}" for D in DURS])
    ax.set_xlabel("Window length (s)")
    ax.set_ylim(0, cap * (1.12 + 0.07 * max(0, len(clipped) - 1)))
    if spikes:
        ax.set_ylabel("|Extra spikes| needed (|ΔFR| × D)")
        ax.set_title("Spike-count change needed")
    else:
        ax.set_ylabel("|ΔFR| needed (Hz)")
        ax.set_title("FR change needed for a calcium event")
    ax.legend(frameon=False, loc="upper right", handlelength=2.2)


for name, spikes in (("fig4D_dFR_needed_vs_window", False), ("fig4D_extra_spikes_needed_vs_window", True)):
    fig, ax = plt.subplots(figsize=(2.2, 2.0))
    plot(ax, spikes)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)
print("[SAVED]", OUT)
