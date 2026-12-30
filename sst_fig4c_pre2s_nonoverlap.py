"""Fig. 4c, final version: mean calcium trace per FR-change bin (Hz bins and % bins), per window length.
Same figure as notebook Part 3 (cells 7-8), but consistent with the final analysis:
  * bins use the 2-s baseline: dFR = FR(window) - mean FR(2 s before); % = 100 * dFR / FR(2 s before)
    (same bin edges, labels and colours as the notebook);
  * each trace = z(t) - MEAN z over the 2 s before window start (mean-to-mean), so the mean of a trace inside the
    window equals the dCa used in Fig. S5 / 4D;
  * non-overlapping windows (span [start - 2 s, start + D)), every layout (10 / 4 / 3 for 0.5 / 2 / 5 s): mean trace
    per bin computed in each layout, then averaged over layouts;
  * 95% band = bootstrap over cells (500 resamples, each with a random layout), not over windows.
Calcium traces are loaded with the notebook's own loading cell (cell 1); nothing is written except into OUT.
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
NB = HERE / "SST_FR_calcium_per_cell_response.ipynb"
nb = json.load(open(NB, encoding="utf-8"))
g = {"__name__": "__main__"}
exec(compile("".join(nb["cells"][1]["source"]), "nb_cell1", "exec"), g)   # constants + cell_data (read-only)
cell_data = g["cell_data"]
import matplotlib.pyplot as plt   # after cell 1, then override its style

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
METHOD = os.environ.get("BASELINE_METHOD", "pre2s")   # "pre2s" (2 s before) or "prevwin" (previous window, length D)
assert METHOD in ("pre2s", "prevwin")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"   # tiled: only windows must not overlap
OUT = BASE / (("fig4c_pre2s_nonoverlap" if METHOD == "pre2s" else "fig4c_prevwin_nonoverlap") + ("_tiled" if TILED else ""))
COL = ({"y": "delta_ca_pre2s_z", "hz": "dFR_pre2s_hz", "pct": "pct_change_pre2s"} if METHOD == "pre2s" else
       {"y": "auc_diff_per_s", "hz": "dFR_hz", "pct": "pct_change"})
BASE_LAB = "2 s before" if METHOD == "pre2s" else "previous window"
SUB = os.environ.get("SST_SUBTRACT", "1") != "0"   # 0 = raw z traces, no baseline subtraction
if not SUB:
    OUT = OUT.parent / (OUT.name + "_raw")
BAND = os.environ.get("SST_BAND", "ci")   # ci (default, 95% cell bootstrap) | sem (SEM across windows) | sd (SD across windows)
if BAND != "ci":
    OUT = OUT.parent / (OUT.name + "_band_" + BAND)
OUT.mkdir(parents=True, exist_ok=True)
DURS = [0.5, 2.0, 5.0]
PRE, STEP_FRAC, LAG = 2.0, 0.5, g["POST_EVENT_LAG_S"]
REF = (lambda D: PRE) if METHOD == "pre2s" else (lambda D: D)   # baseline length before the window
XPRE = lambda D: max(REF(D), PRE)                                # plotted time before the window
# previous-window version: every panel on the same axes (x -5..+5 s, y -10..8 z); traces extracted over that range
FIX_AXES = METHOD == "prevwin"
XLIM, YLIM = (-5.0, 5.0), (-10.0, 8.0)
T_BEFORE = (lambda D: -XLIM[0]) if FIX_AXES else XPRE
T_AFTER = (lambda D: max(XLIM[1], D + LAG)) if FIX_AXES else (lambda D: D + LAG)
NPTS = max(g["N_TRACE_POINTS"], 400) if FIX_AXES else g["N_TRACE_POINTS"]
N_BOOT = 500
RNG = np.random.default_rng(0)
# bins: identical to notebook cells 3 and 5
HZ_EDGES = [-np.inf, -17.5, -10.0, -2.5, 2.5, 10.0, 17.5, np.inf]
HZ_LABELS = ["large decrease (<=-17.5 Hz)", "(-17.5,-10] decrease", "(-10,-2.5] decrease", "no-change (-2.5,2.5]",
             "(2.5,10] increase", "(10,17.5] increase", "large increase (>17.5 Hz)"]
PCT_EDGES = [-100.0, -50.0, -20.0, -10.0, 10.0, 20.0, 50.0, np.inf]
PCT_LABELS = ["large decrease (<=-50%)", "medium decrease (-50%,-20%]", "small decrease (-20%,-10%]",
              "no-change (-10%,+10%)", "small increase [+10%,+20%)", "medium increase [+20%,+50%)",
              "large increase (>=+50%)"]
COLORS = ["#2166ac", "#4393c3", "#92c5de", "#999999", "#f4a582", "#d6604d", "#b2182b"]
INK = "#222222"
plt.rcdefaults()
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
    for _, gg in df.groupby("folder", sort=False):
        gg = gg.sort_values("window_start_time_s")
        t_first = gg["window_start_time_s"].iloc[0]
        last_end = -np.inf
        for idx, t in zip(gg.index, gg["window_start_time_s"].to_numpy()):
            if t < t_first + offset:
                continue
            if t - ref_len >= last_end - 1e-9:
                keep.append(idx)
                last_end = t + D
    return df.loc[keep]


def snippet(folder, t0, D):
    """z(t) - mean z over [t0 - 2 s, t0); same anchor/frame rounding as Part 13 and the notebook snippet code."""
    d = cell_data.get(folder)
    if d is None:
        return None
    t_ca, z, fs = d["t_ca"], d["z"], d["fs"]
    n_ref, n_x = max(1, int(round(REF(D) * fs))), max(1, int(round(XPRE(D) * fs)))
    n_d, n_lag = max(1, int(round(D * fs))), max(0, int(round(LAG * fs)))
    s = int(np.searchsorted(t_ca, t0))
    lo, hi = s - n_x, s + n_d + n_lag
    # inclusion rule (unchanged): complete data over plotted pre-period + baseline + window + lag
    if lo < 0 or hi > len(z) or not np.all(np.isfinite(z[lo:hi])):
        return None
    base = float(np.mean(z[s - n_ref:s]))   # baseline = mean z over the reference period
    # extra context out to the fixed plot range: NaN where the recording ends or frames are missing
    n_b, n_a = int(round(T_BEFORE(D) * fs)), int(round(T_AFTER(D) * fs))
    idx = np.arange(s - n_b, s + n_a + 1)
    seg = np.full(len(idx), np.nan)
    inside = (idx >= 0) & (idx < len(z))
    seg[inside] = z[idx[inside]] - (base if SUB else 0.0)
    t_rel = (idx - s) / fs
    return np.interp(np.linspace(-T_BEFORE(D), T_AFTER(D), NPTS), t_rel, seg)


# ---------------- windows, bins, snippets ----------------
ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev[COL["y"]].notna()].reset_index(drop=True)
ev["hz_bin"] = pd.cut(ev[COL["hz"]], bins=HZ_EDGES, labels=HZ_LABELS).astype(object)
ev["pct_bin"] = pd.cut(ev[COL["pct"]], bins=PCT_EDGES, labels=PCT_LABELS).astype(object)

trace_rows, bin_rows, results = [], [], {}
for D in DURS:
    allw = ev[ev["duration_s"] == D]
    snips = {i: snippet(f, t, D) for i, f, t in zip(allw.index, allw["folder"], allw["window_start_time_s"])}
    ok = [i for i, s in snips.items() if s is not None]
    S = pd.DataFrame(np.vstack([snips[i] for i in ok]), index=ok)
    allw = allw.loc[ok]
    # sanity: mean of the trace inside the window ~ delta_ca_pre2s_z (interpolated grid -> small differences)
    t_grid = np.linspace(-T_BEFORE(D), T_AFTER(D), NPTS)
    inwin = (t_grid >= 0) & (t_grid < D)
    r_chk = np.corrcoef(S.loc[:, inwin].mean(axis=1), allw[COL["y"]])[0, 1]
    SEL = 0.0 if TILED else REF(D)   # length before the window that must not overlap
    n_lay = int(np.ceil((D + SEL) / (D * STEP_FRAC) - 1e-9))
    L = [nonoverlap_subsample(allw, D, SEL, k * D * STEP_FRAC) for k in range(n_lay)]
    print(f"D={D}: {len(ok)} windows with full traces, {n_lay} layouts, check r(trace mean, dCa) = {r_chk:.3f}")
    for kind, labels in (("hz", HZ_LABELS), ("pct", PCT_LABELS)):
        for lab in labels:
            per_layout, cell_stats, win_sd = [], [], []
            for lay in L:
                sub = lay[lay[f"{kind}_bin"] == lab]
                if len(sub) == 0:
                    continue
                X = S.loc[sub.index].to_numpy()
                per_layout.append((np.nanmean(X, axis=0), len(sub)))
                with np.errstate(all="ignore"):
                    win_sd.append((np.nanstd(X, axis=0, ddof=1), np.isfinite(X).sum(axis=0)))   # windows are the unit here
                cid = sub["canonical_cell_id"].to_numpy()
                cells = np.unique(cid)
                sums = np.vstack([np.nansum(X[cid == c], axis=0) for c in cells])
                cnts = np.vstack([np.isfinite(X[cid == c]).sum(axis=0) for c in cells])   # per time point
                cell_stats.append((cells, sums, cnts))
            if not per_layout:
                continue
            mean_tr = np.nanmean([m for m, _ in per_layout], axis=0)
            all_cells = np.unique(np.concatenate([c for c, _, _ in cell_stats]))
            boots = []
            for _ in range(N_BOOT):
                k = RNG.integers(len(cell_stats))
                cells, sums, cnts = cell_stats[k]
                pick = RNG.integers(0, len(cells), len(cells))
                w = np.bincount(pick, minlength=len(cells))
                den = w @ cnts
                with np.errstate(invalid="ignore", divide="ignore"):
                    boots.append(np.where(den > 0, (w @ sums) / np.where(den > 0, den, 1), np.nan))
            lo, hi = np.nanpercentile(np.vstack(boots), [2.5, 97.5], axis=0)
            n_win = np.mean([n for _, n in per_layout])
            with np.errstate(all="ignore"):
                sd_tr = np.nanmean([s for s, _ in win_sd], axis=0)
                sem_tr = np.nanmean([s / np.sqrt(np.maximum(c, 1)) for s, c in win_sd], axis=0)   # mean over layouts of SD / sqrt(n windows)
            if BAND == "sd": lo, hi = mean_tr - sd_tr, mean_tr + sd_tr
            elif BAND == "sem": lo, hi = mean_tr - sem_tr, mean_tr + sem_tr
            results[(kind, D, lab)] = (mean_tr, lo, hi, n_win, len(all_cells))
            bin_rows.append({"bins": kind, "duration_s": D, "bin": lab, "layouts_with_windows": len(per_layout),
                             "n_layouts": n_lay, "windows_per_layout": n_win, "n_cells": len(all_cells),
                             "mean_dCa_in_window": float(mean_tr[inwin].mean())})
            for tt, m, a, b, sdv, sev in zip(t_grid, mean_tr, lo, hi, sd_tr, sem_tr):
                trace_rows.append({"bins": kind, "duration_s": D, "bin": lab, "t_s": tt, "mean": m, "ci_lo": a,
                                   "ci_hi": b, "sd_windows": sdv, "sem_windows": sev})

pd.DataFrame(bin_rows).to_csv(OUT / "fig4c_bin_summary.csv", index=False)
pd.DataFrame(trace_rows).to_csv(OUT / "fig4c_mean_traces.csv", index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame(bin_rows).round(2).to_string(index=False))


# ---------------- figures ----------------
def draw(ax, kind, D, labels, show_legend):
    for lab, col in zip(labels, COLORS):
        if (kind, D, lab) not in results:
            continue
        m, lo, hi, n_win, n_cells = results[(kind, D, lab)]
        t = np.linspace(-T_BEFORE(D), T_AFTER(D), NPTS)
        ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(t, m, color=col, lw=1.0, label=f"{lab} ({n_win:.0f} win, {n_cells} cells)")
    ax.axvline(0, color=INK, lw=0.5, ls=":")
    ax.axvline(D, color=INK, lw=0.5, ls="--")
    ax.axhline(0, color="#bbbbbb", lw=0.4)
    if METHOD == "prevwin":
        ax.axvspan(-D, 0, color="#e0e0e0", alpha=0.5, lw=0)   # baseline period (previous window)
    if FIX_AXES:
        ax.set_xlim(*XLIM)
        if SUB: ax.set_ylim(*YLIM)
        ax.set_xticks([-4, -2, 0, 2, 4])   # identical ticks in every panel; no labels at the shared edges
        if SUB: ax.set_yticks([-10, -5, 0, 5])
    else:
        ax.set_xlim(-XPRE(D), D + LAG)
    ax.set_xlabel("Time from window start (s)")
    ax.set_ylabel(f"ΔCa (z − mean z of {BASE_LAB})" if SUB else "Calcium (z, raw)")
    ax.set_title(f"{D:g} s window")
    if show_legend:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.2)


for kind, labels, nm in (("hz", HZ_LABELS, "FR change in Hz"), ("pct", PCT_LABELS, "FR change in %")):
    for D in DURS:
        fig, ax = plt.subplots(figsize=(1.9, 1.8))
        draw(ax, kind, D, labels, show_legend=True)
        fig.tight_layout()
        save(fig, f"fig4c_traces_{kind}_{D:g}s")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 1.9), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1] if FIX_AXES else [D + XPRE(D) + LAG for D in DURS]})
    for j, (ax, D) in enumerate(zip(axes, DURS)):
        draw(ax, kind, D, labels, show_legend=(j == 2))
        if j:
            ax.set_ylabel("")
        if j != 1:
            ax.set_xlabel("")   # one shared x label (middle panel) so neighbouring labels do not collide
    fig.suptitle(f"Mean calcium trace per bin ({nm}, baseline = {BASE_LAB}; non-overlapping windows, mean of all layouts; "
                 f"band = {dict(ci='95% CI, cell bootstrap', sem='mean ± SEM across windows', sd='mean ± SD across windows')[BAND]})")
    fig.tight_layout()
    save(fig, f"fig4c_traces_{kind}_overview")
    plt.close(fig)
print("[SAVED]", OUT)
