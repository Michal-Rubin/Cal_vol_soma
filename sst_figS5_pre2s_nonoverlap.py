"""Fig. S5 panels, final version: 2-s baseline (mean-to-mean), non-overlapping windows, averaged over ALL layouts.
Read-only on data. Output: BASE/figS5_pre2s_nonoverlap.

Measure (Part 13): dCa = mean z(window) - mean z(2 s before window start); dFR = FR(window) - mean FR(2 s before);
%  = 100 * dFR / FR(2 s before) (only if FR(2 s before) >= the Part 13 minimum).
Layouts (Part 14): a window is kept if its span [start - 2 s, start + D) does not touch the last kept span (greedy per
recording). Start offsets k * D/2, k = 0..ceil((D + 2)/(D/2)) - 1 -> 10 / 4 / 3 layouts for 0.5 / 2 / 5 s. Together
the layouts contain every window once. Every statistic is computed in each layout and then averaged over layouts.

Panel 1  r(dCa, dFR in Hz) vs r(dCa, % change): mean over layouts; 95% CI = bootstrap over recordings, each resample
         drawing a random layout; p = fraction of resamples with r_Hz - r_% <= 0.
Panel 2  dAIC of the logistic detection model (up-event = dCa z-scored within recording x D >= 2, defined on all
         windows); relative models: raw % and log2((FR_pre + dFR + 1)/(FR_pre + 1)); mean over layouts;
         95% CI = bootstrap over cells, each resample drawing a random layout.
Panel 3  matched pairs (Part 9 on each layout, from matched_pre2s/C_nonoverlap_all_layouts): pair difference
         (high-FR - low-FR) averaged per low-side cell within a layout, then averaged over layouts per cell;
         d = mean/SD over cells, 95% CI = bootstrap over cells, p = Wilcoxon on the same per-cell values.
Combined matched figures: per-cell mean dCa of the low and high side (averaged over layouts), paired.
Style: Arial; titles 8 pt; all other text 6 pt; every plot saved as its own SVG (+PNG/PDF).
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
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
# BASELINE_METHOD = "pre2s" (default: 2 s before the window) or "prevwin" (previous window of the same length D)
METHOD = os.environ.get("BASELINE_METHOD", "pre2s")
assert METHOD in ("pre2s", "prevwin")
MODE = os.environ.get("NONOVERLAP_MODE", "strict")   # "strict" (window + baseline span) or "tiled" (windows only)
assert MODE in ("strict", "tiled")
SUF = "_tiled" if MODE == "tiled" else ""
OUT = BASE / (("figS5_pre2s_nonoverlap" if METHOD == "pre2s" else "figS5_prevwin_nonoverlap") + SUF)
OUT_M = OUT / "matched_combined"
OUT_M.mkdir(parents=True, exist_ok=True)
LAY_DIR = BASE / (("matched_pre2s" if METHOD == "pre2s" else "matched_prevwin") + SUF) / "C_nonoverlap_all_layouts"
DURS = [0.5, 2.0, 5.0]
PRE = 2.0
REF = (lambda D: PRE) if METHOD == "pre2s" else (lambda D: D)   # baseline length -> span [start - REF, start + D)
SEL = (lambda D: 0.0) if MODE == "tiled" else REF   # length before the window that must not overlap (tiled: none)
COL = ({"y": "delta_ca_pre2s_z", "hz": "dFR_pre2s_hz", "pct": "pct_change_pre2s", "fr_pre": "fr_pre2s_hz"}
       if METHOD == "pre2s" else
       {"y": "auc_diff_per_s", "hz": "dFR_hz", "pct": "pct_change", "fr_pre": "baseline_FR_hz"})
BASE_LAB = "2 s before" if METHOD == "pre2s" else "previous window"
STEP_FRAC = 0.5
EVENT_SD, MIN_WIN = 2.0, 10
PSEUDO_HZ = 1.0
N_BOOT = 1000
N_BOOT_AIC = 500
RNG = np.random.default_rng(0)

C_HZ, C_PCT, C_LOG = "#1f4e8c", "#e08214", "#7fa3d1"
INK, MUTED = "#222222", "#8c8c8c"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 6,
    "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "legend.title_fontsize": 6, "figure.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def save(fig, name, out=OUT):
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=600, bbox_inches="tight")


def p_fmt(p):
    return "n/a" if not np.isfinite(p) else ("p<0.001" if p < 0.001 else f"p={p:.2g}")


def nonoverlap_subsample(df, D, ref_len, offset):
    """Identical to Part 14 (notebook): greedy per recording, span [start-ref_len, start+D)."""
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


# ---------------- data ----------------
ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev[COL["y"]].notna()].copy()
ev["y"] = ev[COL["y"]]
ev["x_hz"] = ev[COL["hz"]]
ev["x_pct"] = ev[COL["pct"]]
ev["x_log"] = np.log2((ev[COL["fr_pre"]] + ev[COL["hz"]] + PSEUDO_HZ) / (ev[COL["fr_pre"]] + PSEUDO_HZ))
# detection events: defined on all windows of each recording x window length (as in Part 10)
g = ev.groupby(["folder", "duration_s"])["y"]
ev["n_rec"], ev["mu"], ev["sd"] = g.transform("size"), g.transform("mean"), g.transform("std")
ev["is_event_up"] = np.where((ev["n_rec"] >= MIN_WIN) & (ev["sd"] > 0),
                             ((ev["y"] - ev["mu"]) / ev["sd"] >= EVENT_SD).astype(float), np.nan)

n_lay = {D: int(np.ceil((D + SEL(D)) / (D * STEP_FRAC) - 1e-9)) for D in DURS}
layouts = {D: [nonoverlap_subsample(ev[ev["duration_s"] == D], D, SEL(D), k * D * STEP_FRAC) for k in range(n_lay[D])]
           for D in DURS}
print("layouts:", n_lay)


def r_of(df, x):
    d = df[[x, "y"]].dropna()
    return np.corrcoef(d[x], d["y"])[0, 1] if len(d) > 2 else np.nan


# ---------- panel 1: r ----------
r_rows, lay_rows = [], []
for D in DURS:
    L = layouts[D]
    rh = np.array([r_of(s, "x_hz") for s in L])
    rp = np.array([r_of(s, "x_pct") for s in L])
    for k in range(len(L)):
        lay_rows.append({"duration_s": D, "layout": k, "n_windows": len(L[k]), "r_hz": rh[k], "r_pct": rp[k]})
    by_rec = [{f: gg for f, gg in s.groupby("folder")} for s in L]
    recs = np.array(sorted(ev.loc[ev["duration_s"] == D, "folder"].unique()))
    bh, bp = [], []
    for _ in range(N_BOOT):
        br = by_rec[RNG.integers(len(L))]
        pick = [br[f] for f in RNG.choice(recs, len(recs), replace=True) if f in br]
        bs = pd.concat(pick)
        bh.append(r_of(bs, "x_hz"))
        bp.append(r_of(bs, "x_pct"))
    bh, bp = np.array(bh), np.array(bp)
    dd = bh - bp
    r_rows.append({"duration_s": D, "n_layouts": len(L), "n_windows_per_layout": np.mean([len(s) for s in L]),
                   "n_recordings": len(recs),
                   "r_hz": rh.mean(), "r_hz_layout_min": rh.min(), "r_hz_layout_max": rh.max(),
                   "r_hz_lo": np.nanpercentile(bh, 2.5), "r_hz_hi": np.nanpercentile(bh, 97.5),
                   "r_pct": rp.mean(), "r_pct_layout_min": rp.min(), "r_pct_layout_max": rp.max(),
                   "r_pct_lo": np.nanpercentile(bp, 2.5), "r_pct_hi": np.nanpercentile(bp, 97.5),
                   "r_diff": rh.mean() - rp.mean(),
                   "r_diff_lo": np.nanpercentile(dd, 2.5), "r_diff_hi": np.nanpercentile(dd, 97.5),
                   "p_boot_diff_le0": float(np.nanmean(dd <= 0))})
r_df = pd.DataFrame(r_rows)

# ---------- panel 2: dAIC ----------
MODELS = {"Hz": "x_hz", "pct": "x_pct", "logratio": "x_log"}


def aics(df):
    df = df.dropna(subset=["is_event_up", "x_hz", "x_pct", "x_log"])
    out = {}
    for k, x in MODELS.items():
        try:
            out[k] = smf.logit(f"is_event_up ~ {x}", data=df).fit(disp=0).aic
        except Exception:
            out[k] = np.nan
    return {"dAIC_pct": out["pct"] - out["Hz"], "dAIC_logratio": out["logratio"] - out["Hz"], "n": len(df),
            "n_events": int(df["is_event_up"].sum())}


aic_rows, aic_lay_rows = [], []
for D in DURS:
    L = layouts[D]
    res = pd.DataFrame([aics(s) for s in L])
    for k, rr in res.iterrows():
        aic_lay_rows.append({"duration_s": D, "layout": k, **rr.to_dict()})
    by_cell = [{c: gg for c, gg in s.groupby("canonical_cell_id")} for s in L]
    boot = {"pct": [], "logratio": []}
    for _ in range(N_BOOT_AIC):
        bc = by_cell[RNG.integers(len(L))]
        cells = np.array(list(bc))
        bs = pd.concat([bc[c] for c in RNG.choice(cells, len(cells), replace=True)], ignore_index=True)
        r = aics(bs)
        boot["pct"].append(r["dAIC_pct"])
        boot["logratio"].append(r["dAIC_logratio"])
    for k, lab in (("pct", "Hz vs %"), ("logratio", "Hz vs log2 ratio")):
        v = np.array(boot[k])
        v = v[np.isfinite(v)]
        aic_rows.append({"duration_s": D, "comparison": lab, "n_layouts": len(L),
                         "dAIC_mean": res[f"dAIC_{k}"].mean(), "layout_min": res[f"dAIC_{k}"].min(),
                         "layout_max": res[f"dAIC_{k}"].max(), "n_windows_per_layout": res["n"].mean(),
                         "n_events_per_layout": res["n_events"].mean(),
                         "ci_lo_cell_boot": np.percentile(v, 2.5), "ci_hi_cell_boot": np.percentile(v, 97.5),
                         "frac_boot_le0": float(np.mean(v <= 0))})
    print(f"AIC D={D} done")
aic_df = pd.DataFrame(aic_rows)

if not LAY_DIR.exists():   # no matched-pair layouts for this mode: save r and dAIC only
    r_df.to_csv(OUT / "panel_r_hz_vs_pct.csv", index=False)
    aic_df.to_csv(OUT / "panel_dAIC.csv", index=False)
    print("[no matched layouts] saved r and dAIC CSVs only:", OUT)
    raise SystemExit
# ---------- panel 3: matched pairs, combined over layouts ----------
pt = []
for k in range(max(n_lay.values())):
    t = pd.read_csv(LAY_DIR / f"layout_{k}" / "sst_fr_calcium_matched_pairs.csv").assign(layout=k)
    pt.append(t[t["duration_s"].map(lambda D: k < n_lay.get(D, 0))])
pairs = pd.concat(pt, ignore_index=True)
pairs["diff"] = pairs["auc_diff_per_s_high"] - pairs["auc_diff_per_s_low"]

d_rows, cell_tables = [], []
for (design, key, D), gg in pairs.groupby(["design", "match_key", "duration_s"]):
    pl = gg.groupby(["layout", "folder_low"])[["diff", "auc_diff_per_s_low", "auc_diff_per_s_high"]].mean()
    cell = pl.groupby("folder_low").mean()
    x = cell["diff"].to_numpy()
    d_obs = x.mean() / x.std(ddof=1) if x.size > 1 and x.std(ddof=1) > 0 else np.nan
    bd = []
    for _ in range(N_BOOT):
        b = RNG.choice(x, x.size, replace=True)
        if b.size > 1 and b.std(ddof=1) > 0:
            bd.append(b.mean() / b.std(ddof=1))
    p = wilcoxon(x).pvalue if x.size >= 5 and np.any(x != 0) else np.nan
    d_rows.append({"design": design, "match_key": key, "duration_s": D, "n_layouts": gg["layout"].nunique(),
                   "pairs_per_layout": len(gg) / gg["layout"].nunique(), "n_cells": x.size,
                   "mean_low": cell["auc_diff_per_s_low"].mean(), "mean_high": cell["auc_diff_per_s_high"].mean(),
                   "mean_cell_diff": x.mean(), "d": d_obs,
                   "d_lo": np.nanpercentile(bd, 2.5) if bd else np.nan,
                   "d_hi": np.nanpercentile(bd, 97.5) if bd else np.nan, "wilcoxon_p_cells": p})
    cell_tables.append(cell.reset_index().assign(design=design, match_key=key, duration_s=D))
d_df = pd.DataFrame(d_rows)
cells_df = pd.concat(cell_tables, ignore_index=True)

r_df.to_csv(OUT / "panel_r_hz_vs_pct.csv", index=False)
pd.DataFrame(lay_rows).to_csv(OUT / "panel_r_per_layout.csv", index=False)
aic_df.to_csv(OUT / "panel_dAIC.csv", index=False)
pd.DataFrame(aic_lay_rows).to_csv(OUT / "panel_dAIC_per_layout.csv", index=False)
d_df.to_csv(OUT / "panel_matched_effect_size.csv", index=False)
cells_df.to_csv(OUT_M / "matched_per_cell_values.csv", index=False)
pd.set_option("display.width", 250)
print(r_df.round(3).to_string(index=False))
print(aic_df.round(2).to_string(index=False))
print(d_df.round(3).to_string(index=False))

# ---------------- plotting ----------------
X = np.arange(len(DURS))
XT = [f"{D:g}" for D in DURS]


def xaxis(ax):
    ax.set_xticks(X)
    ax.set_xticklabels(XT)
    ax.set_xlim(-0.5, len(DURS) - 0.5)
    ax.set_xlabel("Window length (s)")


def panel_r(ax):
    for off, x, col, lab in ((-0.09, "hz", C_HZ, "absolute (Hz)"), (0.09, "pct", C_PCT, "relative (%)")):
        y, lo, hi = r_df[f"r_{x}"].to_numpy(), r_df[f"r_{x}_lo"].to_numpy(), r_df[f"r_{x}_hi"].to_numpy()
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], color=col, marker="o", ms=3.5, lw=1, elinewidth=0.8,
                    capsize=0, label=lab, mec="white", mew=0.5)
    ymax = np.nanmax(r_df[["r_hz_hi", "r_pct_hi"]].to_numpy())
    ymin = min(0, np.nanmin(r_df[["r_hz_lo", "r_pct_lo"]].to_numpy()))
    for i, r in r_df.iterrows():
        ax.text(X[i], ymax + 0.04, p_fmt(r["p_boot_diff_le0"]) if r["p_boot_diff_le0"] > 0 else f"p<{1 / N_BOOT:g}",
                ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.axhline(0, color=INK, lw=0.6, ls=":")
    xaxis(ax)
    ax.set_ylim(ymin, ymax + 0.13)
    ax.set_ylabel("r (ΔCa vs. ΔFR)")
    ax.set_title("Hz vs. % correlation")
    ax.legend(frameon=False, loc="lower right", handlelength=1.2)


def panel_aic(ax):
    top = 0
    for off, comp, fc, lab in ((-0.14, "Hz vs %", C_HZ, "vs. % change"), (0.14, "Hz vs log2 ratio", C_LOG, "vs. log2 FR ratio")):
        s = aic_df[aic_df["comparison"] == comp].set_index("duration_s").reindex(DURS)
        y, lo, hi = s["dAIC_mean"].to_numpy(), s["ci_lo_cell_boot"].to_numpy(), s["ci_hi_cell_boot"].to_numpy()
        ax.bar(X + off, y, 0.26, color=fc, label=lab)
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], fmt="none", ecolor=INK, elinewidth=0.6, capsize=0)
        top = max(top, np.nanmax(hi))
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(10, color=MUTED, lw=0.6, ls=":")
    xaxis(ax)
    ax.set_ylim(min(0, np.nanmin(aic_df["ci_lo_cell_boot"])) * 1.3, top * 1.55)
    ax.set_ylabel("ΔAIC (relative model − Hz model)")
    ax.set_title("Detection model fit")
    ax.text(0.02, 0.98, ">0: Hz model better", transform=ax.transAxes, ha="left", va="top", fontsize=6, color=MUTED)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92), handlelength=1.0)


def panel_d(ax, design="cross_cell"):
    dd = d_df[d_df["design"] == design]
    for off, key, col, lab in ((-0.09, "dFR_hz", C_HZ, "matched on Hz"), (0.09, "pct_change", C_PCT, "matched on %")):
        s = dd[dd["match_key"] == key].set_index("duration_s").reindex(DURS)
        y, lo, hi = s["d"].to_numpy(), s["d_lo"].to_numpy(), s["d_hi"].to_numpy()
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], color=col, marker="o", ms=3.5, lw=1, elinewidth=0.8,
                    capsize=0, label=lab, mec="white", mew=0.5)
    ax.axhline(0, color=INK, lw=0.6, ls=":")
    lo_all, hi_all = np.nanmin(dd["d_lo"]), np.nanmax(dd["d_hi"])
    span = hi_all - lo_all
    for i, D in enumerate(DURS):
        for j, (key, col) in enumerate((("dFR_hz", C_HZ), ("pct_change", C_PCT))):
            r = dd[(dd["match_key"] == key) & (dd["duration_s"] == D)]
            if len(r):
                ax.text(X[i], hi_all + span * (0.16 - 0.09 * j), p_fmt(r["wilcoxon_p_cells"].iloc[0]),
                        ha="center", va="bottom", fontsize=6, color=col)
    xaxis(ax)
    ax.set_ylim(lo_all - span * 0.45, hi_all + span * 0.3)   # room below the data for the legend
    ax.set_ylabel("Effect size d (high-FR − low-FR)")
    ax.set_title("Matched windows" + (" (across cells)" if design == "cross_cell" else " (within cell)"))
    ax.legend(frameon=False, loc="lower left", handlelength=1.2)


for name, fn, size in (("panel_r_hz_vs_pct", panel_r, (2.0, 1.9)),
                       ("panel_dAIC_detection", panel_aic, (1.8, 1.9)),
                       ("panel_matched_effect_size", panel_d, (2.1, 1.9)),
                       ("panel_matched_effect_size_within_cell", lambda a: panel_d(a, "within_cell"), (2.1, 1.9))):
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.0), gridspec_kw={"width_ratios": [1.1, 1, 1.15]})
for ax, fn in zip(axes, (panel_r, panel_aic, panel_d)):
    fn(ax)
fig.tight_layout(w_pad=1.5)
save(fig, "figS5_summary_combined")
plt.close(fig)

# ---------- combined matched figures: per-cell low vs high (averaged over layouts) ----------
SIDE = {"cross_cell": ("low-FR cell", "high-FR cell"),
        "within_cell": (f"low FR ({BASE_LAB})", f"high FR ({BASE_LAB})")}
KEYLAB = {"dFR_hz": ("matched on Hz", C_HZ), "pct_change": ("matched on %", C_PCT)}


def matched_ax(ax, design, key, D):
    c = cells_df[(cells_df["design"] == design) & (cells_df["match_key"] == key) & (cells_df["duration_s"] == D)]
    r = d_df[(d_df["design"] == design) & (d_df["match_key"] == key) & (d_df["duration_s"] == D)]
    lab, col = KEYLAB[key]
    if not len(c):
        ax.set_axis_off()
        return
    lo, hi = c["auc_diff_per_s_low"].to_numpy(), c["auc_diff_per_s_high"].to_numpy()
    for a, b in zip(lo, hi):
        ax.plot([0, 1], [a, b], color=MUTED, lw=0.4, alpha=0.6)
    ax.scatter(np.zeros(len(lo)), lo, s=6, color=MUTED, zorder=3, linewidths=0)
    ax.scatter(np.ones(len(hi)), hi, s=6, color=col, zorder=3, linewidths=0)
    ax.errorbar([-0.2, 1.2], [lo.mean(), hi.mean()],
                yerr=[lo.std(ddof=1) / np.sqrt(len(lo)), hi.std(ddof=1) / np.sqrt(len(hi))],
                fmt="o", color=INK, ms=3, elinewidth=0.8, capsize=0)
    rr = r.iloc[0]
    ax.text(0.5, 1.0, f"n={int(rr['n_cells'])} cells, d={rr['d']:.2f}, {p_fmt(rr['wilcoxon_p_cells'])}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(SIDE[design], fontsize=6)
    ax.set_xlim(-0.45, 1.45)
    ax.axhline(0, color=INK, lw=0.4, ls=":")
    ax.set_ylabel(f"ΔCa vs. {BASE_LAB} (z)")


for design in ("cross_cell", "within_cell"):
    for key in ("dFR_hz", "pct_change"):
        for D in DURS:
            fig, ax = plt.subplots(figsize=(1.5, 1.9))
            matched_ax(ax, design, key, D)
            ax.set_title(f"{KEYLAB[key][0]}, {D:g} s", pad=10)
            fig.tight_layout()
            save(fig, f"matched_{design}_{key}_{D:g}s", OUT_M)
            plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(4.8, 2.0), sharey=True)
        for ax, D in zip(axes, DURS):
            matched_ax(ax, design, key, D)
            ax.set_title(f"{D:g} s", pad=10)
        for ax in axes[1:]:
            ax.set_ylabel("")
        fig.suptitle(f"{'Across cells' if design == 'cross_cell' else 'Within cell'}, {KEYLAB[key][0]} "
                     f"(per-cell means, averaged over layouts)")
        fig.tight_layout()
        save(fig, f"matched_{design}_{key}_overview", OUT_M)
        plt.close(fig)
print("[SAVED]", OUT)
