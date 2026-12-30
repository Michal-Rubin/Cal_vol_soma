"""Fig. S5 summary panels (SST, windows 0.5 / 2 / 5 s). Read-only on the analysis outputs.

Panel 1  r(calcium change, FR change) for absolute (Hz) vs relative (%) change, per window length,
         95% CI from a bootstrap over recordings (robust to overlapping windows).
Panel 2  dAIC (% model - Hz model) of the logistic detection model, per window length (>0 = Hz better).
Panel 3  matched-window effect size d (high-FR - low-FR cells), matched on Hz vs matched on %:
         pair differences averaged per low-side cell, d = mean/SD across cells, 95% CI from a bootstrap
         over cells; p = Wilcoxon on the same per-cell means (Part 9), so CI and p use the same unit.
Style: Arial; titles 8 pt; axis labels, ticks, legends and annotations 6 pt.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "figS5_summary_panels"
OUT.mkdir(parents=True, exist_ok=True)
DURS = [0.5, 2.0, 5.0]
N_BOOT = 1000
RNG = np.random.default_rng(0)

C_HZ, C_PCT = "#1f4e8c", "#e08214"   # blue / orange (CVD-safe pair); same meaning in every panel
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


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")


def p_fmt(p):
    return "n/a" if not np.isfinite(p) else ("p<0.001" if p < 0.001 else f"p={p:.2g}")


# ---------------- data ----------------
ev = pd.read_csv(BASE / "sst_fr_calcium_candidate_windows_with_signed_bins.csv")
ev = ev[ev["duration_s"].isin(DURS)]
aic = pd.read_csv(BASE / "sst_fr_calcium_detection_model_comparison.csv")
pairs = pd.read_csv(BASE / "sst_fr_calcium_matched_pairs.csv")
psum = pd.read_csv(BASE / "sst_fr_calcium_matched_pairs_summary.csv")


def r_of(df, x):
    d = df[[x, "auc_diff_per_s"]].dropna()
    return np.corrcoef(d[x], d["auc_diff_per_s"])[0, 1] if len(d) > 2 else np.nan


# panel 1: r with recording bootstrap
r_rows = []
for D in DURS:
    sub = ev[ev["duration_s"] == D]
    by_rec = {f: g for f, g in sub.groupby("folder")}
    recs = np.array(list(by_rec))
    boots = {"dFR_hz": [], "pct_change": [], "diff": []}
    for _ in range(N_BOOT):
        bs = pd.concat([by_rec[f] for f in RNG.choice(recs, len(recs), replace=True)])
        rh, rp = r_of(bs, "dFR_hz"), r_of(bs, "pct_change")
        boots["dFR_hz"].append(rh)
        boots["pct_change"].append(rp)
        boots["diff"].append(rh - rp)
    row = {"duration_s": D, "n_windows": len(sub), "n_recordings": len(recs)}
    for x in ("dFR_hz", "pct_change"):
        row[f"r_{x}"] = r_of(sub, x)
        row[f"r_{x}_lo"], row[f"r_{x}_hi"] = np.nanpercentile(boots[x], [2.5, 97.5])
    dd = np.array(boots["diff"])
    row["r_diff_hz_minus_pct"] = row["r_dFR_hz"] - row["r_pct_change"]
    row["r_diff_lo"], row["r_diff_hi"] = np.nanpercentile(dd, [2.5, 97.5])
    row["p_boot_diff_le0"] = float(np.mean(dd <= 0))
    r_rows.append(row)
r_df = pd.DataFrame(r_rows)

# panel 2: dAIC
aic = aic[aic["duration_s"].isin(DURS)].copy()
aic["dAIC_pct_minus_hz"] = aic["AIC_pct"] - aic["AIC_dFR"]

# panel 3: effect size d with bootstrap over low-side recordings (cross-cell design)
d_rows = []
for key in ("dFR_hz", "pct_change"):
    for D in DURS:
        sub = pairs[(pairs["design"] == "cross_cell") & (pairs["match_key"] == key) & (pairs["duration_s"] == D)]
        diff = sub["auc_diff_per_s_high"] - sub["auc_diff_per_s_low"]
        # one value per low-side recording (same unit as Part 9's per-cell Wilcoxon)
        cell_diff = diff.groupby(sub["folder_low"]).mean().to_numpy()
        d_obs = (cell_diff.mean() / cell_diff.std(ddof=1)
                 if cell_diff.size > 1 and cell_diff.std(ddof=1) > 0 else np.nan)
        bd = []
        for _ in range(N_BOOT):
            x = RNG.choice(cell_diff, cell_diff.size, replace=True)
            if x.size > 1 and x.std(ddof=1) > 0:
                bd.append(x.mean() / x.std(ddof=1))
        s = psum[(psum["design"] == "cross_cell") & (psum["match_key"] == key) & (psum["duration_s"] == D)]
        d_rows.append({"match_key": key, "duration_s": D, "n_pairs": len(sub), "d": d_obs,
                       "mean_cell_diff": cell_diff.mean() if cell_diff.size else np.nan,
                       "d_lo": np.nanpercentile(bd, 2.5) if bd else np.nan,
                       "d_hi": np.nanpercentile(bd, 97.5) if bd else np.nan,
                       "n_cells": int(s["n_cells"].iloc[0]) if len(s) else np.nan,
                       "p_cells": float(s["wilcoxon_p_cells"].iloc[0]) if len(s) else np.nan})
d_df = pd.DataFrame(d_rows)

r_df.to_csv(OUT / "panel_r_hz_vs_pct.csv", index=False)
aic.to_csv(OUT / "panel_dAIC.csv", index=False)
d_df.to_csv(OUT / "panel_matched_effect_size.csv", index=False)
print(r_df.round(3).to_string(index=False))
print(aic[["duration_s", "AIC_dFR", "AIC_pct", "dAIC_pct_minus_hz"]].round(1).to_string(index=False))
print(d_df.round(3).to_string(index=False))

# ---------------- plotting ----------------
X = np.arange(len(DURS))
XT = [f"{D:g}" for D in DURS]


def panel_r(ax):
    for off, x, col, lab in ((-0.09, "dFR_hz", C_HZ, "absolute (Hz)"), (0.09, "pct_change", C_PCT, "relative (%)")):
        y = r_df[f"r_{x}"].to_numpy()
        lo, hi = r_df[f"r_{x}_lo"].to_numpy(), r_df[f"r_{x}_hi"].to_numpy()
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], color=col, marker="o", ms=3.5, lw=1, elinewidth=0.8,
                    capsize=0, label=lab, mec="white", mew=0.5)
    ymax = np.nanmax(r_df[["r_dFR_hz_hi", "r_pct_change_hi"]].to_numpy())
    for i, r in r_df.iterrows():
        ax.text(X[i], ymax + 0.04, p_fmt(r["p_boot_diff_le0"]) if r["p_boot_diff_le0"] > 0 else f"p<{1 / N_BOOT:g}",
                ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(X)
    ax.set_xticklabels(XT)
    ax.set_xlim(-0.5, len(DURS) - 0.5)
    ax.set_ylim(0, ymax + 0.13)
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel("r (calcium change vs. FR change)")
    ax.set_title("Hz vs. % correlation")
    ax.legend(frameon=False, loc="lower right", handlelength=1.2)


AIC_CORR = OUT / "panel_dAIC_corrected.csv"   # written by sst_figS5_detection_corrected.py


def panel_aic(ax):
    """Overlap-corrected dAIC: non-overlapping windows (mean over all 4 layouts), 95% CI = bootstrap over cells."""
    c = pd.read_csv(AIC_CORR)
    top = 0
    for off, comp, fc, lab in ((-0.14, "Hz vs %", C_HZ, "vs. % change"),
                               (0.14, "Hz vs log2 ratio", "#7fa3d1", "vs. log2 FR ratio")):
        s = c[c["comparison"] == comp].set_index("duration_s").reindex(DURS)
        y = s["dAIC_nonoverlap_mean"].to_numpy()
        lo, hi = s["ci_lo_cell_boot"].to_numpy(), s["ci_hi_cell_boot"].to_numpy()
        ax.bar(X + off, y, 0.26, color=fc, label=lab)
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], fmt="none", ecolor=INK, elinewidth=0.6, capsize=0)
        top = max(top, np.nanmax(hi))
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(10, color=MUTED, lw=0.6, ls=":")   # dotted line = dAIC 10 (strong-support rule of thumb)
    ax.set_xticks(X)
    ax.set_xticklabels(XT)
    ax.set_xlim(-0.5, len(DURS) - 0.5)
    lo_all = min(0, np.nanmin(c["ci_lo_cell_boot"]))
    ax.set_ylim(lo_all * 1.3, top * 1.55)
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel("ΔAIC (relative model − Hz model)")
    ax.set_title("Detection model fit")
    ax.text(0.02, 0.98, ">0: Hz model better", transform=ax.transAxes, ha="left", va="top", fontsize=6, color=MUTED)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92), handlelength=1.0)


def panel_d(ax):
    for off, key, col, lab in ((-0.09, "dFR_hz", C_HZ, "matched on Hz"), (0.09, "pct_change", C_PCT, "matched on %")):
        s = d_df[d_df["match_key"] == key].set_index("duration_s").reindex(DURS)
        y, lo, hi = s["d"].to_numpy(), s["d_lo"].to_numpy(), s["d_hi"].to_numpy()
        ax.errorbar(X + off, y, yerr=[y - lo, hi - y], color=col, marker="o", ms=3.5, lw=1, elinewidth=0.8,
                    capsize=0, label=lab, mec="white", mew=0.5)
    ax.axhline(0, color=INK, lw=0.6, ls=":")
    lo_all = np.nanmin(d_df["d_lo"])
    hi_all = np.nanmax(d_df["d_hi"])
    span = hi_all - lo_all
    for i, D in enumerate(DURS):
        for j, (key, col) in enumerate((("dFR_hz", C_HZ), ("pct_change", C_PCT))):
            r = d_df[(d_df["match_key"] == key) & (d_df["duration_s"] == D)].iloc[0]
            ax.text(X[i], hi_all + span * (0.16 - 0.09 * j), p_fmt(r["p_cells"]),
                    ha="center", va="bottom", fontsize=6, color=col)
    ax.set_xticks(X)
    ax.set_xticklabels(XT)
    ax.set_xlim(-0.5, len(DURS) - 0.5)
    ax.set_ylim(lo_all - span * 0.08, hi_all + span * 0.3)
    ax.set_xlabel("Window length (s)")
    ax.set_ylabel("Effect size d (high-FR − low-FR cells)")
    ax.set_title("Matched windows")
    ax.legend(frameon=False, loc="lower left", handlelength=1.2)


for name, fn, size in (("panel_r_hz_vs_pct", panel_r, (2.0, 1.9)),
                       ("panel_dAIC_detection", panel_aic, (1.8, 1.9)),
                       ("panel_matched_effect_size", panel_d, (2.1, 1.9))):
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
print("[SAVED]", OUT)
