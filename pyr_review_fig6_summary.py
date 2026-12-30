"""Summary of the Fig. 6 reviewer controls (reads review_controls_fig6/*; writes only there).  Run after pyr_review_fig6_random_removal.py (all configs)."""
import os, glob
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare"
OUT = os.path.join(BASE, "review_controls_fig6")
Y = "pearson_corr_calcium_vs_true_fr"; FE = ["mean_true_fr_hz", "std_true_fr_hz", "cv_true_fr", "isi_cv"]
NAME = {"mean_true_fr_hz": "mean FR", "std_true_fr_hz": "FR STD", "cv_true_fr": "FR CV", "isi_cv": "ISI CV"}
lines = []
def P(s=""): print(s); lines.append(s)


def load_saved(p):
    d = pd.read_csv(p); return d[(d.ok == True) & (d.calibration_mode.astype(str).str.lower() == "unscaled")].copy()


orig = load_saved(os.path.join(BASE, "allC_complex_windows_removed", "original", "v9", "model_compare", "bias_metrics_model_compare.csv"))
rem = pd.read_csv(os.path.join(OUT, "per_cell_replicate.csv"))
key = lambda d: d.cell_path.astype(str) + "|" + d.state.astype(str)
for d in (orig, rem): d["key"] = key(d)


def slope(d, f):
    x = pd.to_numeric(d[f], errors="coerce"); y = pd.to_numeric(d[Y], errors="coerce"); ok = x.notna() & y.notna()
    if ok.sum() < 4 or x[ok].std() == 0: return np.nan, np.nan, np.nan, int(ok.sum())
    r = stats.linregress(x[ok], y[ok]); return r.slope, r.rvalue, r.pvalue, int(ok.sum())


P("FIG. 6 REVIEWER-RESPONSE CONTROLS (pyr_review_fig6_random_removal.py / pyr_review_fig6_summary.py)")
P("Quantity: slope of the per-recording calcium-FR Pearson r against each FR feature (unscaled rows). The 'reversal' = slope sign differs between full and complex-removed traces.")
P("Replication: my copy of the removal + model-compare code reproduces the saved removed table exactly (49 of 49 rows, max |delta r| 2e-16).")
P()
P("1. SAME 21 RECORDINGS: full vs complex windows removed (1.0 s)")
for f in FE:
    so, ro, po, n = slope(orig[orig.key.isin(rem.key)], f); sr, rr, pr, n2 = slope(rem, f)
    P(f"  {NAME[f]:8s}: full slope {so:+.3f} (r {ro:+.2f}, p {po:.3g}, n {n}) -> complex removed {sr:+.3f} (r {rr:+.2f}, p {pr:.3g}, n {n2})")
P()

# ---- random removal nulls (compare on identical recordings) ----
res = {}
for cfg in ("random_nocomplex", "random_any"):
    files = sorted(glob.glob(os.path.join(OUT, f"per_cell_{cfg}_*.csv"))); draws = []
    for f_ in files:
        d = pd.read_csv(f_); d["key"] = key(d); draws.append(d)
    res[cfg] = draws
    P(f"2. MATCHED RANDOM REMOVAL, {cfg}: {len(draws)} draws; same number and durations of 1-s-class windows, placed {'where there is NO complex window' if cfg == 'random_nocomplex' else 'anywhere'}; recordings per draw: min {min(len(d) for d in draws)} median {int(np.median([len(d) for d in draws]))} max {max(len(d) for d in draws)}")
    au = [pd.read_csv(x) for x in sorted(glob.glob(os.path.join(OUT, f"audit_{cfg}_*.csv")))]
    P(f"   fraction of the trace removed: {np.mean([a[a.used == True].frac_removed.mean() for a in au]):.2f} (complex removal: {pd.read_csv(os.path.join(OUT, 'audit_replicate.csv')).query('used == True').frac_removed.mean():.2f})")
    for f in FE:
        sl = []; sl_c = []; sl_o = []
        for d in draws:
            s, r, p, n = slope(d, f); sl.append(s)
            sl_c.append(slope(rem[rem.key.isin(d.key)], f)[0]); sl_o.append(slope(orig[orig.key.isin(d.key)], f)[0])   # complex-removed / full slope on the SAME recordings as this draw
        sl, sl_c, sl_o = map(np.array, (sl, sl_c, sl_o)); so, ro, po, n = slope(rem, f)
        P(f"   {NAME[f]:8s}: random slope {np.nanmean(sl):+.3f} (range {np.nanmin(sl):+.3f} to {np.nanmax(sl):+.3f}); same recordings, full {np.nanmean(sl_o):+.3f}, complex removed {np.nanmean(sl_c):+.3f}; "
          f"draws as extreme as complex removal (same recordings): {int(np.sum(sl >= sl_c)) if np.nanmean(sl_c) > np.nanmean(sl) else int(np.sum(sl <= sl_c))} of {len(sl)}")
        res[(cfg, f)] = (sl, sl_c, sl_o)
    P()

# ---- change in r vs fraction removed ----
audr = pd.read_csv(os.path.join(OUT, "audit_replicate.csv")); audr["key"] = key(audr); audr = audr[audr.used == True]
m = orig.merge(rem, on="key", suffixes=("_o", "_c")).merge(audr[["key", "frac_removed", "n_windows", "n_isi_after", "n_isi_spanning_splice"]], on="key")
m["dr"] = m[Y + "_c"] - m[Y + "_o"]
rho, p = stats.spearmanr(m.frac_removed, m.dr)
P("3. DOES THE FRACTION REMOVED PREDICT THE CHANGE IN CORRELATION? (complex removal, 21 recordings)")
P(f"   mean change in r (removed - full) = {m.dr.mean():+.3f}; fraction removed {m.frac_removed.min():.2f}-{m.frac_removed.max():.2f} (mean {m.frac_removed.mean():.2f}); Spearman(fraction removed, change in r) = {rho:+.2f}, p = {p:.2g}")
rr_ = []
for i, d in enumerate(res["random_nocomplex"]):
    mm = orig.merge(d, on="key", suffixes=("_o", "_r")).merge(audr[["key", "frac_removed"]], on="key"); mm["dr"] = mm[Y + "_r"] - mm[Y + "_o"]; rr_.append(mm.assign(draw=i))
RR = pd.concat(rr_); P(f"   random removal (no complex windows removed), {RR.draw.nunique()} draws: mean change in r = {RR.dr.mean():+.3f}; Spearman(fraction removed, change in r) = {stats.spearmanr(RR.frac_removed, RR.dr)[0]:+.2f}")
mc = m[m.key.isin(RR.key.unique())]; P(f"   complex removal on the same recordings as the random draws ({len(mc)}): mean change in r = {mc.dr.mean():+.3f}")
P()

# ---- splice ISIs ----
au2 = audr.copy(); au2["frac_splice"] = au2.n_isi_spanning_splice / au2.n_isi_after.clip(lower=1)
P("4. ISIs / RATES ACROSS EXCLUDED SEGMENTS")
P(f"   removal splices the traces (windows are physically deleted), so two spikes on either side of a removed window become neighbours. Complex removal: {int(au2.n_isi_spanning_splice.sum())} of {int(au2.n_isi_after.sum())} ISIs span a splice "
  f"({100 * au2.n_isi_spanning_splice.sum() / au2.n_isi_after.sum():.1f}%; per recording median {100 * au2.frac_splice.median():.1f}%, max {100 * au2.frac_splice.max():.1f}%).")
P("   Mean FR = spike count / retained time (unaffected). The ISI features (ISI CV, mean ISI) include these artificial intervals; FR is smoothed in the compacted time base, so the FR trace is also continuous across splices.")
P("   Not yet done: recomputing ISI statistics with the splice-spanning intervals excluded (the model-compare code does not take a splice mask).")
au_r = [pd.read_csv(x) for x in sorted(glob.glob(os.path.join(OUT, "audit_random_nocomplex_*.csv")))]
fr_r = np.mean([100 * a[a.used == True].n_isi_spanning_splice.sum() / a[a.used == True].n_isi_after.sum() for a in au_r]); P(f"   random removal has the same number of splices by construction: {fr_r:.1f}% of ISIs.")
P()
P("5. WINDOW LENGTH AND RECORDING SELECTION (complex removal)")
for cfg, lab in (("win0.5", "0.5 s windows, >= 60 s left"), ("replicate", "1.0 s windows, >= 60 s left (figure)"), ("win2.0", "2.0 s windows, >= 60 s left"), ("minleft30", "1.0 s windows, >= 30 s left")):
    S = pd.read_csv(os.path.join(OUT, f"summary_{cfg}.csv")); S = S[~S.tag.str.contains("saved")]
    P(f"   {lab}: n = {int(S.n.iloc[0])} recordings; " + "; ".join(f"{NAME[r.feature]} slope {r.slope:+.3f} (r {r.r:+.2f}, p {r.p:.2g})" for r in S.itertuples()))
P("   (2.0 s windows leave only 6 recordings with >= 60 s, so that row is not informative.)")
open(os.path.join(OUT, "fig6_review_controls_results.txt"), "w", encoding="utf-8").write("\n".join(lines))

# ---- figure ----
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
f, ax = plt.subplots(1, 3, figsize=(175 / 25.4, 52 / 25.4), gridspec_kw=dict(wspace=0.5))
a = ax[0]
for d, c, l in ((orig[orig.key.isin(rem.key)], "#d62728", "full"), (rem, "#222222", "complex removed")):
    x = d.mean_true_fr_hz.astype(float); y = d[Y].astype(float); a.scatter(x, y, s=8, color=c, label=l); s = stats.linregress(x, y); xs = np.linspace(x.min(), x.max(), 20); a.plot(xs, s.intercept + s.slope * xs, color=c, lw=1)
a.set_xlabel("Mean FR (Hz)"); a.set_ylabel("Calcium-FR r"); a.set_title("Fig. 6 data (21 recordings)"); a.legend(frameon=False)
a = ax[1]; sl_nc = res[("random_nocomplex", "mean_true_fr_hz")]; sl_any = res[("random_any", "mean_true_fr_hz")]
a.hist(sl_nc[0], 12, color="#bbbbbb", label=f"random, no complex windows (n = {len(sl_nc[0])})"); a.hist(sl_any[0], 8, color="#8c8c8c", alpha=0.7, label=f"random, anywhere (n = {len(sl_any[0])})")
a.axvline(slope(rem, "mean_true_fr_hz")[0], color="#222222", lw=1.2); a.axvline(slope(orig[orig.key.isin(rem.key)], "mean_true_fr_hz")[0], color="#d62728", lw=1.2)
a.set_xlabel("Slope of r vs mean FR"); a.set_ylabel("Draws"); a.set_title("Random removal"); a.legend(frameon=False, loc="upper left", fontsize=5)
a.text(0.97, 0.55, "black: complex removed\nred: full", transform=a.transAxes, ha="right", fontsize=5)
a = ax[2]; a.scatter(m.frac_removed, m.dr, s=8, color="#222222", label="complex removal"); a.scatter(RR.frac_removed, RR.dr, s=3, color="#bbbbbb", alpha=0.5, label="random removal")
a.axhline(0, color="k", lw=0.4); a.set_xlabel("Fraction of trace removed"); a.set_ylabel("Change in r (removed - full)"); a.set_title("Data lost vs change in r"); a.legend(frameon=False)
for ext in ("svg", "png", "pdf"): f.savefig(os.path.join(OUT, f"fig6_review_controls.{ext}"), dpi=200, bbox_inches="tight")
print("saved")
