"""S5 floor panels (D, E, F, G) recomputed with the calcium window shifted by the dataset median optimal raw-calcium lag (166.8 ms, Fig 5B) for every cell.
Run with CS_ISO=relaxed (same kernel rule as the saved figure). Read-only on source data; writes only to claims_figure_v3/review_stats/lag167."""
import os, warnings, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings("ignore")
import pyr_cs_calcium_sustain as m
LAG = 0.1668
BASE = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed"
OUT = BASE + "/claims_figure_v3/review_stats/lag167"; os.makedirs(OUT, exist_ok=True)
cells = m.load_all(); m.part1b_kernels(cells)
for c in cells: c["tau_orig"] = c.get("tau", np.nan); c["tau"] = LAG
win = m.part1c(cells)[0]; win["rec"] = win.cid + "|" + win.cell_state
def nn(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + 4.0: n += 1; last = t
    return n
low = win[win.cs_rate < 0.5].groupby("rec").t0.apply(nn); keep = set(low[low >= 2].index)
B44 = set(pd.read_csv(BASE + "/sustain_regime/per_CS_detectability.csv").rec)
W = win[win.rec.isin(keep)].copy(); print("recordings (rule):", W.rec.nunique())
# ---- E joint model ----
co = []
for rec, g in W.groupby("rec"):
    if g.cs_rate.nunique() < 4 or g.ss_rate.nunique() < 4 or len(g) < 12: continue
    zc, zs_ = (g.cs_rate - g.cs_rate.mean()) / g.cs_rate.std(), (g.ss_rate - g.ss_rate.mean()) / g.ss_rate.std()
    y = (g.floor_z - g.floor_z.mean()) / g.floor_z.std(); X = np.c_[np.ones(len(g)), zc, zs_]; b = np.linalg.lstsq(X, y, rcond=None)[0]
    co.append(dict(rec=rec, beta_cs=b[1], beta_ss=b[2]))
JM = pd.DataFrame(co)
# ---- F matched strata ----
W["ss_t"] = W.groupby("rec").ss_rate.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)); W["cs_b"] = pd.cut(W.cs_rate, [-0.001, 0.5, 1.5, 100], labels=False)
eff = []
for rec, g in W.groupby("rec"):
    e_cs = [g[(g.ss_t == t) & (g.cs_b == 2)].floor_z.mean() - g[(g.ss_t == t) & (g.cs_b == 0)].floor_z.mean() for t in range(3)]
    e_ss = [g[(g.cs_b == b) & (g.ss_t == 2)].floor_z.mean() - g[(g.cs_b == b) & (g.ss_t == 0)].floor_z.mean() for b in range(3)]
    eff.append(dict(rec=rec, cs_effect=np.nanmean(e_cs), ss_effect=np.nanmean(e_ss)))
MS = pd.DataFrame(eff).dropna()
# ---- G summation model (kernel A, tau from the isolated-CS fit; same shifted windows) ----
rows = []
for c in cells:
    tau0 = c["tau_orig"]
    if not (np.isfinite(c.get("A", np.nan)) and np.isfinite(tau0)): continue
    c["tau"] = tau0; pred = m.model_prediction(c); c["tau"] = LAG
    g = win[(win.cid == c["cid"]) & (win.label == c["label"])]
    for _, w in g.iterrows():
        i0, i1 = int((w.t0 + LAG) * c["cal_sr"]), int((w.t0 + LAG + 4.0) * c["cal_sr"])
        rows.append(dict(cid=c["cid"], cs_rate=w.cs_rate, obs_z=w.floor_z, pred_z=(np.nanpercentile(pred[i0:i1], 20) - c["base"]) / c["noise"]))
MW = pd.DataFrame(rows); MW.to_csv(OUT + "/G_model_vs_observed_windows_lag167.csv", index=False)
# ---- plotting (same style as CS_claims_figure_v3) ----
INK, MUTED = "#222222", "#8c8c8c"; CS_COL, SS_COL = "#d62728", "#222222"; SC = {"anst": "#0072B2", "awake": "#009E73", "motor": "#E69F00"}
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.labelsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
mm = 1 / 25.4
def panel(name, fn):
    f = plt.figure(figsize=(54 * mm, 50 * mm)); ax = f.add_axes([15 / 54, 1 - 40 / 50, 30 / 54, 30 / 50]); fn(ax); f.savefig(f"{OUT}/S5_{name}_lag167.svg"); plt.close(f)
def pD(ax):
    w = W[W.rec.isin(B44)].copy(); EDGES = [0, .25, .5, 1, 1.5, 20]; w["bin"] = pd.cut(w.cs_rate, EDGES, include_lowest=True)
    g = w.groupby(["rec", "cell_state", "bin"], observed=True).agg(r=("cs_rate", "mean"), f=("floor_z", "mean")).reset_index()
    for st in ["anst", "awake", "motor"]:
        xs, ys, es = [], [], []
        for b, gg in g[g.cell_state == st].groupby("bin", observed=True):
            if len(gg) >= 3: xs.append(gg.r.mean()); ys.append(gg.f.mean()); es.append(gg.f.sem())
        ax.errorbar(xs, ys, es, color=SC[st], marker="o", ms=2, lw=0.8, capsize=1, label=st)
    nb = g.groupby("bin", observed=True).rec.nunique()
    ax.set_xlabel("CS rate (Hz, 4-s windows)"); ax.set_ylabel("Calcium floor (z)"); ax.set_title("Floor vs CS rate")
    ax.text(0.97, 0.04, "recordings per bin\n" + "/".join(str(v) for v in nb.values), transform=ax.transAxes, ha="right", va="bottom", linespacing=1.1); ax.legend(frameon=False, handletextpad=0.1, borderpad=0.1, loc="upper left")
def dots(ax, cols, labels, colors, ylab, title, n):
    for i, (c_, col) in enumerate(zip(cols, colors)):
        v = c_.dropna().values; ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=5, color=col, lw=0, alpha=0.7); ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=col, lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.set_xticks(range(len(cols))); ax.set_xticklabels(labels); ax.set_ylabel(ylab); ax.set_title(title); ax.set_xlabel(f"n = {n} recordings", color=MUTED)
def pE(ax): dots(ax, [JM.beta_cs, JM.beta_ss], ["CS rate", "simple-spike\nrate"], [CS_COL, SS_COL], "Standardized floor effect", "CS vs simple spikes", len(JM))
def pF(ax): dots(ax, [MS.cs_effect, MS.ss_effect], ["high vs low CS,\nSS matched", "high vs low SS,\nCS matched"], [CS_COL, SS_COL], "Floor difference (z)", "Matched windows", len(MS))
def pG(ax):
    mw = MW.copy()
    for c_ in ["obs_z", "pred_z", "cs_rate"]: mw[c_ + "_c"] = mw[c_] - mw.groupby("cid")[c_].transform("mean")
    mw["bin"] = pd.cut(mw.cs_rate, [-0.001, .25, .5, .75, 1, 3]); so, sp = stats.linregress(mw.cs_rate_c, mw.obs_z_c).slope, stats.linregress(mw.cs_rate_c, mw.pred_z_c).slope
    g = mw.groupby(["cid", "bin"], observed=True).agg(x=("cs_rate", "mean"), o=("obs_z_c", "mean"), p=("pred_z_c", "mean")).reset_index(); a = g.groupby("bin", observed=True); x = a.x.mean()
    ax.errorbar(x, a.o.mean(), a.o.sem(), color=CS_COL, marker="o", ms=2.5, lw=0.9, capsize=1.2, label="observed"); ax.errorbar(x, a.p.mean(), a.p.sem(), color=MUTED, marker="s", ms=2.2, lw=0.9, capsize=1.2, ls="--", label="linear-sum model")
    ax.axhline(0, color=MUTED, lw=0.4, ls=":"); ax.set_xlabel("CS rate (Hz, 4-s windows)"); ax.set_ylabel("Floor vs cell mean (z)"); ax.set_title("Summation test")
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.3); ax.legend(frameon=False, handletextpad=0.3, borderpad=0.1, loc="upper left"); ax.text(0.97, 0.05, f"slope: {so:.2f} vs {sp:.2f} z/Hz", transform=ax.transAxes, ha="right", va="bottom")
    global SLOPES; SLOPES = (so, sp, mw.cid.nunique())
for n_, f_ in (("D", pD), ("E", pE), ("F", pF), ("G", pG)): panel(n_, f_)
JM.to_csv(OUT + "/E_joint_model_lag167.csv", index=False); MS.to_csv(OUT + "/F_matched_strata_lag167.csv", index=False); W.to_csv(OUT + "/windows_lag167.csv", index=False)
res = [f"lag = {LAG} s for every cell; recordings kept by rule: {W.rec.nunique()}; D uses the {W.rec.isin(B44).groupby(W.rec).first().sum()} also in B",
 f"E: n={len(JM)}; beta_CS median {JM.beta_cs.median():.2f}, positive {int((JM.beta_cs>0).sum())}/{len(JM)}, p={stats.wilcoxon(JM.beta_cs)[1]:.2g}; beta_SS median {JM.beta_ss.median():.2f}, positive {int((JM.beta_ss>0).sum())}, p={stats.wilcoxon(JM.beta_ss)[1]:.2g}; CS>SS {int((JM.beta_cs>JM.beta_ss).sum())}/{len(JM)}, paired p={stats.wilcoxon(JM.beta_cs, JM.beta_ss)[1]:.2g}",
 f"F: n={len(MS)}; CS effect median {MS.cs_effect.median():.2f} z, positive {int((MS.cs_effect>0).sum())}/{len(MS)}, p={stats.wilcoxon(MS.cs_effect)[1]:.2g}; SS effect median {MS.ss_effect.median():.2f}, positive {int((MS.ss_effect>0).sum())}, p={stats.wilcoxon(MS.ss_effect)[1]:.2g}",
 f"G: n={SLOPES[2]} recordings; slope observed {SLOPES[0]:.2f} vs linear-sum {SLOPES[1]:.2f} z/Hz"]
open(OUT + "/lag167_results.txt", "w").write("\n".join(res)); print("\n".join(res))
