"""Reviewer-response statistics for Fig. 2 (reads review_controls/fig2_events.csv + fig2_controls.csv; writes only into review_controls/).

A  nesting: calcium amplitude vs voltage AUC / event length with random effects (cell, mouse) + within-cell correlations
B  independent contribution: AUC after accounting for spike number (LMM, likelihood-ratio test, partial within-cell correlation)
C   single-spike detectability: amplitude of isolated single-spike events vs matched quiet-time control windows (same statistic), ROC AUC, hit rate at fixed
   false-positive rate, cluster bootstrap over cells
D  identical-window check (CS window, 300 ms, for every event type; events kept only if no other event starts before the peak) for A-C

Amplitude = calcium z at the peak minus the median z in the 210 ms before the first spike (pipeline's amp_local_z, but NOT clipped at 0 for the control comparison).
"""
import os, warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
OUT = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\calciumRes\eventcal3\review_controls"
rng = np.random.default_rng(2026)
E = pd.read_csv(os.path.join(OUT, "fig2_events.csv")); CT = pd.read_csv(os.path.join(OUT, "fig2_controls_rule.csv"))
E = E.drop_duplicates(["cell_folder", "suffix", "event_idx"]).copy(); CT = CT.drop_duplicates(["cell_folder", "suffix", "t_cal"]).copy()
# mouse = cage + marking (e.g. rugc40-r), from the DB 'Mice' column; unmarked/mislabeled rows fixed from their folder path
_db = pd.read_csv(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv").dropna(subset=["Link"])
_fix = {"srugc40-l": "rugc40-l", "rugc42": "rugc42-wh", "rugc42-42": "rugc42-wh", "rugc43": "rugc43-x", "rugc44": "rugc44-l"}
_norm = lambda p: str(p).replace("/", "\\").lower().rstrip("\\")
_map = {_norm(l): _fix.get(str(m).strip().lower(), str(m).strip().lower()) for l, m in zip(_db.Link, _db.Mice)}
mouse = lambda p: _map.get(_norm(p), "UNMAPPED")
for d in (E, CT): d["mouse"] = d.cell_folder.map(mouse); d["cell"] = d.cell_folder.astype(str) + "::" + d.suffix.astype(str)
CT300 = CT[CT.next_first_cal > CT.pk300].copy()   # 300 ms analysis: controls also need no event starting before the peak
E["w300_clean"] = (E.next_first_cal > E.pk300) & (E.pk300 >= 0)           # no other event starts before the 300 ms peak
E["w150_clean"] = (E.next_first_cal > E.pk150) & (E.pk150 >= 0)
E["amp_pipe"] = E.amp_local_z
SEL = E[E.include & E.event_type.isin(["simple", "complex", "plateau"])].copy()
SEL["cls"] = np.where(SEL.event_type == "simple", np.where(SEL.n_spikes == 1, "single", "simple_burst"), "complex")
lines = []
def P(s=""): print(s); lines.append(s)
P("REVIEWER-RESPONSE CONTROLS FOR FIG. 2 (pyr_review_fig2_stats.py)")
P(f"events: {len(E)} total, {len(SEL)} selected (include = True); cells {SEL.cell.nunique()}, mice {SEL.mouse.nunique()}; control windows {len(CT)} in {CT.cell.nunique()} cells")
P("classes (selected): " + ", ".join(f"{k} {v}" for k, v in SEL.cls.value_counts().items()))
P()


def zs(x): x = np.asarray(x, float); return (x - np.nanmean(x)) / np.nanstd(x)


def lmm(df, formula, label):
    """random intercept for mouse (groups) + variance component for cell nested in mouse; falls back to cell-only"""
    try:
        m = smf.mixedlm(formula, df, groups="mouse", re_formula="1", vc_formula={"cell": "0 + C(cell)"}).fit(reml=False, method="lbfgs")
        grp = "mouse + cell-in-mouse"
    except Exception:
        m = smf.mixedlm(formula, df, groups="cell").fit(reml=False, method="lbfgs"); grp = "cell only (mouse model failed)"
    return m, grp


def within_cell(df, x, y, min_n=8):
    rows = []
    for c, g in df.groupby("cell"):
        g = g[[x, y]].dropna()
        if len(g) >= min_n and g[x].std() > 0 and g[y].std() > 0:
            r, _ = stats.pearsonr(g[x], g[y]); rows.append((c, len(g), r, stats.spearmanr(g[x], g[y])[0]))
    t = pd.DataFrame(rows, columns=["cell", "n", "r", "rho"])
    if len(t) < 3: return t, np.nan, np.nan
    z = np.arctanh(t.r.clip(-0.999, 0.999)); return t, float(np.tanh(z.mean())), float(stats.ttest_1samp(z, 0).pvalue)


def block_AB(df, ycol, tag):
    P(f"--- A/B: {tag} (n = {len(df)} events, {df.cell.nunique()} cells, {df.mouse.nunique()} mice) ---")
    d = df.dropna(subset=[ycol, "voltage_auc", "event_length_s", "n_spikes"]).copy()
    d["y"] = zs(d[ycol]); d["auc"] = zs(d.voltage_auc); d["len"] = zs(d.event_length_s); d["nsp"] = zs(d.n_spikes); d["lauc"] = zs(np.log1p(d.voltage_auc.clip(lower=0)))
    pooled = {k: stats.pearsonr(d[k], d.y) for k in ("auc", "len", "nsp")}
    P("pooled Pearson r (events treated as independent, as in the figure): " + ", ".join(f"{k} r = {v[0]:.2f}" for k, v in pooled.items()))
    for x, nm in (("voltage_auc", "voltage AUC"), ("event_length_s", "event length"), ("n_spikes", "spike number")):
        t, rbar, p = within_cell(d, x, ycol)
        P(f"within-cell {nm}: {len(t)} cells (>= 8 events), mean r = {rbar:.2f} (Fisher z), t-test p = {p:.2g}; median per-cell r = {t.r.median():.2f}; positive in {(t.r > 0).sum()} of {len(t)}")
        t.to_csv(os.path.join(OUT, f"fig2_withincell_{tag}_{x}.csv"), index=False)
    res = {}
    for name, f in (("AUC alone", "y ~ auc"), ("event length alone", "y ~ len"), ("spike number alone", "y ~ nsp"), ("spike number + AUC", "y ~ nsp + auc"),
                    ("spike number + AUC + length", "y ~ nsp + auc + len"), ("spike number + AUC + event type", "y ~ nsp + auc + C(event_type)")):
        try:
            m, grp = lmm(d, f, name); res[name] = m
            ci = m.conf_int()
            P(f"LMM [{grp}] {name}: " + "; ".join(f"{k} = {m.params[k]:.2f} [{ci.loc[k,0]:.2f}, {ci.loc[k,1]:.2f}] p = {m.pvalues[k]:.2g}" for k in m.params.index if k in ("auc", "len", "nsp")) + f"; logLik {m.llf:.1f}")
        except Exception as exc:
            P(f"LMM {name}: failed ({exc})")
    if "spike number alone" in res and "spike number + AUC" in res:
        lr = 2 * (res["spike number + AUC"].llf - res["spike number alone"].llf); P(f"likelihood-ratio test, AUC added to spike number: chi2(1) = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.2g}")
    if "AUC alone" in res and "spike number + AUC" in res:
        lr = 2 * (res["spike number + AUC"].llf - res["AUC alone"].llf); P(f"likelihood-ratio test, spike number added to AUC: chi2(1) = {lr:.2f}, p = {stats.chi2.sf(lr, 1):.2g}")
    # partial within-cell correlation of AUC with amplitude after removing spike number and event type
    d["y_c"] = d.y - d.groupby("cell").y.transform("mean"); d["auc_c"] = d.auc - d.groupby("cell").auc.transform("mean"); d["nsp_c"] = d.nsp - d.groupby("cell").nsp.transform("mean")
    ry = smf.ols("y_c ~ nsp_c + C(event_type)", d).fit().resid; rx = smf.ols("auc_c ~ nsp_c + C(event_type)", d).fit().resid
    r_, p_ = stats.pearsonr(rx, ry); P(f"partial correlation AUC - amplitude, within cell, controlling spike number + event type: r = {r_:.2f} (events pooled, p = {p_:.2g} not cluster-corrected)")
    # by event class
    for cls, g in d.groupby("cls" if "cls" in d else "event_type"):
        if len(g) > 30:
            t, rbar, p = within_cell(g, "voltage_auc", ycol); P(f"  {cls}: n = {len(g)}; within-cell AUC-amplitude mean r = {rbar:.2f} (cells {len(t)}, p = {p:.2g})")
    P()


def hit_rate(sig, ctrl, fpr):
    thr = np.nanpercentile(ctrl, 100 * (1 - fpr)); return float(np.mean(sig > thr)), float(thr)


def block_C(sig_df, ctrl_df, a_sig, a_ctrl, tag, cap):
    P(f"--- C: single-spike detectability, {tag} ---")
    s = sig_df.dropna(subset=[a_sig]); c = ctrl_df.dropna(subset=[a_ctrl])
    cells = sorted(set(s.cell) & set(c.cell)); s = s[s.cell.isin(cells)]; c = c[c.cell.isin(cells)]
    P(f"single-spike events: {len(s)} in {s.cell.nunique()} cells; control windows: {len(c)} (same cells)")
    ms, mc = s[a_sig].mean(), c[a_ctrl].mean()
    P(f"mean amplitude: single spikes {ms:.2f} z (pipeline value, clipped at 0: {np.clip(s[a_sig], 0, None).mean():.2f}); matched quiet-time controls {mc:.2f} z; difference {ms - mc:.2f} z")
    pc = pd.DataFrame({"sig": s.groupby("cell")[a_sig].mean(), "ctrl": c.groupby("cell")[a_ctrl].mean(), "n": s.groupby("cell").size()}).dropna(); pc = pc[pc.n >= 3]
    P(f"per cell (>= 3 singles, {len(pc)} cells): mean difference {np.mean(pc.sig - pc.ctrl):.2f} z, positive in {(pc.sig > pc.ctrl).sum()} of {len(pc)}, Wilcoxon p = {stats.wilcoxon(pc.sig - pc.ctrl).pvalue:.2g}")
    y = np.r_[np.ones(len(s)), np.zeros(len(c))]; x = np.r_[s[a_sig], c[a_ctrl]]
    auc = roc_auc_score(y, x); sg = {k: v.values for k, v in s.groupby("cell")[a_sig]}; cg = {k: v.values for k, v in c.groupby("cell")[a_ctrl]}; ks = list(sg)
    bs = []
    for _ in range(1000):
        pick = rng.choice(ks, len(ks)); xs = np.concatenate([sg[k] for k in pick]); xc = np.concatenate([cg[k] for k in pick])
        bs.append(roc_auc_score(np.r_[np.ones(len(xs)), np.zeros(len(xc))], np.r_[xs, xc]))
    P(f"ROC AUC (single spike vs control window) = {auc:.2f}, 95% CI over cells (bootstrap) {np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}  (0.5 = not distinguishable)")
    for fpr in (0.05, 0.01):
        h, thr = hit_rate(s[a_sig].values, c[a_ctrl].values, fpr); hb = []
        for _ in range(1000):
            pick = rng.choice(ks, len(ks)); xs = np.concatenate([sg[k] for k in pick]); xc = np.concatenate([cg[k] for k in pick]); hb.append(hit_rate(xs, xc, fpr)[0])
        P(f"detection probability at {int(fpr*100)}% false-positive rate (threshold {thr:.2f} z from the control windows): {h:.2f} (95% CI {np.percentile(hb, 2.5):.2f}-{np.percentile(hb, 97.5):.2f}); chance = {fpr:.2f}")
    # threshold per cell (each cell's own control distribution)
    hh = [np.mean(sg[k] > np.nanpercentile(cg[k], 95)) for k in ks if len(cg[k]) >= 50]
    P(f"per-cell threshold (own controls, 95th percentile): median hit rate {np.median(hh):.2f} over {len(hh)} cells")
    P()
    return s, c, auc


# ---------------- A/B on the figure's event set ----------------
block_AB(SEL, "amp_pipe", "figure_windows_150_300")
# ---------------- C on the figure's definition (150 ms window for simple events) ----------------
SING = SEL[(SEL.cls == "single")]
sC, cC, aucC = block_C(SING, CT, "amp150_raw", "amp150_raw", "150 ms window (as in the figure)", 150)

# ---------------- C by brain state ----------------
P("--- C by brain state (150 ms window, rule-matched controls) ---")
for stt, g in SING.groupby("brainState"):
    ss = g.dropna(subset=["amp150_raw"]); cc_ = CT[CT.cell.isin(set(ss.cell))]
    if len(ss) < 20 or len(cc_) < 50: P(f"  {stt}: too few (singles {len(ss)}, controls {len(cc_)})"); continue
    au = roc_auc_score(np.r_[np.ones(len(ss)), np.zeros(len(cc_))], np.r_[ss.amp150_raw, cc_.amp150_raw])
    pc_ = pd.DataFrame({"s": np.clip(ss.amp150_raw, 0, None).groupby(ss.cell).mean(), "c": np.clip(cc_.amp150_raw, 0, None).groupby(cc_.cell).mean()}).dropna()
    P(f"  {stt}: singles {len(ss)} in {ss.cell.nunique()} cells, controls {len(cc_)} in {cc_.cell.nunique()} cells; cell-averaged (clipped) single {pc_.s.mean():.2f} z vs control {pc_.c.mean():.2f} z; ROC AUC {au:.2f}")
P()
# ---------------- D: identical window = the complex-spike window (300 ms), no other event starting before the peak ----------------
D = SEL[SEL.w300_clean].copy(); D["amp300"] = D.amp300_raw
P(f"=== D: IDENTICAL WINDOW (300 ms for every event type; kept only if no other event starts before the peak): {len(D)} of {len(SEL)} selected events kept; "
  + ", ".join(f"{k} {int(v)}" for k, v in D.cls.value_counts().items()) + " ===")
D["amp_pipe300"] = np.clip(D.amp300_raw, 0, None)
block_AB(D, "amp_pipe300", "identical_300ms")
sD, cD, aucD = block_C(D[D.cls == "single"], CT300, "amp300_raw", "amp300_raw", "300 ms window (identical to the complex-spike window)", 300)
# same-spike-count comparison, simple burst vs complex, 300 ms for both
rows = []
for n in range(2, 7):
    for cls in ("simple_burst", "complex"):
        g = D[(D.cls == cls) & (D.n_spikes == n)]
        if len(g): rows.append(dict(n_spikes=n, cls=cls, n_events=len(g), n_cells=g.cell.nunique(), mean_amp300=g.amp300_raw.mean()))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "fig2_identical_window_same_spike_count.csv"), index=False)
P("same spike count, simple burst vs complex, 300 ms window for both (mean calcium amplitude, z):"); P(T.round(2).to_string(index=False))
cp = []
for n in range(2, 7):
    a = D[(D.cls == "simple_burst") & (D.n_spikes == n)].groupby("cell").amp300_raw.mean(); b = D[(D.cls == "complex") & (D.n_spikes == n)].groupby("cell").amp300_raw.mean()
    both = a.index.intersection(b.index)
    if len(both) >= 4: cp.append(f"n = {n}: {len(both)} cells with both, complex - simple = {np.mean(b[both] - a[both]):.2f} z, paired Wilcoxon p = {stats.wilcoxon(b[both] - a[both]).pvalue:.2g}")
P("paired by cell: " + (" | ".join(cp) if cp else "not enough cells with both event classes"))
P()
# control level summary
P(f"control-window amplitude (the maximum-of-noise bias): 150 ms window {CT.amp150_raw.mean():.2f} z; 300 ms window {CT300.amp300_raw.mean():.2f} z")
P(f"controls follow the pipeline isolation rule (no simple event 250 ms before / 150 ms after, no complex event 400 ms before / 150 ms after, >= 200 ms from recording start): {len(CT)} windows in {CT.cell.nunique()} of {SEL.cell.nunique()} recordings")

# ---------------- figure ----------------
plt.rcParams.update({"font.family": "Arial", "font.size": 6, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
f, ax = plt.subplots(1, 3, figsize=(175 / 25.4, 50 / 25.4), gridspec_kw=dict(wspace=0.5))
bins = np.linspace(-2, 4, 40)
for a_, (s_, c_, col, nm, a1, a2) in zip(ax[:2], ((sC, cC, "#222222", "150 ms (figure)", "amp150_raw", "amp150_raw"), (sD, cD, "#d62728", "300 ms (identical window)", "amp300_raw", "amp300_raw"))):
    a_.hist(c_[a2], bins, color="#bbbbbb", density=True, label="quiet-time controls"); a_.hist(s_[a1], bins, histtype="step", color=col, lw=1, density=True, label="single spikes")
    a_.set_title(f"Single spike vs control\n{nm}"); a_.set_xlabel("Calcium amplitude (z)"); a_.set_ylabel("Density"); a_.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.2)
    a_.set_xlim(-2, 4); a_.set_ylim(0, a_.get_ylim()[1] * 1.25)
    a_.text(0.97, 0.55, f"ROC AUC {aucC if col == '#222222' else aucD:.2f}", transform=a_.transAxes, ha="right")
t, rbar, p = within_cell(SEL.assign(auc=SEL.voltage_auc), "voltage_auc", "amp_pipe")
ax[2].hist(t.r, 15, color="#8c8c8c"); ax[2].axvline(0, color="k", lw=0.5); ax[2].axvline(t.r.median(), color="#d62728", lw=1)
ax[2].set_title("Within-cell AUC-amplitude r"); ax[2].set_xlabel("Pearson r per cell"); ax[2].set_ylabel("Cells"); ax[2].text(0.97, 0.9, f"median {t.r.median():.2f}\nn = {len(t)} cells", transform=ax[2].transAxes, ha="right", va="top")
for ext in ("svg", "png", "pdf"): f.savefig(os.path.join(OUT, f"fig2_review_controls.{ext}"), dpi=200, bbox_inches="tight")
open(os.path.join(OUT, "fig2_review_controls_results.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("saved")
