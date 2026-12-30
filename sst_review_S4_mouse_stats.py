"""Fig S4 (SST) panels A-D,F: original tests vs mouse-aware mixed models (11 SST mice; mouse = cage + marking from the folder path).
Reads sst_length_control_cell_summary.csv (read-only); writes only to <length_control>/review_stats/.
 A  long vs short full-recording correlation : original Welch t  | LMM  fisherz ~ group + (1|mouse) | + brain-state covariate | Mann-Whitney
 B  first min / second min / full recording  : original paired t (Fisher z) | LMM on paired differences (1|mouse) | Wilcoxon ; Holm over the 3 pairs
 C  mean FR first vs second half             : original paired t | LMM on differences (1|mouse) | Wilcoxon
 D  correlation by brain state               : original Welch t pairs | LMM state + (1|mouse), Tukey/Holm | Mann-Whitney ; Holm over 6 pairs
 F  FR SD vs mean FR                         : Pearson (all cells) | LMM slope with (1|mouse) on z-scored variables
"""
import os, re, itertools, warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
D = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\control\lenght_control"
OUT = os.path.join(D, "review_stats"); os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(D, "sst_length_control_cell_summary.csv"))
def mouse_of(f):
    p = str(f).replace("/", "\\").split("\\"); k = [i for i, s in enumerate(p) if s.lower() == "michal_rubin"][0]
    cage, mark = p[k + 1].lower(), p[k + 2].lower()
    if re.fullmatch(r"[a-z]{1,3}", mark): return f"{cage}-{mark}"
    return "srugc29-wh" if cage == "srugc29" else f"{cage}-?"
d["mouse"] = d.folder.map(mouse_of)
assert not d.mouse.str.contains(r"\?").any(); d["long"] = d.is_two_min_like.astype(bool)
fz = lambda r: np.arctanh(np.clip(r, -0.999, 0.999))
star = lambda p: "n/a" if not np.isfinite(p) else "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); out[i] = run
    return out
def fit_best(formula, data, groups):
    best = None
    for opt in ("lbfgs", "powell", "nm", "bfgs"):
        try:
            r = smf.mixedlm(formula, data, groups=groups).fit(reml=False, method=opt, disp=False)
            if np.isfinite(r.llf) and np.all(np.isfinite(r.bse_fe)) and (best is None or r.llf > best.llf + 1e-9): best = r
        except Exception: pass
    if best is None: raise RuntimeError("no LMM converged")
    return best
def cluster_ols(formula, data, groups, term):
    o = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}); return o.params[term], o.pvalues[term]
L = []; ROWS = []
def P(s=""): print(s); L.append(s)
def rec(panel, test, p, extra=""): ROWS.append(dict(panel=panel, test=test, p=p, extra=extra))
def lmm_const(diff, mouse):   # diff ~ 1 + (1|mouse)
    t = pd.DataFrame(dict(y=np.asarray(diff, float), m=np.asarray(mouse))).dropna()
    try: f = fit_best("y ~ 1", t, t.m); est, p = f.params["Intercept"], f.pvalues["Intercept"]
    except Exception: est, p = np.nan, np.nan
    if not np.isfinite(p): est, p = cluster_ols("y ~ 1", t, t.m, "Intercept")   # mouse variance at 0 boundary -> mouse-clustered robust SE
    return est, p, len(t), t.m.nunique()
P(f"SST cells {len(d)}, mice {d.mouse.nunique()}; long {int(d.long.sum())}, short {int((~d.long).sum())}; states {d.brainState.value_counts().to_dict()}")
# ---------- A
P("\n=== A: long vs short full-recording correlation ===")
d["z_full"] = fz(d.corr_fr_cal_full_recording)
a = d[["z_full", "long", "mouse", "brainState"]].dropna(); a["grp"] = np.where(a.long, "long", "short")
w = stats.ttest_ind(a.z_full[a.long], a.z_full[~a.long], equal_var=False); P(f"original Welch t (raw r): p = {stats.ttest_ind(d.corr_fr_cal_full_recording[d.long].dropna(), d.corr_fr_cal_full_recording[~d.long].dropna(), equal_var=False).pvalue:.3g}")
m = fit_best("z_full ~ grp", a, a.mouse); P(f"LMM (1|mouse): diff short-long (Fisher z) = {m.params['grp[T.short]']:.3f}, p = {m.pvalues['grp[T.short]']:.3g}"); rec("A", "LMM mouse", m.pvalues["grp[T.short]"])
try:
    m2 = smf.mixedlm("z_full ~ grp + C(brainState)", a, groups=a.mouse).fit(reml=False, method="powell", disp=False); P(f"LMM (1|mouse) + brain-state covariate: p = {m2.pvalues['grp[T.short]']:.3g}"); rec("A", "LMM mouse+state", m2.pvalues["grp[T.short]"])
except Exception as e:
    ols = smf.ols("z_full ~ grp + C(brainState)", a).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(a.mouse)[0]}); P(f"LMM with covariate singular ({type(e).__name__}); OLS + brain-state, mouse-clustered SE: p = {ols.pvalues['grp[T.short]']:.3g}"); rec("A", "OLS cluster mouse+state", ols.pvalues["grp[T.short]"])
mw = stats.mannwhitneyu(a.z_full[a.long], a.z_full[~a.long]); P(f"Mann-Whitney: p = {mw.pvalue:.3g}"); rec("A", "MWU", mw.pvalue)
P("long vs short by brain state: " + str(pd.crosstab(a.grp, a.brainState).to_dict("index")))
# ---------- B
P("\n=== B: first minute / second minute / full recording (46 long cells) ===")
b = d[d.long].copy(); cols = {"first minute": "corr_fr_cal_first_minute", "second minute": "corr_fr_cal_second_minute", "full recording": "corr_fr_cal_full_recording"}
rows = []
for (n1, c1), (n2, c2) in itertools.combinations(cols.items(), 2):
    x, y = fz(b[c1]), fz(b[c2]); ok = x.notna() & y.notna(); t = stats.ttest_rel(y[ok], x[ok]); wl = stats.wilcoxon(y[ok], x[ok])
    est, pm, n, nm = lmm_const((y - x)[ok], b.mouse[ok]); rows.append((f"{n1} vs {n2}", t.pvalue, pm, wl.pvalue, est, n, nm))
ph = holm([r[1] for r in rows]); pmh = holm([r[2] for r in rows]); pwh = holm([r[3] for r in rows])
P(f"{'pair':<34}{'paired t (orig)':>18}{'orig Holm':>14}{'LMM mouse':>14}{'LMM Holm':>14}{'Wilcoxon':>14}{'Wilc Holm':>14}")
for r, a1, a2, a3 in zip(rows, ph, pmh, pwh):
    P(f"{r[0]:<34}{r[1]:>12.3g} {star(r[1]):<5}{a1:>9.3g} {star(a1):<4}{r[2]:>9.3g} {star(r[2]):<4}{a2:>9.3g} {star(a2):<4}{r[3]:>9.3g} {star(r[3]):<4}{a3:>9.3g} {star(a3):<4}")
    rec("B", r[0] + " | paired t Holm", a1); rec("B", r[0] + " | LMM mouse Holm", a2); rec("B", r[0] + " | Wilcoxon Holm", a3)
# ---------- C
P("\n=== C: mean FR first vs second half (46 long cells) ===")
x, y = b.mean_fr_first_half_hz, b.mean_fr_second_half_hz; ok = x.notna() & y.notna()
t = stats.ttest_rel(y[ok], x[ok]); wl = stats.wilcoxon(y[ok], x[ok]); est, pm, n, nm = lmm_const((y - x)[ok], b.mouse[ok])
P(f"paired t p = {t.pvalue:.3g} | LMM (1|mouse) diff = {est:.3f} Hz, p = {pm:.3g} (n = {n}, {nm} mice) | Wilcoxon p = {wl.pvalue:.3g}"); rec("C", "LMM mouse", pm)
# ---------- D
P("\n=== D: correlation by brain state (all cells) ===")
S = ["anst", "awake", "motor"]; dd = d[["z_full", "mouse", "brainState", "corr_fr_cal_full_recording"]].dropna(); dd = dd[dd.brainState.isin(S)]
dd["brainState"] = pd.Categorical(dd.brainState, categories=S)
f1 = fit_best("z_full ~ C(brainState)", dd, dd.mouse); n1 = fit_best("z_full ~ 1", dd, dd.mouse)
lr = max(0, 2 * (f1.llf - n1.llf)); P(f"overall state effect, LR test (1|mouse): chi2 = {lr:.2f}, p = {stats.chi2.sf(lr, 2):.3g}; mouse variance = {float(f1.cov_re.iloc[0,0]):.4f}")
names = list(f1.fe_params.index); cov = f1.cov_params().loc[names, names].values; v = f1.fe_params.values
def mv(s):
    x = np.zeros(len(names)); x[names.index("Intercept")] = 1
    if s != S[0]: x[names.index(f"C(brainState)[T.{s}]")] = 1
    return x
rows = []
for s1, s2 in itertools.combinations(S, 2):
    c = mv(s2) - mv(s1); est = c @ v; se = np.sqrt(c @ cov @ c); z = est / se; pr = 2 * stats.norm.sf(abs(z)); pt = stats.studentized_range.sf(np.sqrt(2) * abs(z), len(S), np.inf)
    A_ = dd[dd.brainState == s1].corr_fr_cal_full_recording; B_ = dd[dd.brainState == s2].corr_fr_cal_full_recording
    rows.append((f"{s1}-{s2}", stats.ttest_ind(A_, B_, equal_var=False).pvalue, pr, pt, stats.mannwhitneyu(A_, B_).pvalue))
ph = holm([r[1] for r in rows]); pmh = holm([r[2] for r in rows]); pwh = holm([r[4] for r in rows])
P(f"{'pair':<14}{'Welch (orig)':>16}{'orig Holm':>14}{'LMM Tukey':>14}{'LMM Holm':>14}{'MWU Holm':>14}")
for r, a1, a2, a3 in zip(rows, ph, pmh, pwh):
    P(f"{r[0]:<14}{r[1]:>10.3g} {star(r[1]):<5}{a1:>8.3g} {star(a1):<5}{r[3]:>8.3g} {star(r[3]):<5}{a2:>8.3g} {star(a2):<5}{a3:>8.3g} {star(a3):<4}"); rec("D", r[0] + " | LMM Holm", a2); rec("D", r[0] + " | LMM Tukey", r[3])
# ---------- F
P("\n=== F: FR SD vs mean FR (all cells) ===")
f = d[["mean_fr_full_recording_hz", "std_fr_full_recording_hz", "mouse"]].dropna().rename(columns={"mean_fr_full_recording_hz": "mfr", "std_fr_full_recording_hz": "sd"})
r_, p_ = stats.pearsonr(f.mfr, f.sd); f["zx"] = (f.mfr - f.mfr.mean()) / f.mfr.std(); f["zy"] = (f.sd - f.sd.mean()) / f.sd.std()
mm = fit_best("zy ~ zx", f, f.mouse)
P(f"Pearson r = {r_:.3f}, p = {p_:.3g} (n = {len(f)}) | LMM (1|mouse) standardized slope = {mm.params['zx']:.3f} [{mm.conf_int().loc['zx',0]:.3f}, {mm.conf_int().loc['zx',1]:.3f}], p = {mm.pvalues['zx']:.3g}; "
  f"Spearman r = {stats.spearmanr(f.mfr, f.sd)[0]:.3f}"); rec("F", "LMM mouse slope", mm.pvalues["zx"])
pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "S4_mouse_stats_comparison.csv"), index=False)
open(os.path.join(OUT, "S4_mouse_stats_comparison.txt"), "w", encoding="utf-8").write("\n".join(L))
