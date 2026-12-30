"""Brain-state comparisons for Fig S1 B,C (mean FR, FR SD, CS event rate): several valid tests side by side.
Reads brain_state_cellavg_properties.csv (read-only); writes only to brain_state_properties/review_stats/.
M1 original   : LMM, random intercept = cell (ML), Tukey-approx / Holm   (what the figure shows)
M2 mouse      : LMM, random intercept = mouse + variance component cell-in-mouse (ML)
M3 mouse+rank : M2 on rank-transformed values (no normality assumption)
M4 nonparam   : per pair, Wilcoxon signed-rank on cells recorded in both states if >=6 shared cells, else Mann-Whitney U (unpaired)
All p-values: raw and Holm across the 6 state pairs, per metric."""
import os, itertools, warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
D = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\calciumRes\eventcal3\brain_state_properties"
OUT = os.path.join(D, "review_stats"); os.makedirs(OUT, exist_ok=True)
d0 = pd.read_csv(os.path.join(D, "brain_state_cellavg_properties.csv"))
db = pd.read_csv(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv").dropna(subset=["Link"])
fix = {"srugc40-l": "rugc40-l", "rugc42": "rugc42-wh", "rugc42-42": "rugc42-wh", "rugc43": "rugc43-x", "rugc44": "rugc44-l"}
nm = lambda p: str(p).replace("/", "\\").lower().rstrip("\\")
mp = {nm(l): fix.get(str(m).strip().lower(), str(m).strip().lower()) for l, m in zip(db.Link, db.Mice)}
d0["mouse"] = d0.cell_folder.map(lambda p: mp.get(nm(p), "UNMAPPED")); d0["cell"] = d0.cell_folder.astype(str)
assert (d0.mouse != "UNMAPPED").all(), d0[d0.mouse == "UNMAPPED"].cell_folder.tolist()
STATES = ["anst", "awake", "motor", "rest"]; METRICS = ["mean_fr_hz", "fr_std_hz", "complex_spike_event_rate_hz"]
holm = lambda p: (lambda p: (lambda o: [None])(0) or p)(p)
def holm_adj(p):
    p = np.asarray(p, float); out = np.full(p.size, np.nan); ix = np.flatnonzero(np.isfinite(p)); o = ix[np.argsort(p[ix])]; run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(o) - r) * p[i])); out[i] = run
    return out
def lmm_pairs(d, groups, vc):
    d = d.copy(); ref = STATES[0]
    d["brain_state"] = pd.Categorical(d.brain_state, categories=STATES)
    f = "value ~ C(brain_state)"
    kw = dict(groups=groups, re_formula="1") if vc else dict(groups=groups)
    if vc: kw["vc_formula"] = {"cell": "0 + C(cell)"}
    for opt in ("lbfgs", "powell", "nm"):
        try: fit = smf.mixedlm(f, d, **kw).fit(reml=False, method=opt, disp=False); null = smf.mixedlm("value ~ 1", d, **kw).fit(reml=False, method=opt, disp=False); break
        except Exception as e: fit = None
    if fit is None: return None, np.nan
    lrt = max(0, 2 * (fit.llf - null.llf)); p_lrt = stats.chi2.sf(lrt, 3)
    fe = fit.fe_params; names = list(fe.index); cov = fit.cov_params().loc[names, names].values; v = fe.values
    def mv(s):
        x = np.zeros(len(names)); x[names.index("Intercept")] = 1
        if s != ref: x[names.index(f"C(brain_state)[T.{s}]")] = 1
        return x
    rows = []
    for a, b in itertools.combinations(STATES, 2):
        c = mv(b) - mv(a); est = c @ v; se = np.sqrt(max(c @ cov @ c, 0)); z = est / se
        rows.append(dict(a=a, b=b, est=est, p_raw=2 * stats.norm.sf(abs(z)), p_tukey=stats.studentized_range.sf(np.sqrt(2) * abs(z), 4, np.inf)))
    r = pd.DataFrame(rows); r["p_holm"] = holm_adj(r.p_raw); return r, p_lrt
def nonparam(d):
    rows = []
    for a, b in itertools.combinations(STATES, 2):
        A = d[d.brain_state == a].set_index("cell").value; B = d[d.brain_state == b].set_index("cell").value
        sh = A.index.intersection(B.index)
        if len(sh) >= 6:
            w = stats.wilcoxon(A[sh], B[sh]); rows.append(dict(a=a, b=b, test=f"Wilcoxon paired (n={len(sh)} cells)", p_raw=w.pvalue))
        else:
            u = stats.mannwhitneyu(A, B, alternative="two-sided"); rows.append(dict(a=a, b=b, test=f"Mann-Whitney (n={len(A)} vs {len(B)}; {len(sh)} shared cells)", p_raw=u.pvalue))
    r = pd.DataFrame(rows); r["p_holm"] = holm_adj(r.p_raw); return r
star = lambda p: "n/a" if not np.isfinite(p) else "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."
all_rows = []; L = []
P = lambda s="": (print(s), L.append(s))
P(f"n rows {len(d0)}, cells {d0.cell.nunique()}, mice {d0.mouse.nunique()}; rows per state {d0.brain_state.value_counts().reindex(STATES).to_dict()}")
for m in METRICS:
    d = d0[["cell", "mouse", "brain_state", m]].rename(columns={m: "value"}).dropna(); d = d[d.brain_state.isin(STATES)]
    dr = d.copy(); dr["value"] = stats.rankdata(dr.value)
    res = {}
    res["M1 cell-LMM"], l1 = lmm_pairs(d, d.cell, False)
    res["M2 mouse+cell-LMM"], l2 = lmm_pairs(d, d.mouse, True)
    res["M3 mouse+cell-LMM ranks"], l3 = lmm_pairs(dr, dr.mouse, True)
    npar = nonparam(d)
    P(f"\n=== {m}  (overall state effect LR p: M1 {l1:.2g}, M2 {l2:.2g}, M3 {l3:.2g}) ===")
    P(f"{'pair':<14}{'M1 tukey':>16}{'M1 holm':>16}{'M2 tukey':>16}{'M2 holm':>16}{'M3 tukey':>16}{'M3 holm':>16}{'M4 raw':>14}{'M4 holm':>14}   M4 test")
    for i, (a, b) in enumerate(itertools.combinations(STATES, 2)):
        cells = []
        for k in res:
            r = res[k].iloc[i] if res[k] is not None else None
            if r is None: cells += ["fail", "fail"]; continue
            cells += [f"{r.p_tukey:.2g} {star(r.p_tukey)}", f"{r.p_holm:.2g} {star(r.p_holm)}"]
            all_rows.append(dict(metric=m, a=a, b=b, model=k, estimate=r.est, p_raw=r.p_raw, p_tukey=r.p_tukey, p_holm=r.p_holm))
        q = npar.iloc[i]; all_rows.append(dict(metric=m, a=a, b=b, model="M4 nonparametric", test=q.test, p_raw=q.p_raw, p_holm=q.p_holm))
        P(f"{a+'-'+b:<14}" + "".join(f"{c:>16}" for c in cells) + f"{q.p_raw:>10.2g} {star(q.p_raw):<4}{q.p_holm:>9.2g} {star(q.p_holm):<4}  {q.test}")
pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "S1BC_state_stats_comparison.csv"), index=False)
open(os.path.join(OUT, "S1BC_state_stats_comparison.txt"), "w", encoding="utf-8").write("\n".join(L))
