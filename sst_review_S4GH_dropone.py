"""Fig S4 G/H (SST, 82 full recordings, 64 unique cells): drop-one likelihood-ratio tests with mouse added.
Model: z_corr ~ mean_fr_z + fr_std_z + C(brain_state)  [ML fits].  Random effects compared:
  cell only (= original notebook), mouse only, mouse + cell (cell nested in mouse).  Read-only on data."""
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
warnings.filterwarnings("ignore")
SRC = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\BasicCorr\median_lag_mixed_model\sst_corr_median_lag_mixedlm_meanFR_FRSTD_brainState_full_recordings_sigmaCal0.05_sigmaFR0.05_analysis_rows.csv"
OUT = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\control\lenght_control\review_stats"); OUT.mkdir(exist_ok=True)
d = pd.read_csv(SRC)
def mouse_of(f):
    p = str(f).replace("/", "\\").split("\\"); k = [i for i, s in enumerate(p) if s.lower() == "michal_rubin"][0]
    cage, mark = p[k + 1].lower(), p[k + 2].lower()
    if re.fullmatch(r"[a-z]{1,3}", mark): return f"{cage}-{mark}"
    return "srugc29-wh" if cage == "srugc29" else f"{cage}-?"
d["mouse"] = d.source_folder.map(mouse_of); assert not d.mouse.str.contains(r"\?").any()
d["bs"] = pd.Categorical(d.brain_state, categories=["anesthetized", "awake", "motor"])
F = {"full": "z_corr ~ mean_fr_z + fr_std_z + C(bs)", "without_mean_FR": "z_corr ~ fr_std_z + C(bs)",
     "without_FR_STD": "z_corr ~ mean_fr_z + C(bs)", "without_brain_state": "z_corr ~ mean_fr_z + fr_std_z", "intercept_only": "z_corr ~ 1"}
DF = {"full": 0, "without_mean_FR": 1, "without_FR_STD": 1, "without_brain_state": 2, "intercept_only": 4}
RE = {"cell only": dict(groups="cell_key", vc=None), "mouse only": dict(groups="mouse", vc=None),
      "mouse + cell": dict(groups="mouse", vc={"cell": "0 + C(cell_key)"})}
def fit(formula, re):
    best = None
    for opt in ("lbfgs", "powell", "nm", "bfgs"):
        try:
            m = smf.mixedlm(formula, d, groups=d[re["groups"]], vc_formula=re["vc"]).fit(reml=False, method=opt, disp=False)
            if np.isfinite(m.llf) and (best is None or m.llf > best.llf + 1e-9): best = m
        except Exception: pass
    return best
def r2(m):
    fv = np.var(np.asarray(m.model.exog @ m.fe_params)); rv = float(m.scale)
    gv = float(m.cov_re.iloc[0, 0]) if m.cov_re.shape[0] else 0.0
    vc = float(sum(m.vcomp)) if len(getattr(m, "vcomp", [])) else 0.0
    tot = fv + gv + vc + rv; return fv / tot, (fv + gv + vc) / tot, gv, vc
lines, rows = [], []
P = lambda s="": (print(s), lines.append(s))
P(f"n recordings={len(d)}, unique cells={d.cell_key.nunique()}, mice={d.mouse.nunique()}, states={d.brain_state.value_counts().to_dict()}")
star = lambda p: "n.s." if p >= .05 else "*" if p >= .01 else "**" if p >= .001 else "***"
for rn, re_ in RE.items():
    P(f"\n=== random effects: {rn} ===")
    full = fit(F["full"], re_)
    P(f"{'model':20s} {'dMarR2':>7s} {'dAIC':>7s} {'LR':>7s} {'df':>3s} {'p':>9s}")
    mr_full, _, gv0, vc0 = r2(full)
    for k, f in F.items():
        m = fit(f, re_); mr, cr, gv, vc = r2(m)
        lr = 2 * (full.llf - m.llf); p = chi2.sf(max(lr, 0), DF[k]) if DF[k] else np.nan
        P(f"{k:20s} {mr_full-mr:7.3f} {lr-2*DF[k]:7.2f} {lr:7.2f} {DF[k]:3d} {p:9.2g} {star(p) if DF[k] else ''}  [var mouse/cell={gv:.4f}/{vc:.4f}]")
        rows.append(dict(random_effects=rn, model=k, marginal_r2=mr, drop_marginal_r2=mr_full - mr, lr=lr, df=DF[k], p=p, re_var_group=gv, re_var_cell=vc))
(OUT / "S4GH_dropone_mouse.txt").write_text("\n".join(lines), encoding="utf-8"); pd.DataFrame(rows).to_csv(OUT / "S4GH_dropone_mouse.csv", index=False)
print("saved", OUT)
