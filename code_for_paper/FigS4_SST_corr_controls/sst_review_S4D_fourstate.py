"""Fig S4 D: correlation by 4 brain states (condition means; motor & rest from the same recordings). Mouse-aware re-test."""
import re, warnings, itertools
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import chi2, wilcoxon, mannwhitneyu, studentized_range
warnings.filterwarnings("ignore")
B = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\BasicCorr\median_lag_mixed_model\sst_corr_median_lag_mixedlm_meanFR_FRSTD_brainState_motor_rest_condition_means_combined_sigmaCal0.05_sigmaFR0.05_analysis_rows.csv"
OUT = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\control\lenght_control\review_stats"
d = pd.read_csv(B)
def mouse_of(f):
    p = str(f).replace("/", "\\").split("\\"); k = [i for i, s in enumerate(p) if s.lower() == "michal_rubin"][0]
    cage, mark = p[k + 1].lower(), p[k + 2].lower()
    return f"{cage}-{mark}" if re.fullmatch(r"[a-z]{1,3}", mark) else ("srugc29-wh" if cage == "srugc29" else f"{cage}-?")
d["mouse"] = d.source_folder_for_audit.map(mouse_of); assert not d.mouse.str.contains(r"\?").any()
S = ["anesthetized", "awake", "motor", "rest"]; d = d[d.brain_state.isin(S)].copy(); d["bs"] = pd.Categorical(d.brain_state, S)
L = []; P = lambda s="": (print(s), L.append(s))
P(f"rows={len(d)}, cells={d.cell_key.nunique()}, mice={d.mouse.nunique()}, {d.brain_state.value_counts().to_dict()}")
def fit(f, vc=True):
    best = None
    for o in ("lbfgs", "powell", "nm"):
        try:
            m = smf.mixedlm(f, d, groups=d.mouse, vc_formula={"cell": "0 + C(cell_key)"} if vc else None).fit(reml=False, method=o, disp=False)
            if np.isfinite(m.llf) and (best is None or m.llf > best.llf + 1e-9): best = m
        except Exception: pass
    return best
for nm, vc in (("mouse + cell", True), ("mouse only", False)):
    f, n0 = fit("z_corr ~ C(bs)", vc), fit("z_corr ~ 1", vc); lr = 2 * (f.llf - n0.llf)
    P(f"\n[{nm}] overall state effect: LR={lr:.2f}, df=3, p={chi2.sf(lr,3):.3g}")
    # pairwise contrasts from fixed effects (Tukey-approx on z, Holm)
    names = list(f.fe_params.index); b = f.fe_params; V = f.cov_params().loc[names, names]
    coef = {s: np.array([1.0 if n == "Intercept" or n == f"C(bs)[T.{s}]" else 0.0 for n in names]) if s != S[0] else np.array([1.0 if n == "Intercept" else 0.0 for n in names]) for s in S}
    res = []
    for a, c in itertools.combinations(S, 2):
        w = coef[c] - coef[a]; est = w @ b.values; se = np.sqrt(w @ V.values @ w); z = est / se
        res.append((a, c, est, z, studentized_range.sf(np.sqrt(2) * abs(z), 4, np.inf)))
    for a, c, est, z, pt in res: P(f"   {a}-{c}: diff z={est:+.3f}, Tukey p={pt:.3f}")
mr = d.pivot_table(index="cell_key", columns="brain_state", values="z_corr")
w = mr[["motor", "rest"]].dropna(); P(f"\nmotor vs rest, same cells n={len(w)}: median diff={np.median(w.rest-w.motor):+.3f}, paired Wilcoxon p={wilcoxon(w.motor, w.rest).pvalue:.3g}")
open(OUT + r"\S4D_fourstate_mouse.txt", "w", encoding="utf-8").write("\n".join(L))
