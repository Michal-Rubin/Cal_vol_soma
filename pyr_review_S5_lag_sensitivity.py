"""Sensitivity of S5 floor results (E joint model, F matched strata, D rho) to the calcium-window shift (current: per-cell tau or 0.5 s default).
Read-only on source data; writes new files to claims_figure_v3/review_stats."""
import os, warnings, numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
import pyr_cs_calcium_sustain as m
OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_z_relaxed/claims_figure_v3/review_stats"; os.makedirs(OUT, exist_ok=True)
cells = m.load_all(); m.part1b_kernels(cells)
orig = {id(c): c.get("tau", np.nan) for c in cells}

def nn(t0):
    n, last = 0, -np.inf
    for t in np.sort(np.asarray(t0)):
        if t >= last + 4.0: n += 1; last = t
    return n

def analyse(win):
    win = win.copy(); win["rec"] = win.cid + "|" + win.cell_state
    low = win[win.cs_rate < 0.5].groupby("rec").t0.apply(nn); W = win[win.rec.isin(set(low[low >= 2].index))].copy()
    co = []
    for rec, g in W.groupby("rec"):
        if g.cs_rate.nunique() < 4 or g.ss_rate.nunique() < 4 or len(g) < 12: continue
        zc, zs_ = (g.cs_rate - g.cs_rate.mean()) / g.cs_rate.std(), (g.ss_rate - g.ss_rate.mean()) / g.ss_rate.std()
        y = (g.floor_z - g.floor_z.mean()) / g.floor_z.std(); X = np.c_[np.ones(len(g)), zc, zs_]; b = np.linalg.lstsq(X, y, rcond=None)[0]
        co.append((b[1], b[2]))
    co = np.array(co)
    W["ss_t"] = W.groupby("rec").ss_rate.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)); W["cs_b"] = pd.cut(W.cs_rate, [-0.001, 0.5, 1.5, 100], labels=False)
    eff = []
    for rec, g in W.groupby("rec"):
        e_cs = [g[(g.ss_t == t) & (g.cs_b == 2)].floor_z.mean() - g[(g.ss_t == t) & (g.cs_b == 0)].floor_z.mean() for t in range(3)]
        e_ss = [g[(g.cs_b == b) & (g.ss_t == 2)].floor_z.mean() - g[(g.cs_b == b) & (g.ss_t == 0)].floor_z.mean() for b in range(3)]
        eff.append((np.nanmean(e_cs), np.nanmean(e_ss)))
    EF = pd.DataFrame(eff).dropna().values
    rho = W.groupby("rec").apply(lambda g: stats.spearmanr(g.cs_rate, g.floor_z)[0] if g.cs_rate.nunique() > 2 else np.nan).dropna()
    return dict(n_recordings=W.rec.nunique(), n_windows=len(W), E_n=len(co), E_beta_CS_median=np.median(co[:, 0]), E_CS_positive=int((co[:, 0] > 0).sum()),
                E_beta_SS_median=np.median(co[:, 1]), E_SS_positive=int((co[:, 1] > 0).sum()), E_SS_vs0_p=stats.wilcoxon(co[:, 1])[1], E_CS_gt_SS=int((co[:, 0] > co[:, 1]).sum()),
                F_n=len(EF), F_cs_effect_median=np.median(EF[:, 0]), F_cs_positive=int((EF[:, 0] > 0).sum()), F_cs_p=stats.wilcoxon(EF[:, 0])[1],
                F_ss_effect_median=np.median(EF[:, 1]), F_ss_p=stats.wilcoxon(EF[:, 1])[1], D_rho_median=rho.median())

rows = []
for name, tau in (("current (tau or 0.5 s default)", None), ("fixed 0.15 s", 0.15), ("no shift (0 s)", 0.0), ("fixed 0.5 s (all)", 0.5)):
    for c in cells: c["tau"] = orig[id(c)] if tau is None else tau
    win = m.part1c(cells)[0]; r = analyse(win); r["scenario"] = name; rows.append(r); print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
R = pd.DataFrame(rows).set_index("scenario").T; R.to_csv(OUT + "/S5_lag_sensitivity.csv"); print(R.round(4).to_string())
