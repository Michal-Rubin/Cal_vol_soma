"""Fig S2 D (SST, previous-window baseline, non-overlapping layouts): mouse-aware re-test. Read-only on data.
D left : r(Hz) vs r(%) -> (a) hierarchical bootstrap (mice > recordings, random layout/resample), two-sided + one-sided;
         (b) per-recording r (mean over layouts) paired Wilcoxon; (c) per-mouse mean, paired Wilcoxon.
D right: per-low-FR-cell high-low diff (as in figure) -> Wilcoxon (original), paired t, mouse-level bootstrap of d
         (mice > cells), LMM random intercept for mouse (cluster-OLS fallback).
Writes only to figS5_prevwin_nonoverlap/review_stats/."""
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon, ttest_1samp
warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "figS5_prevwin_nonoverlap" / "review_stats"; OUT.mkdir(exist_ok=True)
DURS, NB, RNG = [0.5, 2.0, 5.0], 2000, np.random.default_rng(1)

def mouse_of(f):
    p = str(f).replace("/", "\\").split("\\"); k = [i for i, s in enumerate(p) if s.lower() == "michal_rubin"][0]
    cage, mark = p[k + 1].lower(), p[k + 2].lower()
    if re.fullmatch(r"[a-z]{1,3}", mark): return f"{cage}-{mark}"
    return "srugc29-wh" if cage == "srugc29" else f"{cage}-?"

def subsample(df, D, ref, off):   # identical to sst_figS5_pre2s_nonoverlap.py
    keep = []
    for _, g in df.groupby("folder", sort=False):
        g = g.sort_values("window_start_time_s"); t0 = g["window_start_time_s"].iloc[0]; last = -np.inf
        for idx, t in zip(g.index, g["window_start_time_s"].to_numpy()):
            if t < t0 + off: continue
            if t - ref >= last - 1e-9: keep.append(idx); last = t + D
    return df.loc[keep]

ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev.duration_s.isin(DURS) & ev.auc_diff_per_s.notna()].copy()
ev["y"], ev["xh"], ev["xp"] = ev["auc_diff_per_s"], ev["dFR_hz"], ev["pct_change"]
ev["mouse"] = ev.folder.map(mouse_of); assert not ev.mouse.str.contains(r"\?").any()
star = lambda p: "n/a" if not np.isfinite(p) else "p<0.001" if p < 1e-3 else f"p={p:.3f}"
lines, rows = [], []
P = lambda s="": (print(s), lines.append(s))

def suff(df, x):   # per-recording sufficient stats for Pearson r
    d = df[[x, "y"]].dropna(); return np.array([len(d), d[x].sum(), d.y.sum(), (d[x]**2).sum(), (d.y**2).sum(), (d[x]*d.y).sum()])
def r_from(s):
    n, sx, sy, sxx, syy, sxy = s; v = (sxx - sx*sx/n) * (syy - sy*sy/n)
    return (sxy - sx*sy/n) / np.sqrt(v) if n > 2 and v > 0 else np.nan

P("=== D LEFT: r(Hz) vs r(%) ===")
for D in DURS:
    nl = int(np.ceil(2 * D / (D * 0.5) - 1e-9))
    L = [subsample(ev[ev.duration_s == D], D, D, k * D * 0.5) for k in range(nl)]
    recs = sorted(ev.loc[ev.duration_s == D, "folder"].unique()); ri = {f: i for i, f in enumerate(recs)}
    mice = np.array([mouse_of(f) for f in recs]); um = sorted(set(mice)); bym = {m: np.where(mice == m)[0] for m in um}
    SH = np.zeros((nl, len(recs), 6)); SP = np.zeros_like(SH)
    for k, s in enumerate(L):
        for f, g in s.groupby("folder"): SH[k, ri[f]] = suff(g, "xh"); SP[k, ri[f]] = suff(g, "xp")
    rh = np.array([r_from(SH[k].sum(0)) for k in range(nl)]); rp = np.array([r_from(SP[k].sum(0)) for k in range(nl)])
    # (a) hierarchical bootstrap
    dd = []
    for _ in range(NB):
        pm = RNG.choice(len(um), len(um)); idx = np.concatenate([RNG.choice(bym[um[i]], len(bym[um[i]])) for i in pm])
        c = np.bincount(idx, minlength=len(recs)); k = RNG.integers(nl)
        dd.append(r_from(c @ SH[k]) - r_from(c @ SP[k]))
    dd = np.array(dd); pl, pg = np.nanmean(dd <= 0), np.nanmean(dd >= 0)
    # (b)/(c) per-recording r, mean over layouts
    def per_rec(S):
        v = np.array([[r_from(S[k, i]) if S[k, i, 0] >= 5 else np.nan for i in range(len(recs))] for k in range(nl)])
        return np.nanmean(v, 0)
    a, b = per_rec(SH), per_rec(SP); ok = np.isfinite(a) & np.isfinite(b); df = a[ok] - b[ok]
    pw2 = wilcoxon(df).pvalue; pw1 = wilcoxon(df, alternative="greater").pvalue
    mm = pd.DataFrame({"m": mice[ok], "a": a[ok], "b": b[ok]}).groupby("m").mean(); dm = mm.a - mm.b
    pm2 = wilcoxon(dm).pvalue
    P(f"{D:g} s: r_hz={rh.mean():.3f} r_pct={rp.mean():.3f} diff={rh.mean()-rp.mean():.3f} | {len(recs)} recs, {len(um)} mice")
    P(f"   hierarchical bootstrap (mice>recs): diff 95% CI [{np.nanpercentile(dd,2.5):.3f},{np.nanpercentile(dd,97.5):.3f}]  one-sided {star(pl)}  two-sided {star(min(1,2*min(pl,pg)))}")
    P(f"   per-recording r (n={ok.sum()}; >=5 windows/layout): median diff={np.median(df):.3f}, Hz>% in {np.mean(df>0)*100:.0f}% ; Wilcoxon two-sided {star(pw2)}, one-sided {star(pw1)}")
    P(f"   per-mouse mean r (n={len(dm)}): median diff={dm.median():.3f}, Hz>% in {np.mean(dm>0)*100:.0f}% of mice; Wilcoxon two-sided {star(pm2)}")
    rows.append(dict(panel="D_left", dur=D, r_hz=rh.mean(), r_pct=rp.mean(), boot_ci_lo=np.nanpercentile(dd,2.5), boot_ci_hi=np.nanpercentile(dd,97.5),
                     p_boot_onesided=pl, p_boot_twosided=min(1, 2*min(pl, pg)), n_rec=int(ok.sum()), p_wilcoxon_rec_2s=pw2, p_wilcoxon_rec_1s=pw1,
                     n_mice=len(dm), p_wilcoxon_mouse_2s=pm2))

P("\n=== D RIGHT: d (high-low) for matched pairs ===")
pairs = pd.concat([pd.read_csv(BASE / "matched_prevwin" / "C_nonoverlap_all_layouts" / f"layout_{k}" / "sst_fr_calcium_matched_pairs.csv").assign(layout=k)
                   for k in range(4)], ignore_index=True)
pairs = pairs[pairs.design == "cross_cell"]
for key, nm in (("dFR_hz", "Hz-matched (B)"), ("pct_change", "%-matched (C)")):
    for D in DURS:
        p = pairs[(pairs.match_key == key) & (pairs.duration_s == D)]
        per = p.groupby(["layout", "folder_low"])[["auc_diff_per_s_low", "auc_diff_per_s_high"]].mean().groupby("folder_low").mean()
        diff = (per.auc_diff_per_s_high - per.auc_diff_per_s_low).rename("diff").to_frame(); diff["mouse"] = [mouse_of(f) for f in diff.index]
        v = diff["diff"].to_numpy(); n = len(v); d = v.mean() / v.std(ddof=1)
        pw = wilcoxon(v).pvalue if n >= 5 else np.nan; pt = ttest_1samp(v, 0).pvalue
        bym = {m: g["diff"].to_numpy() for m, g in diff.groupby("mouse")}; um = list(bym); db = []
        for _ in range(NB):
            x = np.concatenate([RNG.choice(bym[um[i]], len(bym[um[i]])) for i in RNG.choice(len(um), len(um))])
            db.append(x.mean() / x.std(ddof=1) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan)
        db = np.array(db); pl, pg = np.nanmean(db <= 0), np.nanmean(db >= 0)
        try:
            m = smf.mixedlm("diff ~ 1", diff, groups=diff["mouse"]).fit(reml=True)
            pl_m = m.pvalues["Intercept"]; var_m = float(m.cov_re.iloc[0, 0])
            if not np.isfinite(pl_m): raise ValueError
        except Exception:
            m = smf.ols("diff ~ 1", diff).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(diff["mouse"])[0]}); pl_m = m.pvalues["Intercept"]; var_m = np.nan
        P(f"{nm} {D:g}s: n_cells={n}, n_mice={len(um)}, d={d:.2f} | Wilcoxon {star(pw)} | t {star(pt)} | mouse-bootstrap d CI [{np.nanpercentile(db,2.5):.2f},{np.nanpercentile(db,97.5):.2f}] two-sided {star(min(1,2*min(pl,pg)))} | LMM(mouse) {star(pl_m)}")
        rows.append(dict(panel="D_right", match=key, dur=D, n_cells=n, n_mice=len(um), d=d, p_wilcoxon=pw, p_t=pt, boot_ci_lo=np.nanpercentile(db,2.5),
                         boot_ci_hi=np.nanpercentile(db,97.5), p_boot_twosided=min(1, 2*min(pl, pg)), p_lmm_mouse=pl_m, mouse_var=var_m))
(OUT / "S2D_mouse_stats.txt").write_text("\n".join(lines), encoding="utf-8"); pd.DataFrame(rows).to_csv(OUT / "S2D_mouse_stats.csv", index=False)
print("saved", OUT)
