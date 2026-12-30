"""Strict vs tiled non-overlap correction, previous-window baseline. Read-only on data.
strict: span [start - D, start + D) (window + its baseline) must not touch the last kept span -> 4 layouts (offsets k*D/2).
tiled : only the windows themselves must not overlap ([start, start + D)); a kept window's baseline may be the previous
        kept window -> 2 layouts (offsets 0, D/2), twice as many windows per layout.
Same windows in both (dCa, dFR Hz and % defined); calcium events defined on all windows (as Part 10).
Per D and mode: r(Hz), r(%), r diff [recording bootstrap], slope, dAIC % vs Hz [cell bootstrap],
4D |dFR| needed at P = 0.5, baseline coef of the up-event model [cell bootstrap]. Bootstrap: random layout per resample.
Output: BASE/nonoverlap_tiled_vs_strict/tiled_vs_strict_summary.csv
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "nonoverlap_tiled_vs_strict"
OUT.mkdir(parents=True, exist_ok=True)
DURS, N_BOOT, RNG = [0.5, 2.0, 5.0], 300, np.random.default_rng(0)


def nonoverlap_subsample(df, D, ref_len, offset):
    """Identical to Part 14 (notebook)."""
    keep = []
    for _, g in df.groupby("folder", sort=False):
        g = g.sort_values("window_start_time_s")
        t_first = g["window_start_time_s"].iloc[0]
        last_end = -np.inf
        for idx, t in zip(g.index, g["window_start_time_s"].to_numpy()):
            if t < t_first + offset:
                continue
            if t - ref_len >= last_end - 1e-9:
                keep.append(idx)
                last_end = t + D
    return df.loc[keep]


ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["auc_diff_per_s"].notna()].copy()
g = ev.groupby(["folder", "duration_s"])["auc_diff_per_s"]
ev["n_rec"], ev["mu"], ev["sd"] = g.transform("size"), g.transform("mean"), g.transform("std")
ev = ev[(ev["n_rec"] >= 10) & (ev["sd"] > 0)].copy()
ev["up"] = ((ev["auc_diff_per_s"] - ev["mu"]) / ev["sd"] >= 2).astype(int)
ev["down"] = ((ev["auc_diff_per_s"] - ev["mu"]) / ev["sd"] <= -2).astype(int)
ev = ev[ev["dFR_hz"].notna() & ev["pct_change"].notna()].copy()
ev = ev.rename(columns={"auc_diff_per_s": "y", "dFR_hz": "hz", "pct_change": "pct", "baseline_FR_hz": "fr_pre"})


def r_of(d, x):
    return np.corrcoef(d[x], d["y"])[0, 1]


def logit(d, f):
    try:
        return smf.logit(f, data=d).fit(disp=0)
    except Exception:
        return None


def daic(d):
    a, b = logit(d, "up ~ pct"), logit(d, "up ~ hz")
    return a.aic - b.aic if a is not None and b is not None else np.nan


def needed(d, ycol, sign, med):
    m = logit(d, f"{ycol} ~ hz + fr_pre")
    if m is None:
        return np.nan, np.nan
    b0, b1, b2 = m.params["Intercept"], m.params["hz"], m.params["fr_pre"]
    ok = b1 * sign > 0
    return (abs((0 - b0 - b2 * med) / b1) if ok else np.nan), b2


def boot(L, key, fn):
    groups = [{c: gg for c, gg in s.groupby(key)} for s in L]
    out = []
    for _ in range(N_BOOT):
        gr = groups[RNG.integers(len(L))]
        ids = np.array(list(gr))
        out.append(fn(pd.concat([gr[i] for i in RNG.choice(ids, len(ids), replace=True)], ignore_index=True)))
    return np.array(out, dtype=float)


ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
rows = []
for D in DURS:
    allw = ev[ev["duration_s"] == D]
    med = float(allw["fr_pre"].median())
    for mode, ref, n in (("strict", D, 4), ("tiled", 0.0, 2)):
        L = [nonoverlap_subsample(allw, D, ref, k * D * 0.5) for k in range(n)]
        rh = np.array([r_of(s, "hz") for s in L])
        rp = np.array([r_of(s, "pct") for s in L])
        rd = boot(L, "folder", lambda d: r_of(d, "hz") - r_of(d, "pct"))
        da = np.array([daic(s) for s in L])
        dab = boot(L, "canonical_cell_id", daic)
        nu = np.array([needed(s, "up", 1, med) for s in L])
        nd = np.array([needed(s, "down", -1, med) for s in L])
        bb = boot(L, "canonical_cell_id", lambda d: needed(d, "up", 1, med)[1])
        rows.append({"duration_s": D, "mode": mode, "n_layouts": n,
                     "windows_per_layout": np.mean([len(s) for s in L]),
                     "up_events_per_layout": np.mean([s["up"].sum() for s in L]),
                     "r_hz": rh.mean(), "r_pct": rp.mean(), "r_diff": rh.mean() - rp.mean(),
                     "r_diff_lo": ci(rd)[0], "r_diff_hi": ci(rd)[1],
                     "slope_hz": np.mean([np.polyfit(s["hz"], s["y"], 1)[0] for s in L]),
                     "dAIC_pct_vs_hz": da.mean(), "dAIC_lo": ci(dab)[0], "dAIC_hi": ci(dab)[1],
                     "dFR_needed_up_P50": np.nanmean(nu[:, 0]), "dFR_needed_down_P50": np.nanmean(nd[:, 0]),
                     "baseline_coef_up": np.nanmean(nu[:, 1]), "baseline_coef_up_lo": ci(bb)[0],
                     "baseline_coef_up_hi": ci(bb)[1]})
        print(D, mode, "done")
res = pd.DataFrame(rows)
res.to_csv(OUT / "tiled_vs_strict_summary.csv", index=False)
pd.set_option("display.width", 300)
print(res.round(3).to_string(index=False))
