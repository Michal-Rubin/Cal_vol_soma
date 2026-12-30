"""95% CI of r(dCa, dFR Hz), previous-window baseline, non-overlapping sets. Read-only on data.
Bootstrap over recordings (folder), random set per resample. NONOVERLAP_MODE=tiled -> 2 sets, else 4 strict.
Output: BASE/figS5_final_prevwin[_tiled]/H_r_hz_bootstrap_ci.csv"""
import os
from pathlib import Path
import numpy as np, pandas as pd
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"
OUT = BASE / ("figS5_final_prevwin" + ("_tiled" if TILED else "")); N_LAY = 2 if TILED else 4
rng = np.random.default_rng(0)

def sub(df, D, ref, off):
    keep = []
    for _, g in df.groupby("folder", sort=False):
        g = g.sort_values("window_start_time_s"); t0 = g["window_start_time_s"].iloc[0]; last = -np.inf
        for i, t in zip(g.index, g["window_start_time_s"].to_numpy()):
            if t < t0 + off: continue
            if t - ref >= last - 1e-9: keep.append(i); last = t + D
    return df.loc[keep]

ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin([0.5, 2.0, 5.0]) & ev["auc_diff_per_s"].notna() & ev["dFR_hz"].notna() & ev["pct_change"].notna()]
rows = []
for D in (0.5, 2.0, 5.0):
    a = ev[ev["duration_s"] == D]
    L = [sub(a, D, 0.0 if TILED else D, k * D / 2) for k in range(N_LAY)]
    r = lambda d: np.corrcoef(d["dFR_hz"], d["auc_diff_per_s"])[0, 1]
    groups = [{f: g for f, g in s.groupby("folder")} for s in L]
    rp = lambda d: np.corrcoef(d["pct_change"], d["auc_diff_per_s"])[0, 1]
    bs, bp = [], []
    for _ in range(5000):
        gr = groups[rng.integers(N_LAY)]; ids = np.array(list(gr)); dd = pd.concat([gr[i] for i in rng.choice(ids, len(ids))])
        bs.append(r(dd)); bp.append(rp(dd))
    bp, bd = np.array(bp), np.array(bs) - np.array(bp)
    rows.append({"duration_s": D, "n_sets": N_LAY, "n_recordings": a["folder"].nunique(),
                 "r_mean": np.mean([r(s) for s in L]), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "r_pct_mean": np.mean([rp(x) for x in L]), "r_pct_lo": np.percentile(bp, 2.5), "r_pct_hi": np.percentile(bp, 97.5), "r_diff": np.mean([r(x) - rp(x) for x in L]), "r_diff_lo": np.percentile(bd, 2.5), "r_diff_hi": np.percentile(bd, 97.5), "p_boot_diff_le0": (bd <= 0).mean(), "n_boot": len(bs), "n_boot_r_le_0": int((np.array(bs) <= 0).sum()), "p_boot": max(2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean()), 1 / len(bs))})
res = pd.DataFrame(rows); res.to_csv(OUT / "H_r_hz_bootstrap_ci.csv", index=False); print(res.round(3).to_string(index=False))
