"""p-value of r(dCa, dFR Hz) from a circular-shift null, previous-window baseline, non-overlapping sets. Read-only on data.
Null: each recording's calcium z trace is circularly shifted by a random lag (10 s .. T-10 s) relative to its FR; windows and
dFR stay fixed, dCa (window - previous window) is recomputed from the shifted trace (as in sst_baseline_null_check.py).
Per shift: r in each non-overlapping set, averaged over sets (as for the real r). p = (1 + #{|r_null| >= |r_real|}) / (N + 1).
NONOVERLAP_MODE=tiled -> 2 sets, else 4 strict. Output: BASE/figS5_final_prevwin[_tiled]/H_r_hz_shift_null.csv"""
import json, os, warnings
from pathlib import Path
os.environ["SST_DURATIONS"] = "0.5,2,5"
os.environ["SST_OUT_SUBDIR"] = "windows_0.5_2_5"
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
nb = json.load(open(HERE / "SST_FR_calcium_per_cell_response.ipynb", encoding="utf-8"))
g = {"__name__": "__main__"}
exec(compile("".join(nb["cells"][1]["source"]), "nb_cell1", "exec"), g)   # loads cell_data (read-only)
cell_data = g["cell_data"]
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
TILED = os.environ.get("NONOVERLAP_MODE", "strict") == "tiled"
OUT = BASE / ("figS5_final_prevwin" + ("_tiled" if TILED else "")); N_LAY = 2 if TILED else 4
N_SHIFT, MIN_SHIFT_S, DURS = int(os.environ.get("NULL_N_SHIFT", 1000)), 10.0, [0.5, 2.0, 5.0]
RNG = np.random.default_rng(5)

def sub(df, D, ref, off):
    keep = []
    for _, gg in df.groupby("folder", sort=False):
        gg = gg.sort_values("window_start_time_s"); t0 = gg["window_start_time_s"].iloc[0]; last = -np.inf
        for i, t in zip(gg.index, gg["window_start_time_s"].to_numpy()):
            if t < t0 + off: continue
            if t - ref >= last - 1e-9: keep.append(i); last = t + D
    return df.loc[keep]

ev = pd.read_csv(BASE / "baseline_pre2s" / "sst_fr_calcium_windows_with_pre2s.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["folder"].isin(cell_data)].reset_index(drop=True)
ev["s"] = [int(np.searchsorted(cell_data[f]["t_ca"], t)) for f, t in zip(ev["folder"], ev["window_start_time_s"])]
ev["nD"] = [max(1, int(round(D * cell_data[f]["fs"]))) for f, D in zip(ev["folder"], ev["duration_s"])]
rec_rows = {f: np.flatnonzero(ev["folder"].to_numpy() == f) for f in ev["folder"].unique()}

def rmean(C, N, a, b):
    ok = (a >= 0) & (b <= len(C) - 1) & (b > a)
    a2, b2 = np.clip(a, 0, len(C) - 1), np.clip(b, 0, len(C) - 1)
    out = (C[b2] - C[a2]) / np.maximum(b2 - a2, 1)
    out[~ok | ((N[b2] - N[a2]) > 0)] = np.nan
    return out

def dca(shifts):
    out = np.full(len(ev), np.nan)
    for f, idx in rec_rows.items():
        z = np.roll(cell_data[f]["z"], shifts.get(f, 0))
        C = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(z), z, 0.0))]); N = np.concatenate([[0], np.cumsum(~np.isfinite(z))])
        s, nD = ev["s"].to_numpy()[idx], ev["nD"].to_numpy()[idx]
        out[idx] = rmean(C, N, s, s + nD) - rmean(C, N, s - nD, s)
    return out

real = dca({})
ok = np.isfinite(real) & ev["auc_diff_per_s"].notna().to_numpy()
print("check r(recomputed, stored dCa) =", round(np.corrcoef(real[ok], ev["auc_diff_per_s"][ok])[0, 1], 4))
hz = ev["dFR_hz"].to_numpy()
# same windows/sets as the scatter: stored dCa, dFR Hz and % defined; sets built before the shift
base = ev[ev["auc_diff_per_s"].notna() & ev["dFR_hz"].notna() & ev["pct_change"].notna()]
sets = {D: [sub(base[base["duration_s"] == D], D, 0.0 if TILED else D, k * D / 2).index.to_numpy() for k in range(N_LAY)] for D in DURS}

def r_sets(y, D):
    rs = []
    for ix in sets[D]:
        m = np.isfinite(y[ix])
        rs.append(np.corrcoef(hz[ix][m], y[ix][m])[0, 1])
    return np.mean(rs)

r_real = {D: r_sets(ev["auc_diff_per_s"].to_numpy(), D) for D in DURS}
null = {D: [] for D in DURS}
for k in range(N_SHIFT):
    sh = {}
    for f in rec_rows:
        n, fs = len(cell_data[f]["z"]), cell_data[f]["fs"]; lo = int(MIN_SHIFT_S * fs)
        sh[f] = int(RNG.integers(lo, max(lo + 1, n - lo)))
    y = dca(sh)
    for D in DURS: null[D].append(r_sets(y, D))
    if (k + 1) % 100 == 0: print("shift", k + 1, "/", N_SHIFT, flush=True)
rows = []
for D in DURS:
    v = np.array(null[D])
    rows.append({"duration_s": D, "n_sets": N_LAY, "n_shifts": N_SHIFT, "r_real": r_real[D], "r_null_mean": v.mean(),
                 "r_null_sd": v.std(), "r_null_min": v.min(), "r_null_max": v.max(),
                 "n_null_abs_ge_real": int((np.abs(v) >= abs(r_real[D])).sum()),
                 "p_shift": (1 + (np.abs(v) >= abs(r_real[D])).sum()) / (N_SHIFT + 1)})
res = pd.DataFrame(rows); res.to_csv(OUT / "H_r_hz_shift_null.csv", index=False)
pd.set_option("display.width", 250); print(res.round(4).to_string(index=False))
