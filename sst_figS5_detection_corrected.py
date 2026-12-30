"""Overlap-corrected version of the Part 10 detection-model comparison (Fig. S5 middle panel). Read-only on data.

Event definition is unchanged from Part 10: within each recording x window length (>= 10 windows), z-score
auc_diff_per_s against that recording's windows; up-event = z >= 2.
Corrections:
  1. Non-overlapping windows: keep a window only if its whole span [start - D, start + D) (previous window +
     current window) shares no samples with another kept window. Done for every possible layout (4: start
     offset k*D/2, k=0..3); together the layouts contain every window exactly once; results averaged over layouts.
  2. Cell as unit: bootstrap over physical cells (canonical_cell_id), each resample also drawing a random layout.
  3. Fairer relative model: log2((FR_cur + 1) / (FR_prev + 1)) in addition to raw % (raw % is heavily right-skewed).
dAIC = AIC(relative model) - AIC(Hz model); > 0 = Hz model better. All models have 2 parameters.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import warnings

warnings.filterwarnings("ignore")
BASE = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\fr_calcium_min_change\windows_0.5_2_5")
OUT = BASE / "figS5_summary_panels"
DURS = [0.5, 2.0, 5.0]
EVENT_SD, MIN_WIN = 2.0, 10
N_BOOT = 500
STEP_FRAC = 0.5   # windows start every D/2
PSEUDO_HZ = 1.0
RNG = np.random.default_rng(1)

ev = pd.read_csv(BASE / "sst_fr_calcium_candidate_windows_with_signed_bins.csv")
ev = ev[ev["duration_s"].isin(DURS) & ev["auc_diff_per_s"].notna()].copy()
g = ev.groupby(["folder", "duration_s"])["auc_diff_per_s"]
ev["n_rec"], ev["mu"], ev["sd"] = g.transform("size"), g.transform("mean"), g.transform("std")
ev = ev[(ev["n_rec"] >= MIN_WIN) & (ev["sd"] > 0)].copy()
ev["is_event_up"] = ((ev["auc_diff_per_s"] - ev["mu"]) / ev["sd"] >= EVENT_SD).astype(int)
ev = ev[ev["pct_change"].notna()].copy()
ev["log2_ratio"] = np.log2((ev["baseline_FR_hz"] + ev["dFR_hz"] + PSEUDO_HZ) / (ev["baseline_FR_hz"] + PSEUDO_HZ))

MODELS = {"Hz": "dFR_hz", "pct": "pct_change", "logratio": "log2_ratio"}


def aics(df):
    out = {}
    for k, x in MODELS.items():
        try:
            out[k] = smf.logit(f"is_event_up ~ {x}", data=df).fit(disp=0).aic
        except Exception:
            out[k] = np.nan
    return {"dAIC_pct": out["pct"] - out["Hz"], "dAIC_logratio": out["logratio"] - out["Hz"], "n": len(df),
            "n_events": int(df["is_event_up"].sum())}


def nonoverlap(df, D, phase):
    keep = []
    for _, gg in df.groupby("folder", sort=False):
        gg = gg.sort_values("window_start_time_s")
        t = gg["window_start_time_s"].to_numpy()
        last_end = t.min() - D + phase  # random phase shifts where the greedy chain starts
        for idx, ti in zip(gg.index, t):
            if ti - D >= last_end - 1e-9:
                keep.append(idx)
                last_end = ti + D
    return df.loc[keep]


rows, boot_rows = [], []
for D in DURS:
    sub = ev[ev["duration_s"] == D]
    full = aics(sub)
    rows.append({"duration_s": D, "version": "all windows (original)", **full})
    # every possible layout: window step = D/2, span = 2D -> 4 layouts; together they contain every window once
    n_layouts = int(np.ceil(2 * D / (D * STEP_FRAC) - 1e-9))
    phases = [nonoverlap(sub, D, k * D * STEP_FRAC) for k in range(n_layouts)]
    ph_res = pd.DataFrame([aics(p) for p in phases])
    rows.append({"duration_s": D, "version": f"non-overlapping (mean of {n_layouts} layouts)",
                 "n_layouts": n_layouts, **ph_res.mean().to_dict(),
                 "dAIC_pct_phase_min": ph_res["dAIC_pct"].min(), "dAIC_pct_phase_max": ph_res["dAIC_pct"].max(),
                 "dAIC_logratio_phase_min": ph_res["dAIC_logratio"].min(),
                 "dAIC_logratio_phase_max": ph_res["dAIC_logratio"].max()})
    # cell bootstrap on non-overlapping data
    for b in range(N_BOOT):
        p = phases[RNG.integers(len(phases))]
        cells = p["canonical_cell_id"].unique()
        by = {c: gg for c, gg in p.groupby("canonical_cell_id")}
        bs = pd.concat([by[c] for c in RNG.choice(cells, len(cells), replace=True)], ignore_index=True)
        r = aics(bs)
        boot_rows.append({"duration_s": D, "boot": b, "dAIC_pct": r["dAIC_pct"], "dAIC_logratio": r["dAIC_logratio"]})
    print(f"D={D}: done")

res = pd.DataFrame(rows)
boot = pd.DataFrame(boot_rows)
summ = []
for D in DURS:
    b = boot[boot["duration_s"] == D]
    no = res[(res["duration_s"] == D) & res["version"].str.startswith("non")].iloc[0]
    for k in ("pct", "logratio"):
        v = b[f"dAIC_{k}"].dropna()
        summ.append({"duration_s": D, "comparison": {"pct": "Hz vs %", "logratio": "Hz vs log2 ratio"}[k],
                     "dAIC_all_windows": res[(res["duration_s"] == D) & res["version"].str.startswith("all")][f"dAIC_{k}"].iloc[0],
                     "dAIC_nonoverlap_mean": no[f"dAIC_{k}"], "n_nonoverlap_windows": int(no["n"]),
                     "n_events_nonoverlap": int(no["n_events"]),
                     "phase_min": no[f"dAIC_{k}_phase_min"], "phase_max": no[f"dAIC_{k}_phase_max"],
                     "ci_lo_cell_boot": np.percentile(v, 2.5), "ci_hi_cell_boot": np.percentile(v, 97.5),
                     "frac_boot_le0": float(np.mean(v <= 0)), "n_cells": ev[ev["duration_s"] == D]["canonical_cell_id"].nunique()})
summ = pd.DataFrame(summ)
res.to_csv(OUT / "dAIC_detection_versions.csv", index=False)
boot.to_csv(OUT / "dAIC_detection_cell_bootstrap.csv", index=False)
summ.to_csv(OUT / "panel_dAIC_corrected.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(1).to_string(index=False))
print(summ.round(2).to_string(index=False))
