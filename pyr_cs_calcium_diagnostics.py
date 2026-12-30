"""Diagnostics for the CS-rate vs calcium-floor analysis. READ-ONLY on the data; writes to a new folder.
1) per-recording mask / noise checks: calMask vs volMask overlap; noise estimated four ways
   (current = diff of the NaN-compressed masked trace; consecutive-frames-only; unmasked dF/F; unmasked raw).
2) per-recording slow drift of the calcium floor (20th percentile in 10-s blocks): total change over the recording in noise SD.
3) trace figure for one example cell (default: rugc43 / 01-12-2025-awake / fov9 / cell0).
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import pyr_cs_calcium_sustain as m
psb, pe3 = m.psb, m.pe3

OUT = "Z:/Adam-Lab-Shared/Data/Michal_Rubin/data_summery/2026/Pyr/cs_calcium_sustain_diagnostics"
os.makedirs(OUT, exist_ok=True)
EXAMPLE = ("01-12-2025-awake", "fov9", "cell0")
BLOCK_S, FLOOR_PCT = 10.0, 20


def noise_mad(x):
    d = np.diff(x)
    d = d[np.isfinite(d)]
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if d.size > 10 else np.nan


def noise_consecutive(x):
    """frame-to-frame differences only where BOTH frames are valid (no jumps across masked gaps)."""
    ok = np.isfinite(x[1:]) & np.isfinite(x[:-1])
    if ok.sum() <= 10:
        return np.nan
    d = (x[1:] - x[:-1])[ok]
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def block_floor(x, sr):
    n = int(BLOCK_S * sr)
    t, f = [], []
    for i in range(0, x.size - n + 1, n):
        seg = x[i:i + n]
        if np.isfinite(seg).mean() >= 0.8:
            t.append((i + n / 2) / sr)
            f.append(np.nanpercentile(seg, FLOOR_PCT))
    return np.array(t), np.array(f)


cells = psb.load_cells_with_spike_pkls(db_path=m.PYRALL_CSV, motor_mode="full", spike_source="v9")
canon = m.canonical_lookup(m.PYRALL_CSV)
rows, example = [], None
for cell in cells:
    if not cell.get("loaded", False) or not cell.get("states"):
        continue
    st = cell["states"][0]
    d_raw = st.get("spike_pkl_data")
    if d_raw is None:
        continue
    tv = np.asarray(d_raw.get("trace_vol", []), float).ravel()
    if tv.size == 0:
        continue
    folder = cell["cell_path"]
    vmask = pe3._read_bool_mask_csv(os.path.join(folder, "volMask.csv"), len(tv))
    tvm = pe3._apply_mask_to_trace(tv, vmask)
    dd = pe3._filter_payload_spikes_by_mask(d_raw, vmask)
    vol_sr, cal_sr = float(cell["vol_sr_hz"]), float(cell["cal_sr_hz"])
    cs_t = np.array(sorted(ev.first_spike / vol_sr for ev in pe3.build_events_no_plateau(dd)
                           if ev.event_type == "complex" and 0 <= int(ev.first_spike) < tvm.size and np.isfinite(tvm[int(ev.first_spike)])))
    dff = np.asarray(st["calDff"], float).ravel()
    dffm = np.asarray(st["calDffMasked"], float).ravel()
    raw = np.asarray(st["calRaw"], float).ravel()
    cmask = np.asarray(st["calMask"], bool).ravel()
    ok = dffm[np.isfinite(dffm)]
    if ok.size < 100:
        continue
    base = np.nanpercentile(dffm, 10)
    n_cur, n_con, n_unm = noise_mad(ok), noise_consecutive(dffm), noise_mad(dff[np.isfinite(dff)])
    n_raw = noise_mad(raw[np.isfinite(raw)]) / max(np.nanpercentile(raw, 8), 1e-9)       # raw scaled by F0 (p8) -> comparable to dF/F
    # mask agreement: calMask resampled to the voltage time base vs volMask
    jv = np.arange(len(tv))
    ci = np.clip((jv / vol_sr * cal_sr).astype(int), 0, cmask.size - 1)
    cal_valid_on_vol = cmask[ci]
    both = vmask & cal_valid_on_vol
    t, f = block_floor(dffm, cal_sr)
    if t.size >= 4:
        fz = (f - base) / n_con
        sl = stats.linregress(t, fz)
        drift_total = sl.slope * (t[-1] - t[0]); rho = stats.spearmanr(t, fz)[0]
        third = max(1, t.size // 3); d_ends = float(np.mean(fz[-third:]) - np.mean(fz[:third]))
    else:
        drift_total = rho = d_ends = np.nan
    cid = canon.get(folder.lower(), folder)
    rows.append(dict(cid=cid, path=folder, state=str(cell.get("brain_state", "")).lower(), dur_s=dffm.size / cal_sr, n_cs=cs_t.size,
                     cs_rate=cs_t.size / (tvm.size / vol_sr), cal_masked_frac=1 - cmask.mean(), vol_masked_frac=1 - vmask.mean(),
                     vol_valid_but_cal_masked=float((vmask & ~cal_valid_on_vol).sum() / max(vmask.sum(), 1)),
                     cal_valid_but_vol_masked=float((~vmask & cal_valid_on_vol).sum() / max((~vmask).sum(), 1)) if (~vmask).any() else 0.0,
                     noise_current=n_cur, noise_consecutive=n_con, noise_unmasked_dff=n_unm, noise_raw_over_F0=n_raw,
                     drift_total_noiseSD=drift_total, drift_spearman=rho, floor_end_minus_start_noiseSD=d_ends, n_blocks=t.size))
    if all(s in folder for s in EXAMPLE):
        example = dict(folder=folder, cal_sr=cal_sr, dff=dff, dffm=dffm, raw=raw, cmask=cmask, vmask=vmask, vol_sr=vol_sr, cs_t=cs_t,
                       base=base, noise=n_con, bt=t, bf=f, vol=tv)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "per_recording_mask_noise_drift.csv"), index=False)
print(tab[["noise_current", "noise_consecutive", "noise_unmasked_dff", "noise_raw_over_F0", "cal_masked_frac", "vol_masked_frac",
           "drift_total_noiseSD", "floor_end_minus_start_noiseSD", "dur_s"]].describe().round(3).to_string())
print("ratio current/consecutive noise: median %.2f, max %.2f" % ((tab.noise_current / tab.noise_consecutive).median(), (tab.noise_current / tab.noise_consecutive).max()))
print("recordings with |floor change end-start| > 2 noise SD:", int((tab.floor_end_minus_start_noiseSD.abs() > 2).sum()), "of", len(tab))
print("  of those, falling:", int((tab.floor_end_minus_start_noiseSD < -2).sum()), " rising:", int((tab.floor_end_minus_start_noiseSD > 2).sum()))

if example is not None:
    e = example
    print("EXAMPLE", e["folder"])
    print(tab[tab.path == e["folder"]].T.to_string())
    tc = np.arange(e["dff"].size) / e["cal_sr"]
    fig, ax = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
    ax[0].plot(tc, e["raw"], color="#555555", lw=0.6); ax[0].set_ylabel("raw NB (a.u.)"); ax[0].set_title(os.path.relpath(e["folder"], "Z:/Adam-Lab-Shared/Data/Michal_Rubin") if False else e["folder"], fontsize=7)
    ax[1].plot(tc, e["dff"], color="#7b3294", lw=0.6, label="unmasked dF/F (calTraceNBdf)")
    ax[1].plot(tc, e["dffm"], color="#000000", lw=0.8, label="masked dF/F (what the pipeline uses)")
    bad = ~e["cmask"]
    if bad.any(): ax[1].fill_between(tc, *ax[1].get_ylim(), where=bad, color="#e08214", alpha=0.25, lw=0, label="calMask = masked")
    ax[1].legend(fontsize=6, frameon=False, ncol=3, loc="upper right"); ax[1].set_ylabel("dF/F")
    ax[2].plot(e["bt"], e["bf"], "o-", color="#d62728", ms=3); ax[2].axhline(e["base"], color="#8c8c8c", ls=":", lw=0.6)
    ax[2].set_ylabel("floor (20th pct, 10-s blocks)")
    tvol = np.arange(len(e["vmask"])) / e["vol_sr"]
    ax[3].vlines(e["cs_t"], 0, 1, color="#d62728", lw=0.6); ax[3].set_ylabel("CS"); ax[3].set_yticks([])
    ax[3].fill_between(tvol, 0, 1, where=~e["vmask"], color="#1f77b4", alpha=0.25, lw=0, label="volMask = masked"); ax[3].legend(fontsize=6, frameon=False, loc="upper right")
    ax[3].set_xlabel("Time (s)")
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "example_cell_rugc43_fov9_cell0.png"), dpi=200); fig.savefig(os.path.join(OUT, "example_cell_rugc43_fov9_cell0.svg"))
    print("saved example figure")
else:
    print("example cell not found among loaded cells")
print("saved to", OUT)
