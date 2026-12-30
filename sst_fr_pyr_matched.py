"""Rebuild SST FR/calcium corrDicts using the pyramidal FR definition."""

from pathlib import Path
import pickle
import shutil

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr, spearmanr

import pyr_suite2p_based as psb
from spike_index_utils import load_final_spikes_resolved


SIGMA_S = 0.05
OUTPUT_NAME = "corrDict_frSm0.05_calSm0.05.pkl"


def _read_1d(path):
    return np.asarray(pd.read_csv(path), dtype=float).ravel()


def _load_calcium_dff(folder):
    folder = Path(folder)
    for name in ("calNF.csv", "calTrace.csv", "calTraceDF.csv"):
        path = folder / name
        if path.is_file():
            trace = _read_1d(path)
            f0 = float(np.nanpercentile(trace, 8))
            if not np.isfinite(f0) or f0 == 0:
                raise ValueError(f"Invalid calcium 8th-percentile F0 in {path}: {f0}")
            return (trace - f0) / f0, str(path)
    raise FileNotFoundError(f"No calcium trace found in {folder}")


def _load_mask(path, n):
    if not Path(path).is_file():
        return np.ones(int(n), dtype=bool)
    mask = _read_1d(path).astype(bool)
    out = np.zeros(int(n), dtype=bool)
    out[: min(out.size, mask.size)] = mask[: min(out.size, mask.size)]
    return out


def _corr(x, y, fn):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 5 or np.nanstd(x[valid]) == 0 or np.nanstd(y[valid]) == 0:
        return np.nan, np.nan
    result = fn(x[valid], y[valid])
    return float(result.statistic), float(result.pvalue)


def build_sst_corrdict_pyr_matched(folder, cal_sr_hz, vol_sr_hz=500.0):
    """Use calcium-frame spike bins and 50 ms Gaussian smoothing, as for Pyr."""
    folder = Path(folder)
    calcium, calcium_source = _load_calcium_dff(folder)
    n_cal = int(calcium.size)
    cal_mask = _load_mask(folder / "calMask.csv", n_cal)

    spikes, _payload, spike_path, _info = load_final_spikes_resolved(str(folder))
    if spikes is None:
        raise FileNotFoundError(f"No resolved final-spike file in {folder}")
    spikes = np.asarray(spikes, dtype=int).ravel()

    vol_mask_path = folder / "volMask.csv"
    if vol_mask_path.is_file():
        vol_mask = _read_1d(vol_mask_path).astype(bool)
        spikes = spikes[(spikes >= 0) & (spikes < vol_mask.size)]
        spikes = spikes[vol_mask[spikes]]
    spikes = np.unique(spikes[spikes >= 0])

    fr_raw = psb._spike_idx_to_fr_on_cal(
        spikes,
        n_cal=n_cal,
        vol_sr_hz=float(vol_sr_hz),
        cal_sr_hz=float(cal_sr_hz),
    )
    sigma_frames = SIGMA_S * float(cal_sr_hz)
    fr_on_ca = gaussian_filter1d(fr_raw, sigma=sigma_frames, mode="nearest")
    ca_used = gaussian_filter1d(calcium, sigma=sigma_frames, mode="nearest")

    fr_on_ca = np.asarray(fr_on_ca, dtype=float)
    ca_used = np.asarray(ca_used, dtype=float)
    fr_on_ca[~cal_mask] = np.nan
    ca_used[~cal_mask] = np.nan

    pearson_r, pearson_p = _corr(fr_on_ca, ca_used, pearsonr)
    spearman_r, spearman_p = _corr(fr_on_ca, ca_used, spearmanr)

    return {
        "t_ca": np.arange(n_cal, dtype=float) / float(cal_sr_hz),
        "ca_used": ca_used,
        "fr_on_ca": fr_on_ca,
        "fr_raw_on_ca": fr_raw,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "params": {
            "fr_bin_s": 1.0 / float(cal_sr_hz),
            "fr_smooth_sigma_s": SIGMA_S,
            "ca_smooth_sigma_s": SIGMA_S,
            "fr_method": "pyr_calcium_frame_histogram_counts_times_cal_sr",
            "gaussian_mode": "nearest",
            "vol_sr_hz": float(vol_sr_hz),
            "cal_sr_hz": float(cal_sr_hz),
            "calcium_source": calcium_source,
            "spike_source": str(spike_path),
        },
    }


def run_sst_corrdict_pyr_matched(path_list, cal_sr_list, backup_existing=True):
    rows = []
    for folder, cal_sr in zip(path_list, cal_sr_list):
        out_path = Path(folder) / OUTPUT_NAME
        backup_path = out_path.with_name(out_path.stem + "_sst_100ms_backup.pkl")
        try:
            result = build_sst_corrdict_pyr_matched(folder, cal_sr)
            if backup_existing and out_path.is_file() and not backup_path.exists():
                shutil.copy2(out_path, backup_path)
            with out_path.open("wb") as handle:
                pickle.dump(result, handle)
            rows.append({"folder": str(folder), "ok": True, "output": str(out_path),
                         "pearson_r": result["pearson_r"], "error": ""})
            print(f"[SAVED] {out_path}")
        except Exception as exc:
            rows.append({"folder": str(folder), "ok": False, "output": str(out_path),
                         "pearson_r": np.nan, "error": str(exc)})
            print(f"[ERROR] {folder}: {exc}")
    return pd.DataFrame(rows)
