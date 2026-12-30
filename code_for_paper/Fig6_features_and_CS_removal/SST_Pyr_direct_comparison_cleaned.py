# Cleaned export of SST_Pyr_direct_comparison.ipynb (code cells [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]; outputs stripped). Original notebook unchanged.
# Fig6_features_and_CS_removal

# %% ---- SST_Pyr_direct_comparison cell 0 ----
from pathlib import Path
import os, re, pickle, json, warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.stats import wasserstein_distance, ks_2samp, linregress
import statsmodels.api as sm
import statsmodels.formula.api as smf
from IPython.display import display
import pyr_suite2p_based as psb
warnings.filterwarnings('ignore', category=DeprecationWarning, module='pyr_suite2p_based')

SIGMA_BASIC_TARGET_cal = 0.05
SIGMA_BASIC_TARGET_fr = 0.05
MAX_LAG_S = 0.5
SST_VOL_SR_HZ = 500.0
N_PYR_MATCH = 20
N_SST_MATCH = 20
# Explicit mouse tags for recording folders whose path and metadata omit them.
MOUSE_ID_OVERRIDES = {'Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\rugc43\\17-11-2025-anst\\fov1\\cell0': 'x'}
SAVE_SVG = True
PYR_DB = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv')
SST_DB = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\SST_Final.csv')
OUT_DIR = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST_Pyr_compare')
OUT_DIR.mkdir(parents=True, exist_ok=True)
ALL_DIR = OUT_DIR / 'all_recordings'
ALL_DIR.mkdir(parents=True, exist_ok=True)
COLORS = {'SST': '#1f77b4', 'Pyr': '#d62728'}
print('Saving to:', OUT_DIR)

SAVED_TABLE_PATHS = {}

def save_table(table, path, index=False):
    """Save CSV, retaining a timestamped result if another app locks the target."""
    path = Path(path)
    requested_path = path
    try:
        table.to_csv(path, index=index)
    except PermissionError:
        path = path.with_name(path.stem + '__' + pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f') + path.suffix)
        table.to_csv(path, index=index)
        print('Target CSV is locked; saved current results to:', path)
    SAVED_TABLE_PATHS[str(requested_path)] = str(path)
    (OUT_DIR / 'current_table_paths.json').write_text(json.dumps(SAVED_TABLE_PATHS, indent=2), encoding='utf-8')
    return path

# %% ---- SST_Pyr_direct_comparison cell 1 ----
def gaussian_smooth(x, sigma_samples):
    return gaussian_filter1d(np.asarray(x, float), sigma_samples, mode="nearest") if sigma_samples > 0 else np.asarray(x, float).copy()

def _to_float_nan(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan

def _extract_fs_ca(d):
    try:
        params = d.get("params", {}) if isinstance(d, dict) else {}
        fs = _to_float_nan(params.get("fs_ca", np.nan))
        if np.isfinite(fs) and fs > 0:
            return float(fs)
    except Exception:
        pass

    try:
        t = np.asarray(d.get("t_ca", []), dtype=float).ravel()
        if t.size >= 2:
            dt = np.diff(t)
            dt = dt[np.isfinite(dt) & (dt > 0)]
            if dt.size:
                med_dt = float(np.median(dt))
                if med_dt > 0:
                    return float(1.0 / med_dt)
    except Exception:
        pass

    return np.nan

def _pair_by_lag_samples(x, y, lag_samples):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        return None
    n = min(x.size, y.size)
    if n < 3:
        return np.array([], float), np.array([], float)
    x = x[:n]
    y = y[:n]

    lag = int(lag_samples)
    if lag >= 0:
        xa = x[: n - lag] if lag < n else np.array([], float)
        ya = y[lag:] if lag < n else np.array([], float)
    else:
        k = -lag
        xa = x[k:] if k < n else np.array([], float)
        ya = y[: n - k] if k < n else np.array([], float)

    ok = np.isfinite(xa) & np.isfinite(ya)
    return xa[ok], ya[ok]

def _corr_from_arrays(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n < 3:
        return np.nan
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 3:
        return np.nan
    x = x[ok]
    y = y[ok]
    if np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])

def _lag_scan_best_r(x, y, fs, min_lag_s=0.0, max_lag_s=0.5, min_overlap_s=1.0, mode="max_pos"):
    """
    Lag scan restricted to calcium lagging voltage only.
    Positive lag means calcium is shifted earlier by lag to match voltage/FR.
    Allowed lag range: [min_lag_s, max_lag_s] (default 0..0.5 s).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n < 5 or (not np.isfinite(fs)) or fs <= 0:
        return np.nan, np.nan
    x = x[:n]
    y = y[:n]

    min_lag = int(round(max(0.0, float(min_lag_s)) * float(fs)))
    max_lag = int(round(max(0.0, float(max_lag_s)) * float(fs)))
    if max_lag < min_lag:
        max_lag = min_lag
    lags = np.arange(min_lag, max_lag + 1, dtype=int)

    min_overlap = max(int(round(float(min_overlap_s) * float(fs))), 3)

    r_vals = []
    lag_vals = []
    for lag in lags:
        xv, yv = _pair_by_lag_samples(x, y, lag)
        if xv.size < min_overlap or yv.size < min_overlap:
            continue
        r = _corr_from_arrays(xv, yv)
        if np.isfinite(r):
            r_vals.append(r)
            lag_vals.append(lag)

    if len(r_vals) == 0:
        return np.nan, np.nan

    r_vals = np.asarray(r_vals, float)
    lag_vals = np.asarray(lag_vals, int)

    if mode == "max_abs":
        idx = int(np.nanargmax(np.abs(r_vals)))
    elif mode == "max_neg":
        idx = int(np.nanargmin(r_vals))
    else:
        idx = int(np.nanargmax(r_vals))

    return float(r_vals[idx]), float(lag_vals[idx]) / float(fs)

def _corr_with_fixed_lag(x, y, fs, lag_s):
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(lag_s):
        return np.nan
    lag_samples = int(round(float(lag_s) * float(fs)))
    xv, yv = _pair_by_lag_samples(x, y, lag_samples)
    return _corr_from_arrays(xv, yv)

def _read_trace_csv_1d_snr(path):
    vals = []
    for header in (None, 0):
        try:
            df = pd.read_csv(path, header=header)
        except Exception:
            continue
        if df.shape[1] == 0:
            continue
        best = None
        best_n = -1
        for col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            n = int(np.sum(np.isfinite(arr)))
            if n > best_n:
                best = arr
                best_n = n
        if best is not None and best_n > 0:
            vals = best[np.isfinite(best)]
            break
    return np.asarray(vals, dtype=float).ravel()

def _find_sst_voltage_file(folder):
    for name in ("volDF.csv", "volTraceDF.csv", "voltage.csv"):
        p = os.path.join(str(folder), name)
        if os.path.isfile(p):
            return p
    return None

def _find_sst_voltage_mask_file(folder):
    for name in ("volMask.csv", "volmask.csv", "voltageMask.csv", "voltage_mask.csv"):
        p = os.path.join(str(folder), name)
        if os.path.isfile(p):
            return p
    return None

def _read_sst_bool_mask_csv(path, target_length):
    try:
        df = pd.read_csv(path, header=None)
    except Exception:
        return None
    if df.shape[1] == 0:
        return None
    col = df.iloc[:, 0]
    num = pd.to_numeric(col, errors="coerce")
    if int(np.sum(np.isfinite(num.to_numpy(float)))) > 0:
        mask = num.fillna(0).to_numpy(float) != 0
    else:
        text = col.astype(str).str.strip().str.lower()
        mask = text.isin(["1", "true", "t", "yes", "y"]).to_numpy(dtype=bool)
    n = int(target_length)
    if mask.size < n:
        mask = np.pad(mask, (0, n - mask.size), constant_values=False)
    return np.asarray(mask[:n], dtype=bool)

def _sst_valid_voltage_mask_for_isi(folder, n_vol):
    if n_vol is None or int(n_vol) <= 0:
        return None
    n = int(n_vol)
    valid = np.ones(n, dtype=bool)
    try:
        vol_path = _find_sst_voltage_file(folder)
        if vol_path is not None:
            vol = _read_trace_csv_1d_snr(vol_path)
            if vol.size >= n:
                valid &= np.isfinite(vol[:n])
    except Exception:
        pass
    mask_path = _find_sst_voltage_mask_file(folder)
    if mask_path is not None:
        mask = _read_sst_bool_mask_csv(mask_path, n)
        if mask is not None:
            valid &= mask
    return valid

def _masked_isi_s_from_spike_idx(spike_idx, vol_mask, vol_sr_hz):
    spk = np.unique(np.asarray(spike_idx, dtype=int).ravel())
    sr = float(vol_sr_hz)
    if spk.size < 2 or (not np.isfinite(sr)) or sr <= 0:
        return np.array([], dtype=float)
    if vol_mask is None:
        return np.diff(spk.astype(float)) / sr
    mask = np.asarray(vol_mask, dtype=bool).ravel()
    spk = spk[(spk >= 0) & (spk < mask.size) & mask[spk]]
    if spk.size < 2:
        return np.array([], dtype=float)
    keep_isi = []
    for a, b in zip(spk[:-1], spk[1:]):
        lo = int(min(a, b))
        hi = int(max(a, b))
        if np.all(mask[lo : hi + 1]):
            keep_isi.append((float(b) - float(a)) / sr)
    return np.asarray(keep_isi, dtype=float)

def _extract_spike_idx_for_snr(payload):
    if isinstance(payload, dict):
        for key in ("final_spike_idx", "final_spikes", "spike_indices", "spike_idx", "spikes"):
            if key in payload:
                arr = _extract_spike_idx_for_snr(payload[key])
                if arr.size:
                    return arr
        parts = []
        for value in payload.values():
            arr = _extract_spike_idx_for_snr(value)
            if arr.size:
                parts.append(arr)
        return np.concatenate(parts) if parts else np.array([], dtype=int)
    if isinstance(payload, (list, tuple)):
        parts = []
        for value in payload:
            arr = _extract_spike_idx_for_snr(value)
            if arr.size:
                parts.append(arr)
        return np.concatenate(parts) if parts else np.array([], dtype=int)
    arr = np.asarray(payload).ravel()
    if arr.dtype == object:
        parts = []
        for value in arr:
            sub = _extract_spike_idx_for_snr(value)
            if sub.size:
                parts.append(sub)
        return np.concatenate(parts) if parts else np.array([], dtype=int)
    arr = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=int)
    return np.unique(np.rint(arr).astype(int))

def _load_sst_spike_idx_for_snr(folder, n_vol=None):
    names = (
        "final_spikes.pkl",
        "final_spikes_fullVol.pkl",
        "spike_detection_refined_new.pkl",
        "spike_detection_refined_new_rm_complex_highplateau.pkl",
    )
    for name in names:
        p = os.path.join(str(folder), name)
        if not os.path.isfile(p):
            continue
        try:
            with open(p, "rb") as f:
                payload = pickle.load(f)
            idx = _extract_spike_idx_for_snr(payload)
            idx = idx[idx >= 0]
            if n_vol is not None:
                idx = idx[idx < int(n_vol)]
            return np.unique(idx.astype(int)), p
        except Exception:
            continue
    return np.array([], dtype=int), ""

def _sigma_tag_for_file(x):
    return f'{float(x):g}'

def _source_corrdict_path(folder, fr_sig, cal_sig=None):
    if cal_sig is None:
        cal_sig = fr_sig
    fr_tag = _sigma_tag_for_file(fr_sig)
    cal_tag = _sigma_tag_for_file(cal_sig)
    return os.path.join(str(folder), f'corrDict_frSm{fr_tag}_calSm{cal_tag}.pkl')

def _smooth_source_from_sigma0(folder, fr_sig, cal_sig=None):
    """Build a source-like corrDict for missing sigma from corrDict_frSm0_calSm0.pkl.

    Uses the unsmoothed stored traces:
      - fr_on_ca
      - ca_used
    Then applies the requested sigma to both traces. This avoids rebuilding spikes/FR
    from raw files but creates the missing smoothing pair consistently enough for
    the median-lag summary.
    """
    if cal_sig is None:
        cal_sig = fr_sig
    base_path = _source_corrdict_path(folder, 0.0, 0.0)
    if not os.path.isfile(base_path):
        raise FileNotFoundError(f'Missing base corrDict for smoothing fallback: {base_path}')
    with open(base_path, 'rb') as f:
        base = pickle.load(f)

    x0 = np.asarray(base.get('fr_on_ca', []), dtype=float).ravel()
    y0 = np.asarray(base.get('ca_used', []), dtype=float).ravel()
    fs = _extract_fs_ca(base)
    if x0.size == 0 or y0.size == 0 or (not np.isfinite(fs)) or fs <= 0:
        raise ValueError(f'Base corrDict lacks usable fr_on_ca/ca_used/fs_ca: {base_path}')
    n = int(min(x0.size, y0.size))
    x0 = x0[:n]
    y0 = y0[:n]

    fr_sig = float(fr_sig)
    cal_sig = float(cal_sig)
    x = gaussian_smooth(x0, fr_sig * float(fs)) if fr_sig > 0 else x0.copy()
    y = gaussian_smooth(y0, cal_sig * float(fs)) if cal_sig > 0 else y0.copy()

    d = dict(base)
    d['fr_on_ca'] = np.asarray(x, dtype=float)
    d['ca_used'] = np.asarray(y, dtype=float)
    params = d.get('params', {}) if isinstance(d.get('params', {}), dict) else {}
    params = dict(params)
    params['fr_smooth_sigma_s'] = fr_sig
    params['ca_smooth_sigma_s'] = cal_sig
    params['built_from_sigma0_corrdict'] = True
    params['built_from_sigma0_corrdict_path'] = base_path
    d['params'] = params

    # Store the zero-lag correlation for this newly smoothed source before applying median lag.
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) >= 3 and np.nanstd(x[ok]) > 0 and np.nanstd(y[ok]) > 0:
        try:
            rr0, pp0 = pearsonr(x[ok], y[ok])
        except Exception:
            rr0, pp0 = np.nan, np.nan
    else:
        rr0, pp0 = np.nan, np.nan
    d['pearson_r'] = float(rr0) if np.isfinite(rr0) else np.nan
    d['pearson_p'] = float(pp0) if np.isfinite(pp0) else np.nan
    d['smoothing_source_status'] = 'built_from_sigma0_corrdict'
    return d, base_path, 'built_source_from_sigma0'

def _source_corrdict_params_match_requested_sigma(d, fr_sig, cal_sig=None, tol=1e-9):
    """Reject stale/mislabelled source files whose stored smoothing params do not match the requested pair."""
    if cal_sig is None:
        cal_sig = fr_sig
    params = d.get('params', {}) if isinstance(d, dict) else {}
    if not isinstance(params, dict):
        return False
    fr_sig_param = _to_float_nan(params.get('fr_smooth_sigma_s', np.nan))
    cal_sig_param = _to_float_nan(params.get('ca_smooth_sigma_s', np.nan))
    fr_target = float(fr_sig)
    cal_target = float(cal_sig)
    return (
        np.isfinite(fr_sig_param) and np.isfinite(cal_sig_param)
        and abs(float(fr_sig_param) - fr_target) <= tol
        and abs(float(cal_sig_param) - cal_target) <= tol
    )

def _load_or_build_source_corrdict(folder, fr_sig, cal_sig=None):
    if cal_sig is None:
        cal_sig = fr_sig
    src = _source_corrdict_path(folder, fr_sig, cal_sig)
    if os.path.isfile(src):
        with open(src, 'rb') as f:
            d = pickle.load(f)
        if _source_corrdict_params_match_requested_sigma(d, fr_sig, cal_sig):
            return d, src, 'loaded_existing_source'

        # Some existing corrDict filenames do not match their stored smoothing params.
        # Rebuild from sigma0 so median-lag outputs really use the requested FR/Ca sigma.
        rebuilt, base_path, status = _smooth_source_from_sigma0(folder, fr_sig, cal_sig)
        rebuilt['smoothing_source_status'] = 'rebuilt_from_sigma0_due_to_source_param_mismatch'
        params = rebuilt.get('params', {}) if isinstance(rebuilt.get('params', {}), dict) else {}
        params = dict(params)
        params['mismatched_source_path'] = src
        params['mismatch_policy'] = 'ignored_existing_source_and_rebuilt_from_sigma0'
        rebuilt['params'] = params
        return rebuilt, src, 'rebuilt_from_sigma0_due_to_source_param_mismatch'

    d, base_path, status = _smooth_source_from_sigma0(folder, fr_sig, cal_sig)
    return d, base_path, status

def _median_lag_lmm_cell_key(df):
    """Group by mouse + complete fov/cell suffix, deliberately ignoring date."""
    if 'source_folder' in df.columns:
        folders = df['source_folder'].astype(str)
    elif 'folder' in df.columns:
        folders = df['folder'].astype(str)
    else:
        raise KeyError('Median-lag table requires source_folder or folder for cell identity.')

    keys = []
    failures = []
    for row_index, folder in folders.items():
        normalized = str(folder).replace('\\', '/').rstrip('/').lower()
        parts = [part for part in normalized.split('/') if part]
        mouse = None
        try:
            root_index = parts.index('michal_rubin')
            if root_index + 1 < len(parts):
                mouse = parts[root_index + 1]
        except ValueError:
            pass
        if not mouse:
            mouse_match = re.search(r'/(s?rugc\d+|acxp\d+)(?:/|$)', '/' + normalized)
            mouse = mouse_match.group(1) if mouse_match else None

        # Preserve an optional numeric sub-FOV folder, e.g. fov9/2/cell0.
        cell_match = re.search(r'(fov\d+(?:/\d+)?/cell\d+)(?:/|$)', normalized)
        cell_suffix = cell_match.group(1) if cell_match else 'recording/' + normalized
        if mouse and cell_suffix:
            keys.append(f'{mouse}::{cell_suffix}')
        else:
            failures.append((row_index, folder))
            keys.append(None)
    if failures:
        examples = '; '.join(str(folder) for _, folder in failures[:3])
        raise ValueError(f'Could not derive mouse + fov/cell identity for {len(failures)} rows. Examples: {examples}')
    return pd.Series(keys, index=folders.index, dtype='object')

# %% ---- SST_Pyr_direct_comparison cell 2 ----
def isi_summary(isi):
    isi = np.asarray(isi, float)
    isi = isi[np.isfinite(isi) & (isi > 0)]
    mean = float(isi.mean()) if len(isi) else np.nan
    return {'mean_isi_s': mean, 'cv_isi': float(isi.std() / mean) if len(isi) >= 2 else np.nan,
            'n_isi': len(isi)}

def recording_row(kind, folder, fr, calcium, fs, lag, isi, **extra):
    finite_fr = np.asarray(fr, float)
    finite_fr = finite_fr[np.isfinite(finite_fr)]
    mean = float(finite_fr.mean()) if len(finite_fr) else np.nan
    std = float(finite_fr.std()) if len(finite_fr) else np.nan
    return dict(cell_type=kind, folder=str(folder), mean_fr=mean, std_fr=std,
                cv_fr=std / mean if mean > 0 else np.nan,
                correlation=_corr_with_fixed_lag(fr, calcium, fs, lag),
                median_lag_s=lag, fs_ca=fs, sigma_cal=SIGMA_BASIC_TARGET_cal,
                sigma_fr=SIGMA_BASIC_TARGET_fr, **isi_summary(isi), **extra)

def load_comparison_recordings(pyr_db=PYR_DB, sst_db=SST_DB):
    rows, errors, isi_rows, lag_rows = [], [], [], []
    # Reuse the pyramidal state builder: calcium/voltage masks, V9 spike alignment,
    # voltage-derived FR binning, and calcium dF/F are identical to the source.
    # Dummy prediction is only an adapter for this existing helper; no suite2p
    # result is needed or used for this calcium-only analysis.
    if SIGMA_BASIC_TARGET_cal != SIGMA_BASIC_TARGET_fr:
        raise ValueError('Pyramidal source helper requires equal calcium and FR sigmas.')
    loaded = psb.load_cells_with_spike_pkls(db_path=str(pyr_db), motor_mode='full', spike_source='v9')
    prepared = []
    for cell in loaded:
        folder = str(cell['cell_path'])
        try:
            if not cell.get('loaded'):
                raise ValueError(cell.get('error', 'Cell did not load'))
            states = cell.get('states', [])
            if len(states) != 1:
                raise ValueError(f'Expected one full-recording state; found {len(states)}')
            st = dict(states[0])
            st['suite2pSpks'] = np.zeros(len(st['calDff']))
            series, reason = psb._build_state_true_pred_for_compare(
                cell, st, smooth_sigma_s=SIGMA_BASIC_TARGET_fr, max_lag_s=MAX_LAG_S,
                scale_pred_to_true=False, use_cal_mask=True)
            if series is None:
                raise ValueError(reason)
            if not np.isfinite(series['cal_best_lag_corr']):
                raise ValueError('No finite calcium lag correlation')
            isi = _masked_isi_s_from_spike_idx(series['spk_idx'], series['vol_mask'], series['vol_sr'])
            prepared.append((folder, series, isi, st.get('pkl_path', '')))
        except Exception as exc:
            errors.append(dict(cell_type='Pyr', folder=folder, error=str(exc)))
    if prepared:
        median = float(np.median([s['cal_optimal_lag_s'] for _, s, _, _ in prepared]))
        for folder, s, isi, spike_path in prepared:
            rows.append(recording_row('Pyr', folder, s['true_fr'], s['cal_smooth'], s['cal_sr'], median, isi,
                                      individual_lag_s=s['cal_optimal_lag_s'], spike_source=str(spike_path)))
            isi_rows.extend(dict(cell_type='Pyr', folder=folder, isi_s=float(v)) for v in isi)
        lag_rows.append(dict(cell_type='Pyr', median_lag_s=median, n_recordings=len(prepared), lag_source='smoothed traces'))
    del loaded, prepared
    print('Pyramidal recordings completed:', len(rows), flush=True)

    prepared = []
    for folder in pd.read_csv(sst_db)['Link'].dropna().astype(str).drop_duplicates():
        try:
            base_path = Path(folder) / 'corrDict_frSm0_calSm0.pkl'
            with base_path.open('rb') as f:
                base = pickle.load(f)
            # Verify the zero-sigma source rather than trusting the filename.
            if not _source_corrdict_params_match_requested_sigma(base, 0, 0):
                raise ValueError('Base corrDict does not declare zero smoothing for both traces')
            fs0 = _extract_fs_ca(base)
            _, individual = _lag_scan_best_r(base['fr_on_ca'], base['ca_used'], fs0, max_lag_s=MAX_LAG_S)
            if not np.isfinite(individual):
                raise ValueError('No finite unsmoothed lag estimate')
            d, path_used, source_status = _load_or_build_source_corrdict(folder, SIGMA_BASIC_TARGET_fr, SIGMA_BASIC_TARGET_cal)
            fr, ca = np.asarray(d['fr_on_ca'], float).ravel(), np.asarray(d['ca_used'], float).ravel()
            fs = _extract_fs_ca(d)
            if len(fr) != len(ca) or len(fr) < 3 or not np.isfinite(fs) or fs <= 0:
                raise ValueError('Invalid trace lengths or calcium sample rate')
            voltage_path = _find_sst_voltage_file(folder)
            n_vol = len(_read_trace_csv_1d_snr(voltage_path)) if voltage_path else None
            spikes, spike_path = _load_sst_spike_idx_for_snr(folder, n_vol)
            mask = _sst_valid_voltage_mask_for_isi(folder, n_vol)
            isi = _masked_isi_s_from_spike_idx(spikes, mask, SST_VOL_SR_HZ)
            prepared.append((folder, fr, ca, fs, individual, isi, path_used, source_status, spike_path))
        except Exception as exc:
            errors.append(dict(cell_type='SST', folder=folder, error=str(exc)))
    if prepared:
        median = float(np.median([item[4] for item in prepared]))
        for folder, fr, ca, fs, individual, isi, path_used, status, spike_path in prepared:
            rows.append(recording_row('SST', folder, fr, ca, fs, median, isi,
                                      individual_lag_s=individual, trace_source=str(path_used),
                                      smoothing_source=status, spike_source=str(spike_path)))
            isi_rows.extend(dict(cell_type='SST', folder=folder, isi_s=float(v)) for v in isi)
        lag_rows.append(dict(cell_type='SST', median_lag_s=median, n_recordings=len(prepared), lag_source='unsmoothed traces'))
    return pd.DataFrame(rows), pd.DataFrame(errors, columns=['cell_type', 'folder', 'error']), pd.DataFrame(isi_rows), pd.DataFrame(lag_rows)


def normalize_recording_path(folder):
    return '/'.join(part for part in str(folder).strip().replace(chr(92), '/').lower().split('/') if part)

def assign_cage_mouse_ids(recordings):
    """Animal identity is cage + mouse, never cage alone; dates remain separate."""
    metadata = {}
    for kind, csv_path in [('SST', SST_DB), ('Pyr', PYR_DB)]:
        table = pd.read_csv(csv_path).dropna(subset=['Link'])
        for _, row in table.iterrows():
            key = (kind, normalize_recording_path(row.Link))
            value = '' if pd.isna(row.get('Mice')) else str(row.Mice).strip()
            metadata.setdefault(key, set()).add(value)
    overrides = {normalize_recording_path(k): str(v).strip().lower() for k, v in MOUSE_ID_OVERRIDES.items()}
    audit = []
    for _, row in recordings.iterrows():
        path = normalize_recording_path(row.folder)
        parts = path.split('/')
        root_idx = parts.index('michal_rubin')
        cage = parts[root_idx + 1]
        next_folder = parts[root_idx + 2] if len(parts) > root_idx + 2 else ''
        meta_values = metadata.get((row.cell_type, path), set())
        mouse_tag = None
        source = 'unresolved'
        # Mouse folders begin with a letter (L, R, Rb, Xb, RL2, RL-real).
        # Dates, fov folders and cell folders are not valid mouse tags.
        valid_folder = bool(re.fullmatch(r'[a-z][a-z0-9-]*', next_folder)) and not re.match(r'(fov|cell)\d', next_folder)
        if path in overrides:
            mouse_tag = overrides[path]
            source = 'explicit_user_override'
        elif valid_folder:
            mouse_tag = next_folder
            source = 'cage_and_mouse_folders'
        else:
            tags = set()
            for value in meta_values:
                value = value.lower()
                if value.startswith(cage + '-'):
                    tag = value[len(cage)+1:]
                    if re.fullmatch(r'[a-z][a-z0-9-]*', tag):
                        tags.add(tag)
            if len(tags) == 1:
                mouse_tag = next(iter(tags))
                source = 'metadata_mouse_suffix'
        audit.append(dict(cell_type=row.cell_type, folder=row.folder, cage=cage,
            mouse_tag=mouse_tag, mouse=f'{cage}/{mouse_tag}' if mouse_tag else None,
            identity_source=source, metadata_mice=' | '.join(sorted(meta_values)),
            previous_incorrect_cluster=cage))
    audit = pd.DataFrame(audit)
    save_table(audit, OUT_DIR / 'mouse_identity_audit.csv')
    unresolved = audit.loc[audit.mouse.isna()]
    if len(unresolved):
        raise ValueError('Mouse identity is missing for these recordings. Fill MOUSE_ID_OVERRIDES; do not infer cage as mouse: '
                         + ' | '.join(unresolved.folder.astype(str)))
    counts = audit.groupby(['cell_type', 'cage', 'mouse'], as_index=False).size().rename(columns={'size':'n_recordings'})
    save_table(counts, OUT_DIR / 'recordings_per_mouse.csv')
    return audit

def prepare_recording_rows(recordings):
    """Keep each full-recording folder separate, including its recording date."""
    df = recordings.copy()
    animal_ids = assign_cage_mouse_ids(df)
    df['cage'] = animal_ids.cage.to_numpy()
    df['mouse'] = animal_ids.mouse.to_numpy()
    df['mouse_identity_source'] = animal_ids.identity_source.to_numpy()
    df['cell_id'] = df['cell_type'] + '::' + df['folder'].map(
        lambda folder: str(folder).replace(chr(92), '/').rstrip('/').lower())
    if df['cell_id'].duplicated().any():
        raise ValueError('Duplicate recording folders; expected one row per recording folder.')
    valid = np.isfinite(df['correlation']) & df['correlation'].between(-1, 1)
    df['fisher_z'] = np.where(valid, np.arctanh(df['correlation'].clip(-1+1e-7, 1-1e-7)), np.nan)
    bad = df.loc[~valid, ['cell_type', 'folder']].assign(error='Nonfinite/invalid median-lag correlation')
    df = df.loc[valid].copy()
    df['n_recordings'] = 1
    df['folders'] = df['folder']
    return df.copy(), df, bad

# %% ---- SST_Pyr_direct_comparison cell 3 ----
recordings, load_errors, all_isi, lag_summary = load_comparison_recordings()
save_table(load_errors, ALL_DIR / 'loading_errors.csv', index=False)
save_table(recordings, ALL_DIR / 'raw_recording_metrics.csv', index=False)
save_table(all_isi, ALL_DIR / 'all_raw_isi.csv', index=False)
if recordings.empty:
    raise RuntimeError('No usable recordings. See loading_errors.csv.')
all_cells, recordings, invalid_r = prepare_recording_rows(recordings)
save_table(pd.concat([load_errors, invalid_r], ignore_index=True), ALL_DIR / 'loading_errors.csv', index=False)
save_table(recordings, ALL_DIR / 'recording_metrics.csv', index=False)
save_table(all_cells, ALL_DIR / 'all_cell_metrics.csv', index=False)
save_table(lag_summary, ALL_DIR / 'median_lags.csv', index=False)
if set(all_cells.cell_type) != {'SST', 'Pyr'}:
    raise RuntimeError('Both cell types are required. Inspect loading_errors.csv.')
display(lag_summary)
display(all_cells.groupby('cell_type').agg(n_recordings=('cell_id', 'size'), n_mice=('mouse', 'nunique')))
print('Excluded recordings:', len(load_errors) + len(invalid_r))
display(pd.concat([load_errors, invalid_r], ignore_index=True).head(10))

# %% ---- SST_Pyr_direct_comparison cell 4 ----
def fit_interaction_glm(data, label, out_dir=ALL_DIR):
    d = data.replace([np.inf, -np.inf], np.nan).dropna(subset=['fisher_z', 'std_fr', 'mouse']).copy()
    if set(d.cell_type) != {'Pyr', 'SST'} or any(d.groupby('cell_type').size() < 3):
        raise ValueError('Need at least three usable cells in each group')
    scale = d.std_fr.std(ddof=0)
    if not scale > 0:
        raise ValueError('FR STD has no variation')
    d['std_fr_z'] = (d.std_fr - d.std_fr.mean()) / scale
    d['is_sst'] = (d.cell_type == 'SST').astype(int)
    model = smf.glm('fisher_z ~ is_sst * std_fr_z', data=d, family=sm.families.Gaussian())
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise ValueError('Interaction model is rank deficient')
    n_mice = d.mouse.nunique()
    if n_mice < 2:
        raise ValueError('Need at least two mice for mouse-clustered inference')
    fit = model.fit(cov_type='cluster', cov_kwds={'groups': d.mouse, 'use_correction': True})
    ci = fit.conf_int()
    coef = pd.DataFrame({'coefficient': fit.params, 'SE': fit.bse, 'p': fit.pvalues,
                         'CI_low': ci[0], 'CI_high': ci[1]})
    tests = []
    for name, hypothesis in [('slope_difference', 'is_sst:std_fr_z = 0'),
                             ('overall_relationship_difference', 'is_sst = 0, is_sst:std_fr_z = 0')]:
        test = fit.wald_test(hypothesis, scalar=True)
        tests.append(dict(test=name, statistic=float(test.statistic), p=float(test.pvalue)))
    save_table(coef, out_dir / f'{label}_glm_coefficients.csv')
    save_table(pd.DataFrame(tests), out_dir / f'{label}_glm_tests.csv', index=False)
    save_table(d, out_dir / f'{label}_glm_input.csv', index=False)
    (out_dir / f'{label}_glm_summary.txt').write_text(
        fit.summary().as_text() + f'\nFR STD center={d.std_fr.mean():.9g} Hz; scale={scale:.9g} Hz; mice={n_mice}\n', encoding='utf-8')
    print(label, ':', len(d), 'recordings;', n_mice, 'mouse clusters;', len(data)-len(d), 'rows excluded')
    if n_mice < 20:
        print('Few mouse clusters: interpret asymptotic p-values cautiously.')
    display(coef)
    display(pd.DataFrame(tests))
    return fit

glm_all = fit_interaction_glm(all_cells, 'all_cells')

# %% ---- SST_Pyr_direct_comparison cell 5 ----
def choose_distribution_subset(data, source_type='Pyr', reference_type='SST', feature='mean_fr', n_select=20):
    if {source_type, reference_type} != {'Pyr', 'SST'}:
        raise ValueError('Select one population to match the other population.')
    if feature not in {'mean_fr', 'std_fr', 'cv_fr'}:
        raise ValueError('Matching feature must be mean_fr, std_fr or cv_fr.')
    eligible = data.loc[np.isfinite(data[feature]) & np.isfinite(data.correlation)].copy()
    source = eligible.loc[eligible.cell_type == source_type].sort_values('cell_id')
    reference = eligible.loc[eligible.cell_type == reference_type].sort_values('cell_id')
    if source.empty or reference.empty:
        raise ValueError('No eligible recordings in one population.')
    if not isinstance(n_select, (int, np.integer)) or not 1 <= n_select <= len(source):
        raise ValueError(f'n_select must be an integer from 1 to {len(source)}.')
    target = np.sort(reference[feature].to_numpy(float))
    count = len(target)
    left = np.maximum(np.arange(n_select)[:, None] / n_select, np.arange(count)[None, :] / count)
    right = np.minimum((np.arange(n_select)[:, None]+1) / n_select, (np.arange(count)[None, :]+1) / count)
    weights = np.maximum(right-left, 0)
    costs = weights @ np.abs(target[:, None] - source[feature].to_numpy(float)[None, :])
    slots, indices = linear_sum_assignment(costs)
    chosen = source.iloc[indices].copy()
    matched = pd.concat([reference, chosen], ignore_index=True)
    diagnostics = []
    for metric in ['mean_fr', 'std_fr', 'cv_fr', 'cv_isi', 'mean_isi_s']:
        a = reference[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        for stage, frame in [('before', source), ('after', chosen)]:
            b = frame[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            diagnostics.append(dict(feature=metric, stage=stage, source_type=source_type,
                reference_type=reference_type, n_reference=len(a), n_source=len(b),
                wasserstein=wasserstein_distance(a, b) if len(a) and len(b) else np.nan,
                ks_statistic=ks_2samp(a, b).statistic if len(a) and len(b) else np.nan))
    assignment = chosen[['cell_id', 'folder', feature]].copy()
    assignment['target_quantile_slot'] = slots
    assignment['cost_contribution'] = costs[slots, indices]
    assignment['matching_unit'] = 'dimensionless' if feature == 'cv_fr' else 'Hz'
    if feature != 'cv_fr':
        assignment['cost_contribution_Hz'] = costs[slots, indices]
    return matched, pd.DataFrame(diagnostics), assignment

# Keep the original convenience function available.
def choose_pyramidal_subset(data, n_pyr=N_PYR_MATCH):
    return choose_distribution_subset(data, 'Pyr', 'SST', 'mean_fr', n_pyr)

def choose_sst_in_pyr_std_fr_range(data):
    eligible = data.loc[np.isfinite(data.std_fr) & np.isfinite(data.correlation)].copy()
    reference = eligible.loc[eligible.cell_type == 'Pyr'].sort_values('cell_id').copy()
    source = eligible.loc[eligible.cell_type == 'SST'].sort_values('cell_id').copy()
    if reference.empty or source.empty:
        raise ValueError('Need eligible Pyr and SST recordings for std_fr range control.')
    lo = float(reference.std_fr.min())
    hi = float(reference.std_fr.max())
    chosen = source.loc[source.std_fr.between(lo, hi, inclusive='both')].copy()
    matched = pd.concat([reference, chosen], ignore_index=True)
    diagnostics = []
    for metric in ['mean_fr', 'std_fr', 'cv_fr', 'cv_isi', 'mean_isi_s']:
        a = reference[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        for stage, frame in [('before', source), ('after', chosen)]:
            b = frame[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            diagnostics.append(dict(feature=metric, stage=stage, source_type='SST',
                reference_type='Pyr', n_reference=len(a), n_source=len(b),
                range_min=lo if metric == 'std_fr' else np.nan,
                range_max=hi if metric == 'std_fr' else np.nan,
                wasserstein=wasserstein_distance(a, b) if len(a) and len(b) else np.nan,
                ks_statistic=ks_2samp(a, b).statistic if len(a) and len(b) else np.nan))
    assignment = chosen[['cell_id', 'folder', 'std_fr']].copy()
    assignment['pyr_std_fr_min'] = lo
    assignment['pyr_std_fr_max'] = hi
    assignment['selection_rule'] = 'SST std_fr within Pyr min-max range'
    return matched, pd.DataFrame(diagnostics), assignment

MATCHING_PARADIGMS = [
    ('Pyr_to_SST_mean_fr', 'Pyr', 'SST', 'mean_fr', N_PYR_MATCH),
    ('Pyr_to_SST_std_fr', 'Pyr', 'SST', 'std_fr', N_PYR_MATCH),
    ('SST_to_Pyr_mean_fr', 'SST', 'Pyr', 'mean_fr', N_SST_MATCH),
    ('SST_to_Pyr_std_fr', 'SST', 'Pyr', 'std_fr', N_SST_MATCH),
    ('Pyr_to_SST_cv_fr', 'Pyr', 'SST', 'cv_fr', N_PYR_MATCH),
    ('SST_to_Pyr_cv_fr', 'SST', 'Pyr', 'cv_fr', N_SST_MATCH),
]
matching_results = {}
comparison_rows = []
for name, source, reference, feature, requested in MATCHING_PARADIGMS:
    folder = OUT_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    available = int(((all_cells.cell_type == source) & np.isfinite(all_cells[feature]) & np.isfinite(all_cells.correlation)).sum())
    matched, diagnostics, assignment = choose_distribution_subset(all_cells, source, reference, feature, min(requested, available))
    selected = matched.loc[matched.cell_type == source]
    save_table(selected, folder / 'selected_recordings.csv', index=False)
    save_table(matched, folder / 'matched_recording_metrics.csv', index=False)
    save_table(diagnostics, folder / 'matching_diagnostics.csv', index=False)
    save_table(assignment, folder / 'matching_assignment.csv', index=False)
    config = dict(paradigm=name, source_type=source, reference_type=reference, matching_feature=feature,
        matching_unit='dimensionless' if feature == 'cv_fr' else 'Hz',
        n_requested=requested, n_selected=len(selected), sigma_cal=SIGMA_BASIC_TARGET_cal,
        sigma_fr=SIGMA_BASIC_TARGET_fr, analysis_unit='recording_folder_including_date',
        repeated_recordings_averaged=False, matching='exact Wasserstein-1 subset')
    (folder / 'analysis_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    fit = fit_interaction_glm(matched, 'matched_exploratory', out_dir=folder)
    matching_results[name] = dict(data=matched, diagnostics=diagnostics, folder=folder, config=config, fit=fit)
    distances = diagnostics.loc[diagnostics.feature == feature].set_index('stage').wasserstein
    comparison_rows.append(dict(paradigm=name, selected_population=source, n_selected=len(selected),
        reference_population=reference, n_reference=int(sum(matched.cell_type == reference)),
        matching_feature=feature, matching_unit=config['matching_unit'],
        wasserstein_before=distances['before'], wasserstein_after=distances['after']))
# Range-only control: choose all SST recordings whose FR STD falls inside the Pyr FR STD range.
name, source, reference, feature = 'SST_in_Pyr_std_fr_range', 'SST', 'Pyr', 'std_fr'
folder = OUT_DIR / name
folder.mkdir(parents=True, exist_ok=True)
matched, diagnostics, assignment = choose_sst_in_pyr_std_fr_range(all_cells)
selected = matched.loc[matched.cell_type == source]
save_table(selected, folder / 'selected_recordings.csv', index=False)
save_table(matched, folder / 'matched_recording_metrics.csv', index=False)
save_table(diagnostics, folder / 'matching_diagnostics.csv', index=False)
save_table(assignment, folder / 'matching_assignment.csv', index=False)
lo = float(assignment['pyr_std_fr_min'].iloc[0]) if len(assignment) else float(all_cells.loc[all_cells.cell_type == 'Pyr', 'std_fr'].min())
hi = float(assignment['pyr_std_fr_max'].iloc[0]) if len(assignment) else float(all_cells.loc[all_cells.cell_type == 'Pyr', 'std_fr'].max())
config = dict(paradigm=name, source_type=source, reference_type=reference, matching_feature=feature,
    matching_unit='Hz', n_requested='all_in_range', n_selected=len(selected), sigma_cal=SIGMA_BASIC_TARGET_cal,
    sigma_fr=SIGMA_BASIC_TARGET_fr, analysis_unit='recording_folder_including_date',
    repeated_recordings_averaged=False, matching='range filter only; no distribution matching',
    range_source='Pyr std_fr min-max', range_min=lo, range_max=hi)
(folder / 'analysis_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
fit = fit_interaction_glm(matched, 'matched_exploratory', out_dir=folder)
matching_results[name] = dict(data=matched, diagnostics=diagnostics, folder=folder, config=config, fit=fit)
distances = diagnostics.loc[diagnostics.feature == feature].set_index('stage').wasserstein
comparison_rows.append(dict(paradigm=name, selected_population=source, n_selected=len(selected),
    reference_population=reference, n_reference=int(sum(matched.cell_type == reference)),
    matching_feature=feature, matching_unit='Hz', matching='range filter only',
    range_min=lo, range_max=hi, wasserstein_before=distances['before'], wasserstein_after=distances['after']))

matching_overview = pd.DataFrame(comparison_rows)
save_table(matching_overview, OUT_DIR / 'matching_overview.csv', index=False)
display(matching_overview)

# %% ---- SST_Pyr_direct_comparison cell 6 ----
from statsmodels.stats.multitest import multipletests

def significance_label(p):
    if not np.isfinite(p): return 'NA'
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'n.s.'


def test_population_correlation(data, name, folder):
    d = data.replace([np.inf, -np.inf], np.nan).dropna(subset=['correlation', 'mouse']).copy()
    if set(d.cell_type) != {'SST', 'Pyr'}:
        raise ValueError('Both populations are required.')
    if not d.correlation.between(-1, 1).all():
        raise ValueError('Correlations must be between -1 and 1.')
    d['fisher_z'] = np.arctanh(d.correlation.clip(-1+1e-7, 1-1e-7))
    d['is_sst'] = (d.cell_type == 'SST').astype(int)
    n_mice = int(d.mouse.nunique())
    if n_mice < 3:
        raise ValueError('Need at least three mice for this clustered comparison.')
    # No averaging: one input row per original recording folder.
    fit = smf.ols('fisher_z ~ is_sst', data=d).fit(cov_type='cluster',
        cov_kwds={'groups': d.mouse, 'use_correction': True, 'df_correction': True}, use_t=True)
    interval = fit.conf_int().loc['is_sst']
    row = dict(analysis=name, effect_sst_minus_pyr_fisher_z=float(fit.params['is_sst']),
        SE_clustered=float(fit.bse['is_sst']), CI95_low=float(interval.iloc[0]), CI95_high=float(interval.iloc[1]),
        t_statistic=float(fit.tvalues['is_sst']), df=n_mice-1, p_raw=float(fit.pvalues['is_sst']),
        p_holm_matched=np.nan, n_mouse_clusters=n_mice, n_excluded=len(data)-len(d))
    for kind in ['SST', 'Pyr']:
        group = d.loc[d.cell_type == kind]
        row[f'n_{kind}'] = len(group)
        row[f'n_mice_{kind}'] = int(group.mouse.nunique())
        row[f'mean_r_{kind}'] = float(group.correlation.mean())
        row[f'median_r_{kind}'] = float(group.correlation.median())
        row[f'mean_fisher_z_{kind}'] = float(group.fisher_z.mean())
    row['mean_r_difference_sst_minus_pyr_descriptive'] = row['mean_r_SST'] - row['mean_r_Pyr']
    save_table(d, folder / 'population_correlation_test_input.csv', index=False)
    (folder / 'population_correlation_model_summary.txt').write_text(fit.summary().as_text(), encoding='utf-8')
    return row

population_tests = {'all_recordings': test_population_correlation(all_cells, 'all_recordings', ALL_DIR)}
for name, result in matching_results.items():
    population_tests[name] = test_population_correlation(result['data'], name, result['folder'])
matched_names = list(matching_results)
adjusted = multipletests([population_tests[name]['p_raw'] for name in matched_names], method='holm')[1]
for name, p_adjusted in zip(matched_names, adjusted):
    population_tests[name]['p_holm_matched'] = float(p_adjusted)
for name, row in population_tests.items():
    folder = ALL_DIR if name == 'all_recordings' else matching_results[name]['folder']
    row['significant_raw_05'] = row['p_raw'] < .05
    row['significant_holm_05'] = row['p_holm_matched'] < .05 if name != 'all_recordings' else np.nan
    row['significant_05'] = (row['p_raw'] if name == 'all_recordings' else row['p_holm_matched']) < .05
    save_table(pd.DataFrame([row]), folder / 'population_correlation_test.csv', index=False)
    p_used = row['p_raw'] if name == 'all_recordings' else row['p_holm_matched']
    note = (f'{name}\nComparison: SST minus Pyr on the Fisher-z scale.\n'
        f'Effect = {row["effect_sst_minus_pyr_fisher_z"]:.6g}; unadjusted 95% CI '
        f'[{row["CI95_low"]:.6g}, {row["CI95_high"]:.6g}].\n'
        f'Mouse-clustered t({row["df"]}) = {row["t_statistic"]:.6g}; raw p = {row["p_raw"]:.6g}.\n')
    if name != 'all_recordings':
        note += f'Holm-adjusted p across {len(matched_names)} matched comparisons = {p_used:.6g}.\n'
    note += f'Unadjusted significance at 0.05: {row["significant_raw_05"]}.\n'
    if name != 'all_recordings':
        note += f'Holm-adjusted significance at 0.05: {row["significant_holm_05"]}.\n'
    note += 'No recordings were averaged. Few mouse clusters; matched inference conditions on the selected subset.\n'
    (folder / 'population_correlation_test.txt').write_text(note, encoding='utf-8')
population_comparison = pd.DataFrame(population_tests.values())
save_table(population_comparison, OUT_DIR / 'population_correlation_comparisons.csv', index=False)
display(population_comparison[['analysis', 'n_SST', 'n_Pyr', 'mean_r_SST', 'mean_r_Pyr',
    'effect_sst_minus_pyr_fisher_z', 'p_raw', 'p_holm_matched', 'significant_raw_05', 'significant_holm_05']])

# %% ---- SST_Pyr_direct_comparison cell 7 ----
FEATURES = {'mean_fr': 'Mean FR (Hz)', 'std_fr': 'FR STD (Hz)', 'cv_fr': 'CV FR', 'cv_isi': 'CV ISI'}

def add_distribution_panel(fig, data, feature, label, row, col):
    finite = data[feature].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    edges = np.histogram_bin_edges(finite, bins=25) if len(finite) else np.linspace(0, 1, 26)
    for kind in ['SST', 'Pyr']:
        values = data.loc[data.cell_type == kind, feature].replace([np.inf, -np.inf], np.nan).dropna()
        fig.add_trace(go.Histogram(x=values, xbins=dict(start=float(edges[0]), end=float(edges[-1]), size=float(edges[1]-edges[0])),
            histnorm='percent', name=kind, legendgroup=kind, showlegend=False, opacity=.5,
            marker=dict(color=COLORS[kind], line=dict(color=COLORS[kind], width=.35)),
            hovertemplate=kind + '<br>%{x:.3g}<br>%{y:.2f}%<extra></extra>'), row=row, col=col)
    fig.update_xaxes(title_text=label, row=row, col=col)
    fig.update_yaxes(title_text='% of intervals' if feature == 'isi_s' else '% of recordings', row=row, col=col)

def make_summary_figure(data, isi_data, title, subtitle):
    titles = ['1) Calcium–FR correlation', '2) Correlation distribution', '3) Correlation vs mean FR',
              '4) Correlation vs FR STD', '5) Correlation vs CV FR', '6) Correlation vs CV ISI',
              '7) Mean FR distribution', '8) FR STD distribution', '9) CV FR distribution',
              '10) CV ISI distribution', '11) Mean ISI distribution', '12) Raw ISI distribution']
    fig = make_subplots(rows=4, cols=3, horizontal_spacing=.08, vertical_spacing=.07, subplot_titles=titles)
    for kind in ['SST', 'Pyr']:
        d = data.loc[data.cell_type == kind]
        fig.add_trace(go.Violin(x=[kind]*len(d), y=d.correlation, name=kind, legendgroup=kind,
            line_color=COLORS[kind], fillcolor='rgba(31,119,180,.2)' if kind == 'SST' else 'rgba(214,39,40,.2)',
            points='all', pointpos=0, jitter=.3, spanmode='hard', box_visible=True, meanline_visible=True,
            marker=dict(size=2.2, color=COLORS[kind], line=dict(color='white', width=.25)), text=d.folder,
            hovertemplate='%{text}<br>r=%{y:.3f}<extra></extra>'), row=1, col=1)
    fig.update_xaxes(title_text='Cell type', row=1, col=1)
    fig.update_yaxes(title_text='Median-lag Pearson r', row=1, col=1)
    add_distribution_panel(fig, data, 'correlation', 'Median-lag Pearson r', 1, 2)
    fit_rows = []
    for feature, row, col in [('mean_fr', 1, 3), ('std_fr', 2, 1), ('cv_fr', 2, 2), ('cv_isi', 2, 3)]:
        for kind in ['SST', 'Pyr']:
            d = data.loc[data.cell_type == kind].replace([np.inf, -np.inf], np.nan).dropna(subset=[feature, 'correlation'])
            fig.add_trace(go.Scatter(x=d[feature], y=d.correlation, mode='markers', name=kind,
                legendgroup=kind, showlegend=False, marker=dict(color=COLORS[kind], size=3.0, opacity=.8),
                text=d.folder, hovertemplate='%{text}<br>' + FEATURES[feature] + '=%{x:.3f}<br>r=%{y:.3f}<extra></extra>'), row=row, col=col)
        annotations = []
        for kind, color in [('Combined', 'black'), ('SST', COLORS['SST']), ('Pyr', COLORS['Pyr'])]:
            d = data if kind == 'Combined' else data.loc[data.cell_type == kind]
            d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature, 'correlation'])
            if len(d) >= 2 and d[feature].nunique() > 1:
                fit = linregress(d[feature], d.correlation)
                x = np.linspace(d[feature].min(), d[feature].max(), 100)
                fig.add_trace(go.Scatter(x=x, y=fit.intercept+fit.slope*x, mode='lines', name=f'{kind} fit',
                    showlegend=feature == 'mean_fr', legendgroup=f'{kind}_fit', line=dict(color=color, width=.8),
                    hovertemplate=f'{kind} fit<br>r=%{{y:.3f}}<extra></extra>'), row=row, col=col)
                fit_rows.append(dict(feature=feature, group=kind, n=len(d), slope=fit.slope, intercept=fit.intercept, pearson_r=fit.rvalue, pearson_p=fit.pvalue, r_squared=fit.rvalue**2))
                annotations.append(f'<span style="color:{color}">{kind}: r={fit.rvalue:+.2f}, p={fit.pvalue:.3g}</span>')
        axis_index = (row-1)*3+col
        suffix = str(axis_index) if axis_index > 1 else ''
        fig.add_annotation(x=.02, y=.98, xref=f'x{suffix} domain', yref=f'y{suffix} domain',
            text='<br>'.join(annotations), showarrow=False, xanchor='left', yanchor='top',
            align='left', font=dict(size=5.5), bgcolor='rgba(255,255,255,.65)')
        fig.update_xaxes(title_text=FEATURES[feature], row=row, col=col)
        fig.update_yaxes(title_text='Median-lag Pearson r', row=row, col=col)
    for feature, label, row, col in [
        ('mean_fr', 'Mean FR (Hz)', 3, 1), ('std_fr', 'FR STD (Hz)', 3, 2), ('cv_fr', 'CV FR', 3, 3),
        ('cv_isi', 'CV ISI', 4, 1), ('mean_isi_s', 'Mean ISI per recording (s)', 4, 2)]:
        add_distribution_panel(fig, data, feature, label, row, col)
    add_distribution_panel(fig, isi_data, 'isi_s', 'Interspike interval (s)', 4, 3)
    fig.update_layout(template='plotly_white', width=1520, height=2000, barmode='overlay',
        title=dict(text=title+'<br><sup>'+subtitle+'</sup>', x=.02, y=.99, font=dict(size=24)),
        font=dict(family='Arial', size=15), margin=dict(t=190, b=80, l=100, r=70),
        legend=dict(orientation='h', x=0, y=1.055, xanchor='left', yanchor='bottom', font=dict(size=14)))
    for annotation in fig.layout.annotations[:12]:
        annotation.font.size = 17
    fig.update_xaxes(showgrid=True, gridcolor='rgba(0,0,0,.16)', zeroline=False,
                     title_font=dict(size=18), tickfont=dict(size=14))
    fig.update_yaxes(showgrid=True, gridcolor='rgba(0,0,0,.16)', zeroline=False,
                     title_font=dict(size=18), tickfont=dict(size=14))
    return fig, pd.DataFrame(fit_rows)

def save_summary_subplots_svg(data, isi_data, folder, title, subtitle):
    """Save each summary panel separately as 6 cm x 6 cm SVGs."""
    if not SAVE_SVG:
        return
    svg_px = 227  # 6 cm at 96 px/in
    out = folder / 'summary_subplots_svg'
    out.mkdir(parents=True, exist_ok=True)
    panel_specs = [
        ('subplot01_calcium_fr_correlation', '1) Calcium-FR correlation', None),
        ('subplot02_correlation_distribution', '2) Correlation distribution', ('dist', 'correlation', 'Median-lag Pearson r')),
        ('subplot03_correlation_vs_mean_fr', '3) Correlation vs mean FR', ('scatter', 'mean_fr')),
        ('subplot04_correlation_vs_std_fr', '4) Correlation vs FR STD', ('scatter', 'std_fr')),
        ('subplot05_correlation_vs_cv_fr', '5) Correlation vs CV FR', ('scatter', 'cv_fr')),
        ('subplot06_correlation_vs_cv_isi', '6) Correlation vs CV ISI', ('scatter', 'cv_isi')),
        ('subplot07_mean_fr_distribution', '7) Mean FR distribution', ('dist', 'mean_fr', 'Mean FR (Hz)')),
        ('subplot08_std_fr_distribution', '8) FR STD distribution', ('dist', 'std_fr', 'FR STD (Hz)')),
        ('subplot09_cv_fr_distribution', '9) CV FR distribution', ('dist', 'cv_fr', 'CV FR')),
        ('subplot10_cv_isi_distribution', '10) CV ISI distribution', ('dist', 'cv_isi', 'CV ISI')),
        ('subplot11_mean_isi_distribution', '11) Mean ISI distribution', ('dist', 'mean_isi_s', 'Mean ISI per recording (s)')),
        ('subplot12_raw_isi_distribution', '12) Raw ISI distribution', ('dist_isi', 'isi_s', 'Interspike interval (s)')),
    ]
    for stem, panel_title, spec in panel_specs:
        pf = go.Figure()
        if spec is None:
            for kind in ['SST', 'Pyr']:
                d = data.loc[data.cell_type == kind]
                pf.add_trace(go.Violin(x=[kind]*len(d), y=d.correlation, name=kind, legendgroup=kind, showlegend=False,
                    line_color=COLORS[kind], fillcolor='rgba(31,119,180,.2)' if kind == 'SST' else 'rgba(214,39,40,.2)',
                    points='all', pointpos=0, jitter=.3, spanmode='hard', box_visible=True, meanline_visible=True,
                    marker=dict(size=2.2, color=COLORS[kind], line=dict(color='white', width=.25)), text=d.folder,
                    hovertemplate='%{text}<br>r=%{y:.3f}<extra></extra>'))
            pf.update_xaxes(title_text='Cell type')
            pf.update_yaxes(title_text='Median-lag Pearson r')
        elif spec[0] == 'scatter':
            feature = spec[1]
            annotations = []
            for kind in ['SST', 'Pyr']:
                d = data.loc[data.cell_type == kind].replace([np.inf, -np.inf], np.nan).dropna(subset=[feature, 'correlation'])
                pf.add_trace(go.Scatter(x=d[feature], y=d.correlation, mode='markers', name=kind, showlegend=False,
                    marker=dict(color=COLORS[kind], size=3.0, opacity=.8), text=d.folder,
                    hovertemplate='%{text}<br>' + FEATURES[feature] + '=%{x:.3f}<br>r=%{y:.3f}<extra></extra>'))
            for kind, color in [('Combined', 'black'), ('SST', COLORS['SST']), ('Pyr', COLORS['Pyr'])]:
                d = data if kind == 'Combined' else data.loc[data.cell_type == kind]
                d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=[feature, 'correlation'])
                if len(d) >= 2 and d[feature].nunique() > 1:
                    fit = linregress(d[feature], d.correlation)
                    x = np.linspace(d[feature].min(), d[feature].max(), 100)
                    pf.add_trace(go.Scatter(x=x, y=fit.intercept+fit.slope*x, mode='lines', name=f'{kind} fit', showlegend=False, line=dict(color=color, width=.8)))
                    annotations.append(f'<span style="color:{color}">{kind}: r={fit.rvalue:+.2f}, p={fit.pvalue:.3g}</span>')
            if annotations:
                pf.add_annotation(x=.02, y=.98, xref='paper', yref='paper', text='<br>'.join(annotations), showarrow=False,
                    xanchor='left', yanchor='top', align='left', font=dict(size=5.5), bgcolor='rgba(255,255,255,.65)')
            pf.update_xaxes(title_text=FEATURES[feature])
            pf.update_yaxes(title_text='Median-lag Pearson r')
        else:
            _, feature, label = spec
            panel_data = isi_data if spec[0] == 'dist_isi' else data
            finite = panel_data[feature].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            edges = np.histogram_bin_edges(finite, bins=25) if len(finite) else np.linspace(0, 1, 26)
            size = float(edges[1]-edges[0]) if len(edges) > 1 else 1.0
            for kind in ['SST', 'Pyr']:
                values = panel_data.loc[panel_data.cell_type == kind, feature].replace([np.inf, -np.inf], np.nan).dropna()
                pf.add_trace(go.Histogram(x=values, xbins=dict(start=float(edges[0]), end=float(edges[-1]), size=size),
                    histnorm='percent', name=kind, showlegend=False, opacity=.5, marker=dict(color=COLORS[kind], line=dict(color=COLORS[kind], width=.35))))
            pf.update_layout(barmode='overlay')
            pf.update_xaxes(title_text=label)
            pf.update_yaxes(title_text='% of intervals' if feature == 'isi_s' else '% of recordings')
        pf.update_layout(template='plotly_white', width=svg_px, height=svg_px, title=None,
            font=dict(family='Arial', size=6.5), margin=dict(t=4, b=30, l=34, r=5),
            showlegend=False)
        pf.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor='black', linewidth=0.6,
            ticks='outside', tickwidth=0.6, tickcolor='black', title_font=dict(size=7), tickfont=dict(size=6))
        pf.update_yaxes(showgrid=False, zeroline=False, showline=True, linecolor='black', linewidth=0.6,
            ticks='outside', tickwidth=0.6, tickcolor='black', title_font=dict(size=7), tickfont=dict(size=6))
        if stem in {
            'subplot01_calcium_fr_correlation',
            'subplot02_correlation_distribution',
            'subplot03_correlation_vs_mean_fr',
            'subplot04_correlation_vs_std_fr',
            'subplot05_correlation_vs_cv_fr',
            'subplot06_correlation_vs_cv_isi',
        }:
            pf.update_yaxes(dtick=0.2, range=[-0.45, 0.9])
        if stem in {'subplot03_correlation_vs_mean_fr', 'subplot07_mean_fr_distribution'}:
            pf.update_xaxes(dtick=5)
        if stem in {'subplot04_correlation_vs_std_fr', 'subplot08_std_fr_distribution'}:
            pf.update_xaxes(dtick=5)
        pf.write_image(out / f'{stem}.svg')

def save_summary(data, isi_data, folder, title, subtitle):
    fig, fits = make_summary_figure(data, isi_data, title, subtitle)
    comparison = population_tests[folder.name]
    raw_p = comparison['p_raw']
    p_text = f'Unadjusted p={raw_p:.3g} ({significance_label(raw_p)})'
    if folder.name != 'all_recordings':
        adjusted_p = comparison['p_holm_matched']
        p_text += f'<br>Holm p={adjusted_p:.3g} ({significance_label(adjusted_p)})'
    fig.layout.annotations[0].text += f'<br><sup>{p_text}</sup>'
    fig.layout.annotations[0].yshift = 22
    # Self-contained HTML remains interactive without an internet connection.
    fig.write_html(folder / 'summary.html', include_plotlyjs=True)
    if SAVE_SVG:
        fig.write_image(folder / 'summary.svg')
        save_summary_subplots_svg(data, isi_data, folder, title, subtitle)
    save_table(fits, folder / 'descriptive_linear_fits.csv', index=False)
    fig.show()
    print('Saved summary:', folder / 'summary.html')
    return fig

isi_with_ids = all_isi.merge(recordings[['cell_type', 'folder', 'cell_id']],
    on=['cell_type', 'folder'], validate='many_to_one')
summary_figures = {}
counts = all_cells.cell_type.value_counts()
summary_figures['all_recordings'] = save_summary(all_cells, isi_with_ids, ALL_DIR,
    'SST vs pyramidal | All recordings', f'SST n={counts.get("SST", 0)}; Pyr n={counts.get("Pyr", 0)} | '
    f'Median lag | Ca σ={SIGMA_BASIC_TARGET_cal:.2f} s; FR σ={SIGMA_BASIC_TARGET_fr:.2f} s')
for name, result in matching_results.items():
    matched = result['data']
    selected_isi = isi_with_ids.loc[isi_with_ids.cell_id.isin(matched.cell_id)]
    save_table(selected_isi, result['folder'] / 'matched_raw_isi.csv', index=False)
    config = result['config']
    counts = matched.cell_type.value_counts()
    distances = result['diagnostics'].loc[result['diagnostics'].feature == config['matching_feature']]
    distances = distances.set_index('stage').wasserstein
    subtitle = (f'SST n={counts.get("SST", 0)}; Pyr n={counts.get("Pyr", 0)} | '
        f'Wasserstein distance: {distances["before"]:.2f} → {distances["after"]:.2f} {config["matching_unit"]} | '
        f'Ca σ={SIGMA_BASIC_TARGET_cal:.2f} s; FR σ={SIGMA_BASIC_TARGET_fr:.2f} s')
    title = f'{config["source_type"]} subset → {config["reference_type"]} | Match {FEATURES[config["matching_feature"]]}'
    summary_figures[name] = save_summary(matched, selected_isi, result['folder'], title, subtitle)

(OUT_DIR / 'analysis_config.json').write_text(json.dumps(dict(
    sigma_cal=SIGMA_BASIC_TARGET_cal, sigma_fr=SIGMA_BASIC_TARGET_fr, max_lag_s=MAX_LAG_S,
    n_pyr_requested=N_PYR_MATCH, n_sst_requested=N_SST_MATCH,
    pyr_spike_source='v9', sst_voltage_sr_hz=SST_VOL_SR_HZ,
    analysis_unit='recording_folder_including_date', repeated_recordings_averaged=False,
    pyr_db=str(PYR_DB), sst_db=str(SST_DB),
    inference='Gaussian GLM on Fisher z, mouse-clustered SE',
    figure_format='one Plotly summary per paradigm; HTML and optional SVG',
    colors=COLORS, population_comparison='Fisher z ~ cell type; mouse-clustered t; Holm across 6 matched analyses',
    matching_paradigms=[entry[0] for entry in MATCHING_PARADIGMS]
), indent=2), encoding='utf-8')
print('All outputs saved in separate analysis folders under:', OUT_DIR)

# %% ---- SST_Pyr_direct_comparison cell 8 ----
from scipy.stats import norm

EXPLAIN_DIR = OUT_DIR / 'model_explanation'
EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
MODEL_ORDER = ['Intercept', 'is_sst', 'std_fr_z', 'is_sst:std_fr_z']
analysis_labels = {'all_recordings':'All recordings'}
analysis_labels.update({name: source + ' \u2192 ' + reference + ': ' + FEATURES[feature].replace(' (Hz)', '')
    for name, source, reference, feature, requested in MATCHING_PARADIGMS})

def model_contrast(fit, weights):
    weights = np.atleast_2d(np.asarray(weights, float))
    beta = fit.params.loc[MODEL_ORDER].to_numpy()
    covariance = fit.cov_params().loc[MODEL_ORDER, MODEL_ORDER].to_numpy()
    estimate = weights @ beta
    se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', weights, covariance, weights), 0))
    p = 2*norm.sf(np.abs(estimate / se))
    return estimate, estimate-1.95996398454*se, estimate+1.95996398454*se, p

def band(fig, x, mean, low, high, color, fill, row, col, name, showlegend=False):
    fig.add_trace(go.Scatter(x=x,y=low,mode='lines',line=dict(width=0),showlegend=False,hoverinfo='skip'),row=row,col=col)
    fig.add_trace(go.Scatter(x=x,y=high,mode='lines',line=dict(width=0),fill='tonexty',fillcolor=fill,
        showlegend=False,hoverinfo='skip'),row=row,col=col)
    fig.add_trace(go.Scatter(x=x,y=mean,mode='lines',line=dict(color=color,width=3),name=name,
        showlegend=showlegend,hovertemplate='%{x:.2f}<br>%{y:.3f}<extra>'+name+'</extra>'),row=row,col=col)

def explanation_style(fig, title, height):
    fig.update_layout(template='plotly_white',width=1320,height=height,font=dict(family='Arial',size=14),
        title=dict(text=title,x=.03,font=dict(size=22)),margin=dict(l=155,r=80,t=120,b=90),
        legend=dict(orientation='h',x=0,y=1.065))
    fig.update_xaxes(showgrid=True,gridcolor='rgba(0,0,0,.12)',zeroline=False)
    fig.update_yaxes(showgrid=True,gridcolor='rgba(0,0,0,.12)',zeroline=False)
    return fig

center = float(all_cells.std_fr.mean())
scale = float(all_cells.std_fr.std(ddof=0))
fig_model = make_subplots(rows=2,cols=2,horizontal_spacing=.20,vertical_spacing=.22,
    subplot_titles=['1) How correlation changes with FR STD',
                    '2) Slopes and their difference: 95% CI',
                    '3) SST − Pyr at the same FR STD',
                    '4) Does the slope difference survive matching?'])
prediction_rows=[]
for kind, indicator in [('Pyr',0),('SST',1)]:
    group=all_cells.loc[all_cells.cell_type==kind]
    x=np.linspace(group.std_fr.min(),group.std_fr.max(),150)
    z=(x-center)/scale
    design=np.column_stack([np.ones(len(x)),np.full(len(x),indicator),z,indicator*z])
    pred,low,high,_=model_contrast(glm_all,design)
    fill='rgba(31,119,180,.18)' if kind=='SST' else 'rgba(214,39,40,.18)'
    fig_model.add_trace(go.Scatter(x=group.std_fr,y=group.correlation,mode='markers',text=group.folder,
        marker=dict(color=COLORS[kind],size=5,opacity=.45),showlegend=False,
        hovertemplate='%{text}<br>FR STD=%{x:.2f}<br>calcium–FR r=%{y:.3f}<extra></extra>'),row=1,col=1)
    band(fig_model,x,np.tanh(pred),np.tanh(low),np.tanh(high),COLORS[kind],fill,1,1,kind,True)
    prediction_rows.extend(dict(cell_type=kind,std_fr_hz=a,predicted_r=b,CI95_low_r=c,CI95_high_r=d)
        for a,b,c,d in zip(x,np.tanh(pred),np.tanh(low),np.tanh(high)))
fig_model.update_xaxes(title_text='FR STD (Hz)',row=1,col=1)
fig_model.update_yaxes(title_text='Calcium–FR Pearson r',row=1,col=1)

slope_rows=[]
for label,weights,color in [('Pyr slope',[0,0,1,0],COLORS['Pyr']),('SST slope',[0,0,1,1],COLORS['SST']),
                            ('SST − Pyr slope',[0,0,0,1],'black')]:
    effect,low,high,pvalue=model_contrast(glm_all,weights)
    a,b,c,pv=map(float,[effect[0],low[0],high[0],pvalue[0]])
    slope_rows.append(dict(contrast=label,effect=a,CI95_low=b,CI95_high=c,p=pv))
    fig_model.add_trace(go.Scatter(x=[a],y=[label],mode='markers',marker=dict(color=color,size=10),showlegend=False,
        error_x=dict(type='data',symmetric=False,array=[c-a],arrayminus=[a-b],color=color),
        hovertemplate=f'{label}<br>effect={a:.3f}<br>95% CI=[{b:.3f}, {c:.3f}]<br>p={pv:.3g}<extra></extra>'),row=1,col=2)
fig_model.add_vline(x=0,line_dash='dash',line_color='gray',row=1,col=2)
fig_model.update_xaxes(title_text=f'Fisher-z change per {scale:.2f} Hz of FR STD',row=1,col=2)

low_x=max(all_cells.loc[all_cells.cell_type==k,'std_fr'].min() for k in ['SST','Pyr'])
high_x=min(all_cells.loc[all_cells.cell_type==k,'std_fr'].max() for k in ['SST','Pyr'])
x=np.linspace(low_x,high_x,150);z=(x-center)/scale
effect,low,high,_=model_contrast(glm_all,np.column_stack([np.zeros(len(x)),np.ones(len(x)),np.zeros(len(x)),z]))
band(fig_model,x,effect,low,high,'black','rgba(0,0,0,.12)',2,1,'SST − Pyr')
fig_model.add_hline(y=0,line_dash='dash',line_color='gray',row=2,col=1)
fig_model.add_vline(x=center,line_dash='dot',line_color='gray',row=2,col=1)
fig_model.update_xaxes(title_text='FR STD (Hz); shared observed range',row=2,col=1)
fig_model.update_yaxes(title_text='SST − Pyr correlation (Fisher z)',row=2,col=1)
save_table(pd.DataFrame(dict(std_fr_hz=x,effect_sst_minus_pyr_fisher_z=effect,CI95_low=low,CI95_high=high)),
    EXPLAIN_DIR/'conditional_population_difference.csv')

interaction_rows=[]
models={'all_recordings':glm_all,**{name:result['fit'] for name,result in matching_results.items()}}
for name,fit in models.items():
    data=all_cells if name=='all_recordings' else matching_results[name]['data']
    # Express every model in the SAME Hz units; its standardized predictor scale differs.
    model_scale=float(data.std_fr.std(ddof=0))
    effect,low,high,pvalue=model_contrast(fit,[0,0,0,1/model_scale])
    a,b,c,pv=map(float,[effect[0],low[0],high[0],pvalue[0]])
    label=analysis_labels[name]
    interaction_rows.append(dict(analysis=name,slope_difference_fisher_z_per_hz=a,CI95_low=b,CI95_high=c,p_raw=pv))
    fig_model.add_trace(go.Scatter(x=[a],y=[label],mode='markers',marker=dict(color='black',size=9),showlegend=False,
        error_x=dict(type='data',symmetric=False,array=[c-a],arrayminus=[a-b]),
        hovertemplate=f'{label}<br>Slope difference/Hz={a:.3f}<br>p={pv:.3g}<extra></extra>'),row=2,col=2)
fig_model.add_vline(x=0,line_dash='dash',line_color='gray',row=2,col=2)
fig_model.update_xaxes(title_text='SST − Pyr slope (Fisher z per Hz)',row=2,col=2)
explanation_style(fig_model, f"FR-STD interaction model | {sum(all_cells.cell_type == 'SST')} SST and {sum(all_cells.cell_type == 'Pyr')} Pyr recordings; {all_cells.mouse.nunique()} mice", 1150)
fig_model.write_html(EXPLAIN_DIR/'interaction_model_explained.html',include_plotlyjs=True)
if SAVE_SVG:fig_model.write_image(EXPLAIN_DIR/'interaction_model_explained.svg')
save_table(pd.DataFrame(prediction_rows),EXPLAIN_DIR/'model_predicted_correlations.csv')
save_table(pd.DataFrame(slope_rows),EXPLAIN_DIR/'population_slopes.csv')
save_table(pd.DataFrame(interaction_rows),EXPLAIN_DIR/'interaction_across_matching.csv')
fig_model.show()

fig_population=make_subplots(rows=1,cols=2,horizontal_spacing=.27,
    subplot_titles=['1) Observed mean calcium–FR correlation','2) Population difference with 95% CI'])
for _,row in population_comparison.iterrows():
    name=row['analysis'];label=analysis_labels[name]
    for kind in ['SST','Pyr']:
        fig_population.add_trace(go.Scatter(x=[row[f'mean_r_{kind}']],y=[label],mode='markers',
            marker=dict(color=COLORS[kind],size=11),name=kind,showlegend=name=='all_recordings',
            hovertemplate=f'{label}<br>{kind} observed mean r=%{{x:.3f}}<extra></extra>'),row=1,col=1)
    p_text=f'Unadjusted p={row.p_raw:.3g} ({significance_label(row.p_raw)})'
    if name!='all_recordings':
        p_text+=f'<br>Holm p={row.p_holm_matched:.3g} ({significance_label(row.p_holm_matched)})'
    a,b,c=row.effect_sst_minus_pyr_fisher_z,row.CI95_low,row.CI95_high
    fig_population.add_trace(go.Scatter(x=[a],y=[label],mode='markers',marker=dict(color='black',size=10),showlegend=False,
        error_x=dict(type='data',symmetric=False,array=[c-a],arrayminus=[a-b]),
        hovertemplate=f'{label}<br>SST − Pyr={a:.3f}<br>95% CI=[{b:.3f}, {c:.3f}]<br>{p_text}<extra></extra>'),row=1,col=2)
    fig_population.add_annotation(x=.99,y=label,xref='x2 domain',yref='y2',text=p_text,showarrow=False,
        xanchor='right',yshift=20,font=dict(size=11),bgcolor='rgba(255,255,255,.85)')
fig_population.add_vline(x=0,line_dash='dash',line_color='gray',row=1,col=2)
fig_population.update_xaxes(title_text='Observed mean Pearson r (descriptive)',row=1,col=1)
fig_population.update_xaxes(title_text='SST − Pyr correlation (Fisher z)',row=1,col=2)
explanation_style(fig_population,'Which population has higher calcium–FR correlation?<br><sup>Mouse-clustered tests; unadjusted and Holm-adjusted p-values; confidence intervals unadjusted</sup>',820)
fig_population.update_layout(legend=dict(x=1,y=1.12,xanchor='right',yanchor='bottom'))
fig_population.write_html(EXPLAIN_DIR/'population_difference_explained.html',include_plotlyjs=True)
if SAVE_SVG:fig_population.write_image(EXPLAIN_DIR/'population_difference_explained.svg')
fig_population.show()

beta=glm_all.params
at_average_pyr=np.tanh(beta['Intercept'])
at_average_sst=np.tanh(beta['Intercept']+beta['is_sst'])
text=(f'The model tests whether FR STD relates differently to calcium–FR correlation in SST and Pyr.\n\n'
    f'All-recording model: {len(all_cells)} recordings from {all_cells.mouse.nunique()} mice; recordings are not averaged.\n'
    f'FR STD is centered at {center:.3f} Hz; one standardized unit is {scale:.3f} Hz.\n'
    f'At FR STD={center:.3f} Hz, model-predicted correlation is {at_average_pyr:.3f} for Pyr '
    f'and {at_average_sst:.3f} for SST. These are back-transformed predictions, not arithmetic mean r.\n\n')
for row in slope_rows:
    text+=f'{row["contrast"]}: {row["effect"]:+.3f} Fisher z per {scale:.3f} Hz; 95% CI [{row["CI95_low"]:+.3f}, {row["CI95_high"]:+.3f}]; p={row["p"]:.4g}.\n'
text+='\nA significant interaction means different slopes; it does not require both individual slopes to be significant.\n'
text+='The population-comparison test asks a different question: the average correlation difference without an FR covariate.\n'
text+='Matching direction changes which recordings are selected. A nonsignificant matched difference is not proof of equivalence.\n'
text+='Confidence bands describe uncertainty in the fitted mean and are pointwise. Clustered inference is approximate with few mice.\n'
(EXPLAIN_DIR/'model_results_explained.txt').write_text(text,encoding='utf-8')
print(text)
print('Saved explanatory figures and tables to:',EXPLAIN_DIR)

# %% ---- SST_Pyr_direct_comparison cell 9 ----
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

MULTI_DIR=OUT_DIR/'multifeature_models'
MULTI_DIR.mkdir(parents=True,exist_ok=True)
FR_LABELS={'mean_fr':'Mean FR','std_fr':'FR STD','cv_fr':'CV FR','cv_isi':'CV ISI'}
MULTI_SPECS={
    'baseline_std':('STD only',['std_fr']),
    'primary_mean_std':('Mean + STD',['mean_fr','std_fr']),
    'sensitivity_cv_isi':('Mean + STD + CV ISI',['mean_fr','std_fr','cv_isi']),
    'alternative_mean_cv':('Mean + CV FR',['mean_fr','cv_fr']),
}
required=['fisher_z','correlation','mouse','cell_id','cell_type',*FR_LABELS]
multi_data=all_cells.replace([np.inf,-np.inf],np.nan).dropna(subset=required).copy()
multi_data['is_sst']=(multi_data.cell_type=='SST').astype(int)
save_table(multi_data,MULTI_DIR/'common_recording_input.csv')
save_table(all_cells.loc[~all_cells.cell_id.isin(multi_data.cell_id)],MULTI_DIR/'excluded_recordings.csv')
assert multi_data.cell_id.is_unique and multi_data.n_recordings.eq(1).all()
print(f'Common input: {len(multi_data)} recordings, {multi_data.mouse.nunique()} mice; excluded {len(all_cells)-len(multi_data)}.')

def standardized_data(train,test,features):
    a=train.copy();b=test.copy();scales=[]
    for feature in features:
        center=float(train[feature].mean());scale=float(train[feature].std(ddof=0))
        if not np.isfinite(scale) or scale<=0:raise ValueError(f'No variation in {feature}.')
        a[feature+'_z']=(train[feature]-center)/scale
        b[feature+'_z']=(test[feature]-center)/scale
        scales.append(dict(feature=feature,center=center,scale=scale))
    return a,b,pd.DataFrame(scales,columns=['feature','center','scale'])

def multi_formula(features):
    return 'fisher_z ~ is_sst * ('+' + '.join(f+'_z' for f in features)+')' if features else 'fisher_z ~ is_sst'

multi_models={};joint_rows=[];slope_rows=[];vif_rows=[]
for key,(label,features) in MULTI_SPECS.items():
    folder=MULTI_DIR/key;folder.mkdir(parents=True,exist_ok=True)
    d,_,scales=standardized_data(multi_data,multi_data,features)
    model=smf.glm(multi_formula(features),data=d,family=sm.families.Gaussian())
    if np.linalg.matrix_rank(model.exog)!=model.exog.shape[1]:raise ValueError(f'{key}: rank-deficient design.')
    fit=model.fit(cov_type='cluster',cov_kwds={'groups':d.mouse,'use_correction':True,'df_correction':True},use_t=True)
    df_cluster=d.mouse.nunique()-1
    if int(fit.df_resid_inference)!=df_cluster:raise AssertionError('Unexpected inference degrees of freedom.')
    ci=fit.conf_int()
    coefficients=pd.DataFrame(dict(term=fit.params.index,estimate=fit.params.values,SE=fit.bse.values,
        CI95_low=ci.iloc[:,0].values,CI95_high=ci.iloc[:,1].values,p_raw=fit.pvalues.values))
    save_table(coefficients,folder/'coefficients.csv');save_table(d,folder/'model_input.csv')
    save_table(scales,folder/'predictor_scaling.csv')
    (folder/'model_summary.txt').write_text(fit.summary().as_text(),encoding='utf-8')
    restrictions=np.zeros((len(features),len(fit.params)))
    for i,feature in enumerate(features):restrictions[i,fit.params.index.get_loc('is_sst:'+feature+'_z')]=1
    test=fit.wald_test(restrictions,use_f=True,scalar=True)
    joint_rows.append(dict(model=key,label=label,n_recordings=len(d),n_mice=d.mouse.nunique(),
        F=float(test.statistic),df_num=len(features),df_den=df_cluster,p_raw=float(test.pvalue),
        design_condition_number=float(np.linalg.cond(model.exog))))
    # VIF for the full model design, including interaction terms.
    for i,term in enumerate(model.exog_names):
        if term!='Intercept':vif_rows.append(dict(model=key,scope='full_design',population='combined',term=term,
            VIF=float(variance_inflation_factor(model.exog,i))))
    # Also diagnose feature collinearity within each population.
    for kind in ['SST','Pyr']:
        x=d.loc[d.cell_type==kind,[f+'_z' for f in features]].to_numpy()
        x=np.column_stack([np.ones(len(x)),x])
        for i,feature in enumerate(features):vif_rows.append(dict(model=key,scope='within_population_features',population=kind,
            term=feature,VIF=float(variance_inflation_factor(x,i+1))))
    for feature in features:
        for group in ['Pyr','SST','SST minus Pyr']:
            weights=np.zeros(len(fit.params))
            if group!='SST minus Pyr':weights[fit.params.index.get_loc(feature+'_z')]=1
            if group!='Pyr':weights[fit.params.index.get_loc('is_sst:'+feature+'_z')]=1
            effect=float(weights@fit.params.to_numpy());se=float(np.sqrt(max(weights@fit.cov_params().to_numpy()@weights,0)))
            q=student_t.ppf(.975,df_cluster)
            slope_rows.append(dict(model=key,label=label,feature=feature,group=group,estimate=effect,SE=se,
                CI95_low=effect-q*se,CI95_high=effect+q*se,p_raw=2*student_t.sf(abs(effect/se),df_cluster),df=df_cluster))
    multi_models[key]=dict(fit=fit,data=d,features=features,folder=folder)
joint_tests=pd.DataFrame(joint_rows)
joint_tests['p_holm_four_joint_tests']=multipletests(joint_tests.p_raw,method='holm')[1]
multi_slopes=pd.DataFrame(slope_rows);multi_vif=pd.DataFrame(vif_rows)
save_table(joint_tests,MULTI_DIR/'joint_interaction_tests.csv')
save_table(multi_slopes,MULTI_DIR/'conditional_slopes.csv')
save_table(multi_vif,MULTI_DIR/'collinearity_diagnostics.csv')
for key,result in multi_models.items():
    save_table(joint_tests.loc[joint_tests.model==key],result['folder']/'joint_interaction_test.csv')
    save_table(multi_slopes.loc[multi_slopes.model==key],result['folder']/'conditional_slopes.csv')
    save_table(multi_vif.loc[multi_vif.model==key],result['folder']/'collinearity_diagnostics.csv')
display(joint_tests[['label','F','df_num','df_den','p_raw','p_holm_four_joint_tests']])
display(multi_slopes.loc[multi_slopes.model=='primary_mean_std'])

validation_specs={'cell_type_only':('Cell type only',[]),**MULTI_SPECS}
prediction_rows=[];fold_scaling=[]
for key,(label,features) in validation_specs.items():
    for mouse in sorted(multi_data.mouse.unique()):
        train=multi_data.loc[multi_data.mouse!=mouse];test=multi_data.loc[multi_data.mouse==mouse]
        assert set(train.mouse).isdisjoint(set(test.mouse))
        train_z,test_z,scales=standardized_data(train,test,features)
        if train_z.is_sst.nunique()!=2:raise ValueError('Training fold lost one cell type.')
        model=smf.glm(multi_formula(features),data=train_z,family=sm.families.Gaussian())
        if np.linalg.matrix_rank(model.exog)!=model.exog.shape[1]:raise ValueError(f'{key}/{mouse}: rank deficient.')
        fit=model.fit();pred=np.asarray(fit.predict(test_z),float)
        for _,row in scales.iterrows():fold_scaling.append(dict(model=key,held_out_mouse=mouse,**row.to_dict()))
        for (_,row),prediction in zip(test.iterrows(),pred):
            prediction_rows.append(dict(model=key,label=label,held_out_mouse=mouse,cell_id=row.cell_id,cell_type=row.cell_type,
                observed_z=row.fisher_z,predicted_z=prediction,observed_r=row.correlation,predicted_r=float(np.tanh(prediction))))
cv_predictions=pd.DataFrame(prediction_rows)
cv_predictions['squared_error_z']=(cv_predictions.observed_z-cv_predictions.predicted_z)**2
cv_predictions['squared_error_r']=(cv_predictions.observed_r-cv_predictions.predicted_r)**2
fold_errors=cv_predictions.groupby(['model','label','held_out_mouse'],as_index=False).agg(
    n_test=('cell_id','size'),MSE_z=('squared_error_z','mean'),MSE_r=('squared_error_r','mean'))
fold_errors['RMSE_z']=np.sqrt(fold_errors.MSE_z)
cv_summary=fold_errors.groupby(['model','label'],as_index=False).agg(n_mice=('held_out_mouse','size'),
    mean_mouse_MSE_z=('MSE_z','mean'),mean_mouse_MSE_r=('MSE_r','mean'))
cv_summary['equal_mouse_RMSE_z']=np.sqrt(cv_summary.mean_mouse_MSE_z)
cv_summary['equal_mouse_RMSE_r']=np.sqrt(cv_summary.mean_mouse_MSE_r)
pooled=cv_predictions.groupby('model').squared_error_z.mean().pow(.5)
cv_summary['pooled_recording_RMSE_z']=cv_summary.model.map(pooled)
save_table(cv_predictions,MULTI_DIR/'leave_one_mouse_out_predictions.csv')
save_table(fold_errors,MULTI_DIR/'leave_one_mouse_out_fold_errors.csv')
save_table(cv_summary,MULTI_DIR/'leave_one_mouse_out_summary.csv')
save_table(pd.DataFrame(fold_scaling),MULTI_DIR/'leave_one_mouse_out_training_scaling.csv')
for key,result in multi_models.items():
    save_table(cv_predictions.loc[cv_predictions.model==key],result['folder']/'held_out_predictions.csv')
display(cv_summary[['label','equal_mouse_RMSE_z','equal_mouse_RMSE_r','pooled_recording_RMSE_z']])

# %% ---- SST_Pyr_direct_comparison cell 10 ----
def multi_style(fig,title,height=900):
    fig.update_layout(template='plotly_white',width=1380,height=height,font=dict(family='Arial',size=14),
        title=dict(text=title,x=.03,font=dict(size=22)),margin=dict(l=150,r=100,t=110,b=85),
        legend=dict(orientation='h',x=1,y=1.09,xanchor='right'))
    return fig

def save_multi_figure(fig,stem):
    fig.write_html(MULTI_DIR/(stem+'.html'),include_plotlyjs=True)
    if SAVE_SVG:fig.write_image(MULTI_DIR/(stem+'.svg'))
    fig.show()

correlation_figure=make_subplots(rows=2,cols=2,horizontal_spacing=.20,vertical_spacing=.20,
    subplot_titles=['SST: Pearson correlations','Pyr: Pearson correlations','SST: Spearman correlations','Pyr: Spearman correlations'])
correlation_rows=[]
for row,method in enumerate(['pearson','spearman'],1):
    for col,kind in enumerate(['SST','Pyr'],1):
        matrix=multi_data.loc[multi_data.cell_type==kind,list(FR_LABELS)].corr(method=method)
        for a in matrix.index:
            for b in matrix.columns:correlation_rows.append(dict(population=kind,method=method,feature_a=a,feature_b=b,correlation=matrix.loc[a,b]))
        correlation_figure.add_trace(go.Heatmap(z=matrix.values,x=list(FR_LABELS.values()),y=list(FR_LABELS.values()),
            zmin=-1,zmax=1,colorscale='RdBu',reversescale=True,text=matrix.values,texttemplate='%{text:.2f}',
            showscale=row==1 and col==2,colorbar=dict(title='r',len=.8),hovertemplate='%{y} vs %{x}<br>%{z:.3f}<extra></extra>'),row=row,col=col)
save_table(pd.DataFrame(correlation_rows),MULTI_DIR/'within_population_feature_correlations.csv')
multi_style(correlation_figure,'How much information do the FR features share?',880)
save_multi_figure(correlation_figure,'feature_correlations')

inference_figure=make_subplots(rows=1,cols=2,horizontal_spacing=.28,
    subplot_titles=['Primary model: slopes adjusted for the other feature','SST − Pyr feature effects across planned models'])
for _,r in multi_slopes.query("model=='primary_mean_std' and group!='SST minus Pyr'").iterrows():
    label=f'{FR_LABELS[r.feature]} | {r.group}'
    inference_figure.add_trace(go.Scatter(x=[r.estimate],y=[label],mode='markers',showlegend=False,
        marker=dict(color=COLORS[r.group],size=10),error_x=dict(type='data',symmetric=False,
        array=[r.CI95_high-r.estimate],arrayminus=[r.estimate-r.CI95_low],color=COLORS[r.group]),
        hovertemplate=f'{label}<br>Effect=%{{x:.3f}}<br>p={r.p_raw:.3g}<extra></extra>'),row=1,col=1)
feature_colors={'mean_fr':'#9467bd','std_fr':'black','cv_fr':'#2ca02c','cv_isi':'#ff7f0e'}
for _,r in multi_slopes.query("group=='SST minus Pyr'").iterrows():
    label=f'{r.label} | {FR_LABELS[r.feature]}'
    inference_figure.add_trace(go.Scatter(x=[r.estimate],y=[label],mode='markers',showlegend=False,
        marker=dict(color=feature_colors[r.feature],size=9),error_x=dict(type='data',symmetric=False,
        array=[r.CI95_high-r.estimate],arrayminus=[r.estimate-r.CI95_low],color=feature_colors[r.feature]),
        hovertemplate=f'{label}<br>SST − Pyr=%{{x:.3f}}<br>p={r.p_raw:.3g}<extra></extra>'),row=1,col=2)
for col in [1,2]:
    inference_figure.add_vline(x=0,line_color='gray',line_dash='dash',row=1,col=col)
    inference_figure.update_xaxes(title_text='Fisher-z effect per predictor SD; 95% CI',row=1,col=col)
multi_style(inference_figure,'Conditional feature effects | mouse-clustered t intervals',820)
save_multi_figure(inference_figure,'conditional_feature_effects')

prediction_figure=make_subplots(rows=1,cols=2,horizontal_spacing=.20,
    subplot_titles=['Prediction of unseen mice: lower error is better','Does adding mean FR help each held-out mouse?'])
ordered=cv_summary.set_index('model').loc[list(validation_specs)].reset_index()
prediction_figure.add_trace(go.Bar(x=ordered.equal_mouse_RMSE_z,y=ordered.label,orientation='h',
    marker_color=['#999999','black','#9467bd','#ff7f0e','#2ca02c'],showlegend=False,
    text=ordered.equal_mouse_RMSE_z.round(3),textposition='outside'),row=1,col=1)
fold_wide=fold_errors.pivot(index='held_out_mouse',columns='model',values='RMSE_z')
delta=fold_wide.primary_mean_std-fold_wide.baseline_std
mouse_types=multi_data.groupby('mouse').cell_type.first()
for kind in ['SST','Pyr']:
    mice=delta.index[delta.index.map(mouse_types)==kind]
    prediction_figure.add_trace(go.Scatter(x=delta.loc[mice],y=mice,mode='markers',name=kind,
        marker=dict(color=COLORS[kind],size=9),hovertemplate='%{y}<br>RMSE change=%{x:.3f}<extra></extra>'),row=1,col=2)
prediction_figure.add_vline(x=0,line_color='gray',line_dash='dash',row=1,col=2)
prediction_figure.update_xaxes(title_text='Equal-mouse RMSE (Fisher z)',range=[0,float(ordered.equal_mouse_RMSE_z.max())*1.2],row=1,col=1)
prediction_figure.update_xaxes(title_text='RMSE: mean + STD minus STD only<br>Negative = improvement',row=1,col=2)
multi_style(prediction_figure,'Leave-one-mouse-out validation | scaling fitted on training mice only',720)
save_multi_figure(prediction_figure,'held_out_mouse_prediction')

report=['Planned FR-feature models; same complete-case recordings; no averaging across dates.',
        f'{len(multi_data)} recordings; {multi_data.mouse.nunique()} mice.',
        'Primary expanded model: Fisher z ~ cell type * (mean FR + FR STD).',
        'Clustered t/F inference; coefficient intervals unadjusted; Holm across four joint interaction tests.',
        '\nJoint interaction tests:',joint_tests.to_string(index=False),
        '\nPrimary conditional slopes:',multi_slopes.query("model=='primary_mean_std'").to_string(index=False),
        '\nLeave-one-mouse-out error (lower is better):',cv_summary.to_string(index=False),
        '\nInterpret effects conditional on other included features; do not interpret as causal.',
        'A nonsignificant individual coefficient can reflect shared information, not absence of relevance.',
        f'Cross-validation includes {multi_data.mouse.nunique()} mice. Do not select a model solely by its smallest p-value.',
        'Separate sensitivity analyses use CV ISI or replace STD with CV FR; mean, STD and CV FR are never jointly included.']
(MULTI_DIR/'multifeature_results_explained.txt').write_text('\n'.join(report),encoding='utf-8')
(MULTI_DIR/'analysis_config.json').write_text(json.dumps(dict(models={k:v[1] for k,v in MULTI_SPECS.items()},
    analysis_unit='recording_folder_including_date',inference='Gaussian GLM; mouse-clustered t/F',
    validation='leave one mouse out; training-only standardization; equal-mouse primary RMSE',
    n_recordings=len(multi_data),n_mice=int(multi_data.mouse.nunique())),indent=2),encoding='utf-8')
print('Saved expanded models, validation, diagnostics and three summary figures to:',MULTI_DIR)

# %% ---- SST_Pyr_direct_comparison cell 11 ----
identity_summary = all_cells.groupby('cell_type').agg(n_recordings=('cell_id', 'size'), n_mice=('mouse', 'nunique'), n_cages=('cage', 'nunique'))
save_table(identity_summary.reset_index(), OUT_DIR / 'animal_counts.csv')
display(identity_summary)
locked_replacements = {old: new for old, new in SAVED_TABLE_PATHS.items() if old != new}
correction = dict(mouse_identity='cage + mouse tag', n_mice=int(all_cells.mouse.nunique()),
    recordings_not_averaged=True, mouse_id_overrides=MOUSE_ID_OVERRIDES,
    locked_csv_replacements=locked_replacements,
    note='Earlier cage-based uncertainty and held-out-mouse validation are superseded.')
(OUT_DIR / 'mouse_identity_correction.json').write_text(json.dumps(correction, indent=2), encoding='utf-8')
print('Mouse IDs corrected. Clustered models, comparison tests, figures and leave-one-mouse-out validation have been regenerated.')
if locked_replacements:
    print('Locked CSV replacements (also in current_table_paths.json):')
    display(pd.DataFrame([{'requested_path': old, 'current_path': new} for old, new in locked_replacements.items()]))

# %% ---- SST_Pyr_direct_comparison cell 12 ----
DENDRITES_EXPORT_DIR = PYR_DB.parent
DENDRITES_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
export_columns = {
    'cell_id': 'recording_id',
    'folder': 'path',
    'mean_fr': 'mean_fr_hz',
    'std_fr': 'fr_std_hz',
    'cv_fr': 'fr_cv',
    'cv_isi': 'isi_cv',
    'sigma_fr': 'fr_smoothing_sigma_s',
    'sigma_cal': 'calcium_smoothing_sigma_s',
    'median_lag_s': 'median_calcium_lag_s',
}
recording_feature_exports = {}
for population in ['SST', 'Pyr']:
    table = all_cells.loc[all_cells.cell_type == population, list(export_columns)].rename(columns=export_columns)
    table = table.sort_values('recording_id').reset_index(drop=True)
    if table.empty or table.recording_id.isna().any() or not table.recording_id.is_unique:
        raise ValueError(f'{population}: expected nonempty data with a unique ID for every recording.')
    destination = DENDRITES_EXPORT_DIR / f'{population}_recording_FR_features.csv'
    saved = save_table(table, destination, index=False)
    check = pd.read_csv(saved)
    pd.testing.assert_frame_equal(check, table, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    recording_feature_exports[population] = str(saved)
    print(f'{population}: saved and verified {len(table)} recordings -> {saved}')

# %% ---- SST_Pyr_direct_comparison cell 13 ----
import importlib
import sst_pyr_property_interactions as property_analysis
importlib.reload(property_analysis)

PRIMARY_PROPERTIES = {
    'mean_fr': {'primary_transform': 'raw', 'centering': 'mean', 'allow_log1p': True},
    'fr_sd': {'primary_transform': 'raw', 'centering': 'mean', 'allow_log1p': True},
    # CV is unitless; centering makes the SST main effect refer to typical CV.
    # Mean/median centering changes neither fitted values nor the interaction p-value.
    'fr_cv': {'primary_transform': 'raw', 'centering': 'median', 'allow_log1p': True},
    'cv_isi': {'primary_transform': 'raw', 'centering': 'median', 'allow_log1p': True},
}
PROPERTY_BOOTSTRAP_DRAWS = 9999
PROPERTY_BOOTSTRAP_SEED = 20260909
PROPERTY_BOOTSTRAP_PYTHON = (
    property_analysis.DEFAULT_BOOTSTRAP_PYTHON
    if property_analysis.DEFAULT_BOOTSTRAP_PYTHON.is_file() else None
)
PROPERTY_OUTPUT_DIR = OUT_DIR / 'property_interaction_diagnostics'
property_df = all_cells.rename(columns={
    'correlation': 'correlation_r', 'mouse': 'mouse_id', 'std_fr': 'fr_sd',
    'cv_fr': 'fr_cv', 'cell_id': 'recording_id', 'folder': 'path',
    'cv_isi': 'cv_isi',
}).copy()
property_analysis_results = property_analysis.run_property_analysis(
    property_df, PROPERTY_OUTPUT_DIR, properties=PRIMARY_PROPERTIES,
    bootstrap_draws=PROPERTY_BOOTSTRAP_DRAWS, seed=PROPERTY_BOOTSTRAP_SEED,
    bootstrap_python=PROPERTY_BOOTSTRAP_PYTHON, cv=True, overlap_threshold=0.5,
)
display(property_analysis_results['primary_results'][[
    'property', 'transform', 'centering', 'n_records', 'n_mice',
    'interaction_estimate', 'interaction_CI95_low', 'interaction_CI95_high',
    'interaction_p_raw', 'interaction_p_holm', 'wild_bootstrap_interaction_p',
    'bootstrap_status', 'warnings',
]])
print('Results and figures:', property_analysis_results['output_dir'])
