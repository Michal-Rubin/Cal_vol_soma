import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from spike_index_utils import load_final_spikes_resolved


VOL_SR = 500.0
SST_META_CSV = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\SST_Final.csv"
OUT_DIR = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\control\lenght_control"
PUBLICATION_WIDTH_MM = 60.0
PUBLICATION_HEIGHT_MM = 55.0
PX_PER_MM = 96.0 / 25.4


def _read_csv_1d(path, dtype=float):
    return pd.read_csv(path).to_numpy(dtype=dtype).ravel()


def _read_bool_mask(path):
    raw = pd.read_csv(path).to_numpy().ravel()
    if raw.dtype.kind in {"b"}:
        return raw.astype(bool)
    if raw.dtype.kind in {"i", "u", "f"}:
        return raw.astype(float) != 0
    out = []
    for value in raw:
        text = str(value).strip().lower()
        if text in {"true", "t", "1", "yes", "y"}:
            out.append(True)
        elif text in {"false", "f", "0", "no", "n", "", "nan", "none"}:
            out.append(False)
        else:
            out.append(bool(value))
    return np.asarray(out, dtype=bool)


def _fit_length(arr, n, fill_value):
    arr = np.asarray(arr).ravel()
    if arr.size == n:
        return arr
    out = np.full(n, fill_value, dtype=arr.dtype if arr.size else np.asarray(fill_value).dtype)
    keep = min(arr.size, n)
    if keep:
        out[:keep] = arr[:keep]
    return out


def _load_masked_trace(folder, trace_name, mask_name, *, mask_true_means_keep=True):
    trace_path = os.path.join(folder, trace_name)
    mask_path = os.path.join(folder, mask_name)
    trace = _read_csv_1d(trace_path, dtype=float).astype(float)
    raw_mask = np.ones(trace.size, dtype=bool)
    mask_exists = os.path.isfile(mask_path)
    if mask_exists:
        raw_mask = _fit_length(_read_bool_mask(mask_path), trace.size, False).astype(bool)
    keep_mask = raw_mask if mask_true_means_keep else ~raw_mask
    masked = trace.copy()
    masked[~keep_mask] = np.nan
    return masked, keep_mask, {
        f"{mask_name}_exists": bool(mask_exists),
        f"{mask_name}_true_count": int(np.sum(raw_mask)),
        f"{mask_name}_keep_count": int(np.sum(keep_mask)),
    }


def _derive_cell_id(folder):
    s = str(folder).replace("\\", "/").rstrip("/")
    m = re.search(r"([^/]+)/([^/]+)/([^/]+)/([^/]+)/([^/]+)$", s)
    if m:
        return "_".join(m.groups())
    parts = [p for p in s.split("/") if p]
    return "_".join(parts[-3:]) if len(parts) >= 3 else os.path.basename(s)


def _path_part(folder, offset_from_end, default=""):
    parts = [p for p in str(folder).replace("\\", "/").rstrip("/").split("/") if p]
    try:
        return parts[offset_from_end]
    except Exception:
        return default


def _safe_corr(x, y, min_points=5):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n < min_points:
        return np.nan
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < min_points:
        return np.nan
    x = x[ok]
    y = y[ok]
    if np.nanstd(x) <= 0 or np.nanstd(y) <= 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _paired_ttest(x, y, label, min_pairs=3):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    n = min(x.size, y.size)
    if n == 0:
        return {"comparison": label, "n_pairs": 0, "t_stat": np.nan, "p_value": np.nan, "mean_diff": np.nan, "reason": "empty"}
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < min_pairs:
        return {"comparison": label, "n_pairs": int(x.size), "t_stat": np.nan, "p_value": np.nan, "mean_diff": np.nan, "reason": "too_few_pairs"}
    diff = y - x
    if np.nanstd(diff) <= 0:
        return {
            "comparison": label,
            "n_pairs": int(x.size),
            "t_stat": np.nan,
            "p_value": np.nan,
            "mean_diff": float(np.nanmean(diff)),
            "reason": "zero_diff_variance",
        }
    try:
        from scipy import stats

        res = stats.ttest_rel(y, x, nan_policy="omit")
        t_stat = float(res.statistic)
        p_value = float(res.pvalue)
    except Exception:
        t_stat = np.nan
        p_value = np.nan
    return {
        "comparison": label,
        "n_pairs": int(x.size),
        "t_stat": t_stat,
        "p_value": p_value,
        "mean_diff": float(np.nanmean(diff)),
        "reason": "ok" if np.isfinite(p_value) else "test_failed",
    }


def _paired_corr_ttest_fisher_z(x, y, label, min_pairs=3):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    n = min(x.size, y.size)
    if n == 0:
        return {"comparison": label, "n_pairs": 0, "t_stat": np.nan, "p_value": np.nan, "mean_diff": np.nan, "mean_diff_raw_r": np.nan, "reason": "empty"}
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < min_pairs:
        return {"comparison": label, "n_pairs": int(x.size), "t_stat": np.nan, "p_value": np.nan, "mean_diff": np.nan, "mean_diff_raw_r": np.nan, "reason": "too_few_pairs"}
    zx = np.arctanh(np.clip(x, -0.999999, 0.999999))
    zy = np.arctanh(np.clip(y, -0.999999, 0.999999))
    diff = zy - zx
    if np.nanstd(diff) <= 0:
        return {
            "comparison": label,
            "n_pairs": int(x.size),
            "t_stat": np.nan,
            "p_value": np.nan,
            "mean_diff": float(np.nanmean(diff)),
            "mean_diff_raw_r": float(np.nanmean(y - x)),
            "reason": "zero_diff_variance",
        }
    try:
        from scipy import stats

        res = stats.ttest_rel(zy, zx, nan_policy="omit")
        t_stat = float(res.statistic)
        p_value = float(res.pvalue)
    except Exception:
        t_stat = np.nan
        p_value = np.nan
    return {
        "comparison": label,
        "n_pairs": int(x.size),
        "t_stat": t_stat,
        "p_value": p_value,
        "mean_diff": float(np.nanmean(diff)),
        "mean_diff_raw_r": float(np.nanmean(y - x)),
        "reason": "ok" if np.isfinite(p_value) else "test_failed",
    }


def _welch_ttest(x, y, label, min_n=3):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    row = {
        "comparison": label,
        "n_x": int(x.size),
        "n_y": int(y.size),
        "mean_x": float(np.nanmean(x)) if x.size else np.nan,
        "mean_y": float(np.nanmean(y)) if y.size else np.nan,
        "mean_diff_y_minus_x": float(np.nanmean(y) - np.nanmean(x)) if x.size and y.size else np.nan,
        "t_stat": np.nan,
        "p_value": np.nan,
        "reason": "ok",
    }
    if x.size < min_n or y.size < min_n:
        row["reason"] = "too_few_values"
        return row
    if np.nanstd(x) <= 0 and np.nanstd(y) <= 0:
        row["reason"] = "zero_variance"
        return row
    try:
        from scipy import stats

        res = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
        row["t_stat"] = float(res.statistic)
        row["p_value"] = float(res.pvalue)
    except Exception:
        row["reason"] = "test_failed"
    return row


def _linear_fit_stats(x, y, label, min_n=3):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    row = {
        "fit": label,
        "n": int(x.size),
        "slope": np.nan,
        "intercept": np.nan,
        "r_value": np.nan,
        "p_value": np.nan,
        "r_squared": np.nan,
        "reason": "ok",
    }
    if x.size < min_n:
        row["reason"] = "too_few_values"
        return row
    if np.nanstd(x) <= 0 or np.nanstd(y) <= 0:
        row["reason"] = "zero_variance"
        return row
    try:
        from scipy import stats

        res = stats.linregress(x, y)
        row.update(
            {
                "slope": float(res.slope),
                "intercept": float(res.intercept),
                "r_value": float(res.rvalue),
                "p_value": float(res.pvalue),
                "r_squared": float(res.rvalue**2),
            }
        )
    except Exception:
        row["reason"] = "test_failed"
    return row


def _holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(p))
    m = finite_idx.size
    if m == 0:
        return out
    order = finite_idx[np.argsort(p[finite_idx])]
    adjusted_sorted = []
    for rank, idx in enumerate(order):
        adjusted_sorted.append(min(1.0, (m - rank) * p[idx]))
    adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
    for idx, adj in zip(order, adjusted_sorted):
        out[idx] = adj
    return out


def _p_to_stars(p):
    if not np.isfinite(p):
        return "n.s."
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def _add_plotly_sig_annotation(fig, x0, x1, y, text, *, ypad=0.03):
    if not np.isfinite(y):
        return fig
    fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color="black", width=0.8))
    fig.add_shape(type="line", x0=x0, x1=x0, y0=y, y1=y - ypad, line=dict(color="black", width=0.8))
    fig.add_shape(type="line", x0=x1, x1=x1, y0=y, y1=y - ypad, line=dict(color="black", width=0.8))
    fig.add_annotation(x=x0, y=y, text=text, xanchor="center", yanchor="bottom", showarrow=False, font=dict(family="Arial", size=6, color="black"))
    return fig


def _add_subplot_sig_annotation(fig, x0, x1, y, text, *, row, col, ypad=0.03):
    if not np.isfinite(y):
        return fig
    fig.add_shape(type="line", x0=x0, x1=x1, y0=y, y1=y, line=dict(color="black", width=0.8), row=row, col=col)
    fig.add_shape(type="line", x0=x0, x1=x0, y0=y, y1=y - ypad, line=dict(color="black", width=0.8), row=row, col=col)
    fig.add_shape(type="line", x0=x1, x1=x1, y0=y, y1=y - ypad, line=dict(color="black", width=0.8), row=row, col=col)
    fig.add_annotation(x=x0, y=y, text=text, xanchor="center", yanchor="bottom", showarrow=False, font=dict(family="Arial", size=6, color="black"), row=row, col=col)
    return fig


def _add_category_mean_bar(fig, x_label, values, *, color="black", width=0.258, row=None, col=None):
    vals = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return fig
    y = float(np.nanmean(vals))
    trace = go.Scatter(
        x=[x_label],
        y=[y],
        mode="markers",
        marker=dict(symbol="line-ew", size=18, color=color, line=dict(color=color, width=1.6)),
        hovertemplate=f"mean={y:.4g}<extra></extra>",
        showlegend=False,
    )
    if row is None or col is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=col)
    return fig


def _gaussian_smooth(x, sigma_samples):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(sigma_samples) or sigma_samples <= 0:
        return x.copy()
    try:
        from scipy.ndimage import gaussian_filter1d

        return gaussian_filter1d(x, sigma=float(sigma_samples), mode="nearest")
    except Exception:
        radius = int(np.ceil(4 * float(sigma_samples)))
        if radius < 1:
            return x.copy()
        t = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-(t**2) / (2.0 * float(sigma_samples) ** 2))
        kernel /= np.sum(kernel)
        return np.convolve(x, kernel, mode="same")


def _fr_on_calcium_axis(spike_idx_v, n_ca, cal_sr, *, vol_sr=VOL_SR, smooth_sigma_s=0.0):
    spike_idx_v = np.asarray(spike_idx_v if spike_idx_v is not None else [], dtype=float).ravel()
    spike_idx_v = spike_idx_v[np.isfinite(spike_idx_v)].astype(np.int64)
    bin_w = 1.0 / float(cal_sr)
    edges = np.arange(n_ca + 1, dtype=float) * bin_w
    if spike_idx_v.size == 0:
        fr = np.zeros(n_ca, dtype=float)
    else:
        spike_t = spike_idx_v / float(vol_sr)
        counts, _ = np.histogram(spike_t, bins=edges)
        fr = counts.astype(float) / bin_w
    if smooth_sigma_s and smooth_sigma_s > 0:
        fr = _gaussian_smooth(fr, float(smooth_sigma_s) * float(cal_sr))
    return fr


def _nearest_voltage_keep_on_calcium_axis(vol_keep, n_ca, cal_sr, *, vol_sr=VOL_SR):
    t_ca = (np.arange(n_ca, dtype=float) + 0.5) / float(cal_sr)
    idx = np.rint(t_ca * float(vol_sr)).astype(np.int64)
    idx = np.clip(idx, 0, len(vol_keep) - 1)
    return np.asarray(vol_keep, dtype=bool)[idx]


def load_sst_cell(
    folder,
    cal_sr,
    *,
    mask_true_means_keep=True,
    fr_smooth_sigma_s=0.0,
):
    vol, vol_keep, vol_info = _load_masked_trace(
        folder,
        "volTraceDF.csv",
        "volMask.csv",
        mask_true_means_keep=mask_true_means_keep,
    )
    cal, cal_keep, cal_info = _load_masked_trace(
        folder,
        "calTraceDF.csv",
        "calMask.csv",
        mask_true_means_keep=mask_true_means_keep,
    )
    cal_sr = float(cal_sr) if np.isfinite(float(cal_sr)) and float(cal_sr) > 0 else 30.0

    spike_idx, _payload, spike_path, spike_info = load_final_spikes_resolved(folder)
    spike_idx = np.asarray(spike_idx if spike_idx is not None else [], dtype=np.int64)
    spike_idx = spike_idx[(spike_idx >= 0) & (spike_idx < vol.size)]
    spike_idx = spike_idx[np.isfinite(vol[spike_idx]) & vol_keep[spike_idx]]

    fr = _fr_on_calcium_axis(spike_idx, cal.size, cal_sr, smooth_sigma_s=fr_smooth_sigma_s)
    vol_keep_on_cal = _nearest_voltage_keep_on_calcium_axis(vol_keep, cal.size, cal_sr)
    combined_keep_ca = cal_keep & np.isfinite(cal) & vol_keep_on_cal
    fr = fr.astype(float)
    fr[~combined_keep_ca] = np.nan

    return {
        "voltage": vol,
        "calcium": cal,
        "fr_on_calcium": fr,
        "spike_idx": spike_idx,
        "vol_keep": vol_keep,
        "cal_keep": cal_keep,
        "combined_keep_ca": combined_keep_ca,
        "cal_sr": cal_sr,
        "spike_path": spike_path,
        "spike_info": spike_info,
        "load_info": {**vol_info, **cal_info},
    }


def _split_valid_halves(valid_mask):
    valid_idx = np.flatnonzero(np.asarray(valid_mask, dtype=bool))
    if valid_idx.size < 2:
        return valid_idx[:0], valid_idx[:0]
    midpoint = valid_idx.size // 2
    return valid_idx[:midpoint], valid_idx[midpoint:]


def _valid_time_window_indices(valid_mask, fs, start_s, stop_s):
    valid_mask = np.asarray(valid_mask, dtype=bool).ravel()
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0 or valid_mask.size == 0:
        return np.array([], dtype=np.int64)
    idx = np.arange(valid_mask.size, dtype=np.int64)
    t = idx / fs
    return idx[valid_mask & (t >= float(start_s)) & (t < float(stop_s))]


def _cell_summary_row(meta_row, *, mask_true_means_keep, fr_smooth_sigma_s):
    folder = str(meta_row["Link"])
    row = {
        "folder": folder,
        "cell_id": _derive_cell_id(folder),
        "mouse": meta_row.get("Mice", ""),
        "imaging_session": meta_row.get("Imaging_Seshion", ""),
        "imaging_date": meta_row.get("Imaging_Date", ""),
        "fov": _path_part(folder, -2),
        "cell": _path_part(folder, -1),
        "brainState": meta_row.get("brainState", ""),
        "subGroup": meta_row.get("subGroup", ""),
        "CALsr": meta_row.get("CALsr", np.nan),
        "error": "",
    }
    try:
        cell = load_sst_cell(
            folder,
            row["CALsr"],
            mask_true_means_keep=mask_true_means_keep,
            fr_smooth_sigma_s=fr_smooth_sigma_s,
        )
        cal_sr = float(cell["cal_sr"])
        vol = cell["voltage"]
        cal = cell["calcium"]
        fr = cell["fr_on_calcium"]
        combined = cell["combined_keep_ca"] & np.isfinite(fr) & np.isfinite(cal)
        first_idx, second_idx = _split_valid_halves(combined)
        first_minute_idx = _valid_time_window_indices(combined, cal_sr, 0.0, 60.0)
        second_minute_idx = _valid_time_window_indices(combined, cal_sr, 60.0, 120.0)

        row.update(
            {
                "n_voltage_samples": int(vol.size),
                "n_calcium_samples": int(cal.size),
                "n_spikes": int(cell["spike_idx"].size),
                "spike_source": str(cell["spike_path"]),
                "spike_coord_in": cell["spike_info"].get("coordinate_system_in", ""),
                "spike_mapped_from_compressed_mask": bool(cell["spike_info"].get("mapped_from_compressed_mask", False)),
                "voltage_recorded_s": float(np.sum(np.isfinite(vol)) / VOL_SR),
                "calcium_recorded_s": float(np.sum(np.isfinite(cal)) / cal_sr),
                "combined_recorded_s": float(np.sum(combined) / cal_sr),
                "first_half_recorded_s": float(first_idx.size / cal_sr),
                "second_half_recorded_s": float(second_idx.size / cal_sr),
                "first_minute_recorded_s": float(first_minute_idx.size / cal_sr),
                "second_minute_recorded_s": float(second_minute_idx.size / cal_sr),
                "corr_fr_cal_full_recording": _safe_corr(fr[combined], cal[combined]),
                "corr_fr_cal_first_half": _safe_corr(fr[first_idx], cal[first_idx]),
                "corr_fr_cal_second_half": _safe_corr(fr[second_idx], cal[second_idx]),
                "corr_fr_cal_first_minute": _safe_corr(fr[first_minute_idx], cal[first_minute_idx]),
                "corr_fr_cal_second_minute": _safe_corr(fr[second_minute_idx], cal[second_minute_idx]),
                "mean_fr_full_recording_hz": float(np.nanmean(fr[combined])) if np.any(combined) else np.nan,
                "mean_fr_first_half_hz": float(np.nanmean(fr[first_idx])) if first_idx.size else np.nan,
                "mean_fr_second_half_hz": float(np.nanmean(fr[second_idx])) if second_idx.size else np.nan,
                "std_fr_full_recording_hz": float(np.nanstd(fr[combined])) if np.any(combined) else np.nan,
                "std_fr_first_half_hz": float(np.nanstd(fr[first_idx])) if first_idx.size else np.nan,
                "std_fr_second_half_hz": float(np.nanstd(fr[second_idx])) if second_idx.size else np.nan,
            }
        )
        row["delta_corr_second_minus_first"] = row["corr_fr_cal_second_half"] - row["corr_fr_cal_first_half"]
        row["delta_corr_full_minus_first"] = row["corr_fr_cal_full_recording"] - row["corr_fr_cal_first_half"]
        row["delta_corr_full_minus_second"] = row["corr_fr_cal_full_recording"] - row["corr_fr_cal_second_half"]
        row["delta_mean_fr_second_minus_first_hz"] = row["mean_fr_second_half_hz"] - row["mean_fr_first_half_hz"]
        row["delta_mean_fr_full_minus_first_hz"] = row["mean_fr_full_recording_hz"] - row["mean_fr_first_half_hz"]
        row["delta_mean_fr_full_minus_second_hz"] = row["mean_fr_full_recording_hz"] - row["mean_fr_second_half_hz"]
        row["delta_std_fr_second_minus_first_hz"] = row["std_fr_second_half_hz"] - row["std_fr_first_half_hz"]
        row["delta_std_fr_full_minus_first_hz"] = row["std_fr_full_recording_hz"] - row["std_fr_first_half_hz"]
        row["delta_std_fr_full_minus_second_hz"] = row["std_fr_full_recording_hz"] - row["std_fr_second_half_hz"]
        row.update(cell["load_info"])
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def _apply_publication_layout(fig, *, width_mm=PUBLICATION_WIDTH_MM, height_mm=PUBLICATION_HEIGHT_MM, fixed_corr_y=True):
    width_px = int(round(float(width_mm) * PX_PER_MM))
    height_px = int(round(float(height_mm) * PX_PER_MM))
    fig.update_layout(
        width=width_px,
        height=height_px,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=34, r=8, t=14, b=30),
        font=dict(family="Arial", size=8, color="black"),
        title=dict(text=""),
        showlegend=False,
    )
    fig.update_xaxes(
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=False,
        ticks="outside",
        tickcolor="black",
        tickfont=dict(family="Arial", color="black", size=6),
        title_font=dict(family="Arial", color="black", size=8),
        showgrid=False,
        zeroline=False,
    )
    fig.update_yaxes(
        showline=True,
        linecolor="black",
        linewidth=1,
        mirror=False,
        ticks="outside",
        tickcolor="black",
        tickfont=dict(family="Arial", color="black", size=6),
        title_font=dict(family="Arial", color="black", size=8),
        showgrid=False,
        zeroline=False,
    )
    if fixed_corr_y:
        fig.update_yaxes(range=[-0.4, 1], dtick=0.1)
    if fig.layout.annotations:
        for annotation in fig.layout.annotations:
            current_font = annotation.font
            current_size = getattr(current_font, "size", None) if current_font is not None else None
            current_family = getattr(current_font, "family", None) if current_font is not None else None
            if current_family is None and (current_size is None or float(current_size) > 8):
                annotation.font = dict(family="Arial", size=8, color="black")
    return fig


def _write_plotly(fig, html_path, svg_path=None, *, fixed_corr_y=True, width_mm=PUBLICATION_WIDTH_MM, height_mm=PUBLICATION_HEIGHT_MM):
    _apply_publication_layout(fig, fixed_corr_y=fixed_corr_y, width_mm=width_mm, height_mm=height_mm)
    fig.write_html(html_path, include_plotlyjs="cdn")
    if svg_path is not None:
        try:
            fig.write_image(svg_path)
        except Exception as exc:
            print(f"SVG save skipped for {svg_path}: {exc}")


def _safe_to_csv(df, path, **kwargs):
    path = Path(path)
    try:
        df.to_csv(path, **kwargs)
        return str(path)
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_new{path.suffix}")
        df.to_csv(fallback, **kwargs)
        print(f"CSV was locked, saved fallback: {fallback}")
        return str(fallback)


def _connected_box_figure(df_all, df_two_min, y_first, y_second, title, y_title, stats_df=None):
    plot_df = df_two_min[np.isfinite(df_two_min[y_first]) & np.isfinite(df_two_min[y_second])].copy()
    long_full_df = df_two_min[np.isfinite(df_two_min["corr_fr_cal_full_recording"])].copy()
    short_df = df_all[(~df_all["is_two_min_like"]) & (df_all["error"].fillna("") == "") & np.isfinite(pd.to_numeric(df_all["corr_fr_cal_full_recording"], errors="coerce"))].copy()

    fig = go.Figure()
    for _, row in plot_df.iterrows():
        label = str(row["cell_id"])
        fig.add_trace(
            go.Scatter(
                x=["first half", "second half"],
                y=[row[y_first], row[y_second]],
                mode="lines+markers",
                line=dict(color="rgba(90,90,90,0.35)", width=1),
                marker=dict(size=3.2, color="rgba(30,90,160,0.75)"),
                text=[label, label],
                hovertemplate="%{text}<br>%{x}: %{y:.4f}<extra></extra>",
                showlegend=False,
            )
        )

    box_specs = [
        ("first half", plot_df[y_first], "#4C78A8"),
        ("second half", plot_df[y_second], "#F58518"),
        ("whole long rec", long_full_df["corr_fr_cal_full_recording"], "#54A24B"),
        ("all shorter rec", short_df["corr_fr_cal_full_recording"], "#B279A2"),
    ]
    for label, vals, color in box_specs:
        vals = pd.to_numeric(vals, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fig.add_trace(go.Box(x=[label] * len(vals), y=vals, name=label, boxpoints=False, marker_color=color, showlegend=False))
        if len(vals):
            fig.add_trace(
                go.Scatter(
                    x=[label] * len(vals),
                    y=vals,
                    mode="markers",
                    marker=dict(size=3, color=color, opacity=0.5, line=dict(color="rgba(0,0,0,0.3)", width=0.25)),
                    hovertemplate=f"{label}<br>r=%{{y:.4f}}<extra></extra>",
                    showlegend=False,
                )
            )

    fig.update_layout(
        template="plotly_white",
        title=(
            f"{title} | n first/second={len(plot_df)}"
            f" | n whole-long={len(long_full_df)} | n shorter={len(short_df)}"
        ),
        width=1050,
        height=650,
        showlegend=False,
        yaxis_title=y_title,
    )
    if stats_df is not None and len(plot_df):
        vals = pd.to_numeric(
            pd.concat(
                [
                    plot_df[y_first],
                    plot_df[y_second],
                    long_full_df["corr_fr_cal_full_recording"],
                    short_df["corr_fr_cal_full_recording"],
                ],
                ignore_index=True,
            ),
            errors="coerce",
        )
        vals = vals[np.isfinite(vals)]
        if len(vals):
            y_min = float(np.nanmin(vals))
            y_max = float(np.nanmax(vals))
            span = max(1e-6, y_max - y_min)
            ann_specs = [
                ("two_min_first_half_vs_second_half", "first half", "second half", y_max + 0.08 * span),
                ("whole_long_recording_vs_all_shorter_recordings", "whole long rec", "all shorter rec", y_max + 0.18 * span),
            ]
            for comp, x0, x1, y in ann_specs:
                rec = stats_df.loc[stats_df["comparison"] == comp]
                if len(rec):
                    rec = rec.iloc[0]
                    text = f"{rec['stars']} p={rec['p_value']:.3g}"
                    _add_plotly_sig_annotation(fig, x0, x1, y, text, ypad=0.03 * span)
    return fig


def _basic_corr_length_group_figure(df_all, df_two_min, stats_df=None):
    valid_df = df_all[(df_all["error"].fillna("") == "")].copy()
    valid_df["corr_fr_cal_full_recording"] = pd.to_numeric(valid_df["corr_fr_cal_full_recording"], errors="coerce")
    valid_df["corr_fr_cal_first_half"] = pd.to_numeric(valid_df["corr_fr_cal_first_half"], errors="coerce")

    two_min_ids = set(df_two_min["folder"].astype(str))
    non_two_df = valid_df[~valid_df["folder"].astype(str).isin(two_min_ids)].copy()
    long_df = valid_df[valid_df["folder"].astype(str).isin(two_min_ids)].copy()

    all_full = valid_df["corr_fr_cal_full_recording"]
    all_long_first_min = pd.concat(
        [
            non_two_df["corr_fr_cal_full_recording"],
            long_df["corr_fr_cal_first_half"],
        ],
        ignore_index=True,
    )

    box_specs = [
        ("not ~2 min\nfull rec", non_two_df["corr_fr_cal_full_recording"], "#4C78A8"),
        ("~2 min\nfull rec", long_df["corr_fr_cal_full_recording"], "#54A24B"),
        ("~2 min\nfirst min", long_df["corr_fr_cal_first_half"], "#F58518"),
        ("all cells\nfull rec", all_full, "#B279A2"),
        ("all cells\nlong cut first min", all_long_first_min, "#E45756"),
    ]

    fig = go.Figure()
    for label, vals, color in box_specs:
        vals = pd.to_numeric(vals, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fig.add_trace(
            go.Box(
                x=[label] * len(vals),
                y=vals,
                name=f"{label} (n={len(vals)})",
                boxpoints=False,
                marker_color=color,
                showlegend=False,
            )
        )
        if len(vals):
            fig.add_trace(
                go.Scatter(
                    x=[label] * len(vals),
                    y=vals,
                    mode="markers",
                    marker=dict(size=3.2, color=color, opacity=0.58, line=dict(color="rgba(0,0,0,0.35)", width=0.25)),
                    hovertemplate=f"{label}<br>r=%{{y:.4f}}<extra></extra>",
                    showlegend=False,
                )
            )

    n_non_two = int(np.isfinite(non_two_df["corr_fr_cal_full_recording"]).sum())
    n_long_full = int(np.isfinite(long_df["corr_fr_cal_full_recording"]).sum())
    n_long_first = int(np.isfinite(long_df["corr_fr_cal_first_half"]).sum())
    n_all_full = int(np.isfinite(all_full).sum())
    n_all_cut = int(np.isfinite(all_long_first_min).sum())

    fig.update_layout(
        template="plotly_white",
        title=(
            "SST basic FR-calcium correlation by length-control group"
            f" | n non-2min={n_non_two}, long-full={n_long_full}, long-first={n_long_first}, "
            f"all-full={n_all_full}, all-long-cut={n_all_cut}"
        ),
        xaxis_title="recording group",
        yaxis_title="Pearson r (FR vs calcium)",
        width=1250,
        height=650,
        showlegend=False,
    )
    if stats_df is not None:
        all_vals = pd.to_numeric(
            pd.concat(
                [
                    non_two_df["corr_fr_cal_full_recording"],
                    long_df["corr_fr_cal_full_recording"],
                    long_df["corr_fr_cal_first_half"],
                    all_full,
                    all_long_first_min,
                ],
                ignore_index=True,
            ),
            errors="coerce",
        )
        all_vals = all_vals[np.isfinite(all_vals)]
        if len(all_vals):
            y_min = float(np.nanmin(all_vals))
            y_max = float(np.nanmax(all_vals))
            span = max(1e-6, y_max - y_min)
            pairwise = stats_df.loc[
                stats_df.get("family", pd.Series(index=stats_df.index, dtype=object))
                == "basic_corr_length_groups_all_pairwise"
            ].copy()
            if len(pairwise):
                pairwise = pairwise.sort_values(["x_position_0", "x_position_1"]).reset_index(drop=True)
                for k, rec in pairwise.iterrows():
                    y = y_max + (0.08 + 0.07 * k) * span
                    text = f"{rec['stars']} p={rec['p_value']:.3g}"
                    _add_plotly_sig_annotation(fig, rec["group_x"], rec["group_y"], y, text, ypad=0.025 * span)
    return fig


def _corr_minute_full_connected_violin_figure(df_two_min, stats_df=None):
    plot_df = df_two_min.copy()
    for col in ["corr_fr_cal_first_minute", "corr_fr_cal_second_minute", "corr_fr_cal_full_recording"]:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    line_df = plot_df[
        np.isfinite(plot_df["corr_fr_cal_first_minute"])
        & np.isfinite(plot_df["corr_fr_cal_second_minute"])
        & np.isfinite(plot_df["corr_fr_cal_full_recording"])
    ].copy()
    specs = [
        ("first minute", "corr_fr_cal_first_minute", "#4C78A8"),
        ("second minute", "corr_fr_cal_second_minute", "#F58518"),
        ("full recording", "corr_fr_cal_full_recording", "#54A24B"),
    ]
    fig = go.Figure()
    for _, row in line_df.iterrows():
        label = str(row["cell_id"])
        fig.add_trace(
            go.Scatter(
                x=[spec[0] for spec in specs],
                y=[row[spec[1]] for spec in specs],
                mode="lines",
                line=dict(color="rgba(80,80,80,0.28)", width=1),
                text=[label] * len(specs),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for label, col, color in specs:
        vals = plot_df[col]
        vals = vals[np.isfinite(vals)]
        fig.add_trace(
            go.Violin(
                x=[label] * len(vals),
                y=vals,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor=color,
                opacity=0.38,
                line_color=color,
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[label] * len(vals),
                y=vals,
                mode="markers",
                marker=dict(size=3.2, color=color, opacity=0.72, line=dict(color="black", width=0.3)),
                hovertemplate=f"{label}<br>r=%{{y:.4f}}<extra></extra>",
                showlegend=False,
            )
        )
        _add_category_mean_bar(fig, label, vals, color="black")
    fig.update_layout(
        template="plotly_white",
        title=f"SST two-minute-like recordings: first minute, second minute, and full correlation | n={len(line_df)}",
        xaxis_title="recording interval",
        yaxis_title="Pearson r (FR vs calcium)",
        width=950,
        height=650,
        showlegend=False,
    )
    if stats_df is not None and len(stats_df):
        pairwise = stats_df.loc[
            stats_df.get("family", pd.Series(index=stats_df.index, dtype=object))
            == "two_min_minute_full_corr_connected_violin_pairwise"
        ].copy()
        vals = pd.to_numeric(
            pd.concat([plot_df[col] for _, col, _ in specs], ignore_index=True),
            errors="coerce",
        )
        vals = vals[np.isfinite(vals)]
        if len(pairwise) and len(vals):
            y_min = float(np.nanmin(vals))
            y_max = float(np.nanmax(vals))
            span = max(1e-6, y_max - y_min)
            pairwise = pairwise.sort_values(["x_position_0", "x_position_1"]).reset_index(drop=True)
            for k, rec in pairwise.iterrows():
                p_adj = rec.get("p_holm", np.nan)
                stars = rec.get("stars_holm", _p_to_stars(p_adj))
                text = f"{stars} Holm Fisher-z p={float(p_adj):.3g}"
                y = y_max + (0.08 + 0.08 * k) * span
                _add_plotly_sig_annotation(fig, rec["group_x"], rec["group_y"], y, text, ypad=0.025 * span)
    return fig


def _all_first_minute_vs_full_corr_violin_figure(df_all, stats_df=None):
    plot_df = df_all[(df_all["error"].fillna("") == "")].copy()
    for col in ["corr_fr_cal_first_minute", "corr_fr_cal_full_recording"]:
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    line_df = plot_df[
        np.isfinite(plot_df["corr_fr_cal_first_minute"])
        & np.isfinite(plot_df["corr_fr_cal_full_recording"])
    ].copy()
    specs = [
        ("first minute", "corr_fr_cal_first_minute", "#4C78A8"),
        ("full recording", "corr_fr_cal_full_recording", "#54A24B"),
    ]
    fig = go.Figure()
    for _, row in line_df.iterrows():
        label = str(row["cell_id"])
        fig.add_trace(
            go.Scatter(
                x=[spec[0] for spec in specs],
                y=[row[spec[1]] for spec in specs],
                mode="lines",
                line=dict(color="rgba(80,80,80,0.25)", width=1),
                text=[label] * len(specs),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for label, col, color in specs:
        vals = plot_df[col]
        vals = vals[np.isfinite(vals)]
        fig.add_trace(
            go.Violin(
                x=[label] * len(vals),
                y=vals,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor=color,
                opacity=0.38,
                line_color=color,
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[label] * len(vals),
                y=vals,
                mode="markers",
                marker=dict(size=3.2, color=color, opacity=0.72, line=dict(color="black", width=0.3)),
                hovertemplate=f"{label}<br>r=%{{y:.4f}}<extra></extra>",
                showlegend=False,
            )
        )
        _add_category_mean_bar(fig, label, vals, color="black")
    fig.update_layout(
        template="plotly_white",
        title=f"SST all recordings: first-minute vs full-recording FR-calcium correlation | n paired={len(line_df)}",
        xaxis_title="recording interval",
        yaxis_title="Pearson r (FR vs calcium)",
        width=850,
        height=650,
        showlegend=False,
    )
    if stats_df is not None and len(stats_df):
        rec = stats_df.loc[stats_df["comparison"] == "all_full_recording_vs_first_minute_exact"]
        vals = pd.to_numeric(
            pd.concat([plot_df[col] for _, col, _ in specs], ignore_index=True),
            errors="coerce",
        )
        vals = vals[np.isfinite(vals)]
        if len(rec) and len(vals):
            rec = rec.iloc[0]
            y_min = float(np.nanmin(vals))
            y_max = float(np.nanmax(vals))
            span = max(1e-6, y_max - y_min)
            text = f"{rec['stars']} paired p={rec['p_value']:.3g}"
            _add_plotly_sig_annotation(fig, "first minute", "full recording", y_max + 0.08 * span, text, ypad=0.03 * span)
    return fig


def _long_vs_short_full_corr_violin_figure(df_all, df_two_min, stats_df=None):
    valid_df = df_all[(df_all["error"].fillna("") == "")].copy()
    valid_df["corr_fr_cal_full_recording"] = pd.to_numeric(valid_df["corr_fr_cal_full_recording"], errors="coerce")
    two_min_ids = set(df_two_min["folder"].astype(str))
    long_df = valid_df[valid_df["folder"].astype(str).isin(two_min_ids)].copy()
    short_df = valid_df[~valid_df["folder"].astype(str).isin(two_min_ids)].copy()
    specs = [
        ("full long recordings", long_df["corr_fr_cal_full_recording"], "#54A24B"),
        ("full short recordings", short_df["corr_fr_cal_full_recording"], "#B279A2"),
    ]
    fig = go.Figure()
    for label, vals, color in specs:
        vals = pd.to_numeric(vals, errors="coerce")
        vals = vals[np.isfinite(vals)]
        fig.add_trace(
            go.Violin(
                x=[label] * len(vals),
                y=vals,
                name=label,
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor=color,
                opacity=0.38,
                line_color=color,
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[label] * len(vals),
                y=vals,
                mode="markers",
                marker=dict(size=3.2, color=color, opacity=0.72, line=dict(color="black", width=0.3)),
                hovertemplate=f"{label}<br>r=%{{y:.4f}}<extra></extra>",
                showlegend=False,
            )
        )
        _add_category_mean_bar(fig, label, vals, color="black")
    fig.update_layout(
        template="plotly_white",
        title=(
            "SST full-recording FR-calcium correlation: long vs short recordings"
            f" | n long={int(np.isfinite(long_df['corr_fr_cal_full_recording']).sum())}"
            f", n short={int(np.isfinite(short_df['corr_fr_cal_full_recording']).sum())}"
        ),
        xaxis_title="recording duration group",
        yaxis_title="Pearson r (FR vs calcium)",
        width=850,
        height=650,
        showlegend=False,
    )
    if stats_df is not None and len(stats_df):
        rec = stats_df.loc[stats_df["comparison"] == "whole_long_recording_vs_all_shorter_recordings"]
        vals = pd.to_numeric(
            pd.concat([pd.Series(vals) for _, vals, _ in specs], ignore_index=True),
            errors="coerce",
        )
        vals = vals[np.isfinite(vals)]
        if len(rec) and len(vals):
            rec = rec.iloc[0]
            y_min = float(np.nanmin(vals))
            y_max = float(np.nanmax(vals))
            span = max(1e-6, y_max - y_min)
            text = f"{rec['stars']} Welch p={rec['p_value']:.3g}"
            _add_plotly_sig_annotation(fig, "full long recordings", "full short recordings", y_max + 0.08 * span, text, ypad=0.03 * span)
    return fig


def _basic_corr_length_group_values(df_all, df_two_min):
    valid_df = df_all[(df_all["error"].fillna("") == "")].copy()
    valid_df["corr_fr_cal_full_recording"] = pd.to_numeric(valid_df["corr_fr_cal_full_recording"], errors="coerce")
    valid_df["corr_fr_cal_first_half"] = pd.to_numeric(valid_df["corr_fr_cal_first_half"], errors="coerce")

    two_min_ids = set(df_two_min["folder"].astype(str))
    non_two_df = valid_df[~valid_df["folder"].astype(str).isin(two_min_ids)].copy()
    long_df = valid_df[valid_df["folder"].astype(str).isin(two_min_ids)].copy()

    all_full = valid_df["corr_fr_cal_full_recording"]
    all_long_first_min = pd.concat(
        [
            non_two_df["corr_fr_cal_full_recording"],
            long_df["corr_fr_cal_first_half"],
        ],
        ignore_index=True,
    )
    return [
        {
            "group": "not ~2 min\nfull rec",
            "comparison_token": "non_two_min_full_recording",
            "values": non_two_df["corr_fr_cal_full_recording"],
        },
        {
            "group": "~2 min\nfull rec",
            "comparison_token": "two_min_full_recording",
            "values": long_df["corr_fr_cal_full_recording"],
        },
        {
            "group": "~2 min\nfirst min",
            "comparison_token": "two_min_first_minute",
            "values": long_df["corr_fr_cal_first_half"],
        },
        {
            "group": "all cells\nfull rec",
            "comparison_token": "all_cells_full_recording",
            "values": all_full,
        },
        {
            "group": "all cells\nlong cut first min",
            "comparison_token": "all_cells_long_cut_first_minute",
            "values": all_long_first_min,
        },
    ]


def _length_control_paired_stats(df_all, df_two_min):
    valid_df = df_all[(df_all["error"].fillna("") == "")].copy()
    for col in [
        "corr_fr_cal_full_recording",
        "corr_fr_cal_first_half",
        "corr_fr_cal_second_half",
        "corr_fr_cal_first_minute",
        "corr_fr_cal_second_minute",
        "mean_fr_first_half_hz",
        "mean_fr_second_half_hz",
        "std_fr_first_half_hz",
        "std_fr_second_half_hz",
        "mean_fr_full_recording_hz",
        "std_fr_full_recording_hz",
    ]:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")

    two_min_ids = set(df_two_min["folder"].astype(str))
    long_df = valid_df[valid_df["folder"].astype(str).isin(two_min_ids)].copy()
    non_two_df = valid_df[~valid_df["folder"].astype(str).isin(two_min_ids)].copy()

    all_cut_first_min = valid_df["corr_fr_cal_full_recording"].copy()
    long_mask = valid_df["folder"].astype(str).isin(two_min_ids)
    all_cut_first_min.loc[long_mask] = valid_df.loc[long_mask, "corr_fr_cal_first_half"]

    rows = [
        _paired_ttest(
            long_df["corr_fr_cal_first_half"],
            long_df["corr_fr_cal_second_half"],
            "two_min_first_half_vs_second_half",
        ),
        _paired_ttest(
            long_df["corr_fr_cal_full_recording"],
            long_df["corr_fr_cal_first_half"],
            "two_min_full_recording_vs_first_minute",
        ),
        _paired_ttest(
            valid_df["corr_fr_cal_full_recording"],
            all_cut_first_min,
            "all_full_recording_vs_long_cells_cut_to_first_minute",
        ),
        _paired_ttest(
            long_df["mean_fr_first_half_hz"],
            long_df["mean_fr_second_half_hz"],
            "mean_fr_first_half_vs_second_half",
        ),
        _paired_ttest(
            long_df["std_fr_first_half_hz"],
            long_df["std_fr_second_half_hz"],
            "std_fr_first_half_vs_second_half",
        ),
        _paired_ttest(
            long_df["mean_fr_first_half_hz"],
            long_df["mean_fr_full_recording_hz"],
            "mean_fr_first_half_vs_full_recording",
        ),
        _paired_ttest(
            long_df["std_fr_first_half_hz"],
            long_df["std_fr_full_recording_hz"],
            "std_fr_first_half_vs_full_recording",
        ),
        _paired_ttest(
            long_df["mean_fr_second_half_hz"],
            long_df["mean_fr_full_recording_hz"],
            "mean_fr_second_half_vs_full_recording",
        ),
        _paired_ttest(
            long_df["std_fr_second_half_hz"],
            long_df["std_fr_full_recording_hz"],
            "std_fr_second_half_vs_full_recording",
        ),
        _paired_ttest(
            long_df["corr_fr_cal_first_minute"],
            long_df["corr_fr_cal_second_minute"],
            "two_min_first_minute_vs_second_minute",
        ),
        _paired_ttest(
            valid_df["corr_fr_cal_full_recording"],
            valid_df["corr_fr_cal_first_minute"],
            "all_full_recording_vs_first_minute_exact",
        ),
    ]
    stats_df = pd.DataFrame(rows)
    stats_df["family"] = "preplanned_paired_length_controls"
    corr_comparisons = {
        "two_min_first_half_vs_second_half",
        "two_min_full_recording_vs_first_minute",
        "all_full_recording_vs_long_cells_cut_to_first_minute",
        "two_min_first_minute_vs_second_minute",
        "all_full_recording_vs_first_minute_exact",
    }
    stats_df["test_type"] = stats_df["comparison"].map(
        lambda value: "paired_ttest_raw_r" if value in corr_comparisons else "paired_ttest_raw"
    )
    stats_df["p_holm"] = _holm_adjust(stats_df["p_value"].to_numpy(dtype=float))
    stats_df["stars"] = stats_df["p_value"].map(_p_to_stars)
    stats_df["stars_holm"] = stats_df["p_holm"].map(_p_to_stars)
    stats_df["correction"] = "none"
    stats_df["n_two_min_cells"] = int(len(long_df))
    stats_df["n_non_two_min_cells"] = int(len(non_two_df))
    half_plot_pair_df = pd.DataFrame(
        [
            {
                **_welch_ttest(
                    long_df["corr_fr_cal_full_recording"],
                    non_two_df["corr_fr_cal_full_recording"],
                    "whole_long_recording_vs_all_shorter_recordings",
                ),
                "family": "half_corr_plot_unpaired_length_groups",
                "test_type": "welch_ttest",
                "group_x": "whole long rec",
                "group_y": "all shorter rec",
                "note": "Unpaired comparison between long full recordings and shorter full recordings in the half-correlation figure.",
                "n_two_min_cells": int(len(long_df)),
                "n_non_two_min_cells": int(len(non_two_df)),
            }
        ]
    )
    half_plot_pair_df["p_holm"] = _holm_adjust(half_plot_pair_df["p_value"].to_numpy(dtype=float))
    half_plot_pair_df["stars"] = half_plot_pair_df["p_value"].map(_p_to_stars)
    half_plot_pair_df["stars_holm"] = half_plot_pair_df["p_holm"].map(_p_to_stars)
    half_plot_pair_df["correction"] = "none"
    stats_df = pd.concat([stats_df, half_plot_pair_df], ignore_index=True, sort=False)
    minute_pair_specs = [
        (
            long_df["corr_fr_cal_first_minute"],
            long_df["corr_fr_cal_second_minute"],
            "two_min_first_minute_vs_second_minute_pairwise",
            "first minute",
            "second minute",
            0,
            1,
        ),
        (
            long_df["corr_fr_cal_first_minute"],
            long_df["corr_fr_cal_full_recording"],
            "two_min_first_minute_vs_full_recording_pairwise",
            "first minute",
            "full recording",
            0,
            2,
        ),
        (
            long_df["corr_fr_cal_second_minute"],
            long_df["corr_fr_cal_full_recording"],
            "two_min_second_minute_vs_full_recording_pairwise",
            "second minute",
            "full recording",
            1,
            2,
        ),
    ]
    minute_pair_rows = []
    for x_vals, y_vals, comparison, group_x, group_y, x_position_0, x_position_1 in minute_pair_specs:
        rec = _paired_corr_ttest_fisher_z(x_vals, y_vals, comparison)
        rec.update(
            {
                "family": "two_min_minute_full_corr_connected_violin_pairwise",
                "test_type": "paired_ttest_fisher_z",
                "group_x": group_x,
                "group_y": group_y,
                "x_position_0": x_position_0,
                "x_position_1": x_position_1,
                "note": "Pairwise paired t-tests for the first-minute, second-minute, full-recording connected violin; Holm correction is within these three comparisons.",
                "n_two_min_cells": int(len(long_df)),
                "n_non_two_min_cells": int(len(non_two_df)),
            }
        )
        minute_pair_rows.append(rec)
    minute_pair_df = pd.DataFrame(minute_pair_rows)
    if len(minute_pair_df):
        minute_pair_df["p_holm"] = _holm_adjust(minute_pair_df["p_value"].to_numpy(dtype=float))
        minute_pair_df["stars"] = minute_pair_df["p_value"].map(_p_to_stars)
        minute_pair_df["stars_holm"] = minute_pair_df["p_holm"].map(_p_to_stars)
        minute_pair_df["correction"] = "holm_within_3_violin_pairwise_family"
        stats_df = pd.concat([stats_df, minute_pair_df], ignore_index=True, sort=False)
    group_specs = _basic_corr_length_group_values(df_all, df_two_min)
    pair_rows = []
    for i in range(len(group_specs)):
        for j in range(i + 1, len(group_specs)):
            left = group_specs[i]
            right = group_specs[j]
            rec = _welch_ttest(
                left["values"],
                right["values"],
                f"{left['comparison_token']}_vs_{right['comparison_token']}",
            )
            rec.update(
                {
                    "family": "basic_corr_length_groups_all_pairwise",
                    "test_type": "welch_ttest_exploratory",
                    "group_x": left["group"],
                    "group_y": right["group"],
                    "x_position_0": i,
                    "x_position_1": j,
                    "note": "Exploratory pairwise comparison of plotted distributions; some groups share cells/values and are not independent.",
                    "n_two_min_cells": int(len(long_df)),
                    "n_non_two_min_cells": int(len(non_two_df)),
                }
            )
            pair_rows.append(rec)
    pair_df = pd.DataFrame(pair_rows)
    if len(pair_df):
        pair_df["p_holm"] = _holm_adjust(pair_df["p_value"].to_numpy(dtype=float))
        pair_df["stars"] = pair_df["p_value"].map(_p_to_stars)
        pair_df["stars_holm"] = pair_df["p_holm"].map(_p_to_stars)
        pair_df["correction"] = "none"
        stats_df = pd.concat([stats_df, pair_df], ignore_index=True, sort=False)
    return stats_df


def _duration_histogram(df):
    vals = pd.to_numeric(df["combined_recorded_s"], errors="coerce")
    vals = vals[np.isfinite(vals)]
    fig = go.Figure(
        go.Histogram(
            x=vals,
            nbinsx=30,
            marker=dict(color="#4C78A8", line=dict(color="white", width=1)),
        )
    )
    fig.add_vline(x=120, line_width=2, line_dash="dash", line_color="black")
    fig.update_layout(
        template="plotly_white",
        title=f"SST recording duration after masks | n={len(vals)}",
        xaxis_title="recorded duration used for correlation (s)",
        yaxis_title="cell count",
        width=900,
        height=550,
    )
    return fig


def _fr_halves_and_delta_figure(df, stats_df=None, linear_fit_rows=None):
    plot_df = df.copy()
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Mean FR by half",
            "FR STD by half",
            "Delta correlation vs delta mean FR",
            "Delta correlation vs delta FR STD",
        ],
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )
    panels = [
        ("mean_fr_first_half_hz", "mean_fr_second_half_hz", "Mean FR (Hz)", 1, 1),
        ("std_fr_first_half_hz", "std_fr_second_half_hz", "FR STD (Hz)", 1, 2),
    ]
    stat_lookup = {}
    if stats_df is not None and len(stats_df):
        stat_lookup = {str(row["comparison"]): row for _, row in stats_df.iterrows() if "comparison" in row}
    for first_col, second_col, y_title, r, c in panels:
        sub = plot_df[np.isfinite(plot_df[first_col]) & np.isfinite(plot_df[second_col])]
        for _, row in sub.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=["first half", "second half"],
                    y=[row[first_col], row[second_col]],
                    mode="lines+markers",
                    line=dict(color="rgba(90,90,90,0.35)", width=1),
                    marker=dict(size=3, color=["#4C78A8", "#F58518"], line=dict(color="rgba(0,0,0,0.35)", width=0.25)),
                    text=[row["cell_id"], row["cell_id"]],
                    hovertemplate="%{text}<br>%{x}: %{y:.4f}<extra></extra>",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
        fig.add_trace(
            go.Violin(
                x=["first half"] * len(sub),
                y=sub[first_col],
                name="first",
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor="#4C78A8",
                opacity=0.35,
                line_color="#4C78A8",
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Violin(
                x=["second half"] * len(sub),
                y=sub[second_col],
                name="second",
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor="#F58518",
                opacity=0.35,
                line_color="#F58518",
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        _add_category_mean_bar(fig, "first half", sub[first_col], color="black", row=r, col=c)
        _add_category_mean_bar(fig, "second half", sub[second_col], color="black", row=r, col=c)
        fig.update_yaxes(title_text=y_title, dtick=5, row=r, col=c)
        if len(sub):
            y_vals = pd.to_numeric(pd.concat([sub[first_col], sub[second_col]], ignore_index=True), errors="coerce")
            y_vals = y_vals[np.isfinite(y_vals)]
            if len(y_vals):
                y_min = float(np.nanmin(y_vals))
                y_max = float(np.nanmax(y_vals))
                span = max(1e-6, y_max - y_min)
                comp = "mean_fr_first_half_vs_second_half" if first_col.startswith("mean_fr") else "std_fr_first_half_vs_second_half"
                rec = stat_lookup.get(comp)
                if rec is not None:
                    text = f"{rec.get('stars', _p_to_stars(rec.get('p_value', np.nan)))} p={float(rec.get('p_value', np.nan)):.3g}"
                    _add_subplot_sig_annotation(fig, "first half", "second half", y_max + 0.08 * span, text, row=r, col=c, ypad=0.03 * span)

    scatter_specs = [
        ("delta_mean_fr_second_minus_first_hz", "Delta mean FR (Hz)", 2, 1),
        ("delta_std_fr_second_minus_first_hz", "Delta FR STD (Hz)", 2, 2),
    ]
    for x_col, x_title, r, c in scatter_specs:
        sub = plot_df[np.isfinite(plot_df[x_col]) & np.isfinite(plot_df["delta_corr_second_minus_first"])]
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub["delta_corr_second_minus_first"],
                mode="markers",
                marker=dict(size=4, color="#54A24B", line=dict(color="rgba(0,0,0,0.45)", width=0.35)),
                text=sub["cell_id"],
                hovertemplate="%{text}<br>x=%{x:.4f}<br>delta r=%{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fit = _linear_fit_stats(
            sub[x_col],
            sub["delta_corr_second_minus_first"],
            f"{x_col}_vs_delta_corr_second_minus_first",
        )
        if linear_fit_rows is not None:
            linear_fit_rows.append(fit)
        if fit["reason"] == "ok":
            x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
            y_line = fit["intercept"] + fit["slope"] * x_line
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    line=dict(color="black", width=1),
                    hovertemplate=f"slope={fit['slope']:.4g}<br>p={fit['p_value']:.3g}<extra></extra>",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
            fig.add_annotation(
                x=0.98,
                y=0.04,
                xref=f"x{(r - 1) * 2 + c} domain",
                yref=f"y{(r - 1) * 2 + c} domain",
                text=f"r={fit['r_value']:.3g}<br>p={fit['p_value']:.3g}",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(family="Arial", size=6, color="black"),
            )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=r, col=c)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", row=r, col=c)
        fig.update_xaxes(title_text=x_title, row=r, col=c)
        fig.update_yaxes(title_text="Delta r (second - first)", row=r, col=c)

    fig.update_layout(
        template="plotly_white",
        title=f"SST two-minute-like recordings: FR half controls | n={len(plot_df)}",
        width=1250,
        height=900,
    )
    return fig


def _fr_half_control_single_panel_figures(df, stats_df=None):
    plot_df = df.copy()
    stat_lookup = {}
    if stats_df is not None and len(stats_df):
        stat_lookup = {str(row["comparison"]): row for _, row in stats_df.iterrows() if "comparison" in row}

    def paired_panel(first_col, second_col, y_title, comparison):
        sub = plot_df[np.isfinite(plot_df[first_col]) & np.isfinite(plot_df[second_col])]
        fig = go.Figure()
        for _, row in sub.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=["first half", "second half"],
                    y=[row[first_col], row[second_col]],
                    mode="lines+markers",
                    line=dict(color="rgba(90,90,90,0.35)", width=0.8),
                    marker=dict(size=3, color=["#4C78A8", "#F58518"], line=dict(color="rgba(0,0,0,0.35)", width=0.25)),
                    text=[row["cell_id"], row["cell_id"]],
                    hovertemplate="%{text}<br>%{x}: %{y:.4f}<extra></extra>",
                    showlegend=False,
                )
            )
        fig.add_trace(
            go.Violin(
                x=["first half"] * len(sub),
                y=sub[first_col],
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor="#4C78A8",
                opacity=0.35,
                line_color="#4C78A8",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Violin(
                x=["second half"] * len(sub),
                y=sub[second_col],
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor="#F58518",
                opacity=0.35,
                line_color="#F58518",
                showlegend=False,
            )
        )
        _add_category_mean_bar(fig, "first half", sub[first_col], color="black")
        _add_category_mean_bar(fig, "second half", sub[second_col], color="black")
        if len(sub):
            y_vals = pd.to_numeric(pd.concat([sub[first_col], sub[second_col]], ignore_index=True), errors="coerce")
            y_vals = y_vals[np.isfinite(y_vals)]
            if len(y_vals):
                y_max = float(np.nanmax(y_vals))
                y_min = float(np.nanmin(y_vals))
                span = max(1e-6, y_max - y_min)
                rec = stat_lookup.get(comparison)
                if rec is not None:
                    text = f"{rec.get('stars', _p_to_stars(rec.get('p_value', np.nan)))} p={float(rec.get('p_value', np.nan)):.3g}"
                    _add_plotly_sig_annotation(fig, "first half", "second half", y_max + 0.08 * span, text, ypad=0.03 * span)
        fig.update_layout(template="plotly_white")
        fig.update_xaxes(title_text="recording half")
        fig.update_yaxes(title_text=y_title, dtick=5)
        return fig

    def delta_scatter_panel(x_col, x_title):
        sub = plot_df[np.isfinite(plot_df[x_col]) & np.isfinite(plot_df["delta_corr_second_minus_first"])]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub["delta_corr_second_minus_first"],
                mode="markers",
                marker=dict(size=4, color="#54A24B", line=dict(color="rgba(0,0,0,0.45)", width=0.35)),
                text=sub["cell_id"],
                hovertemplate="%{text}<br>x=%{x:.4f}<br>delta r=%{y:.4f}<extra></extra>",
                showlegend=False,
            )
        )
        fit = _linear_fit_stats(sub[x_col], sub["delta_corr_second_minus_first"], f"{x_col}_vs_delta_corr_second_minus_first")
        if fit["reason"] == "ok":
            x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=fit["intercept"] + fit["slope"] * x_line,
                    mode="lines",
                    line=dict(color="black", width=1),
                    showlegend=False,
                )
            )
            fig.add_annotation(
                x=0.98,
                y=0.04,
                xref="x domain",
                yref="y domain",
                text=f"r={fit['r_value']:.3g}<br>p={fit['p_value']:.3g}",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(family="Arial", size=6, color="black"),
            )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.update_layout(template="plotly_white")
        fig.update_xaxes(title_text=x_title)
        fig.update_yaxes(title_text="Delta r (second - first)")
        return fig

    return [
        ("subplot01_mean_fr_by_half", paired_panel("mean_fr_first_half_hz", "mean_fr_second_half_hz", "Mean FR (Hz)", "mean_fr_first_half_vs_second_half"), False),
        ("subplot02_fr_std_by_half", paired_panel("std_fr_first_half_hz", "std_fr_second_half_hz", "FR STD (Hz)", "std_fr_first_half_vs_second_half"), False),
        ("subplot03_delta_corr_vs_delta_mean_fr", delta_scatter_panel("delta_mean_fr_second_minus_first_hz", "Delta mean FR (Hz)"), True),
        ("subplot04_delta_corr_vs_delta_fr_std", delta_scatter_panel("delta_std_fr_second_minus_first_hz", "Delta FR STD (Hz)"), True),
    ]


def _paired_fr_property_violin_figure(
    df,
    *,
    left_label,
    right_label,
    mean_left_col,
    mean_right_col,
    std_left_col,
    std_right_col,
    mean_comparison,
    std_comparison,
    delta_corr_col,
    delta_mean_col,
    delta_std_col,
    delta_y_title,
    stats_df=None,
    linear_fit_rows=None,
):
    plot_df = df.copy()
    stat_lookup = {}
    if stats_df is not None and len(stats_df):
        stat_lookup = {str(row["comparison"]): row for _, row in stats_df.iterrows() if "comparison" in row}
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=["Mean FR", "FR STD", "Delta correlation vs delta mean FR", "Delta correlation vs delta FR STD"],
        horizontal_spacing=0.22,
        vertical_spacing=0.24,
    )
    panel_specs = [
        (mean_left_col, mean_right_col, "Mean FR (Hz)", mean_comparison, 1),
        (std_left_col, std_right_col, "FR STD (Hz)", std_comparison, 2),
    ]
    for left_col, right_col, y_title, comparison, col in panel_specs:
        sub = plot_df[np.isfinite(plot_df[left_col]) & np.isfinite(plot_df[right_col])]
        for _, row in sub.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[left_label, right_label],
                    y=[row[left_col], row[right_col]],
                    mode="lines+markers",
                    line=dict(color="rgba(90,90,90,0.35)", width=0.8),
                    marker=dict(size=3, color=["#4C78A8", "#54A24B"], line=dict(color="rgba(0,0,0,0.35)", width=0.25)),
                    text=[row["cell_id"], row["cell_id"]],
                    hovertemplate="%{text}<br>%{x}: %{y:.4f}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
        for label, vals, color in [(left_label, sub[left_col], "#4C78A8"), (right_label, sub[right_col], "#54A24B")]:
            fig.add_trace(
                go.Violin(
                    x=[label] * len(sub),
                    y=vals,
                    box_visible=True,
                    meanline_visible=True,
                    points=False,
                    fillcolor=color,
                    opacity=0.35,
                    line_color=color,
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
            _add_category_mean_bar(fig, label, vals, color="black", row=1, col=col)
        if len(sub):
            y_vals = pd.to_numeric(pd.concat([sub[left_col], sub[right_col]], ignore_index=True), errors="coerce")
            y_vals = y_vals[np.isfinite(y_vals)]
            if len(y_vals):
                y_max = float(np.nanmax(y_vals))
                y_min = float(np.nanmin(y_vals))
                span = max(1e-6, y_max - y_min)
                rec = stat_lookup.get(comparison)
                if rec is not None:
                    text = f"{rec.get('stars', _p_to_stars(rec.get('p_value', np.nan)))} p={float(rec.get('p_value', np.nan)):.3g}"
                    _add_subplot_sig_annotation(fig, left_label, right_label, y_max + 0.08 * span, text, row=1, col=col, ypad=0.03 * span)
        fig.update_xaxes(title_text="", row=1, col=col)
        fig.update_yaxes(title_text=y_title, dtick=5, row=1, col=col)
    scatter_specs = [
        (delta_mean_col, "Delta mean FR (Hz)", 2, 1),
        (delta_std_col, "Delta FR STD (Hz)", 2, 2),
    ]
    for x_col, x_title, row_idx, col_idx in scatter_specs:
        sub = plot_df[np.isfinite(plot_df[x_col]) & np.isfinite(plot_df[delta_corr_col])]
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[delta_corr_col],
                mode="markers",
                marker=dict(size=4, color="#54A24B", line=dict(color="rgba(0,0,0,0.45)", width=0.35)),
                text=sub["cell_id"],
                hovertemplate="%{text}<br>x=%{x:.4f}<br>delta r=%{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=row_idx,
            col=col_idx,
        )
        fit = _linear_fit_stats(sub[x_col], sub[delta_corr_col], f"{x_col}_vs_{delta_corr_col}")
        if linear_fit_rows is not None:
            linear_fit_rows.append(fit)
        if fit["reason"] == "ok":
            x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=fit["intercept"] + fit["slope"] * x_line,
                    mode="lines",
                    line=dict(color="black", width=1),
                    hovertemplate=f"slope={fit['slope']:.4g}<br>p={fit['p_value']:.3g}<extra></extra>",
                    showlegend=False,
                ),
                row=row_idx,
                col=col_idx,
            )
            fig.add_annotation(
                x=0.98,
                y=0.04,
                xref=f"x{(row_idx - 1) * 2 + col_idx} domain",
                yref=f"y{(row_idx - 1) * 2 + col_idx} domain",
                text=f"r={fit['r_value']:.3g}<br>p={fit['p_value']:.3g}",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(family="Arial", size=6, color="black"),
            )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=row_idx, col=col_idx)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", row=row_idx, col=col_idx)
        fig.update_xaxes(title_text=x_title, row=row_idx, col=col_idx)
        fig.update_yaxes(title_text=delta_y_title, range=[-0.4, 1], dtick=0.1, row=row_idx, col=col_idx)
    fig.update_layout(template="plotly_white")
    return fig


def _paired_fr_property_single_violin_figure(df, *, left_label, right_label, left_col, right_col, y_title, comparison, stats_df=None):
    plot_df = df.copy()
    stat_lookup = {}
    if stats_df is not None and len(stats_df):
        stat_lookup = {str(row["comparison"]): row for _, row in stats_df.iterrows() if "comparison" in row}
    sub = plot_df[np.isfinite(plot_df[left_col]) & np.isfinite(plot_df[right_col])]
    fig = go.Figure()
    for _, row in sub.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[left_label, right_label],
                y=[row[left_col], row[right_col]],
                mode="lines+markers",
                line=dict(color="rgba(90,90,90,0.35)", width=0.8),
                marker=dict(size=3, color=["#4C78A8", "#54A24B"], line=dict(color="rgba(0,0,0,0.35)", width=0.25)),
                text=[row["cell_id"], row["cell_id"]],
                hovertemplate="%{text}<br>%{x}: %{y:.4f}<extra></extra>",
                showlegend=False,
            )
        )
    for label, vals, color in [(left_label, sub[left_col], "#4C78A8"), (right_label, sub[right_col], "#54A24B")]:
        fig.add_trace(
            go.Violin(
                x=[label] * len(sub),
                y=vals,
                box_visible=True,
                meanline_visible=True,
                points=False,
                fillcolor=color,
                opacity=0.35,
                line_color=color,
                showlegend=False,
            )
        )
        _add_category_mean_bar(fig, label, vals, color="black")
    if len(sub):
        y_vals = pd.to_numeric(pd.concat([sub[left_col], sub[right_col]], ignore_index=True), errors="coerce")
        y_vals = y_vals[np.isfinite(y_vals)]
        if len(y_vals):
            y_max = float(np.nanmax(y_vals))
            y_min = float(np.nanmin(y_vals))
            span = max(1e-6, y_max - y_min)
            rec = stat_lookup.get(comparison)
            if rec is not None:
                text = f"{rec.get('stars', _p_to_stars(rec.get('p_value', np.nan)))} p={float(rec.get('p_value', np.nan)):.3g}"
                _add_plotly_sig_annotation(fig, left_label, right_label, y_max + 0.08 * span, text, ypad=0.03 * span)
    fig.update_layout(template="plotly_white")
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text=y_title, dtick=5)
    return fig


def _paired_fr_property_single_delta_scatter_figure(df, *, x_col, y_col, x_title, y_title):
    plot_df = df.copy()
    sub = plot_df[np.isfinite(plot_df[x_col]) & np.isfinite(plot_df[y_col])]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub[x_col],
            y=sub[y_col],
            mode="markers",
            marker=dict(size=4, color="#54A24B", line=dict(color="rgba(0,0,0,0.45)", width=0.35)),
            text=sub["cell_id"],
            hovertemplate="%{text}<br>x=%{x:.4f}<br>delta r=%{y:.4f}<extra></extra>",
            showlegend=False,
        )
    )
    fit = _linear_fit_stats(sub[x_col], sub[y_col], f"{x_col}_vs_{y_col}")
    if fit["reason"] == "ok":
        x = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        x_line = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=fit["intercept"] + fit["slope"] * x_line,
                mode="lines",
                line=dict(color="black", width=1),
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=0.98,
            y=0.04,
            xref="x domain",
            yref="y domain",
            text=f"r={fit['r_value']:.3g}<br>p={fit['p_value']:.3g}",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(family="Arial", size=6, color="black"),
        )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white")
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text=y_title, range=[-0.4, 1], dtick=0.1)
    return fig


def _paired_fr_property_violin_subplots(
    df,
    *,
    left_label,
    right_label,
    mean_left_col,
    mean_right_col,
    std_left_col,
    std_right_col,
    mean_comparison,
    std_comparison,
    delta_corr_col,
    delta_mean_col,
    delta_std_col,
    delta_y_title,
    stats_df=None,
):
    return [
        (
            "subplot01_mean_fr",
            _paired_fr_property_single_violin_figure(
                df,
                left_label=left_label,
                right_label=right_label,
                left_col=mean_left_col,
                right_col=mean_right_col,
                y_title="Mean FR (Hz)",
                comparison=mean_comparison,
                stats_df=stats_df,
            ),
        ),
        (
            "subplot02_fr_std",
            _paired_fr_property_single_violin_figure(
                df,
                left_label=left_label,
                right_label=right_label,
                left_col=std_left_col,
                right_col=std_right_col,
                y_title="FR STD (Hz)",
                comparison=std_comparison,
                stats_df=stats_df,
            ),
        ),
        (
            "subplot03_delta_corr_vs_delta_mean_fr",
            _paired_fr_property_single_delta_scatter_figure(
                df,
                x_col=delta_mean_col,
                y_col=delta_corr_col,
                x_title="Delta mean FR (Hz)",
                y_title=delta_y_title,
            ),
        ),
        (
            "subplot04_delta_corr_vs_delta_fr_std",
            _paired_fr_property_single_delta_scatter_figure(
                df,
                x_col=delta_std_col,
                y_col=delta_corr_col,
                x_title="Delta FR STD (Hz)",
                y_title=delta_y_title,
            ),
        ),
    ]


def run_length_control(
    *,
    meta_csv=SST_META_CSV,
    out_dir=OUT_DIR,
    target_duration_s=120.0,
    target_tolerance_s=10.0,
    mask_true_means_keep=True,
    fr_smooth_sigma_s=0.0,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(meta_csv)
    if "Link" not in meta.columns:
        raise RuntimeError(f"{meta_csv} must contain a Link column")
    rows = [
        _cell_summary_row(
            meta_row,
            mask_true_means_keep=mask_true_means_keep,
            fr_smooth_sigma_s=fr_smooth_sigma_s,
        )
        for _, meta_row in meta.iterrows()
    ]
    df = pd.DataFrame(rows)
    df["target_duration_s"] = float(target_duration_s)
    df["target_tolerance_s"] = float(target_tolerance_s)
    df["is_two_min_like"] = (
        pd.to_numeric(df["combined_recorded_s"], errors="coerce").sub(float(target_duration_s)).abs()
        <= float(target_tolerance_s)
    )

    summary_csv = out_path / "sst_length_control_cell_summary.csv"
    two_min_csv = out_path / "sst_length_control_two_min_like_cells.csv"
    paired_stats_csv = out_path / "sst_length_control_paired_ttests.csv"
    summary_csv = _safe_to_csv(df, summary_csv, index=False)
    two_min_df = df[df["is_two_min_like"] & (df["error"].fillna("") == "")].copy()
    two_min_csv = _safe_to_csv(two_min_df, two_min_csv, index=False)
    paired_stats_df = _length_control_paired_stats(df, two_min_df)
    paired_stats_csv = _safe_to_csv(paired_stats_df, paired_stats_csv, index=False)
    linear_fit_rows = []
    linear_fit_csv = out_path / "sst_length_control_linear_fits.csv"

    duration_fig = _duration_histogram(df)
    corr_fig = _connected_box_figure(
        df,
        two_min_df,
        "corr_fr_cal_first_half",
        "corr_fr_cal_second_half",
        "FR-calcium correlation controls",
        "Pearson r (FR vs calcium)",
        stats_df=paired_stats_df,
    )
    fr_fig = _fr_halves_and_delta_figure(two_min_df, stats_df=paired_stats_df, linear_fit_rows=linear_fit_rows)
    basic_corr_group_fig = _basic_corr_length_group_figure(df, two_min_df, stats_df=paired_stats_df)
    minute_full_corr_fig = _corr_minute_full_connected_violin_figure(two_min_df, stats_df=paired_stats_df)
    all_first_minute_full_corr_fig = _all_first_minute_vs_full_corr_violin_figure(df, stats_df=paired_stats_df)
    long_short_full_corr_fig = _long_vs_short_full_corr_violin_figure(df, two_min_df, stats_df=paired_stats_df)
    first_half_full_fr_fig = _paired_fr_property_violin_figure(
        two_min_df,
        left_label="first half",
        right_label="full recording",
        mean_left_col="mean_fr_first_half_hz",
        mean_right_col="mean_fr_full_recording_hz",
        std_left_col="std_fr_first_half_hz",
        std_right_col="std_fr_full_recording_hz",
        mean_comparison="mean_fr_first_half_vs_full_recording",
        std_comparison="std_fr_first_half_vs_full_recording",
        delta_corr_col="delta_corr_full_minus_first",
        delta_mean_col="delta_mean_fr_full_minus_first_hz",
        delta_std_col="delta_std_fr_full_minus_first_hz",
        delta_y_title="Delta r (full - first)",
        stats_df=paired_stats_df,
        linear_fit_rows=linear_fit_rows,
    )
    second_half_full_fr_fig = _paired_fr_property_violin_figure(
        two_min_df,
        left_label="second half",
        right_label="full recording",
        mean_left_col="mean_fr_second_half_hz",
        mean_right_col="mean_fr_full_recording_hz",
        std_left_col="std_fr_second_half_hz",
        std_right_col="std_fr_full_recording_hz",
        mean_comparison="mean_fr_second_half_vs_full_recording",
        std_comparison="std_fr_second_half_vs_full_recording",
        delta_corr_col="delta_corr_full_minus_second",
        delta_mean_col="delta_mean_fr_full_minus_second_hz",
        delta_std_col="delta_std_fr_full_minus_second_hz",
        delta_y_title="Delta r (full - second)",
        stats_df=paired_stats_df,
        linear_fit_rows=linear_fit_rows,
    )
    fr_panel_figs = _fr_half_control_single_panel_figures(two_min_df, stats_df=paired_stats_df)
    linear_fit_df = pd.DataFrame(linear_fit_rows)
    linear_fit_csv = _safe_to_csv(linear_fit_df, linear_fit_csv, index=False)

    _write_plotly(duration_fig, out_path / "sst_recording_duration_histogram.html", out_path / "sst_recording_duration_histogram.svg")
    _write_plotly(corr_fig, out_path / "sst_two_min_half_corr_connected_box.html", out_path / "sst_two_min_half_corr_connected_box.svg")
    _write_plotly(
        fr_fig,
        out_path / "sst_two_min_fr_half_properties_and_delta_scatter.html",
        out_path / "sst_two_min_fr_half_properties_and_delta_scatter.svg",
        fixed_corr_y=False,
    )
    fr_subplot_dir = out_path / "sst_two_min_fr_half_properties_and_delta_scatter_subplots"
    fr_subplot_dir.mkdir(parents=True, exist_ok=True)
    for panel_name, panel_fig, panel_fixed_corr_y in fr_panel_figs:
        _write_plotly(
            panel_fig,
            fr_subplot_dir / f"{panel_name}.html",
            fr_subplot_dir / f"{panel_name}.svg",
            fixed_corr_y=panel_fixed_corr_y,
        )
    _write_plotly(
        minute_full_corr_fig,
        out_path / "sst_two_min_minute_full_corr_connected_violin.html",
        out_path / "sst_two_min_minute_full_corr_connected_violin.svg",
    )
    _write_plotly(
        all_first_minute_full_corr_fig,
        out_path / "sst_all_first_minute_vs_full_corr_violin.html",
        out_path / "sst_all_first_minute_vs_full_corr_violin.svg",
    )
    _write_plotly(
        long_short_full_corr_fig,
        out_path / "sst_long_vs_short_full_recording_corr_violin.html",
        out_path / "sst_long_vs_short_full_recording_corr_violin.svg",
    )
    _write_plotly(
        first_half_full_fr_fig,
        out_path / "sst_two_min_first_half_vs_full_fr_properties_violin.html",
        out_path / "sst_two_min_first_half_vs_full_fr_properties_violin.svg",
        fixed_corr_y=False,
        width_mm=120.0,
        height_mm=110.0,
    )
    first_half_full_subplot_dir = out_path / "sst_two_min_first_half_vs_full_fr_properties_violin_subplots"
    first_half_full_subplot_dir.mkdir(parents=True, exist_ok=True)
    for panel_name, panel_fig in _paired_fr_property_violin_subplots(
        two_min_df,
        left_label="first half",
        right_label="full recording",
        mean_left_col="mean_fr_first_half_hz",
        mean_right_col="mean_fr_full_recording_hz",
        std_left_col="std_fr_first_half_hz",
        std_right_col="std_fr_full_recording_hz",
        mean_comparison="mean_fr_first_half_vs_full_recording",
        std_comparison="std_fr_first_half_vs_full_recording",
        stats_df=paired_stats_df,
        delta_corr_col="delta_corr_full_minus_first",
        delta_mean_col="delta_mean_fr_full_minus_first_hz",
        delta_std_col="delta_std_fr_full_minus_first_hz",
        delta_y_title="Delta r (full - first)",
    ):
        _write_plotly(
            panel_fig,
            first_half_full_subplot_dir / f"{panel_name}.html",
            first_half_full_subplot_dir / f"{panel_name}.svg",
            fixed_corr_y=False,
        )
    _write_plotly(
        second_half_full_fr_fig,
        out_path / "sst_two_min_second_half_vs_full_fr_properties_violin.html",
        out_path / "sst_two_min_second_half_vs_full_fr_properties_violin.svg",
        fixed_corr_y=False,
        width_mm=120.0,
        height_mm=110.0,
    )
    second_half_full_subplot_dir = out_path / "sst_two_min_second_half_vs_full_fr_properties_violin_subplots"
    second_half_full_subplot_dir.mkdir(parents=True, exist_ok=True)
    for panel_name, panel_fig in _paired_fr_property_violin_subplots(
        two_min_df,
        left_label="second half",
        right_label="full recording",
        mean_left_col="mean_fr_second_half_hz",
        mean_right_col="mean_fr_full_recording_hz",
        std_left_col="std_fr_second_half_hz",
        std_right_col="std_fr_full_recording_hz",
        mean_comparison="mean_fr_second_half_vs_full_recording",
        std_comparison="std_fr_second_half_vs_full_recording",
        stats_df=paired_stats_df,
        delta_corr_col="delta_corr_full_minus_second",
        delta_mean_col="delta_mean_fr_full_minus_second_hz",
        delta_std_col="delta_std_fr_full_minus_second_hz",
        delta_y_title="Delta r (full - second)",
    ):
        _write_plotly(
            panel_fig,
            second_half_full_subplot_dir / f"{panel_name}.html",
            second_half_full_subplot_dir / f"{panel_name}.svg",
            fixed_corr_y=False,
        )
    _write_plotly(
        basic_corr_group_fig,
        out_path / "sst_basic_corr_length_group_boxplot.html",
        out_path / "sst_basic_corr_length_group_boxplot.svg",
    )

    return {
        "summary_df": df,
        "two_min_df": two_min_df,
        "paired_stats_df": paired_stats_df,
        "duration_fig": duration_fig,
        "corr_fig": corr_fig,
        "fr_fig": fr_fig,
        "basic_corr_group_fig": basic_corr_group_fig,
        "minute_full_corr_fig": minute_full_corr_fig,
        "all_first_minute_full_corr_fig": all_first_minute_full_corr_fig,
        "long_short_full_corr_fig": long_short_full_corr_fig,
        "first_half_full_fr_fig": first_half_full_fr_fig,
        "second_half_full_fr_fig": second_half_full_fr_fig,
        "fr_panel_figs": fr_panel_figs,
        "summary_csv": str(summary_csv),
        "two_min_csv": str(two_min_csv),
        "paired_stats_csv": str(paired_stats_csv),
        "linear_fit_csv": str(linear_fit_csv),
        "out_dir": str(out_path),
    }
