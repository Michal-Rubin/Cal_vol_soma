from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal, stats

from .config import Config
from .preprocessing import preprocess_dff

TIME_DOMAIN_FEATURES = [
    "frame_rate_hz",
    "recording_duration_s",
    "trace_median",
    "trace_mad",
    "trace_iqr",
    "dynamic_range_p95_p05",
    "skewness",
    "kurtosis",
    "fast_noise_mad",
    "fast_noise_rms",
    "dynamic_range_to_noise",
    "median_abs_derivative_per_s",
    "derivative_iqr_per_s",
    "drift_slope_per_s",
    "early_late_median_change",
    "outlier_fraction",
    "acf_1e_timescale_s",
    "acf_first_zero_s",
]

PSD_SUMMARY_FEATURES = [
    "relative_power_0p033_0p1_hz",
    "relative_power_0p1_0p5_hz",
    "relative_power_0p5_2_hz",
    "relative_power_2_5_hz",
    "relative_power_5_10_hz",
    "spectral_centroid_hz",
    "spectral_entropy",
    "psd_slope_0p1_2_hz",
]


def psd_bin_columns(config: Config) -> list[str]:
    return [f"psd_bin_{idx:02d}" for idx in range(int(config.psd_n_bins))]


def shared_psd_grid_hz(config: Config) -> np.ndarray:
    return np.geomspace(float(config.psd_fmin_hz), float(config.psd_fmax_hz), int(config.psd_n_bins))


PSD_QC_COLUMNS = [
    "psd_supported",
    "psd_unsupported_reason",
    "psd_valid_duration_s",
    "psd_number_of_valid_segments",
    "psd_window_s_used",
    "psd_frequency_resolution_hz",
    "psd_fmin_hz_used",
    "psd_fmax_hz_used",
    "psd_relative_integral",
]


def _mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanmedian(np.abs(x - np.nanmedian(x))))


def _iqr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.nanpercentile(x, 75) - np.nanpercentile(x, 25))


def _robust_slope(t: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(t) & np.isfinite(y)
    if int(np.sum(ok)) < 3:
        return np.nan
    try:
        return float(stats.theilslopes(y[ok], t[ok]).slope)
    except Exception:
        slope, _intercept = np.polyfit(t[ok], y[ok], 1)
        return float(slope)


def extract_time_domain_features(dff_raw: np.ndarray, dff_detrended: np.ndarray, fs: float, config: Config) -> dict[str, float]:
    raw = np.asarray(dff_raw, dtype=float).ravel()
    detrended = np.asarray(dff_detrended, dtype=float).ravel()
    n = int(min(raw.size, detrended.size))
    raw = raw[:n]
    detrended = detrended[:n]
    fs = float(fs)
    dx = np.diff(detrended)
    dynamic_range = float(np.nanpercentile(detrended, 95) - np.nanpercentile(detrended, 5))
    fast_noise_mad = 1.4826 * _mad(dx) / np.sqrt(2)
    robust_scale = 1.4826 * _mad(detrended) + config.epsilon
    robust_z = (detrended - np.nanmedian(detrended)) / robust_scale
    max_lag = min(int(round(config.acf_max_lag_s * fs)), max(1, n - 1))
    centered = detrended - np.nanmedian(detrended)
    centered = np.where(np.isfinite(centered), centered, 0.0)
    denom = float(np.dot(centered, centered))
    acf = np.full(max_lag + 1, np.nan, dtype=float)
    if denom > 0:
        for lag in range(max_lag + 1):
            acf[lag] = float(np.dot(centered[: n - lag], centered[lag:]) / denom)
    crossing = np.flatnonzero(acf <= 1.0 / np.e)
    zero = np.flatnonzero(acf <= 0)

    return {
        "frame_rate_hz": fs,
        "recording_duration_s": float(n / fs),
        "trace_median": float(np.nanmedian(raw)),
        "trace_mad": float(1.4826 * _mad(detrended)),
        "trace_iqr": _iqr(detrended),
        "dynamic_range_p95_p05": dynamic_range,
        "skewness": float(stats.skew(detrended, nan_policy="omit")),
        "kurtosis": float(stats.kurtosis(detrended, nan_policy="omit")),
        "fast_noise_mad": float(fast_noise_mad),
        "fast_noise_rms": float(np.sqrt(np.nanmean(dx**2)) / np.sqrt(2)) if dx.size else np.nan,
        "dynamic_range_to_noise": float(dynamic_range / (fast_noise_mad + config.epsilon)),
        "median_abs_derivative_per_s": float(np.nanmedian(np.abs(dx)) * fs) if dx.size else np.nan,
        "derivative_iqr_per_s": float(_iqr(dx) * fs) if dx.size else np.nan,
        "drift_slope_per_s": _robust_slope(np.arange(n, dtype=float) / fs, raw),
        "early_late_median_change": float(np.nanmedian(raw[int(0.75 * n) :]) - np.nanmedian(raw[: max(1, int(0.25 * n))])),
        "outlier_fraction": float(np.nanmean(np.abs(robust_z) > config.outlier_robust_z_threshold)),
        "acf_1e_timescale_s": float(crossing[0] / fs) if crossing.size else float(max_lag / fs),
        "acf_first_zero_s": float(zero[0] / fs) if zero.size else np.nan,
    }


def _finite_segments(x: np.ndarray) -> list[tuple[int, int]]:
    finite = np.isfinite(x)
    if not finite.any():
        return []
    edges = np.diff(np.concatenate([[False], finite, [False]]).astype(int))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _unsupported_psd(config: Config, reason: str, valid_duration_s: float, n_valid_segments: int, fs: float) -> dict[str, Any]:
    out: dict[str, Any] = {
        "psd_supported": False,
        "psd_unsupported_reason": reason,
        "psd_valid_duration_s": float(valid_duration_s),
        "psd_number_of_valid_segments": int(n_valid_segments),
        "psd_window_s_used": float(config.psd_welch_window_s),
        "psd_frequency_resolution_hz": float(1.0 / config.psd_welch_window_s),
        "psd_fmin_hz_used": np.nan,
        "psd_fmax_hz_used": min(float(config.psd_fmax_hz), 0.8 * float(fs) / 2.0) if np.isfinite(fs) else np.nan,
        "psd_relative_integral": np.nan,
    }
    for name in PSD_SUMMARY_FEATURES + psd_bin_columns(config):
        out[name] = np.nan
    return out


def extract_psd_features(dff_detrended: np.ndarray, fs: float, config: Config) -> dict[str, Any]:
    x = np.asarray(dff_detrended, dtype=float).ravel()
    fs = float(fs)
    segments = _finite_segments(x)
    valid_duration_s = float(np.sum(np.isfinite(x)) / fs) if np.isfinite(fs) and fs > 0 else 0.0
    n_valid_segments = len(segments)
    if not np.isfinite(fs) or fs < config.psd_min_sampling_rate_hz:
        return _unsupported_psd(config, "sampling_rate_below_minimum", valid_duration_s, n_valid_segments, fs)
    max_supported_hz = 0.8 * fs / 2.0
    if max_supported_hz < config.psd_fmax_hz:
        return _unsupported_psd(config, "fixed_psd_fmax_above_supported_frequency", valid_duration_s, n_valid_segments, fs)
    if valid_duration_s < config.psd_min_valid_duration_s:
        return _unsupported_psd(config, "insufficient_valid_duration", valid_duration_s, n_valid_segments, fs)

    nperseg = int(round(config.psd_welch_window_s * fs))
    noverlap = int(round(config.psd_welch_overlap_fraction * nperseg))
    step = max(1, nperseg - noverlap)
    grid = shared_psd_grid_hz(config)
    segment_powers = []
    segment_weights = []
    for start, stop in segments:
        segment = x[start:stop]
        if segment.size < nperseg:
            continue
        freqs, power = signal.welch(segment, fs=fs, nperseg=nperseg, noverlap=noverlap, detrend="linear")
        keep = (freqs > 0) & (freqs <= max_supported_hz) & np.isfinite(power) & (power >= 0)
        freqs = freqs[keep]
        power = power[keep]
        frequency_resolution = fs / nperseg
        if freqs.size < 2 or grid[0] < freqs[0] - 0.5 * frequency_resolution or grid[-1] > freqs[-1]:
            continue
        interp_power = np.interp(np.log10(grid), np.log10(freqs), power, left=power[0], right=np.nan)
        if np.isfinite(interp_power).all():
            n_windows = 1 + max(0, (segment.size - nperseg) // step)
            segment_powers.append(interp_power)
            segment_weights.append(float(n_windows))
    if not segment_powers:
        return _unsupported_psd(config, "no_contiguous_segment_supports_fixed_psd_grid", valid_duration_s, n_valid_segments, fs)

    raw_power = np.average(np.vstack(segment_powers), axis=0, weights=np.asarray(segment_weights, dtype=float))
    integrated_power = float(np.trapezoid(raw_power, grid))
    relative_power = raw_power / (integrated_power + config.psd_epsilon)
    relative_integral = float(np.trapezoid(relative_power, grid))
    log_relative_power = np.log10(relative_power + config.psd_epsilon)

    def rel_band(lo: float, hi: float) -> float:
        band_grid = np.unique(np.concatenate(([lo, hi], grid[(grid > lo) & (grid < hi)])))
        band_power = np.interp(np.log10(band_grid), np.log10(grid), raw_power)
        return float(np.trapezoid(band_power, band_grid) / (integrated_power + config.psd_epsilon))

    probability = relative_power / (np.sum(relative_power) + config.psd_epsilon)
    log_raw_power = np.log10(raw_power + config.psd_epsilon)
    slope_mask = (grid >= 0.1) & (grid <= 2.0)
    out: dict[str, Any] = {
        "psd_supported": True,
        "psd_unsupported_reason": None,
        "psd_valid_duration_s": valid_duration_s,
        "psd_number_of_valid_segments": n_valid_segments,
        "psd_window_s_used": float(config.psd_welch_window_s),
        "psd_frequency_resolution_hz": float(fs / nperseg),
        "psd_fmin_hz_used": float(grid[0]),
        "psd_fmax_hz_used": float(grid[-1]),
        "psd_relative_integral": relative_integral,
        "relative_power_0p033_0p1_hz": rel_band(config.psd_fmin_hz, 0.1),
        "relative_power_0p1_0p5_hz": rel_band(0.1, 0.5),
        "relative_power_0p5_2_hz": rel_band(0.5, 2.0),
        "relative_power_2_5_hz": rel_band(2.0, 5.0),
        "relative_power_5_10_hz": rel_band(5.0, 10.0),
        "spectral_centroid_hz": float(np.trapezoid(grid * relative_power, grid)),
        "spectral_entropy": float(-np.sum(probability * np.log(probability + config.psd_epsilon)) / np.log(probability.size)),
        "psd_slope_0p1_2_hz": _robust_slope(np.log10(grid[slope_mask]), log_raw_power[slope_mask])
        if int(np.sum(slope_mask)) >= 3
        else np.nan,
    }
    for col, value in zip(psd_bin_columns(config), log_relative_power):
        out[col] = float(value)
    return out


def build_feature_table(recordings: list[dict[str, Any]], config: Config) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in recordings:
        pre = preprocess_dff(rec["dff"], rec["frame_rate_hz"], config)
        td = extract_time_domain_features(pre["dff_raw"], pre["dff_detrended"], rec["frame_rate_hz"], config)
        psd = extract_psd_features(pre["dff_detrended"], rec["frame_rate_hz"], config)
        q = float(rec["Q"])
        row = {
            "recording_id": rec["recording_id"],
            "parent_recording_id": rec.get("parent_recording_id", rec["recording_id"]),
            "segment_id": rec.get("segment_id", "full_recording"),
            "cell_id": rec["cell_id"],
            "animal_id": rec["animal_id"],
            "session_id": rec.get("session_id"),
            "Q": q,
            "Q_clipped": float(np.clip(q, -0.999, 0.999)),
            "zQ": float(np.arctanh(np.clip(q, -0.999, 0.999))),
            "fr_available_diagnostic": rec.get("fr") is not None,
        }
        row.update(td)
        row.update(psd)
        for key, value in pre["flags"].items():
            row[f"preprocess_{key}"] = value
        metadata = rec.get("metadata", {})
        if isinstance(metadata, dict):
            row["source_corrdict_path"] = metadata.get("corrdict_path", "")
            row["source_folder"] = metadata.get("folder", "")
            row["cal_mask_path"] = metadata.get("cal_mask_path", "")
            row["cal_mask_applied"] = metadata.get("cal_mask_applied", False)
            row["cal_mask_invalid_samples"] = metadata.get("cal_mask_invalid_samples", 0)
            row["cal_mask_warning"] = metadata.get("cal_mask_warning", "")
            row["segment_start_s"] = metadata.get("segment_start_s", np.nan)
            row["segment_stop_s"] = metadata.get("segment_stop_s", np.nan)
            row["q_source"] = metadata.get("q_source", "")
        rows.append(row)
    return pd.DataFrame(rows)
