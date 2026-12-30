from __future__ import annotations

import hashlib
import os
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib

from .config import Config


def _sigma_tag(value: float) -> str:
    return f"{float(value):g}"


def _read_path_column(table: pd.DataFrame) -> str:
    for name in ("Link", "link", "folder", "Folder", "path", "Path"):
        if name in table.columns:
            return name
    raise ValueError("Could not find a path column in SST_Final.csv.")


def _infer_animal_id(folder: str) -> str:
    parts = re.split(r"[\\/]+", str(folder))
    for part in parts:
        if re.match(r"^s?rugc\d+$", part, flags=re.IGNORECASE):
            return part
    return "unknown_animal"


def _infer_session_id(folder: str) -> str | None:
    parts = re.split(r"[\\/]+", str(folder))
    for part in parts:
        if re.search(r"\d{2}-\d{2}-\d{4}", part):
            return part
    return None


def _infer_cell_id(folder: str) -> str:
    text = str(folder).replace("\\", "/")
    match = re.search(r"(fov\d+/cell\d+)", text, flags=re.IGNORECASE)
    if match:
        return f"{_infer_animal_id(folder)}:{match.group(1).lower()}"
    return hashlib.sha1(text.lower().encode("utf-8")).hexdigest()[:12]


def _extract_frame_rate(payload: dict[str, Any]) -> float:
    for key in ("fs_ca", "frame_rate_hz", "cal_sr_hz", "calcium_frame_rate_hz"):
        value = payload.get(key, np.nan)
        try:
            value = float(value)
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
    params = payload.get("params", {})
    if isinstance(params, dict):
        for key in ("fs_ca", "frame_rate_hz", "cal_sr_hz", "calcium_frame_rate_hz"):
            try:
                value = float(params.get(key, np.nan))
                if np.isfinite(value) and value > 0:
                    return value
            except Exception:
                pass
    return np.nan


def _extract_frame_rate_from_row(row: pd.Series) -> float:
    for key in ("CALsr", "calSR", "cal_sr", "frame_rate_hz", "calcium_frame_rate_hz"):
        try:
            value = float(row.get(key, np.nan))
            if np.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
    return np.nan


def _extract_frame_rate_from_time(payload: dict[str, Any], n_samples: int) -> float:
    t_ca = np.asarray(payload.get("t_ca", []), dtype=float).ravel()
    if t_ca.size >= 2:
        dt = np.nanmedian(np.diff(t_ca))
        if np.isfinite(dt) and dt > 0:
            return float(1.0 / dt)
    duration_s = payload.get("recording_duration_s", payload.get("summary_recording_duration_s", np.nan))
    try:
        duration_s = float(duration_s)
        if np.isfinite(duration_s) and duration_s > 0 and n_samples > 1:
            return float(n_samples / duration_s)
    except Exception:
        pass
    return np.nan


def _median_lag_corrdict_path(folder: str, fr_sigma: float, cal_sigma: float) -> str:
    fr_tag = _sigma_tag(fr_sigma)
    cal_tag = _sigma_tag(cal_sigma)
    return os.path.join(folder, f"corrDict_meadianLag_frSm{fr_tag}_calSm{cal_tag}.pkl")


def _recording_cache_path(config: Config) -> Path:
    fr_tag = _sigma_tag(config.corrdict_fr_sigma)
    cal_tag = _sigma_tag(config.corrdict_cal_sigma)
    csv_tag = hashlib.sha1(str(config.sst_final_csv).lower().encode("utf-8")).hexdigest()[:8]
    segment_tag = f"seg{float(config.analysis_segment_duration_s):g}_qseg{int(config.calculate_segment_q)}_lag{int(config.segment_q_use_median_lag)}"
    return Path(config.output_dir) / f"recording_cache_{csv_tag}_{segment_tag}_frSm{fr_tag}_calSm{cal_tag}.joblib"


def _read_bool_mask_csv_fast(path: str) -> np.ndarray:
    values: list[bool] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle):
            token = line.strip().split(",", 1)[0].strip().strip('"').strip("'").lower()
            if line_number == 0 and token in {"mask", "calmask", "cal_mask", "0"}:
                continue
            if token in {"true", "1", "t", "yes"}:
                values.append(True)
            elif token in {"false", "0", "f", "no"}:
                values.append(False)
            elif token:
                try:
                    values.append(bool(float(token)))
                except ValueError as exc:
                    raise ValueError(f"Cannot parse boolean mask value {token!r} in {path}") from exc
    return np.asarray(values, dtype=bool)


def _read_cal_mask(folder: str, n_samples: int) -> tuple[np.ndarray | None, str | None, str | None]:
    for name in ("calMask.csv", "cal_mask.csv", "calciumMask.csv", "calcium_mask.csv"):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            mask = _read_bool_mask_csv_fast(path)
        except Exception as exc:
            return None, path, f"failed_to_read_cal_mask:{exc}"
        if mask.size != n_samples:
            return None, path, f"cal_mask_length_mismatch:{mask.size}_vs_{n_samples}"
        return mask, path, None
    return None, None, "cal_mask_not_found"


def _has_full_valid_segment_after_short_gap_interpolation(segment: np.ndarray, fs: float, config: Config) -> bool:
    finite = np.isfinite(np.asarray(segment, dtype=float))
    if finite.all():
        return True
    max_gap_n = max(0, int(round(float(config.max_gap_s) * float(fs))))
    bad = np.flatnonzero(~finite)
    if bad.size == 0:
        return True
    for group in np.split(bad, np.where(np.diff(bad) > 1)[0] + 1):
        if group.size > max_gap_n:
            return False
    return True


def _pearson_segment_q(ca: np.ndarray, fr: np.ndarray, fs: float, lag_s: float, use_lag: bool) -> float:
    ca = np.asarray(ca, dtype=float).ravel()
    fr = np.asarray(fr, dtype=float).ravel()
    n = min(ca.size, fr.size)
    ca = ca[:n]
    fr = fr[:n]
    lag_n = int(round(float(lag_s) * float(fs))) if use_lag and np.isfinite(lag_s) else 0
    if lag_n > 0:
        ca = ca[lag_n:]
        fr = fr[: ca.size]
    elif lag_n < 0:
        fr = fr[-lag_n:]
        ca = ca[: fr.size]
    ok = np.isfinite(ca) & np.isfinite(fr)
    if int(np.sum(ok)) < 3:
        return np.nan
    if np.nanstd(ca[ok]) <= 0 or np.nanstd(fr[ok]) <= 0:
        return np.nan
    return float(np.corrcoef(ca[ok], fr[ok])[0, 1])


def load_my_recordings(config: Config | None = None) -> list[dict[str, Any]]:
    """Load SST calcium-only segment-Q records from median-lag corrDict PKLs.

    By default, each loaded recording is split into non-overlapping 60-s segments.
    Q is calculated from paired `ca_used` and `fr_on_ca` only for the same segment.
    `fr_on_ca` is never used as a model feature.
    """
    config = config or Config()
    cache_path = _recording_cache_path(config)
    if config.use_recording_cache and not config.force_rebuild_recording_cache and cache_path.exists():
        return joblib.load(cache_path)

    csv_path = Path(config.sst_final_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"SST_Final.csv not found: {csv_path}")
    table = pd.read_csv(csv_path)
    path_col = _read_path_column(table)
    recordings: list[dict[str, Any]] = []

    for _, row in table.iterrows():
        folder = str(row.get(path_col, "")).strip()
        if not folder or folder.lower() == "nan":
            continue
        pkl_path = _median_lag_corrdict_path(folder, config.corrdict_fr_sigma, config.corrdict_cal_sigma)
        if not os.path.isfile(pkl_path):
            continue
        with open(pkl_path, "rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict):
            continue
        dff = np.asarray(payload.get("ca_used", []), dtype=float).ravel()
        q_value = payload.get("pearson_r_meadianLag", payload.get("pearson_r", np.nan))
        try:
            q_value = float(q_value)
        except Exception:
            q_value = np.nan
        fs = _extract_frame_rate(payload)
        if not np.isfinite(fs):
            fs = _extract_frame_rate_from_row(row)
        if not np.isfinite(fs):
            fs = _extract_frame_rate_from_time(payload, dff.size)
        fr_on_ca = np.asarray(payload.get("fr_on_ca", []), dtype=float).ravel() if "fr_on_ca" in payload else None
        if dff.size == 0 or not np.isfinite(fs):
            continue

        recording_id = hashlib.sha1(pkl_path.lower().encode("utf-8")).hexdigest()[:16]
        cal_mask, cal_mask_path, cal_mask_warning = _read_cal_mask(folder, dff.size)
        cal_mask_applied = cal_mask is not None
        cal_mask_invalid_samples = 0
        if cal_mask is not None:
            cal_mask_invalid_samples = int(np.sum(~cal_mask))
            dff = dff.copy()
            dff[~cal_mask] = np.nan

        parent_recording_id = hashlib.sha1(pkl_path.lower().encode("utf-8")).hexdigest()[:16]
        lag_s = payload.get("median_lag_s", payload.get("meadian_lag_s", np.nan))
        metadata = {
            "folder": folder,
            "corrdict_path": pkl_path,
            "corrdict_fr_sigma": float(config.corrdict_fr_sigma),
            "corrdict_cal_sigma": float(config.corrdict_cal_sigma),
            "median_lag_s": lag_s,
            "cal_mask_path": cal_mask_path or "",
            "cal_mask_applied": cal_mask_applied,
            "cal_mask_invalid_samples": cal_mask_invalid_samples,
            "cal_mask_warning": cal_mask_warning,
        }
        cell_id = _infer_cell_id(folder)
        animal_id = _infer_animal_id(folder)
        session_id = _infer_session_id(folder)
        segment_n = int(round(float(config.analysis_segment_duration_s) * fs))
        if config.calculate_segment_q:
            if fr_on_ca is None or fr_on_ca.size == 0 or segment_n <= 0:
                continue
            n_available = min(dff.size, fr_on_ca.size)
            n_segments = n_available // segment_n
            for segment_idx in range(n_segments):
                start = segment_idx * segment_n
                stop = start + segment_n
                dff_segment = dff[start:stop]
                if not _has_full_valid_segment_after_short_gap_interpolation(dff_segment, fs, config):
                    continue
                q_segment = _pearson_segment_q(
                    dff_segment,
                    fr_on_ca[start:stop],
                    fs,
                    float(lag_s) if np.isfinite(float(lag_s)) else 0.0,
                    config.segment_q_use_median_lag,
                )
                if not np.isfinite(q_segment):
                    continue
                segment_metadata = dict(metadata)
                segment_metadata.update(
                    {
                        "parent_recording_id": parent_recording_id,
                        "segment_id": f"segment_{segment_idx:02d}",
                        "segment_start_s": float(start / fs),
                        "segment_stop_s": float(stop / fs),
                        "q_source": "segment_ca_fr_corr_median_lag" if config.segment_q_use_median_lag else "segment_ca_fr_corr_zero_lag",
                    }
                )
                recordings.append(
                    {
                        "recording_id": f"{parent_recording_id}_seg{segment_idx:02d}",
                        "parent_recording_id": parent_recording_id,
                        "segment_id": f"segment_{segment_idx:02d}",
                        "cell_id": cell_id,
                        "animal_id": animal_id,
                        "session_id": session_id,
                        "frame_rate_hz": fs,
                        "dff": dff_segment,
                        "Q": q_segment,
                        "fr": fr_on_ca[start:stop],
                        "metadata": segment_metadata,
                    }
                )
        elif np.isfinite(q_value):
            recordings.append(
                {
                    "recording_id": parent_recording_id,
                    "parent_recording_id": parent_recording_id,
                    "segment_id": "full_recording",
                    "cell_id": cell_id,
                    "animal_id": animal_id,
                    "session_id": session_id,
                    "frame_rate_hz": fs,
                    "dff": dff,
                    "Q": q_value,
                    "fr": fr_on_ca,
                    "metadata": metadata,
                }
            )
    if config.use_recording_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(recordings, cache_path)
    return recordings


def _interpolate_short_nan_gaps(values: np.ndarray, fs: float, max_gap_s: float) -> tuple[np.ndarray, dict[str, Any]]:
    x = np.asarray(values, dtype=float).ravel().copy()
    finite = np.isfinite(x)
    flags: dict[str, Any] = {
        "nan_fraction": float(np.mean(~finite)) if x.size else np.nan,
        "has_long_nan_gap": False,
        "n_interpolated_samples": 0,
    }
    if finite.all():
        return x, flags
    if not finite.any():
        raise ValueError("dff contains no finite samples.")
    max_gap_n = int(round(float(max_gap_s) * float(fs)))
    max_gap_n = max(max_gap_n, 0)
    bad = np.flatnonzero(~finite)
    groups = np.split(bad, np.where(np.diff(bad) > 1)[0] + 1)
    for group in groups:
        if group.size <= max_gap_n:
            flags["n_interpolated_samples"] += int(group.size)
        else:
            flags["has_long_nan_gap"] = True
    idx = np.arange(x.size)
    x[~finite] = np.interp(idx[~finite], idx[finite], x[finite])
    for group in groups:
        if group.size > max_gap_n:
            x[group] = np.nan
    return x, flags


def preprocess_dff(dff: np.ndarray, fs: float, config: Config) -> dict[str, Any]:
    x = np.asarray(dff, dtype=float).ravel()
    if x.ndim != 1 or x.size < 2:
        raise ValueError("dff must be a 1D array with at least two samples.")
    fs = float(fs)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("frame rate must be finite and positive.")
    duration_s = float(x.size / fs)
    dff_raw, nan_flags = _interpolate_short_nan_gaps(x, fs, config.max_gap_s)

    baseline_window_s = config.baseline_window_s if duration_s >= config.baseline_window_s else config.min_baseline_window_s
    baseline_window_n = max(3, int(round(float(baseline_window_s) * fs)))
    baseline = (
        pd.Series(dff_raw)
        .rolling(window=baseline_window_n, center=True, min_periods=max(3, baseline_window_n // 4))
        .quantile(0.10)
        .interpolate(limit_direction="both")
        .to_numpy(float)
    )
    dff_detrended = dff_raw - baseline
    flags = {
        "recording_duration_s": duration_s,
        "short_recording": bool(duration_s < config.min_recording_duration_s),
        "baseline_window_s_used": float(baseline_window_s),
        **nan_flags,
    }
    return {
        "dff_raw": dff_raw,
        "dff_detrended": dff_detrended,
        "baseline": baseline,
        "flags": flags,
    }
