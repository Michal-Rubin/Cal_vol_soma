"""Version 6 compatibility layer for pyramidal complex-spike detection.

This module keeps the proven signal-processing implementation from
``qixin_spike_detection_4`` and replaces the parts whose units or parameter
flow were ambiguous.  Existing v4 imports remain available.

Important v6 unit convention
----------------------------
V6 now uses raw local amplitudes throughout detection.  CS and SS scores are
``raw_peak - raw_local_baseline`` and Vm/plateau amplitudes remain in the same
raw trace units.  Spike-height fitting is retained in the saved output for
diagnostics/SNR compatibility, but it no longer scales detection thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
from scipy import signal

# Re-export the established v4 API.  Corrected functions below intentionally
# replace names imported by this wildcard.
from qixin_spike_detection_4 import *  # noqa: F401,F403
import qixin_spike_detection_4 as _v4


V6_VERSION = "6.0"


@dataclass
class DetectionParameters:
    """Active parameters used by the v6 60-second GUI.

    The historical ``_ratio`` field names are retained for PKL compatibility,
    but in raw V6 they contain raw-amplitude thresholds.
    """

    simple_threshold_cs: float = 6.0
    cs_height_ratio: float = 0.50
    cb_amp_ratio: float = 0.30
    cb_duration_ms: float = 20.0
    min_complex_spikes: int = 2
    max_complex_isi_ms: float = 20.0
    simple_threshold_ss: float = 6.0
    ss_min_height_ratio: float = 0.50
    ss_highpass_hz: float = 100.0

    def validate(self, frame_rate: float = 500.0) -> "DetectionParameters":
        numeric_nonnegative = (
            "simple_threshold_cs", "cs_height_ratio", "cb_amp_ratio",
            "cb_duration_ms", "max_complex_isi_ms", "simple_threshold_ss",
            "ss_min_height_ratio", "ss_highpass_hz",
        )
        for name in numeric_nonnegative:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0; got {value!r}")
        if int(self.min_complex_spikes) < 1:
            raise ValueError("min_complex_spikes must be >= 1")
        if not np.isfinite(frame_rate) or float(frame_rate) <= 0:
            raise ValueError("frame_rate must be finite and > 0")
        nyquist = float(frame_rate) / 2.0
        if not 0 < float(self.ss_highpass_hz) < nyquist:
            raise ValueError(f"ss_highpass_hz must be between 0 and Nyquist ({nyquist:g} Hz)")
        return self

    def to_saved_dict(self, frame_rate: float = 500.0) -> Dict[str, Any]:
        self.validate(frame_rate)
        out = asdict(self)
        # Backward-compatible aliases expected by existing analysis notebooks.
        out.update({
            "threshold": float(self.cs_height_ratio),
            "cb_amp_threshold": float(self.cb_amp_ratio),
            "cb_duration_threshold": float(self.cb_duration_ms),
            "isi_threshold_ms": float(self.max_complex_isi_ms),
            "simple_threshold_ss": float(self.simple_threshold_ss),
            "simple_threshold_cs": float(self.simple_threshold_cs),
            "ss_cap": float(self.ss_min_height_ratio),
            "f_hp": float(self.ss_highpass_hz),
            "simple_f_hp": float(self.ss_highpass_hz),
            "frame_rate": float(frame_rate),
            "normalization": "none_raw_local_amplitude",
            "amplitude_units": "raw_trace_units",
            "raw_amplitude_mode": True,
            "pipeline_version": V6_VERSION,
        })
        return out


def _as_same_length_finite_scale(values: Sequence[float], n: int) -> np.ndarray:
    """Return a positive, finite, length-n normalization vector."""
    scale = np.asarray(values, dtype=float).ravel()
    if scale.size != n:
        raise ValueError(
            "spike_heights_interpolated must have the same length as trace "
            f"({scale.size} != {n})"
        )
    valid = np.isfinite(scale) & (scale > 0)
    if not np.any(valid):
        raise ValueError("spike_heights_interpolated has no finite positive values")
    if not np.all(valid):
        x = np.arange(n)
        scale = scale.copy()
        scale[~valid] = np.interp(x[~valid], x[valid], scale[valid])
    return scale


def median_spike_height(values: Sequence[float], n: Optional[int] = None) -> float:
    """Robust global typical-spike height from the fitted height curve."""
    scale = np.asarray(values, dtype=float).ravel()
    if n is not None and scale.size != int(n):
        raise ValueError(
            "spike_heights_interpolated must have the same length as trace "
            f"({scale.size} != {int(n)})"
        )
    valid = scale[np.isfinite(scale) & (scale > 0)]
    if valid.size == 0:
        raise ValueError("spike_heights_interpolated has no finite positive values")
    return float(np.median(valid))


def normalized_trace(trace: Sequence[float], spike_heights_interpolated: Sequence[float]) -> np.ndarray:
    """Compatibility helper: raw V6 returns the unscaled trace."""
    raw = np.asarray(trace, dtype=float).ravel()
    scale = np.asarray(spike_heights_interpolated, dtype=float).ravel()
    if scale.size != raw.size:
        raise ValueError("spike_heights_interpolated must have the same length as trace")
    return raw.copy()


def local_spike_height_ratios(
    trace: Sequence[float],
    spike_indices: Iterable[int],
    spike_heights_interpolated: Sequence[float],
    baseline_trace: Optional[Sequence[float]] = None,
    baseline_samples: int = 2,
) -> np.ndarray:
    """Raw local amplitude for each requested spike index.

    The historical function name is retained for notebook compatibility.
    """
    raw = np.asarray(trace, dtype=float).ravel()
    scale_values = np.asarray(spike_heights_interpolated, dtype=float).ravel()
    if scale_values.size != raw.size:
        raise ValueError("spike_heights_interpolated must have the same length as trace")
    baseline = raw if baseline_trace is None else np.asarray(baseline_trace, dtype=float).ravel()
    if baseline.size != raw.size:
        raise ValueError("baseline_trace and trace must have the same length")
    indices = np.asarray(list(spike_indices), dtype=int).ravel()
    ratios = np.full(indices.size, np.nan, dtype=float)
    for j, idx in enumerate(indices):
        if idx < 0 or idx >= raw.size:
            continue
        left = max(0, idx - max(1, int(baseline_samples)))
        region = baseline[left:idx]
        local_base = float(np.nanmin(region)) if np.any(np.isfinite(region)) else float(baseline[idx])
        ratios[j] = raw[idx] - local_base
    return ratios


def filter_spikes_by_height_ratio(
    trace: Sequence[float],
    spike_indices: Iterable[int],
    spike_heights_interpolated: Sequence[float],
    minimum_ratio: Optional[float],
    baseline_trace: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Keep spikes whose raw local amplitude meets the raw threshold."""
    indices = np.asarray(list(spike_indices), dtype=int).ravel()
    if minimum_ratio is None:
        return indices
    ratios = local_spike_height_ratios(
        trace, indices, spike_heights_interpolated, baseline_trace=baseline_trace
    )
    return indices[np.isfinite(ratios) & (ratios >= float(minimum_ratio))]


def detect_complex_spikes(
    trace: Sequence[float],
    complex_bursts_dict: Dict[str, Any],
    spike_heights_interpolated: Sequence[float],
    threshold: float | Sequence[float] = 0.25,
    plotflag: bool = False,
):
    """Detect CS peaks using raw peak-minus-raw-baseline amplitude."""
    raw = np.asarray(trace, dtype=float).ravel()
    scale_values = np.asarray(spike_heights_interpolated, dtype=float).ravel()
    if scale_values.size != raw.size:
        raise ValueError("spike_heights_interpolated must have the same length as trace")
    baseline = np.asarray(complex_bursts_dict.get("trace_mf", []), dtype=float).ravel()
    if baseline.size != raw.size:
        raise ValueError("complex_bursts_dict['trace_mf'] must match raw trace length")

    starts = np.asarray(complex_bursts_dict.get("starts", []), dtype=int).ravel()
    ends = np.asarray(complex_bursts_dict.get("ends", []), dtype=int).ravel()
    if starts.size != ends.size:
        raise ValueError("complex burst starts and ends must have equal length")

    thresholds = np.asarray(threshold, dtype=float).ravel()
    if thresholds.size == 0 or np.any(~np.isfinite(thresholds)) or np.any(thresholds < 0):
        raise ValueError("threshold must contain finite non-negative raw amplitudes")

    output = []
    for start, end in zip(starts, ends):
        start = max(0, int(start)); end = min(raw.size - 1, int(end))
        if end < start:
            output.append([]); continue
        peaks, _ = signal.find_peaks(raw[start:end + 1])
        accepted = []
        for position, rel_peak in enumerate(peaks):
            peak = start + int(rel_peak)
            left = max(0, peak - 2)
            region = baseline[left:peak]
            local_base = float(np.nanmin(region)) if np.any(np.isfinite(region)) else float(baseline[peak])
            ratio = raw[peak] - local_base
            cutoff = thresholds[min(position, thresholds.size - 1)]
            if np.isfinite(ratio) and ratio >= cutoff:
                accepted.append(peak)
        output.append(accepted)

    if plotflag:
        # Keep plotting behavior without duplicating the v4 plotting code.
        constant_scale = np.ones(raw.size, dtype=float)
        _v4.detect_complex_spikes(raw, complex_bursts_dict, constant_scale, threshold, plotflag=True)
    return output


def detect_bursts_from_vm(
    trace_idx, spike_heights_interpolated, complex_bursts_dict, all_spikes, fr,
    highpass=1, median_window=11, cb_amp_threshold=0.3,
    cb_duration_threshold=20, isi_threshold_ms=20,
    baseline_subtract=False, baseline_window_ms=20, baseline_percentile=10,
    min_num_spikes=2, merge_SS_ms=None, merge_CB_ms=None, plotflag=False,
    **kwargs,
):
    """V4 Vm classifier in raw units with enforced ISI.

    V4 accepted ``isi_threshold_ms`` but its basic classifier did not use it.
    V6 first runs that established classifier and then demotes any returned
    complex event that has no within-event consecutive-spike ISI at or below
    the requested maximum.
    """
    raw = np.asarray(trace_idx, dtype=float).ravel()
    scale_values = np.asarray(spike_heights_interpolated, dtype=float).ravel()
    if scale_values.size != raw.size:
        raise ValueError("spike_heights_interpolated must have the same length as trace")
    scale = np.ones(raw.size, dtype=float)
    ret = _v4.detect_bursts_from_vm(
        raw, scale, complex_bursts_dict, all_spikes, fr,
        highpass=highpass, median_window=median_window,
        cb_amp_threshold=cb_amp_threshold,
        cb_duration_threshold=cb_duration_threshold,
        isi_threshold_ms=isi_threshold_ms,
        baseline_subtract=baseline_subtract,
        baseline_window_ms=baseline_window_ms,
        baseline_percentile=baseline_percentile,
        min_num_spikes=int(min_num_spikes), merge_SS_ms=merge_SS_ms,
        merge_CB_ms=merge_CB_ms,
    )
    simple, complex_, all_out, trace_snr, vm, metrics, bursts = ret[:7]
    simple = np.asarray(simple, dtype=int)
    complex_ = np.asarray(complex_, dtype=int)
    all_out = np.asarray(all_out, dtype=int)
    starts = np.asarray(bursts.get("starts", []), dtype=int)
    ends = np.asarray(bursts.get("ends", []), dtype=int)
    max_isi_frames = float(isi_threshold_ms) * float(fr) / 1000.0
    keep = []
    demote = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        event_spikes = np.sort(complex_[(complex_ >= start) & (complex_ <= end)])
        has_fast_pair = event_spikes.size >= 2 and np.any(np.diff(event_spikes) <= max_isi_frames)
        if event_spikes.size >= int(min_num_spikes) and has_fast_pair:
            keep.append(i)
        else:
            demote.extend(event_spikes.tolist())
    if demote:
        demote_arr = np.asarray(demote, dtype=int)
        simple = np.unique(np.r_[simple, demote_arr])
        complex_ = complex_[~np.isin(complex_, demote_arr)]
    keep_arr = np.asarray(keep, dtype=int)
    filtered = dict(bursts)
    for key, value in list(filtered.items()):
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] == starts.size:
            filtered[key] = arr[keep_arr]
    if isinstance(metrics, list) and len(metrics) == starts.size:
        metrics = [metrics[i] for i in keep]
    return simple, complex_, all_out, trace_snr, vm, metrics, filtered


def platue_detection(trace_idx, spike_heights_interpolated, *args, **kwargs):
    """Run the established plateau detector in raw trace units.

    The historical function name is intentionally preserved for compatibility.
    """
    raw = np.asarray(trace_idx, dtype=float).ravel()
    scale_values = np.asarray(spike_heights_interpolated, dtype=float).ravel()
    if scale_values.size != raw.size:
        raise ValueError("spike_heights_interpolated must have the same length as trace")
    constant_scale = np.ones(raw.size, dtype=float)
    return _v4.platue_detection(raw, constant_scale, *args, **kwargs)


def parameter_audit() -> Dict[str, Dict[str, str]]:
    """Machine-readable summary used by the notebook and pipeline CSV."""
    return {
        "simple_threshold_cs": {"units": "MAD multiples", "stage": "candidate CS windows"},
        "cs_height_ratio": {"units": "raw local amplitude", "stage": "spikes inside CS windows"},
        "cb_amp_ratio": {"units": "raw Vm amplitude", "stage": "Vm event classification"},
        "cb_duration_ms": {"units": "ms", "stage": "Vm event classification"},
        "min_complex_spikes": {"units": "count", "stage": "Vm event classification"},
        "max_complex_isi_ms": {"units": "ms", "stage": "Vm event classification; enforced in v6"},
        "simple_threshold_ss": {"units": "MAD multiples", "stage": "simple-spike refinement"},
        "ss_min_height_ratio": {"units": "raw local amplitude", "stage": "simple-spike filter"},
        "ss_highpass_hz": {"units": "Hz", "stage": "simple-spike refinement"},
    }
