"""Version 7 two-round spike and complex-burst detector.

The detector follows the algorithmic structure used by the current miniVI
manual-spike application while retaining the output conventions needed by
Michal's chunked matplotlib GUI and downstream PKL cells.

Key conventions
---------------
* First-round high-pass peaks provide the spikes used to estimate spike height
  and identify the first-round Vm/complex-burst windows.
* Second-round MAD thresholds are estimated with those windows excluded from
  the noise statistics, while SS candidates may still be detected everywhere.
* Second-round Vm windows are built from the refined SS candidates, then the
  lower CS threshold is applied only inside those windows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

# Preserve downstream helpers (plateau detection, plotting, etc.).  The new
# detector below does not call the inherited v4/v6 spike-classification path.
from qixin_spike_detection_6 import *  # noqa: F401,F403


V7_VERSION = "7.0"


@dataclass
class GitStyleDetectionParameters:
    """Parameters exposed by the v7 GUI plus documented fixed preprocessing."""

    first_round_threshold_mad: float = 4.0
    second_round_ss_threshold_mad: float = 5.0
    second_round_cs_threshold_mad: float = 4.0
    second_round_simple_min_height_fraction: float = 0.9
    spike_highpass_hz: float = 20.0
    cb_amp_ratio: float = 0.6
    cb_duration_ms: float = 20.0
    cb_min_spikes: int = 2
    cb_max_isi_ms: Optional[float] = None

    baseline_window_s: float = 10.0
    spike_baseline_window_ms: float = 51.0
    segment_duration_s: float = 120.0
    vm_median_window_ms: float = 21.0
    vm_crossing_ratio: float = 0.15
    height_isolation_isi_ms: float = 20.0
    min_isolated_spikes_for_height: int = 5
    find_peak_distance_frames: int = 2

    def validate(self, frame_rate: float) -> "GitStyleDetectionParameters":
        nonnegative = (
            "first_round_threshold_mad", "second_round_ss_threshold_mad",
            "second_round_cs_threshold_mad",
            "second_round_simple_min_height_fraction", "cb_amp_ratio",
            "cb_duration_ms", "vm_crossing_ratio", "height_isolation_isi_ms",
        )
        for name in nonnegative:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0; got {value!r}")
        if not np.isfinite(frame_rate) or float(frame_rate) <= 0:
            raise ValueError("frame_rate must be finite and > 0")
        if not 0 < float(self.spike_highpass_hz) < float(frame_rate) / 2.0:
            raise ValueError("spike_highpass_hz must be between 0 and Nyquist")
        if int(self.cb_min_spikes) < 0:
            raise ValueError("cb_min_spikes must be >= 0")
        if self.cb_max_isi_ms is not None:
            value = float(self.cb_max_isi_ms)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("cb_max_isi_ms must be None or finite and > 0")
        if int(self.min_isolated_spikes_for_height) < 1:
            raise ValueError("min_isolated_spikes_for_height must be >= 1")
        return self

    def to_saved_dict(self, frame_rate: float) -> dict[str, Any]:
        self.validate(frame_rate)
        out = asdict(self)
        out.update({
            "pipeline_version": V7_VERSION,
            "algorithm": "qixin_step4_two_round_ss_all_refine_cb_true_cs",
            "normalization": "same-unit raw amplitude / segment typical spike height",
            "frame_rate": float(frame_rate),
            # Backward-compatible aliases used by older summary scripts.
            "simple_threshold_cs": float(self.first_round_threshold_mad),
            "simple_threshold_ss": float(self.second_round_ss_threshold_mad),
            "threshold": float(self.second_round_cs_threshold_mad),
            "ss_cap": float(self.second_round_simple_min_height_fraction),
            "f_hp": float(self.spike_highpass_hz),
            "simple_f_hp": float(self.spike_highpass_hz),
            "cb_amp_threshold": float(self.cb_amp_ratio),
            "cb_duration_threshold": float(self.cb_duration_ms),
            "min_complex_spikes": int(self.cb_min_spikes),
            "isi_threshold_ms": self.cb_max_isi_ms,
            "simple_spike_height_filter_enabled": True,
            "simple_spike_rule": "second-round HP threshold, then local height >= ss_cap * segment spike height",
            "complex_spike_rule": "second-round CS HP threshold inside second-round true/putative CB windows",
            "detection_order": "ss_all_refine_cb_true_cs",
        })
        return out


def _finite_fill(values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float).reshape(-1)
    missing = ~np.isfinite(values)
    if values.size == 0:
        return values.copy(), missing
    if np.all(missing):
        return np.zeros(values.size, dtype=float), missing
    filled = values.copy()
    x = np.arange(values.size)
    filled[missing] = np.interp(x[missing], x[~missing], filled[~missing])
    return filled, missing


def _odd_frames(duration: float, frame_rate: float, *, milliseconds: bool = False) -> int:
    seconds = float(duration) / 1000.0 if milliseconds else float(duration)
    frames = max(1, int(round(seconds * float(frame_rate))))
    return frames if frames % 2 == 1 else frames + 1


def _median_baseline_subtract(
    trace: Sequence[float], frame_rate: float, duration: float, *, milliseconds: bool = False,
) -> np.ndarray:
    filled, missing = _finite_fill(trace)
    if filled.size == 0:
        return filled
    result = np.asarray(trace, dtype=float).reshape(-1) - median_filter(
        filled, size=_odd_frames(duration, frame_rate, milliseconds=milliseconds), mode="nearest"
    )
    result[missing] = np.nan
    return result


def _highpass(trace: Sequence[float], frame_rate: float, cutoff_hz: float) -> np.ndarray:
    trace = np.asarray(trace, dtype=float).reshape(-1)
    filled, missing = _finite_fill(trace)
    if filled.size < 32:
        return trace.copy()
    sos = signal.butter(3, float(cutoff_hz), btype="highpass", fs=float(frame_rate), output="sos")
    try:
        filtered = signal.sosfiltfilt(sos, filled)
    except ValueError:
        filtered = signal.sosfilt(sos, filled)
    filtered[missing] = np.nan
    return filtered


def _segment_bounds(n: int, frame_rate: float, segment_duration_s: float) -> list[tuple[int, int]]:
    width = max(1, int(round(float(frame_rate) * float(segment_duration_s))))
    return [(start, min(n, start + width)) for start in range(0, n, width)]


def _segment_thresholds(
    trace_hp: np.ndarray,
    bounds: list[tuple[int, int]],
    multiplier: float,
    exclusion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    thresholds = np.full(len(bounds), np.nan, dtype=float)
    for segment_index, (start, end) in enumerate(bounds):
        values = np.asarray(trace_hp[start:end], dtype=float)
        valid = np.isfinite(values)
        if exclusion_mask is not None:
            valid &= ~np.asarray(exclusion_mask[start:end], dtype=bool)
        stats = values[valid]
        if stats.size == 0:
            stats = values[np.isfinite(values)]
        if stats.size == 0:
            continue
        center = float(np.median(stats))
        mad = float(np.median(np.abs(stats - center)))
        thresholds[segment_index] = center + float(multiplier) * mad
    return thresholds


def _detect_peaks(
    trace_hp: np.ndarray,
    bounds: list[tuple[int, int]],
    thresholds: np.ndarray,
    distance: int,
    allowed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    found: list[np.ndarray] = []
    for segment_index, (start, end) in enumerate(bounds):
        if segment_index >= len(thresholds) or not np.isfinite(thresholds[segment_index]):
            continue
        values = np.asarray(trace_hp[start:end], dtype=float).copy()
        valid = np.isfinite(values)
        if allowed_mask is not None:
            valid &= np.asarray(allowed_mask[start:end], dtype=bool)
        values[~valid] = -np.inf
        peaks, _ = signal.find_peaks(
            values, height=float(thresholds[segment_index]), distance=max(1, int(distance))
        )
        if peaks.size:
            found.append(peaks.astype(np.int64) + int(start))
    if not found:
        return np.array([], dtype=np.int64)
    return np.sort(np.unique(np.concatenate(found).astype(np.int64)))


def _local_height(trace: np.ndarray, spike: int, baseline_points: int = 3) -> float:
    spike = int(spike)
    if spike < 0 or spike >= trace.size or not np.isfinite(trace[spike]):
        return float("nan")
    start = max(0, spike - max(1, int(baseline_points)))
    baseline_values = trace[start:spike]
    baseline_values = baseline_values[np.isfinite(baseline_values)]
    if baseline_values.size == 0:
        return float("nan")
    return float(trace[spike] - np.min(baseline_values))


def _isolated_spikes(spikes: np.ndarray, frame_rate: float, isi_ms: float) -> np.ndarray:
    spikes = np.sort(np.unique(np.asarray(spikes, dtype=np.int64)))
    if spikes.size <= 1:
        return spikes
    gap = float(isi_ms) * float(frame_rate) / 1000.0
    diffs = np.diff(spikes).astype(float)
    before = np.r_[np.inf, diffs]
    after = np.r_[diffs, np.inf]
    return spikes[(before > gap) & (after > gap)]


def _segment_spike_heights(
    trace: np.ndarray,
    spikes: np.ndarray,
    bounds: list[tuple[int, int]],
    frame_rate: float,
    params: GitStyleDetectionParameters,
) -> tuple[np.ndarray, np.ndarray]:
    heights = np.full(len(bounds), np.nan, dtype=float)
    counts = np.zeros(len(bounds), dtype=np.int64)
    last_valid = float("nan")
    for index, (start, end) in enumerate(bounds):
        local = spikes[(spikes >= start) & (spikes < end)]
        isolated = _isolated_spikes(local, frame_rate, params.height_isolation_isi_ms)
        counts[index] = isolated.size
        measured = np.asarray([_local_height(trace, spike) for spike in isolated], dtype=float)
        measured = measured[np.isfinite(measured) & (measured > 0)]
        # Upstream step4 uses a strict "more than minimum" test (default 5,
        # therefore at least 6 eligible spikes are required).
        if measured.size > int(params.min_isolated_spikes_for_height):
            last_valid = float(np.mean(measured))
        heights[index] = last_valid

    valid = heights[np.isfinite(heights) & (heights > 0)]
    if valid.size:
        fallback = float(np.median(valid))
    else:
        all_measured = np.asarray([_local_height(trace, spike) for spike in spikes], dtype=float)
        all_measured = all_measured[np.isfinite(all_measured) & (all_measured > 0)]
        if all_measured.size:
            fallback = float(np.median(all_measured))
        else:
            finite = trace[np.isfinite(trace)]
            fallback = float(np.percentile(np.abs(finite - np.median(finite)), 95)) if finite.size else 1.0
    if not np.isfinite(fallback) or fallback <= 1e-12:
        fallback = 1.0
    heights[~np.isfinite(heights) | (heights <= 0)] = fallback
    return heights, counts


def _contiguous_windows(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    transitions = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(transitions == 1) + 1)
    ends = list(np.flatnonzero(transitions == -1))
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(mask.size - 1)
    return [(int(start), int(end)) for start, end in zip(starts, ends) if end >= start]


def _vm_candidates_from_mad(
    trace: np.ndarray,
    bounds: list[tuple[int, int]],
    frame_rate: float,
    threshold_mad: float,
    minimum_duration_ms: float,
    median_window_ms: float = 21.0,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Find sustained positive Vm events before detecting their spikes."""
    vm = np.full(trace.size, np.nan, dtype=float)
    thresholds = np.full(len(bounds), np.nan, dtype=float)
    events: list[dict[str, Any]] = []
    vm_window = _odd_frames(median_window_ms, frame_rate, milliseconds=True)

    for segment_index, (start, end) in enumerate(bounds):
        segment = np.asarray(trace[start:end], dtype=float)
        filled, missing = _finite_fill(segment)
        segment_vm = median_filter(filled, size=vm_window, mode="nearest")
        segment_vm[missing] = np.nan
        vm[start:end] = segment_vm

        finite = segment_vm[np.isfinite(segment_vm)]
        if finite.size == 0:
            continue
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center)))
        if not np.isfinite(mad) or mad <= 1e-12:
            continue
        threshold = center + float(threshold_mad) * mad
        thresholds[segment_index] = threshold
        above = np.isfinite(segment_vm) & (segment_vm >= threshold)

        for local_start, local_end in _contiguous_windows(above):
            duration_ms = float(local_end - local_start + 1) * 1000.0 / float(frame_rate)
            if duration_ms < float(minimum_duration_ms):
                continue
            window = segment_vm[local_start:local_end + 1]
            peak_local = int(np.nanargmax(window))
            events.append({
                "start": int(start + local_start),
                "end": int(start + local_end),
                "loc": int(start + local_start + peak_local),
                "amplitude_mad": float((np.nanmax(window) - center) / mad),
                "duration_ms": duration_ms,
                "segment_index": int(segment_index),
            })

    return vm, events, thresholds


def _vm_candidates(
    trace: np.ndarray,
    spikes: np.ndarray,
    bounds: list[tuple[int, int]],
    segment_heights: np.ndarray,
    frame_rate: float,
    params: GitStyleDetectionParameters,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    vm = np.full(trace.size, np.nan, dtype=float)
    events: list[dict[str, Any]] = []
    vm_window = _odd_frames(params.vm_median_window_ms, frame_rate, milliseconds=True)
    for segment_index, (start, end) in enumerate(bounds):
        segment = np.asarray(trace[start:end], dtype=float)
        filled, missing = _finite_fill(segment)
        segment_vm = median_filter(filled, size=vm_window, mode="nearest")
        segment_vm[missing] = np.nan
        vm[start:end] = segment_vm
        finite_vm = segment_vm[np.isfinite(segment_vm)]
        if finite_vm.size == 0:
            continue
        center = float(np.median(finite_vm))
        height = float(segment_heights[segment_index])
        normalized = (segment_vm - center) / height
        normalized_finite = np.where(np.isfinite(normalized), normalized, -np.inf)
        for local_start, local_end in _contiguous_windows(normalized_finite > params.vm_crossing_ratio):
            window = normalized_finite[local_start:local_end + 1]
            if window.size == 0:
                continue
            amplitude = float(np.max(window))
            duration_ms = float(local_end - local_start + 1) * 1000.0 / float(frame_rate)
            if amplitude < params.cb_amp_ratio or duration_ms < params.cb_duration_ms:
                continue
            global_start = start + local_start
            global_end = start + local_end
            input_spikes = spikes[(spikes >= global_start) & (spikes <= global_end)]
            events.append({
                "start": global_start,
                "end": global_end,
                "loc": start + local_start + int(np.argmax(window)),
                "amplitude": amplitude,
                "duration_ms": duration_ms,
                "segment_index": segment_index,
                "input_spikes": input_spikes,
            })
    return vm, events


def _window_mask(n: int, events: Iterable[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros(int(n), dtype=bool)
    for event in events:
        start = max(0, int(event["start"]))
        end = min(int(n) - 1, int(event["end"]))
        if end >= start:
            mask[start:end + 1] = True
    return mask


def _filter_by_segment_height(
    trace: np.ndarray,
    spikes: np.ndarray,
    bounds: list[tuple[int, int]],
    segment_heights: np.ndarray,
    minimum_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    kept: list[int] = []
    removed: list[int] = []
    for spike in np.asarray(spikes, dtype=np.int64):
        segment_index = next((i for i, (start, end) in enumerate(bounds) if start <= spike < end), None)
        if segment_index is None:
            continue
        height = _local_height(trace, int(spike))
        ratio = height / float(segment_heights[segment_index])
        (kept if np.isfinite(ratio) and ratio >= float(minimum_fraction) else removed).append(int(spike))
    return np.asarray(kept, dtype=np.int64), np.asarray(removed, dtype=np.int64)


def detect_spikes_two_round(
    trace: Sequence[float],
    frame_rate: float,
    params: GitStyleDetectionParameters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the complete v7 detector and return GUI/downstream-compatible arrays."""
    if params is None:
        params = GitStyleDetectionParameters()
    elif isinstance(params, dict):
        params = GitStyleDetectionParameters(**params)
    params.validate(frame_rate)

    raw = np.asarray(trace, dtype=float).reshape(-1)
    analysis_trace = _median_baseline_subtract(raw, frame_rate, params.baseline_window_s)
    spike_trace = _median_baseline_subtract(
        analysis_trace, frame_rate, params.spike_baseline_window_ms, milliseconds=True
    )
    trace_hp = _highpass(spike_trace, frame_rate, params.spike_highpass_hz)
    bounds = _segment_bounds(raw.size, frame_rate, params.segment_duration_s)

    # 1) Qixin step4 first round: detect HP peaks throughout each segment.
    first_thresholds = _segment_thresholds(
        trace_hp, bounds, params.first_round_threshold_mad
    )
    first_spikes = _detect_peaks(
        trace_hp, bounds, first_thresholds, params.find_peak_distance_frames
    )

    # First-round spikes define the segment spike-height scale and the first
    # Vm/complex-burst windows. All quantities remain in baseline-subtracted
    # raw units until the explicit division by segment spike height.
    segment_heights, height_counts = _segment_spike_heights(
        analysis_trace, first_spikes, bounds, frame_rate, params
    )
    _first_vm, first_events = _vm_candidates(
        analysis_trace, first_spikes, bounds, segment_heights, frame_rate, params
    )
    first_mask = _window_mask(raw.size, first_events)

    # 2) Qixin step4 second-round thresholds: exclude first-round CB windows
    # from median/MAD estimation, but allow SS detection at every finite sample.
    ss_thresholds = _segment_thresholds(
        trace_hp, bounds, params.second_round_ss_threshold_mad,
        exclusion_mask=first_mask,
    )
    cs_thresholds = _segment_thresholds(
        trace_hp, bounds, params.second_round_cs_threshold_mad,
        exclusion_mask=first_mask,
    )

    # 3) Detect SS everywhere, then apply the linked notebook's optional
    # local-height refinement (enabled there with a default fraction of 0.9).
    second_ss_unfiltered = _detect_peaks(
        trace_hp, bounds, ss_thresholds, params.find_peak_distance_frames
    )
    second_ss, removed_ss = _filter_by_segment_height(
        analysis_trace, second_ss_unfiltered, bounds, segment_heights,
        params.second_round_simple_min_height_fraction,
    )

    # 4) Recompute Vm/CB candidates from refined second-round SS. The lower CS
    # HP threshold is used only inside these putative CB windows.
    vm, candidate_events = _vm_candidates(
        analysis_trace, second_ss, bounds, segment_heights, frame_rate, params
    )
    candidate_mask = _window_mask(raw.size, candidate_events)
    # The app then recomputes the displayed/final thresholds with the
    # second-round true + failed amp/duration windows excluded from statistics.
    final_ss_thresholds = _segment_thresholds(
        trace_hp, bounds, params.second_round_ss_threshold_mad,
        exclusion_mask=candidate_mask,
    )
    final_cs_thresholds = _segment_thresholds(
        trace_hp, bounds, params.second_round_cs_threshold_mad,
        exclusion_mask=candidate_mask,
    )
    candidate_cs = _detect_peaks(
        trace_hp, bounds, final_cs_thresholds, params.find_peak_distance_frames,
        allowed_mask=candidate_mask,
    )
    if removed_ss.size:
        candidate_cs = candidate_cs[~np.isin(candidate_cs, removed_ss)]

    accepted_events: list[dict[str, Any]] = []
    accepted_complex: list[int] = []
    max_isi_frames = (
        None if params.cb_max_isi_ms is None
        else float(params.cb_max_isi_ms) * float(frame_rate) / 1000.0
    )
    for event in candidate_events:
        event_spikes = candidate_cs[
            (candidate_cs >= int(event["start"])) & (candidate_cs <= int(event["end"]))
        ]
        enough_spikes = event_spikes.size >= int(params.cb_min_spikes)
        fast_enough = True
        if max_isi_frames is not None:
            fast_enough = event_spikes.size >= 2 and bool(np.any(np.diff(event_spikes) <= max_isi_frames))
        if not (enough_spikes and fast_enough):
            continue
        saved_event = dict(event)
        saved_event["spikes"] = event_spikes.astype(np.int64)
        saved_event["n_spikes"] = int(event_spikes.size)
        accepted_events.append(saved_event)
        accepted_complex.extend(event_spikes.tolist())

    complex_spikes = np.sort(np.unique(np.asarray(accepted_complex, dtype=np.int64)))
    accepted_mask = _window_mask(raw.size, accepted_events)
    # High-threshold peaks in rejected Vm candidates remain eligible as simple.
    # Only peaks inside accepted complex events are removed from the SS list.
    simple_spikes = second_ss[~accepted_mask[second_ss]] if second_ss.size else second_ss
    all_spikes = np.sort(np.unique(np.r_[simple_spikes, complex_spikes]).astype(np.int64))

    per_sample_height = np.full(raw.size, np.nan, dtype=float)
    vm_normalized = np.full(raw.size, np.nan, dtype=float)
    trace_normalized = np.full(raw.size, np.nan, dtype=float)
    for segment_index, (start, end) in enumerate(bounds):
        height = float(segment_heights[segment_index])
        center_values = vm[start:end]
        center_values = center_values[np.isfinite(center_values)]
        center = float(np.median(center_values)) if center_values.size else 0.0
        per_sample_height[start:end] = height
        vm_normalized[start:end] = (vm[start:end] - center) / height
        trace_normalized[start:end] = (analysis_trace[start:end] - center) / height

    bursts = {
        "starts": np.asarray([event["start"] for event in accepted_events], dtype=np.int64),
        "ends": np.asarray([event["end"] for event in accepted_events], dtype=np.int64),
        "locs": np.asarray([event["loc"] for event in accepted_events], dtype=np.int64),
        "amplitudes": np.asarray([event["amplitude"] for event in accepted_events], dtype=float),
        "durations_ms": np.asarray([event["duration_ms"] for event in accepted_events], dtype=float),
        "n_spikes": np.asarray([event["n_spikes"] for event in accepted_events], dtype=np.int64),
        "segment_indices": np.asarray([event["segment_index"] for event in accepted_events], dtype=np.int64),
        "trace_mf": vm.copy(),
    }
    metrics = [
        {
            "start": int(event["start"]), "end": int(event["end"]),
            "duration_ms": float(event["duration_ms"]),
            "peak_amp": float(event["amplitude"]),
            "n_spikes": int(event["n_spikes"]), "is_complex": True,
        }
        for event in accepted_events
    ]
    return {
        "pipeline_version": V7_VERSION,
        "detection_params": params.to_saved_dict(frame_rate),
        "trace": analysis_trace,
        "trace_hp": trace_hp,
        "trace_normalized": trace_normalized,
        "vm": vm,
        "vm_normalized": vm_normalized,
        "first_round_spikes": first_spikes,
        "first_round_complex_bursts": first_events,
        "second_round_unfiltered_simple_spikes": second_ss_unfiltered,
        "removed_simple_spikes": removed_ss,
        "simple_spikes": simple_spikes,
        "complex_spikes": complex_spikes,
        "all_spikes": all_spikes,
        "complex_bursts": bursts,
        "burst_metrics": metrics,
        "segment_bounds": bounds,
        "segment_spike_heights": segment_heights,
        "segment_spike_height_counts": height_counts,
        "spike_heights": per_sample_height,
        "spike_snr": trace_normalized,
        "first_round_thresholds": first_thresholds,
        "second_round_ss_thresholds": final_ss_thresholds,
        "second_round_cs_thresholds": final_cs_thresholds,
    }


def parameter_audit_v7() -> dict[str, dict[str, str]]:
    return {
        "first_round_threshold_mad": {"units": "high-pass raw MAD multiples", "stage": "first-round all-spike detection"},
        "second_round_ss_threshold_mad": {"units": "high-pass raw MAD multiples", "stage": "second-round SS detection everywhere"},
        "second_round_cs_threshold_mad": {"units": "high-pass raw MAD multiples", "stage": "second-round CS detection inside putative CB windows"},
        "second_round_simple_min_height_fraction": {"units": "fraction of segment spike height", "stage": "second-round SS height refinement"},
        "spike_highpass_hz": {"units": "Hz", "stage": "both detection rounds"},
        "cb_amp_ratio": {"units": "fraction of segment spike height", "stage": "Vm/CB amplitude acceptance"},
        "cb_duration_ms": {"units": "ms", "stage": "Vm-window acceptance"},
        "cb_min_spikes": {"units": "count", "stage": "final complex-event acceptance"},
        "cb_max_isi_ms": {"units": "ms or None", "stage": "optional final fast-pair requirement"},
    }
