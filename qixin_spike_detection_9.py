"""V9 complex- and simple-spike detection.

Detection order:
1. Find positive regions in a 30-ms median-filtered trace.
2. Detect high-pass peaks inside those regions with threshold m.
3. Interpolate those regions, subtract a 30-ms median filter, then detect
   ordinary spikes with threshold l.

Inside-region spikes use a fixed 100-Hz high-pass filter. Outside simple
spikes use 30-ms median subtraction. Both thresholds use a centered
60-second rolling median plus a multiple of the filtered-trace SD. All
means, medians, SDs, percentile baselines, and median spike heights are
calculated independently inside each parameter chunk.
"""

from __future__ import annotations

import copy
import os
import pickle
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, Slider
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt


LOWPASS_HZ = 20.0
COMPLEX_MEDIAN_FILTER_MS = 30.0
SIMPLE_MEDIAN_FILTER_MS = 30.0
HIGHPASS_HZ = 100.0
ROLLING_MEDIAN_S = 60.0


@dataclass
class V9Params:
    k_complex: float = 2.0
    k2_classify_complex: float = 3.0
    m_inside: float = 2.0
    l_outside: float = 3.0
    r_outside_height: float = 0.5
    cb_duration_ms: float = 20.0


def _coerce_v9_params(value=None):
    if isinstance(value, V9Params):
        return copy.deepcopy(value)
    data = value if isinstance(value, dict) else {}
    allowed = V9Params.__dataclass_fields__.keys()
    return V9Params(**{key: data[key] for key in allowed if key in data})


def _finite_trace(trace):
    raw = np.asarray(trace, dtype=float).ravel()
    x = raw.copy()
    good = np.isfinite(x)
    if not np.any(good):
        return raw, np.zeros_like(raw)
    if not np.all(good):
        x[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), x[good])
    return raw, x


def _read_numeric_csv_1d(path):
    """Read a one-dimensional CSV while safely ignoring text headers."""
    values = pd.read_csv(path).to_numpy().ravel()
    numeric = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    return numeric.to_numpy(dtype=float)


def _read_mask_csv_1d(path):
    """Read masks saved as True/False strings or numeric zero/one values."""
    values = pd.read_csv(path, dtype=str).to_numpy().ravel()
    parsed = []
    for value in values:
        text = str(value).strip().lower()
        if text in {'true', 't', 'yes'}:
            parsed.append(True)
        elif text in {'false', 'f', 'no'}:
            parsed.append(False)
        else:
            try:
                parsed.append(bool(float(text)))
            except (TypeError, ValueError):
                # Ignore column headers such as "mask".
                continue
    return np.asarray(parsed, dtype=bool)


def _filter(x, frame_rate, cutoff_hz, kind, order=3):
    x = np.asarray(x, dtype=float)
    if x.size < 16:
        return x.copy()
    nyquist = 0.5 * float(frame_rate)
    cutoff = min(float(cutoff_hz), 0.95 * nyquist)
    if cutoff <= 0:
        raise ValueError('Filter cutoff must be positive')
    sos = butter(order, cutoff / nyquist, btype=kind, output='sos')
    try:
        return sosfiltfilt(sos, x)
    except ValueError:
        # Very short final recordings can be shorter than scipy's default pad.
        return sosfiltfilt(sos, x, padlen=max(0, x.size - 2))


def _rolling_median(x, frame_rate, window_s=ROLLING_MEDIAN_S):
    window = max(1, int(round(float(window_s) * float(frame_rate))))
    return (
        pd.Series(np.asarray(x, dtype=float))
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def _rolling_quantile(x, frame_rate, quantile, window_s=ROLLING_MEDIAN_S):
    window = max(1, int(round(float(window_s) * float(frame_rate))))
    return (
        pd.Series(np.asarray(x, dtype=float))
        .rolling(window=window, center=True, min_periods=1)
        .quantile(float(quantile))
        .to_numpy(dtype=float)
    )


def _chunkwise_rolling_quantile(x, frame_rate, chunk_n, quantile, window_s=ROLLING_MEDIAN_S):
    x = np.asarray(x, dtype=float)
    out = np.full(x.size, np.nan, dtype=float)
    window = max(1, int(round(float(window_s) * float(frame_rate))))
    for start in range(0, x.size, int(chunk_n)):
        end = min(x.size, start + int(chunk_n))
        out[start:end] = (
            pd.Series(x[start:end])
            .rolling(window=window, center=True, min_periods=1)
            .quantile(float(quantile))
            .to_numpy(dtype=float)
        )
    return out


def _chunkwise_mean_std(x, chunk_n):
    x = np.asarray(x, dtype=float)
    mean_curve = np.full(x.size, np.nan, dtype=float)
    sigma_curve = np.full(x.size, np.nan, dtype=float)
    means, sigmas = [], []
    for start in range(0, x.size, int(chunk_n)):
        end = min(x.size, start + int(chunk_n))
        chunk = x[start:end]
        mean_value = float(np.nanmean(chunk))
        sigma_value = float(np.nanstd(chunk))
        mean_curve[start:end] = mean_value
        sigma_curve[start:end] = sigma_value
        means.append(mean_value)
        sigmas.append(sigma_value)
    return mean_curve, sigma_curve, np.asarray(means), np.asarray(sigmas)


def _segments_from_mask(mask, min_frames):
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends_exclusive = np.flatnonzero(edges == -1)
    keep = (ends_exclusive - starts) >= int(min_frames)
    return starts[keep].astype(int), (ends_exclusive[keep] - 1).astype(int)


def _segments_from_mask_duration_curve(mask, duration_ms_curve, frame_rate):
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends_exclusive = np.flatnonzero(edges == -1)
    keep = []
    for start, end_exclusive in zip(starts, ends_exclusive):
        midpoint = min(mask.size - 1, (int(start) + int(end_exclusive) - 1) // 2)
        required = max(1, int(np.ceil(float(duration_ms_curve[midpoint]) * frame_rate / 1000.0)))
        keep.append((int(end_exclusive) - int(start)) >= required)
    keep = np.asarray(keep, dtype=bool)
    return starts[keep].astype(int), (ends_exclusive[keep] - 1).astype(int)


def _parameter_schedule(n, frame_rate, params, parameter_chunk_s=None):
    if isinstance(params, V9Params):
        items = [_coerce_v9_params(params)]
    elif isinstance(params, dict):
        items = [_coerce_v9_params(params)]
    elif isinstance(params, (list, tuple)) and len(params):
        items = [_coerce_v9_params(item) for item in params]
    else:
        items = [V9Params()]

    if parameter_chunk_s is None or len(items) == 1:
        chunk_n = max(1, int(n))
    else:
        chunk_n = max(1, int(round(float(parameter_chunk_s) * float(frame_rate))))
    curves = {name: np.empty(n, dtype=float) for name in asdict(items[0])}
    for chunk_index, start in enumerate(range(0, n, chunk_n)):
        item = items[min(chunk_index, len(items) - 1)]
        end = min(n, start + chunk_n)
        for name, value in asdict(item).items():
            curves[name][start:end] = float(value)
    return items, curves, chunk_n


def _mask_from_segments(n, starts, ends):
    mask = np.zeros(int(n), dtype=bool)
    for start, end in zip(starts, ends):
        mask[max(0, int(start)):min(n, int(end) + 1)] = True
    return mask


def _interpolate_segments(trace, starts, ends):
    out = np.asarray(trace, dtype=float).copy()
    n = out.size
    for start, end in zip(starts, ends):
        start = max(0, int(start))
        end = min(n - 1, int(end))
        left = start - 1
        right = end + 1
        if left >= 0 and right < n:
            out[start:end + 1] = np.linspace(out[left], out[right], right - left + 1)[1:-1]
        elif right < n:
            out[start:end + 1] = out[right]
        elif left >= 0:
            out[start:end + 1] = out[left]
    return out


def _positive_peaks_above(hp_trace, threshold_curve, allowed_mask, frame_rate):
    hp_trace = np.asarray(hp_trace, dtype=float)
    threshold_curve = np.asarray(threshold_curve, dtype=float)
    minimum_distance = max(1, int(round(0.002 * float(frame_rate))))
    peak_input = hp_trace.copy()
    peak_input[~np.isfinite(peak_input)] = -np.inf
    peaks, _ = find_peaks(peak_input, distance=minimum_distance)
    keep = (
        np.asarray(allowed_mask, dtype=bool)[peaks]
        & np.isfinite(threshold_curve[peaks])
        & (hp_trace[peaks] > threshold_curve[peaks])
    )
    return peaks[keep].astype(int)


def detect_spikes_v9(trace, frame_rate=500.0, params=None, parameter_chunk_s=None):
    """Run the complete V9 detector on one continuous recording."""
    raw, filled = _finite_trace(trace)
    n = filled.size
    param_items, param_curves, parameter_chunk_n = _parameter_schedule(
        n, frame_rate, params, parameter_chunk_s
    )

    # Step 1: positive regions in a median-smoothed trace.
    median_kernel_frames = max(
        1, int(round(COMPLEX_MEDIAN_FILTER_MS * float(frame_rate) / 1000.0))
    )
    if median_kernel_frames % 2 == 0:
        median_kernel_frames += 1
    lowpass = median_filter(filled, size=median_kernel_frames, mode='nearest')
    lowpass_mean_curve, lowpass_sigma_curve, lowpass_means, lowpass_sigmas = (
        _chunkwise_mean_std(lowpass, parameter_chunk_n)
    )
    lowpass_threshold = (
        lowpass_mean_curve + param_curves['k_complex'] * lowpass_sigma_curve
    )
    above = lowpass > lowpass_threshold

    # Keep the unfiltered k-regions so spikes in duration-failing regions can
    # still be detected with m and relabeled simple.
    raw_candidate_starts, raw_candidate_ends = _segments_from_mask(above, 1)
    raw_duration_pass = []
    for start, end in zip(raw_candidate_starts, raw_candidate_ends):
        midpoint = min(n - 1, (int(start) + int(end)) // 2)
        required = max(
            1,
            int(np.ceil(param_curves['cb_duration_ms'][midpoint] * frame_rate / 1000.0)),
        )
        raw_duration_pass.append((int(end) - int(start) + 1) >= required)
    raw_duration_pass = np.asarray(raw_duration_pass, dtype=bool)
    raw_candidate_mask = _mask_from_segments(n, raw_candidate_starts, raw_candidate_ends)

    # Step 1b: a stricter second threshold classifies each candidate event.
    # Candidate boundaries remain defined by k; k2 changes only the label.
    lowpass_classification_threshold = (
        lowpass_mean_curve
        + param_curves['k2_classify_complex'] * lowpass_sigma_curve
    )
    raw_k2_pass = np.asarray([
        bool(np.any(lowpass[start:end + 1] > lowpass_classification_threshold[start:end + 1]))
        for start, end in zip(raw_candidate_starts, raw_candidate_ends)
    ], dtype=bool)

    # Step 2: spikes inside candidate regions, using the original trace.
    hp_inside = _filter(filled, frame_rate, HIGHPASS_HZ, 'highpass')
    median_inside = _chunkwise_rolling_quantile(
        hp_inside, frame_rate, parameter_chunk_n, 0.5
    )
    _, sigma_inside_curve, _, sigma_inside_by_chunk = _chunkwise_mean_std(
        hp_inside, parameter_chunk_n
    )
    threshold_inside = (
        median_inside + param_curves['m_inside'] * sigma_inside_curve
    )
    spikes_inside_all = _positive_peaks_above(
        hp_inside, threshold_inside, raw_candidate_mask, frame_rate
    )

    # Count detected spikes before final event classification. Empty k-regions
    # are removed; one-spike events are retained only as simple candidates.
    raw_event_spike_counts = np.asarray([
        int(np.count_nonzero((spikes_inside_all >= start) & (spikes_inside_all <= end)))
        for start, end in zip(raw_candidate_starts, raw_candidate_ends)
    ], dtype=int)
    raw_event_has_spike = raw_event_spike_counts > 0
    raw_final_complex = raw_duration_pass & raw_k2_pass & (raw_event_spike_counts >= 2)

    all_candidate_starts = raw_candidate_starts[raw_event_has_spike]
    all_candidate_ends = raw_candidate_ends[raw_event_has_spike]
    duration_pass = raw_duration_pass[raw_event_has_spike]
    event_spike_counts = raw_event_spike_counts[raw_event_has_spike]
    all_candidate_mask = _mask_from_segments(n, all_candidate_starts, all_candidate_ends)

    interpolation_event = raw_duration_pass & raw_event_has_spike
    starts = raw_candidate_starts[interpolation_event]
    ends = raw_candidate_ends[interpolation_event]
    event_is_complex = raw_final_complex[interpolation_event]
    candidate_spike_counts = raw_event_spike_counts[interpolation_event]
    complex_mask = _mask_from_segments(n, starts, ends)
    duration_failed_event = (~raw_duration_pass) & raw_event_has_spike
    duration_failed_starts = raw_candidate_starts[duration_failed_event]
    duration_failed_ends = raw_candidate_ends[duration_failed_event]

    classified_starts = raw_candidate_starts[raw_final_complex]
    classified_ends = raw_candidate_ends[raw_final_complex]
    classified_complex_mask = _mask_from_segments(n, classified_starts, classified_ends)
    spikes_inside = spikes_inside_all[classified_complex_mask[spikes_inside_all]]
    reclassified_simple_before_height = spikes_inside_all[
        ~classified_complex_mask[spikes_inside_all]
    ]
    duration_failed_mask = all_candidate_mask & ~complex_mask
    duration_failed_before_height = spikes_inside_all[
        duration_failed_mask[spikes_inside_all]
    ]
    k2_failed_mask = complex_mask & ~classified_complex_mask
    k2_failed_before_height = spikes_inside_all[k2_failed_mask[spikes_inside_all]]
    one_spike_event = raw_event_spike_counts == 1
    one_spike_event_starts = raw_candidate_starts[one_spike_event]
    one_spike_event_ends = raw_candidate_ends[one_spike_event]
    one_spike_before_height = spikes_inside_all[
        _mask_from_segments(n, one_spike_event_starts, one_spike_event_ends)[spikes_inside_all]
    ]

    # Step 3: interpolate candidate regions before ordinary spike detection.
    no_complex = _interpolate_segments(filled, starts, ends)
    simple_median_kernel_frames = max(
        1, int(round(SIMPLE_MEDIAN_FILTER_MS * float(frame_rate) / 1000.0))
    )
    if simple_median_kernel_frames % 2 == 0:
        simple_median_kernel_frames += 1
    outside_fast_median = median_filter(
        no_complex, size=simple_median_kernel_frames, mode='nearest'
    )
    hp_outside = no_complex - outside_fast_median
    median_outside = _chunkwise_rolling_quantile(
        hp_outside, frame_rate, parameter_chunk_n, 0.5
    )
    _, sigma_outside_curve, _, sigma_outside_by_chunk = _chunkwise_mean_std(
        hp_outside, parameter_chunk_n
    )
    threshold_outside = (
        median_outside + param_curves['l_outside'] * sigma_outside_curve
    )
    outside_candidate_spikes = _positive_peaks_above(
        hp_outside, threshold_outside, ~all_candidate_mask, frame_rate
    )

    # Additional raw-height rule for every simple candidate, including spikes
    # reclassified because of duration, k2, or the two-spike minimum.
    simple_candidates_before_height = np.unique(
        np.r_[outside_candidate_spikes, reclassified_simple_before_height]
    ).astype(int)
    # The rolling 8th-percentile baseline and median candidate height are both
    # calculated independently inside each parameter chunk.
    outside_height_baseline = _chunkwise_rolling_quantile(
        filled, frame_rate, parameter_chunk_n, 0.08
    )
    simple_candidate_heights = (
        filled[simple_candidates_before_height]
        - outside_height_baseline[simple_candidates_before_height]
    )
    median_height_curve = np.full(n, np.nan, dtype=float)
    median_outside_spike_height_by_chunk = []
    for start in range(0, n, parameter_chunk_n):
        end = min(n, start + parameter_chunk_n)
        in_chunk = (
            (simple_candidates_before_height >= start)
            & (simple_candidates_before_height < end)
        )
        chunk_heights = simple_candidate_heights[in_chunk]
        valid = chunk_heights[np.isfinite(chunk_heights) & (chunk_heights > 0)]
        median_value = float(np.nanmedian(valid)) if valid.size else np.nan
        median_outside_spike_height_by_chunk.append(median_value)
        median_height_curve[start:end] = median_value
    median_outside_spike_height_by_chunk = np.asarray(
        median_outside_spike_height_by_chunk, dtype=float
    )
    finite_chunk_medians = median_outside_spike_height_by_chunk[
        np.isfinite(median_outside_spike_height_by_chunk)
    ]
    median_outside_spike_height = (
        float(np.nanmedian(finite_chunk_medians)) if finite_chunk_medians.size else np.nan
    )
    outside_height_threshold_curve = (
        outside_height_baseline
        + param_curves['r_outside_height'] * median_height_curve
    )
    required_heights = (
        param_curves['r_outside_height'][simple_candidates_before_height]
        * median_height_curve[simple_candidates_before_height]
    )
    keep_height = (
        np.isfinite(required_heights) & (simple_candidate_heights > required_heights)
    )
    spikes_outside = simple_candidates_before_height[keep_height].astype(int)

    outside_candidate_heights = (
        filled[outside_candidate_spikes] - outside_height_baseline[outside_candidate_spikes]
    )
    outside_candidate_required_heights = (
        param_curves['r_outside_height'][outside_candidate_spikes]
        * median_height_curve[outside_candidate_spikes]
    )

    spikes_outside_height_pass = np.intersect1d(
        spikes_outside, outside_candidate_spikes, assume_unique=False
    ).astype(int)
    reclassified_simple_spikes = np.intersect1d(
        spikes_outside, reclassified_simple_before_height, assume_unique=False
    ).astype(int)
    duration_failed_simple_spikes = np.intersect1d(
        spikes_outside, duration_failed_before_height, assume_unique=False
    ).astype(int)
    k2_failed_simple_spikes = np.intersect1d(
        spikes_outside, k2_failed_before_height, assume_unique=False
    ).astype(int)
    one_spike_simple_spikes = np.intersect1d(
        spikes_outside, one_spike_before_height, assume_unique=False
    ).astype(int)

    all_spikes = np.unique(np.r_[spikes_inside, spikes_outside]).astype(int)
    return {
        'trace_vol': raw,
        'lowpass_trace': lowpass,
        'lowpass_mean': lowpass_means,
        'lowpass_sigma': lowpass_sigmas,
        'lowpass_mean_curve': lowpass_mean_curve,
        'lowpass_sigma_curve': lowpass_sigma_curve,
        'lowpass_threshold': lowpass_threshold,
        'lowpass_classification_threshold': lowpass_classification_threshold,
        'all_k_candidate_starts': all_candidate_starts,
        'all_k_candidate_ends': all_candidate_ends,
        'all_k_candidate_mask': all_candidate_mask,
        'candidate_duration_pass': duration_pass,
        'candidate_spike_counts': event_spike_counts,
        'duration_passing_candidate_spike_counts': candidate_spike_counts,
        'zero_spike_regions_removed': int(np.count_nonzero(~raw_event_has_spike)),
        'duration_failed_starts': duration_failed_starts,
        'duration_failed_ends': duration_failed_ends,
        'complex_candidate_starts': starts,
        'complex_candidate_ends': ends,
        'complex_candidate_mask': complex_mask,
        'complex_candidate_is_classified': event_is_complex,
        'classified_complex_starts': classified_starts,
        'classified_complex_ends': classified_ends,
        'classified_complex_mask': classified_complex_mask,
        'trace_interpolated_no_complex': no_complex,
        'hp_inside': hp_inside,
        'rolling_median_inside': median_inside,
        'threshold_inside': threshold_inside,
        'sigma_inside': sigma_inside_by_chunk,
        'sigma_inside_curve': sigma_inside_curve,
        'hp_outside': hp_outside,
        'outside_fast_median_trace': outside_fast_median,
        'rolling_median_outside': median_outside,
        'threshold_outside': threshold_outside,
        'sigma_outside': sigma_outside_by_chunk,
        'sigma_outside_curve': sigma_outside_curve,
        'outside_height_baseline_8pct': outside_height_baseline,
        'outside_height_threshold_curve': outside_height_threshold_curve,
        'outside_candidate_spikes_before_height': outside_candidate_spikes,
        'outside_candidate_spike_heights': outside_candidate_heights,
        'outside_candidate_required_heights': outside_candidate_required_heights,
        'simple_candidates_before_height': simple_candidates_before_height,
        'simple_candidate_spike_heights': simple_candidate_heights,
        'simple_candidate_required_heights': required_heights,
        'median_outside_spike_height': median_outside_spike_height,
        'median_outside_spike_height_by_chunk': median_outside_spike_height_by_chunk,
        'median_outside_spike_height_curve': median_height_curve,
        'inside_spikes_before_k2': spikes_inside_all,
        'reclassified_simple_spikes_before_height': reclassified_simple_before_height,
        'reclassified_simple_spikes': reclassified_simple_spikes,
        'duration_failed_simple_spikes_before_height': duration_failed_before_height,
        'duration_failed_simple_spikes': duration_failed_simple_spikes,
        'k2_failed_simple_spikes_before_height': k2_failed_before_height,
        'k2_failed_simple_spikes': k2_failed_simple_spikes,
        'one_spike_event_starts': one_spike_event_starts,
        'one_spike_event_ends': one_spike_event_ends,
        'one_spike_simple_spikes_before_height': one_spike_before_height,
        'one_spike_simple_spikes': one_spike_simple_spikes,
        'outside_spikes_after_height': spikes_outside_height_pass,
        'complex_spikes': spikes_inside,
        'simple_spikes': spikes_outside,
        'all_spikes': all_spikes,
        # Compatibility names used by later project cells.
        'vm_complex_spikes': spikes_inside,
        'vm_simple_spikes': spikes_outside,
        'vm_all_spikes': all_spikes,
        'vm_burst_dict': {
            'starts': classified_starts, 'ends': classified_ends,
            'candidate_starts': starts,
            'candidate_ends': ends,
            'event_is_complex': event_is_complex,
            'spike_counts': candidate_spike_counts,
        },
        'detection_params': {
            **asdict(param_items[0]),
            'parameter_chunk_s': None if parameter_chunk_s is None else float(parameter_chunk_s),
            'parameter_chunk_frames': int(parameter_chunk_n),
            'chunk_params': [asdict(item) for item in param_items],
            'statistics_scope': 'separate_per_parameter_chunk',
            'rolling_windows_cross_chunk_boundaries': False,
            'lowpass_hz': None,
            'complex_smoothing': 'median_filter',
            'complex_median_filter_ms': COMPLEX_MEDIAN_FILTER_MS,
            'complex_median_filter_frames': int(median_kernel_frames),
            'highpass_hz': HIGHPASS_HZ,
            'inside_highpass_hz': HIGHPASS_HZ,
            'outside_highpass_hz': None,
            'outside_spike_filter': 'median_subtract',
            'outside_spike_median_filter_ms': SIMPLE_MEDIAN_FILTER_MS,
            'outside_spike_median_filter_frames': int(simple_median_kernel_frames),
            'rolling_median_s': ROLLING_MEDIAN_S,
            'frame_rate': float(frame_rate),
            'method': 'v9_median_regions_then_inside_and_interpolated_outside_hp',
        },
    }


def _save_summary_html(result, output_path, frame_rate):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    trace = np.asarray(result['trace_vol'], dtype=float)
    t = np.arange(trace.size) / float(frame_rate)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=('Complex-region detection', 'Spike-filtered traces')
    )
    fig.add_trace(go.Scattergl(x=t, y=trace, mode='lines', name='Raw trace', line={'color': 'gray', 'width': 1}), row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['lowpass_trace'], mode='lines', name='30-ms median-filtered trace', line={'color': 'green', 'width': 1}), row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['lowpass_threshold'], mode='lines', name='Candidate threshold k', line={'color': 'red', 'dash': 'dash'}), row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['lowpass_classification_threshold'], mode='lines', name='Classification threshold k2', line={'color': 'purple', 'dash': 'dot'}), row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['outside_height_baseline_8pct'], mode='lines', name='Rolling 8th-percentile baseline', line={'color': 'darkorange', 'width': 1}), row=1, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['outside_height_threshold_curve'], mode='lines', name='Outside raw-height threshold', line={'color': 'blue', 'dash': 'dot'}), row=1, col=1)
    for key, name, color, symbol in [
        ('complex_spikes', 'Complex spikes (raw)', 'red', 'x'),
        ('simple_spikes', 'Simple spikes (raw)', 'blue', 'circle'),
    ]:
        idx = np.asarray(result[key], dtype=int)
        if idx.size:
            fig.add_trace(go.Scattergl(
                x=t[idx], y=trace[idx], mode='markers', name=name,
                marker={'color': color, 'symbol': symbol, 'size': 7}
            ), row=1, col=1)
    for start, end in zip(result['complex_candidate_starts'], result['complex_candidate_ends']):
        fig.add_vrect(x0=t[start], x1=t[end], fillcolor='gold', opacity=0.18, line_width=0, row=1, col=1)
    for start, end in zip(result['duration_failed_starts'], result['duration_failed_ends']):
        fig.add_vrect(x0=t[start], x1=t[end], fillcolor='gray', opacity=0.12, line_width=0, row=1, col=1)

    fig.add_trace(go.Scattergl(x=t, y=result['hp_inside'], mode='lines', name='Inside: 100-Hz high-pass', line={'color': 'black', 'width': 1}), row=2, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['hp_outside'], mode='lines', name='Outside: trace minus 30-ms median', line={'color': 'lightblue', 'width': 1}), row=2, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['threshold_inside'], mode='lines', name='Inside threshold', line={'color': 'magenta', 'dash': 'dash'}), row=2, col=1)
    fig.add_trace(go.Scattergl(x=t, y=result['threshold_outside'], mode='lines', name='Outside threshold', line={'color': 'blue', 'dash': 'dash'}), row=2, col=1)
    for key, name, color, symbol in [
        ('complex_spikes', 'Spikes inside complex regions', 'red', 'x'),
        ('simple_spikes', 'Ordinary simple spikes', 'blue', 'circle'),
    ]:
        idx = np.asarray(result[key], dtype=int)
        if idx.size:
            if key == 'complex_spikes':
                y = result['hp_inside'][idx]
            else:
                inside_candidate = result['complex_candidate_mask'][idx]
                y = np.where(inside_candidate, result['hp_inside'][idx], result['hp_outside'][idx])
            fig.add_trace(go.Scattergl(x=t[idx], y=y, mode='markers', name=name, marker={'color': color, 'symbol': symbol, 'size': 7}), row=2, col=1)
    fig.update_xaxes(title_text='Time (s)', row=2, col=1)
    fig.update_yaxes(title_text='Fluorescence', row=1, col=1)
    fig.update_yaxes(title_text='Spike-filtered signal', row=2, col=1)
    fig.update_layout(template='plotly_white', height=850, title='V9 spike detection summary')
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)


def save_v9_result(result, cell_folder, trace_cal=None, output_subfolder='v9', frame_rate=500.0):
    output_dir = os.path.join(cell_folder, output_subfolder)
    os.makedirs(output_dir, exist_ok=True)
    saved = copy.deepcopy(result)
    if trace_cal is not None:
        saved['trace_cal'] = np.asarray(trace_cal, dtype=float).ravel()
    pkl_path = os.path.join(output_dir, 'spike_detection_refined_new.pkl')
    html_path = os.path.join(output_dir, 'atest_spike_deleted_and_classified.html')
    with open(pkl_path, 'wb') as handle:
        pickle.dump(saved, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _save_summary_html(saved, html_path, frame_rate)
    return pkl_path, html_path


def _v9_sorted_indices(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    return np.unique(np.rint(arr).astype(int))


def _v9_spike_arrays(data):
    simple = _v9_sorted_indices(data.get('simple_spikes', data.get('vm_simple_spikes', [])))
    complex_spikes = _v9_sorted_indices(data.get('complex_spikes', data.get('vm_complex_spikes', [])))
    return simple, complex_spikes


def _v9_sync_spike_arrays(data, simple, complex_spikes):
    simple = _v9_sorted_indices(simple)
    complex_spikes = _v9_sorted_indices(complex_spikes)
    all_spikes = np.unique(np.r_[simple, complex_spikes]).astype(int)
    for key in ('simple_spikes', 'vm_simple_spikes'):
        data[key] = simple.copy()
    for key in ('complex_spikes', 'vm_complex_spikes'):
        data[key] = complex_spikes.copy()
    for key in ('all_spikes', 'vm_all_spikes'):
        data[key] = all_spikes.copy()


def _v9_final_event_windows(data):
    def _paired_vector(values):
        arr = np.asarray(values, dtype=float).ravel()
        return np.rint(arr).astype(int) if arr.size and np.all(np.isfinite(arr)) else np.array([], dtype=int)
    starts = _paired_vector(data.get('classified_complex_starts', []))
    ends = _paired_vector(data.get('classified_complex_ends', []))
    if not starts.size or not ends.size:
        burst = data.get('vm_burst_dict', {}) if isinstance(data.get('vm_burst_dict', {}), dict) else {}
        starts = _paired_vector(burst.get('starts', []))
        ends = _paired_vector(burst.get('ends', []))
    count = min(starts.size, ends.size)
    windows = []
    for index in range(count):
        start, end = int(starts[index]), int(ends[index])
        windows.append([min(start, end), max(start, end)])
    return windows


def _v9_write_postprocess(data, pkl_path, backup_tag, audit_rows, audit_tag, backup_data=None):
    backup_path = os.path.splitext(pkl_path)[0] + f'_before_{backup_tag}.pkl'
    if not os.path.exists(backup_path):
        with open(backup_path, 'wb') as handle:
            pickle.dump(data if backup_data is None else backup_data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp_path = pkl_path + '.tmp'
    with open(temp_path, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_path, pkl_path)
    audit_path = os.path.splitext(pkl_path)[0] + f'_{audit_tag}.csv'
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)
    html_path = os.path.join(os.path.dirname(pkl_path), 'atest_spike_deleted_and_classified.html')
    try:
        frame_rate = float(data.get('detection_params', {}).get('frame_rate', 500.0))
        _save_summary_html(data, html_path, frame_rate)
    except Exception as exc:
        print(f'Could not refresh V9 HTML for {pkl_path}: {exc}')
    return backup_path, audit_path, html_path


def merge_v9_simple_near_complex(pkl_path, merge_ms=20.0):
    """Move simple spikes strictly less than merge_ms from a complex spike."""
    with open(pkl_path, 'rb') as handle:
        data = pickle.load(handle)
    original_data = copy.deepcopy(data)
    simple, complex_spikes = _v9_spike_arrays(data)
    frame_rate = float(data.get('detection_params', {}).get('frame_rate', 500.0))
    merge_frames = float(merge_ms) * frame_rate / 1000.0
    windows = _v9_final_event_windows(data)
    active_complex = complex_spikes.copy()
    remaining = set(simple.tolist())
    moved_rows = []
    changed = True
    while changed and remaining and active_complex.size:
        changed = False
        for spike in sorted(list(remaining)):
            distances = np.abs(active_complex - int(spike))
            nearest_pos = int(np.argmin(distances))
            if float(distances[nearest_pos]) >= merge_frames:
                continue
            anchor = int(active_complex[nearest_pos])
            event_index = next(
                (i for i, (start, end) in enumerate(windows) if start <= anchor <= end),
                None,
            )
            if event_index is None and windows:
                event_index = int(np.argmin([
                    min(abs(anchor - start), abs(anchor - end)) for start, end in windows
                ]))
            if event_index is not None:
                windows[event_index][0] = min(windows[event_index][0], int(spike))
                windows[event_index][1] = max(windows[event_index][1], int(spike))
            moved_rows.append({
                'spike': int(spike), 'anchor_complex_spike': anchor,
                'distance_frames': int(distances[nearest_pos]),
                'distance_ms': float(distances[nearest_pos]) * 1000.0 / frame_rate,
                'event_index': -1 if event_index is None else int(event_index),
            })
            active_complex = np.unique(np.r_[active_complex, int(spike)]).astype(int)
            remaining.remove(int(spike))
            changed = True

    simple_new = np.asarray(sorted(remaining), dtype=int)
    complex_new = active_complex.astype(int)
    _v9_sync_spike_arrays(data, simple_new, complex_new)
    if windows:
        windows = sorted(windows, key=lambda window: (window[0], window[1]))
        merged_windows = []
        for start, end in windows:
            if merged_windows and start <= merged_windows[-1][1]:
                merged_windows[-1][1] = max(merged_windows[-1][1], end)
            else:
                merged_windows.append([start, end])
        windows = merged_windows
        starts = np.asarray([window[0] for window in windows], dtype=int)
        ends = np.asarray([window[1] for window in windows], dtype=int)
        data['classified_complex_starts'] = starts
        data['classified_complex_ends'] = ends
        burst = data.get('vm_burst_dict', {}) if isinstance(data.get('vm_burst_dict', {}), dict) else {}
        burst['starts'], burst['ends'] = starts.copy(), ends.copy()
        data['vm_burst_dict'] = burst
    data['v9_simple_near_complex_merge'] = {
        'merge_ms_strictly_less_than': float(merge_ms),
        'n_moved': int(len(moved_rows)),
        'moved_spikes': np.asarray([row['spike'] for row in moved_rows], dtype=int),
    }
    backup, audit, html = _v9_write_postprocess(
        data, pkl_path, 'simple_near_complex_merge', moved_rows,
        'simple_near_complex_merge', backup_data=original_data,
    )
    print(f'[V9 MERGE] {pkl_path} | moved={len(moved_rows)}')
    return data, backup, audit, html


def cleanup_v9_complex_plateau_spikes(pkl_path, high_fraction=0.9):
    """Apply the V4 post-peak high-plateau rule to V9 complex events."""
    with open(pkl_path, 'rb') as handle:
        data = pickle.load(handle)
    original_data = copy.deepcopy(data)
    trace = np.asarray(data.get('trace_vol', []), dtype=float).ravel()
    simple, complex_spikes = _v9_spike_arrays(data)
    windows = _v9_final_event_windows(data)
    removed = []
    audit_rows = []
    for event_index, (start, end) in enumerate(windows):
        start = max(0, min(int(start), max(0, trace.size - 1)))
        end = max(start, min(int(end), max(0, trace.size - 1)))
        event_spikes = complex_spikes[
            (complex_spikes >= start) & (complex_spikes <= end)
        ]
        if trace.size == 0 or event_spikes.size <= 2:
            continue
        segment = trace[start:end + 1]
        if not np.any(np.isfinite(segment)):
            continue
        baseline = float(trace[start]) if np.isfinite(trace[start]) else float(np.nanmin(segment))
        event_max = float(np.nanmax(segment))
        high_threshold = baseline + float(high_fraction) * (event_max - baseline)
        crossings = np.flatnonzero(np.isfinite(segment) & (segment >= high_threshold))
        high_start = int(start + crossings[0]) if crossings.size else int(start + np.nanargmax(segment))
        plateau_spikes = event_spikes[event_spikes >= high_start]
        removable = plateau_spikes[1:] if plateau_spikes.size > 1 else np.array([], dtype=int)
        max_remove = max(0, int(event_spikes.size) - 2)
        removable = removable[:max_remove]
        for spike in removable:
            removed.append(int(spike))
            audit_rows.append({
                'event_index': int(event_index), 'event_start': start,
                'event_end': end, 'high_start': high_start,
                'high_threshold': high_threshold, 'removed_spike': int(spike),
            })

    removed = _v9_sorted_indices(removed)
    complex_new = complex_spikes[~np.isin(complex_spikes, removed)]
    _v9_sync_spike_arrays(data, simple, complex_new)
    data['v9_complex_event_postpeak_cleanup'] = {
        'high_fraction': float(high_fraction),
        'n_removed': int(removed.size),
        'removed_spikes': removed,
        'minimum_complex_spikes_retained_per_event': 2,
        'rule': 'V4_COMPLEX_EVENT_POSTPEAK_CLEANUP_V1 high plateau rule',
    }
    backup, audit, html = _v9_write_postprocess(
        data, pkl_path, 'complex_event_postpeak_cleanup', audit_rows,
        'complex_event_postpeak_cleanup', backup_data=original_data,
    )
    print(f'[V9 POSTPEAK] {pkl_path} | removed={removed.size}')
    return data, backup, audit, html


def tune_v9_gui(
    trace, frame_rate=500.0, initial_params=None,
    view_duration_s=60.0, initial_view_start_s=0.0,
    parameter_chunk_s=60.0,
):
    """Tune independent parameters for consecutive chunks of one recording."""
    trace = np.asarray(trace, dtype=float).ravel()
    if isinstance(initial_params, (list, tuple)) and len(initial_params):
        initial_param_items = [_coerce_v9_params(item) for item in initial_params]
    else:
        initial_param_items = [_coerce_v9_params(initial_params)]
    params = initial_param_items[0]
    duration_s = trace.size / float(frame_rate)
    parameter_chunk_s = float(parameter_chunk_s or view_duration_s)
    parameter_chunk_n = max(1, int(round(parameter_chunk_s * float(frame_rate))))
    n_chunks = max(1, int(np.ceil(trace.size / parameter_chunk_n)))
    chunk_params = [
        copy.deepcopy(initial_param_items[min(index, len(initial_param_items) - 1)])
        for index in range(n_chunks)
    ]
    initial_chunk = min(n_chunks - 1, max(0, int(float(initial_view_start_s) // parameter_chunk_s)))
    state = {
        'result': detect_spikes_v9(trace, frame_rate, chunk_params, parameter_chunk_s),
        'accepted': False,
        'chunk_index': initial_chunk,
        'loading_chunk': False,
        'chunk_params': chunk_params,
    }

    fig = plt.figure(figsize=(16, 10))
    ax_raw = fig.add_axes([0.07, 0.58, 0.90, 0.34])
    ax_hp = fig.add_axes([0.07, 0.25, 0.90, 0.25], sharex=ax_raw)
    slider_axes = [fig.add_axes([0.18, y, 0.68, 0.018]) for y in (0.205, 0.178, 0.151, 0.124, 0.097, 0.070)]
    ax_previous = fig.add_axes([0.03, 0.020, 0.10, 0.045])
    ax_chunk = fig.add_axes([0.22, 0.035, 0.43, 0.020])
    ax_next = fig.add_axes([0.68, 0.020, 0.10, 0.045])
    ax_accept = fig.add_axes([0.82, 0.020, 0.12, 0.045])

    s_k = Slider(slider_axes[0], 'Complex region k', 0.0, 10.0, valinit=params.k_complex, valstep=0.05)
    s_k2 = Slider(slider_axes[1], 'Complex classify k2', 0.0, 10.0, valinit=params.k2_classify_complex, valstep=0.05)
    s_m = Slider(slider_axes[2], 'Inside spike m', 0.0, 10.0, valinit=params.m_inside, valstep=0.05)
    s_l = Slider(slider_axes[3], 'Outside spike l', 0.0, 10.0, valinit=params.l_outside, valstep=0.05)
    s_r = Slider(slider_axes[4], 'Outside height r', 0.0, 5.0, valinit=params.r_outside_height, valstep=0.05)
    s_d = Slider(slider_axes[5], 'CB duration (ms)', 2.0, 500.0, valinit=params.cb_duration_ms, valstep=2.0)
    s_chunk = Slider(
        ax_chunk, 'Parameter chunk', 0, max(1, n_chunks - 1),
        valinit=initial_chunk, valstep=1
    )
    previous_button = Button(ax_previous, 'Previous')
    next_button = Button(ax_next, 'Next')
    accept_button = Button(ax_accept, 'Accept')

    def redraw_plot(preserve_zoom=False):
        result = state['result']
        chunk_index = int(state['chunk_index'])
        start = chunk_index * parameter_chunk_n
        end = min(trace.size, start + parameter_chunk_n)
        sl = slice(start, end)
        t = np.arange(start, end) / frame_rate

        had_existing_plot = bool(ax_raw.lines or ax_raw.collections)
        if preserve_zoom and had_existing_plot:
            saved_xlim = ax_raw.get_xlim()
            saved_raw_ylim = ax_raw.get_ylim()
            saved_hp_ylim = ax_hp.get_ylim()

        ax_raw.clear()
        ax_raw.plot(t, trace[sl], color='0.55', lw=0.55, label='Raw')
        ax_raw.plot(t, result['lowpass_trace'][sl], color='green', lw=1.0, label='30-ms median filter')
        ax_raw.plot(t, result['lowpass_threshold'][sl], color='red', ls='--', lw=1, label='candidate: mean + k sigma')
        ax_raw.plot(t, result['lowpass_classification_threshold'][sl], color='purple', ls=':', lw=1, label='classify: mean + k2 sigma')
        ax_raw.plot(t, result['outside_height_baseline_8pct'][sl], color='darkorange', lw=0.8, label='60-s rolling 8th percentile')
        ax_raw.plot(t, result['outside_height_threshold_curve'][sl], color='blue', ls=':', lw=1, label='baseline + r x median height')
        for a, b in zip(result['complex_candidate_starts'], result['complex_candidate_ends']):
            if b >= start and a < end:
                ax_raw.axvspan(max(a, start) / frame_rate, min(b, end - 1) / frame_rate, color='gold', alpha=0.25)
        for a, b in zip(result['duration_failed_starts'], result['duration_failed_ends']):
            if b >= start and a < end:
                ax_raw.axvspan(max(a, start) / frame_rate, min(b, end - 1) / frame_rate, color='gray', alpha=0.15)
        idx_complex = np.asarray(result['complex_spikes'], dtype=int)
        idx_complex = idx_complex[(idx_complex >= start) & (idx_complex < end)]
        if idx_complex.size:
            ax_raw.scatter(
                idx_complex / frame_rate, trace[idx_complex], c='red', marker='x',
                s=34, label='Complex spikes', zorder=7
            )
        idx_simple = np.asarray(result['simple_spikes'], dtype=int)
        idx_simple = idx_simple[(idx_simple >= start) & (idx_simple < end)]
        if idx_simple.size:
            ax_raw.scatter(
                idx_simple / frame_rate, trace[idx_simple], c='blue', marker='o',
                s=24, label='Simple spikes', zorder=6
            )
        ax_raw.set_ylabel('Fluorescence')
        ax_raw.legend(loc='upper right', fontsize=8)

        ax_hp.clear()
        ax_hp.plot(t, result['hp_inside'][sl], color='0.35', lw=0.55, label='Inside: 100-Hz high-pass')
        ax_hp.plot(t, result['hp_outside'][sl], color='lightskyblue', lw=0.55, label='Outside: trace - 30-ms median')
        ax_hp.plot(t, result['threshold_inside'][sl], color='magenta', ls='--', lw=1, label='Inside threshold')
        ax_hp.plot(t, result['threshold_outside'][sl], color='blue', ls='--', lw=1, label='Outside threshold')
        for key, color, marker, label in [
            ('complex_spikes', 'red', 'x', 'Complex spikes'),
            ('simple_spikes', 'blue', 'o', 'Simple spikes'),
        ]:
            idx = np.asarray(result[key], dtype=int)
            idx = idx[(idx >= start) & (idx < end)]
            if idx.size:
                if key == 'complex_spikes':
                    y_values = result['hp_inside'][idx]
                else:
                    inside_candidate = result['complex_candidate_mask'][idx]
                    y_values = np.where(
                        inside_candidate, result['hp_inside'][idx], result['hp_outside'][idx]
                    )
                ax_hp.scatter(idx / frame_rate, y_values, c=color, marker=marker, s=30, label=label, zorder=5)
        ax_hp.set_xlabel('Time (s)')
        ax_hp.set_ylabel('Spike-filtered signal')
        ax_hp.legend(loc='upper right', fontsize=8)
        if preserve_zoom and had_existing_plot:
            ax_raw.set_xlim(saved_xlim)
            ax_raw.set_ylim(saved_raw_ylim)
            ax_hp.set_ylim(saved_hp_ylim)
        fig.suptitle(
            f"V9 parameter chunk {chunk_index + 1}/{n_chunks} "
            f"({start/frame_rate:.1f}-{end/frame_rate:.1f}s) | "
            f"k regions={len(result['all_k_candidate_starts'])} | duration pass={len(result['complex_candidate_starts'])} | "
            f"classified complex={len(result['classified_complex_starts'])} | "
            f"inside spikes={len(result['complex_spikes'])} | simple spikes={len(result['simple_spikes'])} | "
            f"median outside height={result['median_outside_spike_height_by_chunk'][chunk_index]:.3g}\n"
            + ('ENTER: next chunk' if chunk_index < n_chunks - 1 else 'ENTER: save trace and open next selected cell')
        )
        fig.canvas.draw_idle()

    def parameter_changed(_=None):
        if state['loading_chunk']:
            return
        state['chunk_params'][state['chunk_index']] = V9Params(
            k_complex=float(s_k.val),
            k2_classify_complex=float(s_k2.val),
            m_inside=float(s_m.val),
            l_outside=float(s_l.val),
            r_outside_height=float(s_r.val),
            cb_duration_ms=float(s_d.val),
        )
        state['result'] = detect_spikes_v9(
            trace, frame_rate, state['chunk_params'], parameter_chunk_s
        )
        redraw_plot(preserve_zoom=True)

    def chunk_changed(_=None):
        new_index = min(n_chunks - 1, max(0, int(round(s_chunk.val))))
        state['chunk_index'] = new_index
        selected = state['chunk_params'][new_index]
        state['loading_chunk'] = True
        try:
            s_k.set_val(selected.k_complex)
            s_k2.set_val(selected.k2_classify_complex)
            s_m.set_val(selected.m_inside)
            s_l.set_val(selected.l_outside)
            s_r.set_val(selected.r_outside_height)
            s_d.set_val(selected.cb_duration_ms)
        finally:
            state['loading_chunk'] = False
        redraw_plot()

    def previous_chunk(_=None):
        target = max(0, int(state['chunk_index']) - 1)
        s_chunk.set_val(target)

    def next_chunk(_=None):
        target = min(n_chunks - 1, int(state['chunk_index']) + 1)
        s_chunk.set_val(target)

    def accept(_=None):
        parameter_changed()
        state['accepted'] = True
        try:
            fig.canvas.stop_event_loop()
        except Exception:
            pass
        plt.close(fig)

    def window_closed(_=None):
        # Closing with the window X should also release the notebook loop.
        state['accepted'] = True

    for slider in (s_k, s_k2, s_m, s_l, s_r, s_d):
        slider.on_changed(parameter_changed)
    s_chunk.on_changed(chunk_changed)
    previous_button.on_clicked(previous_chunk)
    next_button.on_clicked(next_chunk)
    accept_button.on_clicked(accept)
    def key_pressed(event):
        if event.key == 'enter':
            if int(state['chunk_index']) < n_chunks - 1:
                next_chunk()
            else:
                accept()
        elif event.key in {'right', 'pagedown'}:
            next_chunk()
        elif event.key in {'left', 'pageup'}:
            previous_chunk()
    fig.canvas.mpl_connect('key_press_event', key_pressed)
    fig.canvas.mpl_connect('close_event', window_closed)
    chunk_changed()
    # A global blocking Qt show can remain stuck after the figure is closed
    # from a callback in Jupyter. Polling the specific figure lets Accept
    # return control cleanly so saving and the next selected cell can proceed.
    plt.show(block=False)
    while plt.fignum_exists(fig.number) and not state['accepted']:
        plt.pause(0.05)
    if plt.fignum_exists(fig.number):
        plt.close(fig)
    return state['result']


def _load_saved_v9_defaults(cell_folder, output_subfolder):
    pkl_path = os.path.join(cell_folder, output_subfolder, 'spike_detection_refined_new.pkl')
    if not os.path.exists(pkl_path):
        return None, None
    try:
        with open(pkl_path, 'rb') as handle:
            saved = pickle.load(handle)
        detection_params = saved.get('detection_params', {}) if isinstance(saved, dict) else {}
        chunk_params = detection_params.get('chunk_params', None)
        defaults = chunk_params if isinstance(chunk_params, list) and chunk_params else detection_params
        saved_chunk_s = detection_params.get('parameter_chunk_s', None)
        if saved_chunk_s is not None:
            saved_chunk_s = float(saved_chunk_s)
        return defaults, saved_chunk_s
    except Exception as exc:
        print(f'Could not load existing V9 parameters from {pkl_path}: {exc}')
        return None, None


def run_cell_v9(
    cell_folder, frame_rate=500.0, cal_sr=30.0, initial_params=None,
    output_subfolder='v9', flip_trace=False, show_gui=True,
    view_duration_s=60.0, initial_view_start_s=0.0,
    parameter_chunk_s=60.0,
):
    """Load one cell folder, run V9, and save its PKL and HTML summary."""
    vol_path = os.path.join(cell_folder, 'volTraceDF.csv')
    cal_path = os.path.join(cell_folder, 'calTraceNB.csv')
    vol = _read_numeric_csv_1d(vol_path)
    cal = _read_numeric_csv_1d(cal_path) if os.path.exists(cal_path) else np.array([])
    vol_mask_path = os.path.join(cell_folder, 'volMask.csv')
    cal_mask_path = os.path.join(cell_folder, 'calMask.csv')
    if os.path.exists(vol_mask_path):
        mask = _read_mask_csv_1d(vol_mask_path)
        n_mask = min(vol.size, mask.size)
        vol[np.flatnonzero(~mask[:n_mask])] = np.nan
        if n_mask < vol.size:
            vol[n_mask:] = np.nan
    if cal.size and os.path.exists(cal_mask_path):
        mask = _read_mask_csv_1d(cal_mask_path)
        n_mask = min(cal.size, mask.size)
        cal[np.flatnonzero(~mask[:n_mask])] = np.nan
        if n_mask < cal.size:
            cal[n_mask:] = np.nan
    if flip_trace:
        vol = -vol

    effective_params = initial_params
    saved_params, saved_chunk_s = _load_saved_v9_defaults(cell_folder, output_subfolder)
    if saved_params is not None:
        # The notebook setting controls the current chunk length. If the old
        # PKL used a different length, map its defaults by chunk start time.
        if (
            isinstance(saved_params, list) and saved_params
            and saved_chunk_s is not None and np.isfinite(saved_chunk_s)
            and saved_chunk_s > 0 and parameter_chunk_s is not None
            and float(parameter_chunk_s) > 0
        ):
            n_current_chunks = max(
                1, int(np.ceil((vol.size / float(frame_rate)) / float(parameter_chunk_s)))
            )
            effective_params = []
            for current_index in range(n_current_chunks):
                start_s = current_index * float(parameter_chunk_s)
                saved_index = min(
                    len(saved_params) - 1, int(np.floor(start_s / float(saved_chunk_s)))
                )
                effective_params.append(saved_params[saved_index])
            print(
                f'Using saved V9 parameter defaults remapped from '
                f'{saved_chunk_s:g}s to {float(parameter_chunk_s):g}s chunks'
            )
        else:
            effective_params = saved_params
            print(f'Using saved V9 parameters from {os.path.join(cell_folder, output_subfolder)}')

    if show_gui:
        result = tune_v9_gui(
            vol, frame_rate, effective_params,
            view_duration_s=view_duration_s,
            initial_view_start_s=initial_view_start_s,
            parameter_chunk_s=parameter_chunk_s,
        )
    else:
        result = detect_spikes_v9(vol, frame_rate, effective_params, parameter_chunk_s)
    result['trace_flipped'] = bool(flip_trace)
    result['cal_sr'] = float(cal_sr)
    pkl_path, html_path = save_v9_result(result, cell_folder, cal, output_subfolder, frame_rate)
    print(f'Saved V9 PKL: {pkl_path}')
    print(f'Saved V9 HTML: {html_path}')
    return result
