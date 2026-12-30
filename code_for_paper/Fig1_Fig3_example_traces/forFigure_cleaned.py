# Cleaned export of forFigure.ipynb (code cells [0, 1, 2, 3, 4, 6, 7, 8, 9]; outputs stripped). Original notebook unchanged.
# Fig1_Fig3_example_traces

# %% ---- forFigure cell 0 ----
# GLOBAL_ARIAL_FIGURE_FONT_SETUP
# Run this cell before any plotting/saving cells.
# It enforces Arial for Matplotlib and Plotly saved figures without editing every plotting function.
import copy
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    'font.family': 'Arial',
    'font.sans-serif': ['Arial'],
    'axes.labelsize': mpl.rcParams.get('axes.labelsize', 12),
    'axes.titlesize': mpl.rcParams.get('axes.titlesize', 12),
    'xtick.labelsize': mpl.rcParams.get('xtick.labelsize', 10),
    'ytick.labelsize': mpl.rcParams.get('ytick.labelsize', 10),
    'legend.fontsize': mpl.rcParams.get('legend.fontsize', 10),
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def force_matplotlib_arial(fig=None):
    if fig is None:
        fig = plt.gcf()
    try:
        for text in fig.findobj(match=mpl.text.Text):
            text.set_fontfamily('Arial')
    except Exception:
        pass
    return fig


def force_plotly_arial(fig, family='Arial'):
    try:
        fig.update_layout(font=dict(family=family))
        fig.update_annotations(font=dict(family=family))
        fig.for_each_xaxis(lambda ax: ax.update(title_font=dict(family=family), tickfont=dict(family=family)))
        fig.for_each_yaxis(lambda ax: ax.update(title_font=dict(family=family), tickfont=dict(family=family)))
        for trace in fig.data:
            for attr in ('textfont', 'insidetextfont', 'outsidetextfont'):
                try:
                    current = getattr(trace, attr, None)
                    if current is not None:
                        trace.update({attr: dict(family=family)})
                except Exception:
                    pass
            try:
                if getattr(trace, 'marker', None) is not None and getattr(trace.marker, 'colorbar', None) is not None:
                    trace.marker.colorbar.title.font.family = family
                    trace.marker.colorbar.tickfont.family = family
            except Exception:
                pass
        for layout_key in ('legend', 'title'):
            try:
                obj = getattr(fig.layout, layout_key, None)
                if obj is not None and hasattr(obj, 'font'):
                    obj.font.family = family
            except Exception:
                pass
    except Exception:
        pass
    return fig


try:
    import matplotlib.figure as _mpl_figure
    if not getattr(_mpl_figure.Figure.savefig, '_arial_patched', False):
        _original_mpl_savefig = _mpl_figure.Figure.savefig
        def _arial_savefig(self, *args, **kwargs):
            force_matplotlib_arial(self)
            return _original_mpl_savefig(self, *args, **kwargs)
        _arial_savefig._arial_patched = True
        _mpl_figure.Figure.savefig = _arial_savefig
except Exception:
    pass

try:
    import plotly.graph_objects as go
    import plotly.io as pio
    if not getattr(go.Figure.write_html, '_arial_patched', False):
        _original_plotly_write_html = go.Figure.write_html
        def _arial_write_html(self, *args, **kwargs):
            force_plotly_arial(self)
            return _original_plotly_write_html(self, *args, **kwargs)
        _arial_write_html._arial_patched = True
        go.Figure.write_html = _arial_write_html
    if not getattr(go.Figure.write_image, '_arial_patched', False):
        _original_plotly_write_image = go.Figure.write_image
        def _arial_write_image(self, *args, **kwargs):
            force_plotly_arial(self)
            return _original_plotly_write_image(self, *args, **kwargs)
        _arial_write_image._arial_patched = True
        go.Figure.write_image = _arial_write_image
    if not getattr(pio.write_html, '_arial_patched', False):
        _original_pio_write_html = pio.write_html
        def _arial_pio_write_html(fig, *args, **kwargs):
            force_plotly_arial(fig)
            return _original_pio_write_html(fig, *args, **kwargs)
        _arial_pio_write_html._arial_patched = True
        pio.write_html = _arial_pio_write_html
    if not getattr(pio.write_image, '_arial_patched', False):
        _original_pio_write_image = pio.write_image
        def _arial_pio_write_image(fig, *args, **kwargs):
            force_plotly_arial(fig)
            return _original_pio_write_image(fig, *args, **kwargs)
        _arial_pio_write_image._arial_patched = True
        pio.write_image = _arial_pio_write_image
except Exception:
    pass

print('Arial font enforcement active for Matplotlib and Plotly saves.')

# %% ---- forFigure cell 1 ----
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _read_trace_csv_1d(csv_path):
    arr = pd.read_csv(csv_path).to_numpy(dtype=float).ravel()
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]


def _find_existing_file(base_path, candidates):
    for name in candidates:
        p = base_path / name
        if p.is_file():
            return p
    return None


def _gaussian_smooth_1d(x, sigma_samples):
    x = np.asarray(x, dtype=float).ravel()
    sigma_samples = float(sigma_samples)
    if x.size == 0 or (not np.isfinite(sigma_samples)) or sigma_samples <= 0:
        return x.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    k = np.arange(-radius, radius + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma_samples) ** 2)
    w /= np.sum(w)
    return np.convolve(x, w, mode='same')


def _safe_axis_limits(y, pad_frac=0.08, fallback=(0.0, 1.0)):
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if y.size == 0:
        return [float(fallback[0]), float(fallback[1])]

    lo = float(np.min(y))
    hi = float(np.max(y))
    span = hi - lo

    if not np.isfinite(lo) or not np.isfinite(hi):
        return [float(fallback[0]), float(fallback[1])]

    if span <= 0:
        pad = max(1e-3, 0.05 * abs(hi) + 1e-3)
    else:
        pad = max(1e-9, float(pad_frac) * span)

    return [lo - pad, hi + pad]


def plot_cal_vol_first60_for_figure(
    cell_path,
    cal_sr,
    start_s=0.0,
    vol_sr=500.0,
    window_s=60.0,
    save_stem='cal_vol_first60_forFigure',
    add_overlay_panel=True,
    cal_smooth_sigma_s=0.05,
):
    """
    Paper-style trace figure:
    - row 1: voltage only (magenta)
    - row 2: calcium only (green)
    - row 3 (optional): overlay voltage+calcium with separate y-axes
    Saves HTML and SVG in cell folder.
    """
    cell_path = Path(cell_path)
    if not cell_path.is_dir():
        raise FileNotFoundError(f'Folder not found: {cell_path}')

    cal_file = _find_existing_file(cell_path, ['calDF.csv', 'calTraceDF.csv'])
    vol_file = _find_existing_file(cell_path, ['volDF.csv', 'volTraceDF.csv'])

    if cal_file is None:
        raise FileNotFoundError(f'No calcium file found in {cell_path} (expected calDF.csv or calTraceDF.csv)')
    if vol_file is None:
        raise FileNotFoundError(f'No voltage file found in {cell_path} (expected volDF.csv or volTraceDF.csv)')

    cal = _read_trace_csv_1d(cal_file)
    vol = _read_trace_csv_1d(vol_file)

    cal_sr = float(cal_sr)
    start_s = float(start_s)
    vol_sr = float(vol_sr)
    window_s = float(window_s)
    cal_smooth_sigma_s = float(cal_smooth_sigma_s)
    end_s = start_s + window_s

    i0 = max(0, int(round(start_s * vol_sr)))
    i1 = min(len(vol), int(round(end_s * vol_sr)))
    if i1 <= i0:
        raise ValueError('Selected window is outside voltage trace range.')

    ci0 = max(0, int(round(start_s * cal_sr)))
    ci1 = min(len(cal), int(round(end_s * cal_sr)))
    if ci1 <= ci0:
        raise ValueError('Selected window is outside calcium trace range.')

    cal_60 = cal[ci0:ci1]
    cal_sigma_samples = max(0.0, cal_smooth_sigma_s * cal_sr)
    cal_60_smooth = _gaussian_smooth_1d(cal_60, cal_sigma_samples)
    vol_60 = vol[i0:i1]

    t_cal = np.arange(ci0, ci1, dtype=float) / cal_sr
    t_vol = np.arange(i0, i1, dtype=float) / vol_sr

    # Robust limits (finite-only) and consistent voltage scaling across panels
    v_rng = _safe_axis_limits(vol_60, pad_frac=0.06)
    # Add explicit top headroom so spikes do not look visually capped at the panel ceiling.
    v_span = max(1e-9, float(v_rng[1] - v_rng[0]))
    v_rng[1] = float(v_rng[1] + 0.12 * v_span)
    c_rng = _safe_axis_limits(cal_60_smooth, pad_frac=0.10)

    # Keep overlay voltage on the exact same scale as row 1 to prevent visual mismatch/capping
    v_ov_rng = list(v_rng)
    c_ov_rng = _safe_axis_limits(cal_60_smooth, pad_frac=0.08)

    if add_overlay_panel:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.31, 0.31, 0.38],
            specs=[[{}], [{}], [{'secondary_y': True}]],
        )
    else:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.5, 0.5],
            specs=[[{}], [{}]],
        )

    # Row 1: voltage
    fig.add_trace(
        go.Scatter(
            x=t_vol,
            y=vol_60,
            mode='lines',
            line=dict(color='#d62728', width=1.1),
            name='Voltage',
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Row 2: calcium
    fig.add_trace(
        go.Scatter(
            x=t_cal,
            y=cal_60_smooth,
            mode='lines',
            line=dict(color='mediumseagreen', width=1.4),
            name='Calcium',
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Row 3: overlay with dual y-axis
    if add_overlay_panel:
        fig.add_trace(
            go.Scatter(
                x=t_vol,
                y=vol_60,
                mode='lines',
                line=dict(color='#d62728', width=1.1),
                name='Voltage (overlay)',
                showlegend=False,
            ),
            row=3,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=t_cal,
                y=cal_60_smooth,
                mode='lines',
                line=dict(color='mediumseagreen', width=1.4),
                name='Calcium (overlay)',
                showlegend=False,
            ),
            row=3,
            col=1,
            secondary_y=True,
        )

    common_axis_style = dict(
        showgrid=False,
        showline=True,
        linewidth=2.6,
        linecolor='black',
        mirror=False,
        ticks='outside',
        tickwidth=2.4,
        ticklen=7,
        tickfont=dict(size=14, family='Helvetica', color='black'),
    )
    fig.update_xaxes(**common_axis_style)
    fig.update_yaxes(**common_axis_style)

    if add_overlay_panel:
        fig.update_xaxes(title_text='<b>Time (s)</b>', title_font=dict(size=18, family='Helvetica', color='black'), range=[start_s, end_s], row=3, col=1)
    else:
        fig.update_xaxes(title_text='<b>Time (s)</b>', title_font=dict(size=18, family='Helvetica', color='black'), range=[start_s, end_s], row=2, col=1)

    fig.update_yaxes(title_text='<b>Voltage</b>', title_font=dict(size=18, family='Helvetica', color='black'), range=v_rng, row=1, col=1)
    fig.update_yaxes(title_text='<b>Calcium dF/F</b>', title_font=dict(size=18, family='Helvetica', color='black'), range=c_rng, row=2, col=1)

    if add_overlay_panel:
        fig.update_yaxes(title_text='<b>Voltage (overlay)</b>', title_font=dict(size=16, family='Helvetica', color='black'), range=v_ov_rng, row=3, col=1, secondary_y=False)
        fig.update_yaxes(title_text='<b>Calcium dF/F (overlay)</b>', title_font=dict(size=16, family='Helvetica', color='black'), range=c_ov_rng, row=3, col=1, secondary_y=True)

    fig.update_layout(
        template='simple_white',
        width=1500,
        height=760 if add_overlay_panel else 520,
        font=dict(family='Helvetica', size=14, color='black'),
        showlegend=False,
        margin=dict(l=95, r=75, t=25, b=75),
    )

    # Re-assert voltage ranges at the end to guarantee row1 and overlay left axis match exactly.
    fig.update_yaxes(range=v_rng, row=1, col=1)
    if add_overlay_panel:
        fig.update_yaxes(range=v_rng, row=3, col=1, secondary_y=False)

    html_path = cell_path / f'{save_stem}.html'
    svg_path = cell_path / f'{save_stem}.svg'

    fig.write_html(str(html_path))
    try:
        fig.write_image(str(svg_path))
    except Exception as e:
        print(f'[WARN] SVG export failed: {e}')

    print('Saved HTML:', html_path)
    print('Saved SVG :', svg_path)
    return fig, html_path, svg_path


# ===== Example usage =====
CELL_PATH = r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5'  # <-- change
CAL_SR = 30  # <-- change
START_S = 0  # <-- choose start time (s)

fig, html_path, svg_path = plot_cal_vol_first60_for_figure(
    cell_path=CELL_PATH,
    cal_sr=CAL_SR,
    start_s=START_S,
    vol_sr=500.0,
    window_s=29.55,
    cal_smooth_sigma_s=0.03,
    save_stem='cal_vol_first60_forFigure',
    add_overlay_panel=True,
)

# %% ---- forFigure cell 2 ----
# SINGLE_CELL_SVG_OVERLAY_V2
# One saved SVG: voltage + calcium overlay with voltage-detected spikes.
# Size: 21 cm wide x 7 cm high.
# Voltage is red, calcium is dark purple. Normal axes are hidden.
# Spike PKL selection prefers *_rm_complex_highplateau.pkl when available.

import os
import re
import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

# Convert text to vector paths in SVG exports. This avoids PowerPoint/Edge font issues.
plt.rcParams['svg.fonttype'] = 'path'


def _read_trace_csv_1d(csv_path):
    arr = pd.read_csv(csv_path).to_numpy(dtype=float).ravel()
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]

def _find_existing_file(base_path, candidates):
    base_path = Path(base_path)
    for name in candidates:
        p = base_path / name
        if p.is_file():
            return p
    return None

def _cm_to_in(cm):
    return float(cm) / 2.54

def _add_vertical_scale_bar(ax, value, label, color, side='left', y_frac=0.12, label_fontsize=5, x_offset=0.0, label_rotation=0):
    value = float(value)
    if (not np.isfinite(value)) or value <= 0:
        return

    y0_lim, y1_lim = ax.get_ylim()
    yr = float(y1_lim - y0_lim)
    if (not np.isfinite(yr)) or yr <= 0:
        return

    y0 = y0_lim + float(y_frac) * yr
    y1 = y0 + value
    if y1 > y1_lim:
        y1 = y1_lim - 0.04 * yr
        y0 = y1 - value
    if y0 < y0_lim:
        y0 = y0_lim + 0.04 * yr
        y1 = y0 + value

    x = (-0.012 if side == 'left' else 1.012) + float(x_offset)
    ha = 'right' if side == 'left' else 'left'
    text_x = x - 0.006 if side == 'left' else x + 0.006
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    ax.plot([x, x], [y0, y1], transform=trans, color=color, lw=1.4, clip_on=False)
    if label:
        ax.text(text_x, (y0 + y1) / 2.0, label, transform=trans,
                ha=ha, va='center', rotation=float(label_rotation), fontsize=label_fontsize,
                color=color, linespacing=0.9, clip_on=False)

def _unique_sorted_in_bounds(x, n):
    if x is None:
        return np.array([], dtype=int)
    try:
        a = np.asarray(x, dtype=int).ravel()
    except Exception:
        # Support ragged inputs like list[ndarray], list[list[int]], etc.
        vals = []
        try:
            it = list(x) if isinstance(x, (list, tuple, np.ndarray)) else [x]
            for elem in it:
                try:
                    ee = np.asarray(elem, dtype=float).ravel()
                    if ee.size:
                        vals.extend(ee.tolist())
                except Exception:
                    try:
                        vals.append(float(elem))
                    except Exception:
                        pass
            a = np.asarray(vals, dtype=int).ravel()
        except Exception:
            return np.array([], dtype=int)
    if a.size == 0:
        return np.array([], dtype=int)
    a = a[(a >= 0) & (a < int(n))]
    return np.unique(a) if a.size else np.array([], dtype=int)

def _enforce_refractory(idx, min_frames=2):
    idx = np.asarray(idx, dtype=int).ravel()
    if idx.size == 0:
        return idx
    keep = [int(idx[0])]
    for x in idx[1:]:
        if int(x) - keep[-1] >= int(min_frames):
            keep.append(int(x))
    return np.asarray(keep, dtype=int)

def _extract_spikes_from_pkl_payload(payload, n_vol):
    if payload is None:
        return np.array([], dtype=int)
    if isinstance(payload, (list, tuple, np.ndarray)):
        return _unique_sorted_in_bounds(payload, n_vol)
    if not isinstance(payload, dict):
        return np.array([], dtype=int)

    # Prefer corrected/all-spike keys, then merge class-specific spike keys if needed.
    for key in ('spike_indices', 'vm_all_spikes', 'all_spikes', 'spikes', 'spike_idx', 'spikeID'):
        if key in payload:
            sp = _unique_sorted_in_bounds(payload.get(key), n_vol)
            if sp.size:
                return sp

    parts = []
    for key in (
        'vm_simple_spike', 'vm_simple_spikes',
        'vm_complex_spike', 'vm_complex_spikes',
        'vm_plateau_spike', 'vm_plateau_spikes',
        'simple_spikes', 'complex_spikes', 'plateau_spikes',
    ):
        sp = _unique_sorted_in_bounds(payload.get(key), n_vol)
        if sp.size:
            parts.append(sp)
    if parts:
        return np.unique(np.concatenate(parts).astype(int))
    return np.array([], dtype=int)

def _extract_spike_types_from_pkl_payload(payload, n_vol):
    """Return per-type spike indices from known payload keys."""
    if not isinstance(payload, dict):
        return {
            "simple": np.array([], dtype=int),
            "complex": np.array([], dtype=int),
            "plateau": np.array([], dtype=int),
        }

    def _first_existing(keys):
        for k in keys:
            if k in payload:
                return payload.get(k)
        return None

    simple = _unique_sorted_in_bounds(
        _first_existing(["vm_simple_spike", "vm_simple_spikes", "simple_spikes"]), n_vol
    )
    complex_ = _unique_sorted_in_bounds(
        _first_existing(["vm_complex_spike", "vm_complex_spikes", "complex_spikes"]), n_vol
    )
    plateau = _unique_sorted_in_bounds(
        _first_existing(["vm_plateau_spike", "vm_plateau_spikes", "plateau_spikes"]), n_vol
    )

    # Some PKLs store plateau spike indices inside vm_plateaus_dict['spike_indices'].
    if plateau.size == 0 and isinstance(payload.get("vm_plateaus_dict"), dict):
        pidx = payload["vm_plateaus_dict"].get("spike_indices", None)
        plateau = _unique_sorted_in_bounds(pidx, n_vol)

    # Also derive plateau spikes from plateau start/end windows, using available spike train.
    # This is robust when spike_indices is missing/incomplete.
    if isinstance(payload.get("vm_plateaus_dict"), dict):
        pdict = payload["vm_plateaus_dict"]
        p_starts = _unique_sorted_in_bounds(pdict.get("starts", None), n_vol)
        p_ends = _unique_sorted_in_bounds(pdict.get("ends", None), n_vol)
        if p_starts.size and p_ends.size:
            m = min(p_starts.size, p_ends.size)
            p_starts = p_starts[:m]
            p_ends = p_ends[:m]

            all_sp = _unique_sorted_in_bounds(
                _first_existing(["vm_all_spikes", "all_spikes"]), n_vol
            )
            if all_sp.size == 0:
                all_sp = np.unique(np.concatenate([simple, complex_])).astype(int) if (simple.size or complex_.size) else np.array([], dtype=int)

            if all_sp.size:
                pwin = []
                for s, e in zip(p_starts, p_ends):
                    if e < s:
                        s, e = e, s
                    # Treat spikes immediately adjacent to a plateau window as part of the same plateau event.
                    # 15 frames = 30 ms at the 500 Hz voltage sampling used here.
                    gap = 15
                    hit = all_sp[(all_sp >= int(s) - gap) & (all_sp <= int(e) + gap)]
                    if hit.size:
                        pwin.append(hit)
                if pwin:
                    plateau_from_windows = np.unique(np.concatenate(pwin)).astype(int)
                    plateau = np.unique(np.concatenate([plateau, plateau_from_windows])).astype(int) if plateau.size else plateau_from_windows

    # Keep types mutually exclusive for plotting.
    if plateau.size:
        complex_ = complex_[~np.isin(complex_, plateau)]
        simple = simple[~np.isin(simple, plateau)]
    if complex_.size:
        simple = simple[~np.isin(simple, complex_)]

    return {"simple": simple, "complex": complex_, "plateau": plateau}

def _fallback_detect_spikes_from_voltage(vol, min_dist_frames=2):
    vol = np.asarray(vol, dtype=float).ravel()
    if vol.size < 3:
        return np.array([], dtype=int)
    y = vol.copy()
    finite = np.isfinite(y)
    if not finite.any():
        return np.array([], dtype=int)
    med = np.nanmedian(y[finite])
    mad = np.nanmedian(np.abs(y[finite] - med))
    sd = 1.4826 * mad if mad > 0 else np.nanstd(y[finite])
    thr = med + max(3.0 * sd, 0.15 * (np.nanmax(y[finite]) - np.nanmin(y[finite])))
    peaks = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > thr))[0] + 1
    return _enforce_refractory(peaks, min_frames=min_dist_frames)

def _baseline_before_index(trace, exclude_mask, idx, sr_hz, baseline_window_ms=20.0, baseline_percentile=10.0, fallback_pre_frames=3):
    trace = np.asarray(trace, dtype=float).ravel()
    idx = int(idx)
    win = max(1, int(round(float(baseline_window_ms) * float(sr_hz) / 1000.0)))
    lo = max(0, idx - win)
    cand = np.arange(lo, idx, dtype=int)
    if cand.size:
        cand = cand[~exclude_mask[cand]]
    vals = trace[cand] if cand.size else np.array([], dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 3:
        pre = max(1, int(round(float(fallback_pre_frames))))
        vals = trace[max(0, idx - pre):idx]
        vals = vals[np.isfinite(vals)]
    if vals.size:
        return float(np.nanpercentile(vals, float(baseline_percentile)))
    return 0.0

def _compute_burst_aware_spike_heights(
    trace,
    spike_idx,
    vol_sr=500.0,
    baseline_pre_frames=3,
    baseline_window_ms=20.0,
    baseline_percentile=10.0,
    exclude_spike_pad_frames=1,
    event_isi_ms=20.0,
    event_post_ms=50.0,
    exclude_spike_idx=None,
):
    trace = np.asarray(trace, dtype=float).ravel()
    spikes = _unique_sorted_in_bounds(spike_idx, trace.size)
    exclude_spikes = _unique_sorted_in_bounds(
        np.array([], dtype=int) if exclude_spike_idx is None else exclude_spike_idx,
        trace.size,
    )
    excluded_per_spike = np.isin(spikes, exclude_spikes) if spikes.size else np.array([], dtype=bool)
    exclude = np.zeros(trace.size, dtype=bool)
    pad = max(0, int(round(float(exclude_spike_pad_frames))))
    for sp in spikes:
        lo = max(0, int(sp) - pad)
        hi = min(trace.size, int(sp) + pad + 1)
        exclude[lo:hi] = True

    local_heights = np.full(spikes.size, np.nan, dtype=float)
    local_baselines = np.full(spikes.size, np.nan, dtype=float)
    local_peaks = np.full(spikes.size, np.nan, dtype=float)
    for j, sp in enumerate(spikes):
        baseline = _baseline_before_index(
            trace, exclude, int(sp), vol_sr,
            baseline_window_ms=baseline_window_ms,
            baseline_percentile=baseline_percentile,
            fallback_pre_frames=baseline_pre_frames,
        )
        peak = float(trace[int(sp)]) if np.isfinite(trace[int(sp)]) else np.nan
        local_baselines[j] = baseline
        local_peaks[j] = peak
        local_heights[j] = peak - baseline if np.isfinite(peak) and np.isfinite(baseline) else np.nan

    event_gap = max(1, int(round(float(event_isi_ms) * float(vol_sr) / 1000.0)))
    event_post = max(0, int(round(float(event_post_ms) * float(vol_sr) / 1000.0)))
    event_starts = []
    event_ends = []
    event_first_spikes = []
    event_last_spikes = []
    event_n_spikes = []
    event_baselines = []
    event_peaks = []
    event_peak_indices = []
    event_heights = []
    event_id_per_spike = np.full(spikes.size, -1, dtype=np.int64)

    if spikes.size:
        groups = []
        cur = [int(spikes[0])]
        for sp in spikes[1:]:
            sp = int(sp)
            if sp - cur[-1] <= event_gap:
                cur.append(sp)
            else:
                groups.append(cur)
                cur = [sp]
        groups.append(cur)

        spike_to_pos = {int(sp): pos for pos, sp in enumerate(spikes.tolist())}
        for event_id, group in enumerate(groups):
            first_sp = int(group[0])
            last_sp = int(group[-1])
            ev_start = first_sp
            ev_end = min(trace.size - 1, last_sp + event_post)
            baseline = _baseline_before_index(
                trace, exclude, first_sp, vol_sr,
                baseline_window_ms=baseline_window_ms,
                baseline_percentile=baseline_percentile,
                fallback_pre_frames=baseline_pre_frames,
            )
            seg = trace[ev_start:ev_end + 1]
            if seg.size and np.any(np.isfinite(seg)):
                rel_peak = int(np.nanargmax(seg))
                peak_idx = int(ev_start + rel_peak)
                peak = float(trace[peak_idx])
            else:
                peak_idx = int(first_sp)
                peak = np.nan
            height = peak - baseline if np.isfinite(peak) and np.isfinite(baseline) else np.nan
            event_starts.append(ev_start)
            event_ends.append(ev_end)
            event_first_spikes.append(first_sp)
            event_last_spikes.append(last_sp)
            event_n_spikes.append(len(group))
            event_baselines.append(baseline)
            event_peaks.append(peak)
            event_peak_indices.append(peak_idx)
            event_heights.append(height)
            for sp in group:
                pos = spike_to_pos.get(int(sp))
                if pos is not None:
                    event_id_per_spike[pos] = event_id

    event_heights = np.asarray(event_heights, dtype=float)
    event_height_per_spike = np.full(spikes.size, np.nan, dtype=float)
    for j, event_id in enumerate(event_id_per_spike):
        if 0 <= event_id < event_heights.size:
            event_height_per_spike[j] = event_heights[event_id]

    if excluded_per_spike.size:
        local_heights[excluded_per_spike] = np.nan
        event_height_per_spike[excluded_per_spike] = np.nan

    valid_height_mask = np.isfinite(local_heights) & (~excluded_per_spike)

    return {
        'spikes': spikes.astype(np.int64),
        'local_heights': local_heights.astype(float),
        'local_baselines': local_baselines.astype(float),
        'local_peaks': local_peaks.astype(float),
        'excluded_per_spike': excluded_per_spike.astype(bool),
        'valid_height_mask': valid_height_mask.astype(bool),
        'event_id_per_spike': event_id_per_spike.astype(np.int64),
        'event_height_per_spike': event_height_per_spike.astype(float),
        'event_starts': np.asarray(event_starts, dtype=np.int64),
        'event_ends': np.asarray(event_ends, dtype=np.int64),
        'event_first_spikes': np.asarray(event_first_spikes, dtype=np.int64),
        'event_last_spikes': np.asarray(event_last_spikes, dtype=np.int64),
        'event_n_spikes': np.asarray(event_n_spikes, dtype=np.int64),
        'event_baselines': np.asarray(event_baselines, dtype=float),
        'event_peaks': np.asarray(event_peaks, dtype=float),
        'event_peak_indices': np.asarray(event_peak_indices, dtype=np.int64),
        'event_heights': event_heights.astype(float),
    }

def _save_recomputed_spike_heights_to_pkl(
    pkl_path,
    payload,
    spike_idx_global,
    full_vol,
    spike_align_off=0,
    vol_sr=500.0,
    baseline_pre_frames=3,
    baseline_window_ms=20.0,
    baseline_percentile=10.0,
    exclude_spike_pad_frames=1,
    event_isi_ms=20.0,
    event_post_ms=50.0,
    exclude_spike_idx_global=None,
    exclude_spike_reason='complex_or_plateau',
):
    if pkl_path is None or not isinstance(payload, dict):
        return False
    pkl_path = Path(pkl_path)
    metrics = _compute_burst_aware_spike_heights(
        full_vol,
        spike_idx_global,
        vol_sr=vol_sr,
        baseline_pre_frames=baseline_pre_frames,
        baseline_window_ms=baseline_window_ms,
        baseline_percentile=baseline_percentile,
        exclude_spike_pad_frames=exclude_spike_pad_frames,
        event_isi_ms=event_isi_ms,
        event_post_ms=event_post_ms,
        exclude_spike_idx=exclude_spike_idx_global,
    )
    spikes_global = metrics['spikes']
    if spikes_global.size == 0:
        return False
    local_idx = spikes_global - int(spike_align_off)

    payload['spike_heights'] = np.asarray(metrics['local_heights'], dtype=np.float32)
    payload['spike_heights_local'] = np.asarray(metrics['local_heights'], dtype=np.float32)
    payload['spike_height_baselines_local'] = np.asarray(metrics['local_baselines'], dtype=np.float32)
    payload['spike_height_peaks_local'] = np.asarray(metrics['local_peaks'], dtype=np.float32)
    payload['spike_height_indices'] = np.asarray(local_idx, dtype=np.int64)
    payload['spike_height_indices_global_forFigure'] = np.asarray(spikes_global, dtype=np.int64)
    payload['spike_height_excluded_mask'] = np.asarray(metrics['excluded_per_spike'], dtype=bool)
    payload['spike_height_valid_mask'] = np.asarray(metrics['valid_height_mask'], dtype=bool)
    payload['spike_height_excluded_indices'] = np.asarray(local_idx[np.asarray(metrics['excluded_per_spike'], dtype=bool)], dtype=np.int64)
    payload['spike_height_excluded_indices_global_forFigure'] = np.asarray(spikes_global[np.asarray(metrics['excluded_per_spike'], dtype=bool)], dtype=np.int64)
    payload['spike_heights_included_only'] = np.asarray(metrics['local_heights'][np.asarray(metrics['valid_height_mask'], dtype=bool)], dtype=np.float32)
    payload['spike_height_indices_included_only'] = np.asarray(local_idx[np.asarray(metrics['valid_height_mask'], dtype=bool)], dtype=np.int64)

    payload['spike_event_id_per_spike'] = np.asarray(metrics['event_id_per_spike'], dtype=np.int64)
    payload['spike_event_height_per_spike'] = np.asarray(metrics['event_height_per_spike'], dtype=np.float32)
    payload['spike_event_starts'] = np.asarray(metrics['event_starts'] - int(spike_align_off), dtype=np.int64)
    payload['spike_event_ends'] = np.asarray(metrics['event_ends'] - int(spike_align_off), dtype=np.int64)
    payload['spike_event_starts_global_forFigure'] = np.asarray(metrics['event_starts'], dtype=np.int64)
    payload['spike_event_ends_global_forFigure'] = np.asarray(metrics['event_ends'], dtype=np.int64)
    payload['spike_event_first_spikes'] = np.asarray(metrics['event_first_spikes'] - int(spike_align_off), dtype=np.int64)
    payload['spike_event_last_spikes'] = np.asarray(metrics['event_last_spikes'] - int(spike_align_off), dtype=np.int64)
    payload['spike_event_n_spikes'] = np.asarray(metrics['event_n_spikes'], dtype=np.int64)
    payload['spike_event_baselines'] = np.asarray(metrics['event_baselines'], dtype=np.float32)
    payload['spike_event_peaks'] = np.asarray(metrics['event_peaks'], dtype=np.float32)
    payload['spike_event_peak_indices'] = np.asarray(metrics['event_peak_indices'] - int(spike_align_off), dtype=np.int64)
    payload['spike_event_heights'] = np.asarray(metrics['event_heights'], dtype=np.float32)

    payload['spike_height_method'] = {
        'source': 'forFigure.plot_10s_window_with_spikes_and_overlay',
        'saved_against': 'actual spike_idx loaded/aligned by plotting function',
        'spike_heights': 'local per-spike height; kept as compatibility alias for spike_heights_local',
        'local_definition': 'height = voltage[spike] - percentile(non-spike voltage before spike)',
        'event_definition': 'event_height = max(voltage[first_spike:last_spike+event_post]) - percentile(non-spike voltage before first_spike)',
        'baseline_window_ms': float(baseline_window_ms),
        'baseline_percentile': float(baseline_percentile),
        'baseline_pre_frames_fallback': int(max(1, round(float(baseline_pre_frames)))),
        'exclude_spike_pad_frames': int(max(0, round(float(exclude_spike_pad_frames)))),
        'event_isi_ms': float(event_isi_ms),
        'event_post_ms': float(event_post_ms),
        'excluded_spikes': str(exclude_spike_reason),
        'excluded_storage': 'excluded spikes are kept aligned but their heights are NaN; included-only arrays are also saved',
    }
    with open(pkl_path, 'wb') as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return True

def _estimate_segment_offset_in_full_trace(full_vol, seg_vol):
    full = np.asarray(full_vol, dtype=float).ravel()
    seg = np.asarray(seg_vol, dtype=float).ravel()
    if full.size == 0 or seg.size == 0 or seg.size > full.size:
        return None

    step = max(1, int(round(seg.size / 3000)))
    template = seg[::step]
    best_off = None
    best_score = np.inf
    max_off = full.size - seg.size
    probe_step = max(1, int(round(full.size / 2000)))
    for off in range(0, max_off + 1, probe_step):
        cand = full[off:off + seg.size:step]
        if cand.size != template.size:
            continue
        ok = np.isfinite(cand) & np.isfinite(template)
        if int(np.sum(ok)) < 50:
            continue
        tt = template[ok] - np.nanmedian(template[ok])
        cc = cand[ok] - np.nanmedian(cand[ok])
        ts = np.nanstd(tt)
        cs = np.nanstd(cc)
        if (not np.isfinite(ts)) or (not np.isfinite(cs)) or ts <= 0 or cs <= 0:
            continue
        score = float(np.nanmean(((tt / ts) - (cc / cs)) ** 2))
        if score < best_score:
            best_score = score
            best_off = off
    return best_off

def _numeric_csv_values(csv_path):
    p = Path(csv_path)
    if not p.is_file():
        return np.array([], dtype=float)
    raw = pd.read_csv(p, header=None).to_numpy().ravel()
    vals = pd.to_numeric(pd.Series(raw), errors='coerce').dropna().to_numpy(dtype=float)
    return vals[np.isfinite(vals)]

def _state_from_pkl_name(pkl_path):
    name = Path(pkl_path).name.lower()
    m = re.search(r'(?:new)?([mr]\d+)(?:_|\.|$)', name)
    if m:
        return m.group(1)
    m = re.search(r'([mr]\d+)', name)
    return m.group(1) if m else None

def _segment_offsets_from_changepoint(cell_path, n_vol):
    vals = _numeric_csv_values(Path(cell_path) / 'changepoint.csv')
    if vals.size == 0:
        return {}
    cps = [int(round(v)) for v in vals if np.isfinite(v)]
    cps = [v for v in cps if 0 <= v < int(n_vol)]
    if not cps:
        return {}

    labels = []
    for k in range(len(cps) + 1):
        labels.append(f'm{k}') if k % 2 == 0 else labels.append(f'r{k // 2}')
    # Above gives m0,r0,m2,r1,... for k indexing; construct explicitly instead.
    labels = []
    for seg_i in range(len(cps) + 1):
        if seg_i % 2 == 0:
            labels.append(f'm{seg_i // 2}')
        else:
            labels.append(f'r{seg_i // 2}')

    offsets = {labels[0]: 0}
    for label, cp in zip(labels[1:], cps):
        offsets[label] = int(cp)
    return offsets

def _exact_segment_offset_for_pkl(pkl_path, n_vol):
    if pkl_path is None:
        return None
    state = _state_from_pkl_name(pkl_path)
    if state is None:
        return None
    offsets = _segment_offsets_from_changepoint(Path(pkl_path).parent, n_vol)
    return offsets.get(state, None)

def _align_spikes_to_full_trace_if_needed(spike_idx, payload, full_vol, pkl_path=None, vol_sr=500.0):
    sp = _unique_sorted_in_bounds(spike_idx, len(full_vol))
    if sp.size == 0 or not isinstance(payload, dict):
        return sp, 0

    pkl_vol = None
    for key in ('trace_vol', 'vm', 'voltage', 'vol', 'trace_raw', 'raw_voltage'):
        if key in payload:
            try:
                pkl_vol = np.asarray(payload[key], dtype=float).ravel()
            except Exception:
                pkl_vol = None
            if pkl_vol is not None and pkl_vol.size > 0:
                break

    # Motor/repetition segment PKLs store local indices. Prefer exact boundaries
    # from changepoint.csv over correlation-based matching.
    exact_off = _exact_segment_offset_for_pkl(pkl_path, len(full_vol))
    if exact_off is not None and exact_off > 0:
        if pkl_vol is None or pkl_vol.size < len(full_vol):
            name = Path(pkl_path).name if pkl_path is not None else 'pkl'
            print(f'[ALIGN] {name}: shifted spikes by +{exact_off} frames ({exact_off / float(vol_sr):.3f}s) from changepoint.csv')
            return _unique_sorted_in_bounds(sp + int(exact_off), len(full_vol)), int(exact_off)

    # Fallback for older segment files without changepoint.csv.
    if pkl_vol is not None and pkl_vol.size < len(full_vol) and sp.max(initial=0) < pkl_vol.size:
        off = _estimate_segment_offset_in_full_trace(full_vol, pkl_vol)
        if off is not None and off > 0:
            name = Path(pkl_path).name if pkl_path is not None else 'pkl'
            print(f'[ALIGN] {name}: shifted spikes by +{off} frames ({off / float(vol_sr):.3f}s) to full-trace timeline')
            return _unique_sorted_in_bounds(sp + int(off), len(full_vol)), int(off)
    return sp, 0

def _spike_pkl_priority(path, preferred_name=None):
    name = Path(path).name.lower()
    if Path(path).parent.name.lower() == 'v9' and name == 'spike_detection_refined_new.pkl':
        return -2
    if name == 'spike_detection_refined_new_before_complex_event_postpeak_cleanup.pkl':
        return -1
    preferred = str(preferred_name or '').lower()
    if preferred.startswith('final_spikes') and name.startswith('final_spikes'):
        return 0
    if name.startswith('spike_detection_refined_new') and 'rm_complex_highplateau' in name:
        return 1
    if name.startswith('event_spike_overlay__plus_plateau') and 'rm_complex_highplateau' in name:
        return 2
    if preferred and name == preferred:
        return 3
    if name.startswith('spike_detection_refined_new'):
        return 4
    if name.startswith('final_correct_spike_detection'):
        return 5
    if name.startswith('final_spikes'):
        return 6
    return 9

def _candidate_spike_pkls(cell_path, preferred_name=None, spike_source='legacy'):
    cell_path = Path(cell_path)
    spike_source = str(spike_source).strip().lower()
    if spike_source not in {'legacy', 'v9'}:
        raise ValueError("spike_source must be 'legacy' or 'v9'")
    if spike_source == 'v9':
        return [p for p in (
            cell_path / 'v9' / 'spike_detection_refined_new.pkl',
            cell_path / 'v9' / 'spike_detection_refined_new_before_complex_event_postpeak_cleanup.pkl',
        ) if p.is_file()]
    cand = []
    if preferred_name:
        exact = cell_path / str(preferred_name)
        if exact.is_file():
            cand.append(exact)
    cand.extend(Path(x) for x in glob.glob(str(cell_path / 'spike_detection_refined_new*_rm_complex_highplateau.pkl')))
    cand.extend(Path(x) for x in glob.glob(str(cell_path / 'event_spike_overlay__plus_plateau*_rm_complex_highplateau.pkl')))
    cand.extend(Path(x) for x in glob.glob(str(cell_path / 'spike_detection_refined_new*.pkl')))
    cand.extend(Path(x) for x in glob.glob(str(cell_path / 'final_correct_spike_detection*.pkl')))
    cand.extend(Path(x) for x in glob.glob(str(cell_path / 'final_spikes*.pkl')))

    seen, out = set(), []
    for c in cand:
        c = Path(c)
        k = str(c).lower()
        if k not in seen and c.is_file():
            seen.add(k)
            out.append(c)
    return out

def _find_spike_pkl(cell_path, preferred_name='spike_detection_refined_new.pkl', spike_source='legacy'):
    cands = _candidate_spike_pkls(cell_path, preferred_name=preferred_name, spike_source=spike_source)
    if not cands:
        return None

    def _key(path):
        name = Path(path).name.lower()
        m = re.search(r'(?:m|r)?(\d+)(?=.*\.pkl$)', name)
        num = int(m.group(1)) if m else -1
        return (_spike_pkl_priority(path, preferred_name), -num, name)

    return sorted(cands, key=_key)[0]

def _load_segmented_spikes_for_full_trace(cell_path, full_vol, vol_sr=500.0, preferred_name='spike_detection_refined_new.pkl', spike_source='legacy'):
    offsets = _segment_offsets_from_changepoint(cell_path, len(full_vol))
    if not offsets:
        return None

    cands = []
    for c in _candidate_spike_pkls(cell_path, preferred_name=preferred_name, spike_source=spike_source):
        state = _state_from_pkl_name(c)
        if state in offsets:
            cands.append((state, c))
    if not cands:
        return None

    by_state = {}
    for state, c in cands:
        cur = by_state.get(state)
        if cur is None or _spike_pkl_priority(c, preferred_name) < _spike_pkl_priority(cur, preferred_name):
            by_state[state] = c

    all_spikes = []
    all_types = {
        'simple': [],
        'complex': [],
        'plateau': [],
    }
    source_names = []
    for state in sorted(by_state.keys(), key=lambda x: (x[0], int(re.search(r'\d+', x).group(0)) if re.search(r'\d+', x) else -1)):
        c = by_state[state]
        off = int(offsets[state])
        try:
            with open(c, 'rb') as f:
                payload = pickle.load(f)
            sp_local = _extract_spikes_from_pkl_payload(payload, len(full_vol))
            if isinstance(payload, dict):
                pkl_len = None
                for key in ('trace_vol', 'vm', 'voltage', 'vol', 'trace_raw', 'raw_voltage'):
                    if key in payload:
                        try:
                            pkl_len = int(np.asarray(payload[key]).ravel().size)
                        except Exception:
                            pkl_len = None
                        break
                if pkl_len is not None and pkl_len > 0:
                    sp_local = sp_local[sp_local < pkl_len]
            sp_global = _unique_sorted_in_bounds(sp_local + off, len(full_vol))
            if sp_global.size:
                all_spikes.append(sp_global)

            type_local = _extract_spike_types_from_pkl_payload(payload, len(full_vol))
            for k in ('simple', 'complex', 'plateau'):
                arr = np.asarray(type_local.get(k, np.array([], dtype=int)), dtype=int).ravel()
                if isinstance(payload, dict) and pkl_len is not None and pkl_len > 0:
                    arr = arr[arr < pkl_len]
                arr = _unique_sorted_in_bounds(arr + off, len(full_vol))
                if arr.size:
                    all_types[k].append(arr)
            source_names.append(f'{state}:{c.name}@{off}')
        except Exception as e:
            print(f'[WARN] failed loading segmented spikes from {c}: {e}')

    if not all_spikes:
        return None
    spike_idx = np.unique(np.concatenate(all_spikes)).astype(int)
    spike_types = {}
    for k, parts in all_types.items():
        spike_types[k] = np.unique(np.concatenate(parts)).astype(int) if parts else np.array([], dtype=int)
    return spike_idx, spike_types, '; '.join(source_names)

def _choose_best_pkl_for_window(cell_path, preferred_name, full_vol, i0, i1, vol_sr=500.0, spike_source='legacy'):
    cands = _candidate_spike_pkls(cell_path, preferred_name=preferred_name, spike_source=spike_source)
    if not cands:
        return None

    preferred_l = str(preferred_name or '').lower()
    state_match = re.search(r'([mr]\d+)', preferred_l)
    if state_match:
        state = state_match.group(1)
        state_cands = [c for c in cands if state in c.name.lower()]
        if state_cands:
            cands = state_cands

    scored = []
    for c in cands:
        try:
            with open(c, 'rb') as f:
                payload = pickle.load(f)
            sp = _extract_spikes_from_pkl_payload(payload, len(full_vol))
            sp, _ = _align_spikes_to_full_trace_if_needed(sp, payload, full_vol, pkl_path=c, vol_sr=vol_sr)
            n_in = int(np.sum((sp >= int(i0)) & (sp < int(i1))))
            scored.append((_spike_pkl_priority(c, preferred_name), -n_in, c.name.lower(), c, n_in))
        except Exception:
            continue

    if not scored:
        return _find_spike_pkl(cell_path, preferred_name=preferred_name, spike_source=spike_source)

    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    best = scored[0][3]
    best_n = scored[0][4]
    print(f'[PKL-SELECT] chose {best.name} for window ({i0 / vol_sr:.3f}-{i1 / vol_sr:.3f}s), spikes_in_window={best_n}')
    return best

def _gaussian_smooth_1d(x, sigma_samples):
    x = np.asarray(x, dtype=float).ravel()
    sigma_samples = float(sigma_samples)
    if x.size == 0 or (not np.isfinite(sigma_samples)) or sigma_samples <= 0:
        return x.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    k = np.arange(-radius, radius + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma_samples) ** 2)
    w /= np.sum(w)
    return np.convolve(x, w, mode='same')

def _parse_corrdict_sigmas_single(fp):
    name = os.path.basename(str(fp))
    m = re.search(r"corrDict.*_frSm(?P<fr>\d+(?:\.\d+)?)_calSm(?P<cal>\d+(?:\.\d+)?)\.pkl$", name, flags=re.IGNORECASE)
    if m is None:
        return None
    return float(m.group('fr')), float(m.group('cal'))

def _find_corrdict_for_sigmas_single(cell_folder, fr_n=0.1, cal_n=0.1):
    files = sorted(glob.glob(os.path.join(str(cell_folder), 'corrDict*_frSm*_calSm*.pkl')))
    if not files:
        return None, None, None
    fr_n = float(fr_n)
    cal_n = float(cal_n)
    scored = []
    for fp in files:
        sig = _parse_corrdict_sigmas_single(fp)
        if sig is None:
            continue
        fr_s, cal_s = sig
        exact = int(abs(fr_s - fr_n) < 1e-12 and abs(cal_s - cal_n) < 1e-12)
        dist = abs(fr_s - fr_n) + abs(cal_s - cal_n)
        scored.append((1 - exact, dist, abs(fr_s - fr_n), abs(cal_s - cal_n), fp, fr_s, cal_s))
    if not scored:
        return None, None, None
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], str(x[4]).lower()))
    _, _, _, _, fp, fr_s, cal_s = scored[0]
    return fp, fr_s, cal_s

def _load_sst_fr_from_corrdict_single(cell_folder, fr_n=0.1, cal_n=0.1, fallback_cal_sr=30.0):
    fp, fr_s, cal_s = _find_corrdict_for_sigmas_single(cell_folder, fr_n=fr_n, cal_n=cal_n)
    if fp is None:
        return np.array([], dtype=float), np.array([], dtype=float), None
    with open(fp, 'rb') as f:
        d = pickle.load(f)
    if not isinstance(d, dict):
        return np.array([], dtype=float), np.array([], dtype=float), fp
    fr = np.asarray(d.get('fr_on_ca', []), dtype=float).ravel()
    t = np.asarray(d.get('t_ca', []), dtype=float).ravel()
    if t.size == 0 and fr.size > 0:
        t = np.arange(fr.size, dtype=float) / float(fallback_cal_sr)
    n = min(t.size, fr.size)
    if n <= 0:
        return np.array([], dtype=float), np.array([], dtype=float), fp
    t = t[:n]
    fr = fr[:n]
    ok = np.isfinite(t) & np.isfinite(fr)
    return t[ok], fr[ok], fp

def _safe_axis_limits(y, pad_frac=0.50, fallback=(0.0, 1.0)):
    y = np.asarray(y, dtype=float).ravel()
    y = y[np.isfinite(y)]
    if y.size == 0:
        return [float(fallback[0]), float(fallback[1])]
    lo = float(np.min(y))
    hi = float(np.max(y))
    span = hi - lo
    if not np.isfinite(lo) or not np.isfinite(hi):
        return [float(fallback[0]), float(fallback[1])]
    pad = max(1e-3, (float(pad_frac) * span) if span > 0 else 0.05 * abs(hi) + 1e-3)
    return [lo - pad, hi + pad]

def plot_10s_window_with_spikes_and_overlay(
    cell_path,
    cal_sr,
    start_s,
    duration_s=10.0,
    vol_sr=500.0,
    save_stem='cal_vol_single_trace_with_spikes',
    spike_pkl_name='spike_detection_refined_new.pkl',
    spike_source='legacy',
    cal_smooth_sigma_s=0.03,
    fig_width_cm=21.0,
    fig_height_cm=5.0,
    vol_color='#d62728',
    vol_lw=0.4,
    voltageTY='raw',
    voltage_snr_spike_pad_frames=1,
    voltage_snr_complex_post_ms=60.0,
    recompute_spike_heights=True,
    spike_height_baseline_pre_frames=3,
    spike_height_baseline_window_ms=20.0,
    spike_height_baseline_percentile=10.0,
    spike_height_exclude_spike_pad_frames=1,
    spike_height_event_isi_ms=20.0,
    spike_height_event_post_ms=50.0,
    spike_height_exclude_complex=True,
    include_plateau = True,
    plateau_as_complex=False,
    cal_color='#4b0082',
    cal_lw=0.4,
    cal_ylim=None,
    cal_y_range_source='first_60s',
    cal_y_pad_frac=0.25,
    cal_y_percentiles=None,
    spike_color='black',
    spike_s=5,
    color_spikes_by_type=False,
    mark_event_distance_unchosen_spikes=False,
    event_distance_suffix='main',
    unchosen_spike_color='#9e9e9e',
    auto_choose_pkl_for_window=True,
    scale_bar_s=0.1,
    scale_bar_label=None,
    scale_bar_fontsize=20,
    scale_bar_fontweight='normal',
    vol_y_scale_bar_x_offset=0.035,
    vol_y_scale_bar_y_frac=0.22,
    show_sst_fr=False,
    fr_n=0.1,
    fr_cal_n=None,
    fr_color='#8B4513',
    fr_band_y_frac=(0.06, 0.26),
    fr_lw=1.8,
    fr_alpha=0.95,
    show_fr_y_axis=True,
    fr_y_axis_label='FR (Hz)',
    fr_y_axis_x_offset=-0.09,
    fr_y_axis_pad_hz=5.0,
    highlight_ranges=None,
    highlight_edge_color='0.45',
    highlight_edge_lw=2.0,
    highlight_ymin=0.02,
    highlight_ymax=1.18,
):
    cell_path = Path(cell_path)
    if not cell_path.is_dir():
        raise FileNotFoundError(f'Folder not found: {cell_path}')

    cal_file = _find_existing_file(cell_path, ['calDF.csv', 'calTraceDF.csv'])
    vol_file = _find_existing_file(cell_path, ['volDF.csv', 'volTraceDF.csv'])
    if cal_file is None:
        raise FileNotFoundError(f'No calcium file found in {cell_path} (expected calDF.csv or calTraceDF.csv)')
    if vol_file is None:
        raise FileNotFoundError(f'No voltage file found in {cell_path} (expected volDF.csv or volTraceDF.csv)')

    cal = _read_trace_csv_1d(cal_file)
    vol = _read_trace_csv_1d(vol_file)
    cal_sr = float(cal_sr)
    vol_sr = float(vol_sr)
    start_s = float(start_s)
    duration_s = float(duration_s)
    end_s = start_s + duration_s

    i0 = max(0, int(round(start_s * vol_sr)))
    i1 = min(len(vol), int(round(end_s * vol_sr)))
    if i1 <= i0:
        raise ValueError('Selected window is outside voltage trace range.')

    # Match calcium coverage to the voltage window. Some motor/rest segment exports
    # end a few calcium samples before the voltage window; pad with the last finite
    # calcium value so the calcium line reaches the same end time as voltage.
    ci0 = max(0, int(round(start_s * cal_sr)))
    ci1_target = max(ci0 + 1, int(np.ceil((i1 / vol_sr) * cal_sr)))
    if ci1_target > len(cal):
        finite_cal = cal[np.isfinite(cal)]
        pad_value = float(finite_cal[-1]) if finite_cal.size else 0.0
        n_pad = int(ci1_target - len(cal))
        cal = np.concatenate([cal, np.full(n_pad, pad_value, dtype=float)])
        print(f'[CAL-PAD] padded calcium by {n_pad} frames so calcium end >= voltage window end')
    ci1 = min(len(cal), ci1_target)
    if ci1 <= ci0:
        raise ValueError('Selected window is outside calcium trace range.')

    pkl_path = None
    pkl_payload = None
    spike_align_off = 0
    segmented_source = None
    spike_idx = np.array([], dtype=int)
    spike_types = {"simple": np.array([], dtype=int), "complex": np.array([], dtype=int), "plateau": np.array([], dtype=int)}

    segmented = None
    if not str(spike_pkl_name).lower().startswith('final_spikes'):
        segmented = _load_segmented_spikes_for_full_trace(
            cell_path=cell_path,
            full_vol=vol,
            vol_sr=vol_sr,
            preferred_name=spike_pkl_name,
            spike_source=spike_source,
        )
    if segmented is not None:
        spike_idx, spike_types, segmented_source = segmented
    else:
        if bool(auto_choose_pkl_for_window):
            pkl_path = _choose_best_pkl_for_window(
                cell_path=cell_path,
                preferred_name=spike_pkl_name,
                full_vol=vol,
                i0=i0,
                i1=i1,
                vol_sr=vol_sr,
                spike_source=spike_source,
            )
        if pkl_path is None:
            pkl_path = _find_spike_pkl(cell_path, preferred_name=spike_pkl_name, spike_source=spike_source)

        if pkl_path is not None:
            try:
                with open(pkl_path, 'rb') as f:
                    pkl_payload = pickle.load(f)
                spike_idx = _extract_spikes_from_pkl_payload(pkl_payload, len(vol))
                spike_idx, spike_align_off = _align_spikes_to_full_trace_if_needed(
                    spike_idx, payload=pkl_payload, full_vol=vol, pkl_path=pkl_path, vol_sr=vol_sr
                )
                spike_types = _extract_spike_types_from_pkl_payload(pkl_payload, len(vol))
                if int(spike_align_off) != 0:
                    for k in ("simple", "complex", "plateau"):
                        if spike_types[k].size:
                            spike_types[k] = _unique_sorted_in_bounds(spike_types[k] + int(spike_align_off), len(vol))
            except Exception as e:
                print(f'[WARN] failed loading spikes from {pkl_path}: {e}')
                spike_idx = np.array([], dtype=int)
                spike_types = {"simple": np.array([], dtype=int), "complex": np.array([], dtype=int), "plateau": np.array([], dtype=int)}
    if spike_idx.size == 0:
        spike_idx = _fallback_detect_spikes_from_voltage(vol, min_dist_frames=2)

    if bool(recompute_spike_heights):
        try:
            exclude_height_spikes = np.array([], dtype=int)
            if bool(spike_height_exclude_complex):
                exclude_parts = []
                for _exclude_key in ('complex', 'plateau'):
                    _arr = np.asarray(spike_types.get(_exclude_key, np.array([], dtype=int)), dtype=int).ravel()
                    if _arr.size:
                        exclude_parts.append(_arr)
                if exclude_parts:
                    exclude_height_spikes = _unique_sorted_in_bounds(np.concatenate(exclude_parts), len(vol))
            saved_heights = _save_recomputed_spike_heights_to_pkl(
                pkl_path, pkl_payload, spike_idx, vol,
                spike_align_off=spike_align_off,
                vol_sr=vol_sr,
                baseline_pre_frames=spike_height_baseline_pre_frames,
                baseline_window_ms=spike_height_baseline_window_ms,
                baseline_percentile=spike_height_baseline_percentile,
                exclude_spike_pad_frames=spike_height_exclude_spike_pad_frames,
                event_isi_ms=spike_height_event_isi_ms,
                event_post_ms=spike_height_event_post_ms,
                exclude_spike_idx_global=exclude_height_spikes,
                exclude_spike_reason='complex_or_plateau' if bool(spike_height_exclude_complex) else 'none',
            )
            if saved_heights:
                n_excl = int(np.asarray(exclude_height_spikes).size)
                n_keep = int(np.asarray(spike_idx).size) - n_excl
                print(f'[SPIKE-HEIGHT] recomputed and saved {n_keep} included heights ({n_excl} excluded complex/plateau) -> {Path(pkl_path).name}')
            elif segmented_source is not None:
                print('[SPIKE-HEIGHT] segmented spike source; not writing heights back to multiple PKLs from this plotting call')
        except Exception as e:
            print(f'[WARN] failed recomputing/saving spike heights: {e}')

    vol_w = vol[i0:i1]
    cal_w = cal[ci0:ci1]
    cal_sigma_samples = max(0.0, float(cal_smooth_sigma_s) * cal_sr)
    cal_w_smooth = _gaussian_smooth_1d(cal_w, cal_sigma_samples)

    cal_range_mode = str(cal_y_range_source).strip().lower().replace('-', '_')
    if cal_range_mode not in {'window', 'first_60s', 'full'}:
        raise ValueError("cal_y_range_source must be 'window', 'first_60s', or 'full'")
    if cal_range_mode == 'window':
        cal_ref_smooth = cal_w_smooth
    elif cal_range_mode == 'full':
        cal_ref_smooth = _gaussian_smooth_1d(cal, cal_sigma_samples)
    else:
        cal_ref_end = max(1, min(len(cal), int(round(60.0 * cal_sr))))
        cal_ref_smooth = _gaussian_smooth_1d(cal[:cal_ref_end], cal_sigma_samples)

    fr_t_w = np.array([], dtype=float)
    fr_w = np.array([], dtype=float)
    fr_source = None
    if bool(show_sst_fr):
        use_fr_cal_n = float(fr_n) if fr_cal_n is None else float(fr_cal_n)
        try:
            fr_t, fr_all, fr_source = _load_sst_fr_from_corrdict_single(
                cell_path, fr_n=float(fr_n), cal_n=use_fr_cal_n, fallback_cal_sr=cal_sr
            )
            fr_mask = (fr_t >= start_s) & (fr_t <= end_s)
            fr_t_w = fr_t[fr_mask] - start_s
            fr_w = fr_all[fr_mask]
            if fr_t_w.size == 0:
                print(f'[WARN] no SST FR samples in window from {fr_source}')
            elif fr_source is not None:
                print(f'[FR] overlay from {Path(fr_source).name}')
        except Exception as e:
            print(f'[WARN] failed loading SST FR overlay: {e}')
            fr_t_w = np.array([], dtype=float)
            fr_w = np.array([], dtype=float)

    t_vol = np.arange(i0, i1, dtype=float) / vol_sr - start_s
    t_cal = np.arange(ci0, ci1, dtype=float) / cal_sr - start_s
    spk_w = spike_idx[(spike_idx >= i0) & (spike_idx < i1)]
    unchosen_spk_w = np.array([], dtype=int)
    if bool(mark_event_distance_unchosen_spikes):
        event_suffix = str(event_distance_suffix).strip() or 'main'
        event_table_path = cell_path / 'event_cal3' / 'event_distance' / f'event_table_cal3_{event_suffix}.csv'
        if not event_table_path.is_file():
            print(f'[WARN] event-distance table not found; cannot mark unchosen spikes: {event_table_path}')
        else:
            try:
                event_table = pd.read_csv(event_table_path)
                required_cols = {'first_spike', 'last_spike', 'include'}
                if not required_cols.issubset(event_table.columns):
                    print(f'[WARN] event-distance table lacks required columns {sorted(required_cols)}: {event_table_path}')
                else:
                    include_text = event_table['include'].astype(str).str.strip().str.lower()
                    is_included = include_text.isin({'true', '1', 'yes'})
                    rejected_events = event_table.loc[~is_included, ['first_spike', 'last_spike']].copy()
                    rejected_events['first_spike'] = pd.to_numeric(rejected_events['first_spike'], errors='coerce')
                    rejected_events['last_spike'] = pd.to_numeric(rejected_events['last_spike'], errors='coerce')
                    rejected_parts = []
                    for first_spike, last_spike in rejected_events.dropna().to_numpy():
                        lo = int(min(first_spike, last_spike))
                        hi = int(max(first_spike, last_spike))
                        rejected_parts.append(spike_idx[(spike_idx >= lo) & (spike_idx <= hi)])
                    if rejected_parts:
                        unchosen_all = np.unique(np.concatenate(rejected_parts)).astype(int)
                        unchosen_spk_w = unchosen_all[(unchosen_all >= i0) & (unchosen_all < i1)]
                    print(f'[EVENT-DISTANCE] {int(unchosen_spk_w.size)} unchosen spikes in window from {event_table_path.name}')
            except Exception as exc:
                print(f'[WARN] failed loading event-distance table {event_table_path}: {exc}')
    chosen_spk_w = spk_w[~np.isin(spk_w, unchosen_spk_w)]
    spk_t = chosen_spk_w.astype(float) / vol_sr - start_s

    vol_plot = vol.copy().astype(float)
    voltage_mode = str(voltageTY).strip().lower()
    vol_scale_value = 1.00
    vol_scale_label = '100%\n\u0394F/F'
    if voltage_mode in {'snr', 'z', 'zscore', 'robust_z'}:
        baseline_mask = np.isfinite(vol_plot)
        exclude = np.zeros(vol_plot.shape, dtype=bool)
        pad = max(0, int(round(float(voltage_snr_spike_pad_frames))))
        for sp in np.asarray(spike_idx, dtype=int).ravel():
            if 0 <= sp < exclude.size:
                lo = max(0, sp - pad)
                hi = min(exclude.size, sp + pad + 1)
                exclude[lo:hi] = True
        complex_post_frames = max(0, int(round(float(voltage_snr_complex_post_ms) * float(vol_sr) / 1000.0)))
        for sp in np.asarray(spike_types.get('complex', np.array([], dtype=int)), dtype=int).ravel():
            if 0 <= sp < exclude.size:
                lo = max(0, sp - pad)
                hi = min(exclude.size, sp + complex_post_frames + pad + 1)
                exclude[lo:hi] = True
        baseline_mask &= ~exclude
        baseline_vals = vol_plot[baseline_mask]
        if baseline_vals.size < 5:
            baseline_vals = vol_plot[np.isfinite(vol_plot)]
        center = float(np.nanmedian(baseline_vals)) if baseline_vals.size else 0.0
        mad = float(np.nanmedian(np.abs(baseline_vals - center))) if baseline_vals.size else np.nan
        robust_std = 1.4826 * mad if np.isfinite(mad) else np.nan
        if (not np.isfinite(robust_std)) or robust_std <= 0:
            robust_std = float(np.nanstd(baseline_vals)) if baseline_vals.size else np.nan
        if np.isfinite(robust_std) and robust_std > 0:
            vol_plot = (vol_plot - center) / robust_std
            vol_scale_value = 5.0
            vol_scale_label = 'SNR=5'
        else:
            print('[WARN] voltageTY=snr requested but robust std could not be estimated; plotting raw voltage')
            voltage_mode = 'raw'

    vol_w = vol_plot[i0:i1]
    spk_y = vol_plot[chosen_spk_w] if chosen_spk_w.size else np.array([], dtype=float)
    # If include_plateau=False, do not draw plateau as green.
# Treat plateau spikes as complex spikes instead.
    spike_types_for_plot = {
        k: np.asarray(spike_types.get(k, np.array([], dtype=int)), dtype=int).ravel()
        for k in ("simple", "complex", "plateau")
            }

    if (not bool(include_plateau)) or bool(plateau_as_complex):
        spike_types_for_plot["complex"] = np.unique(
            np.concatenate([
                spike_types_for_plot["complex"],
                spike_types_for_plot["plateau"],
            ])
        ).astype(int)
        spike_types_for_plot["plateau"] = np.array([], dtype=int)
    spk_types_w = {}
    

    for _k in ("simple", "complex", "plateau"):
        arr = np.asarray(spike_types_for_plot.get(_k, np.array([], dtype=int)), dtype=int).ravel()
        arr = arr[(arr >= i0) & (arr < i1)]
        arr = arr[~np.isin(arr, unchosen_spk_w)]
        spk_types_w[_k] = arr
    if bool(color_spikes_by_type):
        print(
            "Spikes by type in window:",
            f"simple={int(spk_types_w['simple'].size)}",
            f"complex={int(spk_types_w['complex'].size)}",
            f"plateau={int(spk_types_w['plateau'].size)}",
        )

    v_rng = _safe_axis_limits(vol_w, pad_frac=0.25)
    if cal_ylim is not None:
        c_rng = np.asarray(cal_ylim, dtype=float).ravel()
        if c_rng.size != 2 or (not np.all(np.isfinite(c_rng))) or c_rng[1] <= c_rng[0]:
            raise ValueError('cal_ylim must be a finite (min, max) pair with max > min')
        c_rng = [float(c_rng[0]), float(c_rng[1])]
    else:
        cal_range_values = np.asarray(cal_ref_smooth, dtype=float).ravel()
        cal_range_values = cal_range_values[np.isfinite(cal_range_values)]
        if cal_y_percentiles is not None and cal_range_values.size:
            pct = np.asarray(cal_y_percentiles, dtype=float).ravel()
            if pct.size != 2 or (not np.all(np.isfinite(pct))) or pct[0] < 0 or pct[1] > 100 or pct[1] <= pct[0]:
                raise ValueError('cal_y_percentiles must be a (low, high) percentile pair within 0..100')
            lo, hi = np.nanpercentile(cal_range_values, pct)
            span = float(hi - lo)
            pad = max(1e-6, float(cal_y_pad_frac) * span if span > 0 else 0.05 * max(abs(float(hi)), 1.0))
            c_rng = [float(lo - pad), float(hi + pad)]
        else:
            c_rng = _safe_axis_limits(cal_range_values, pad_frac=float(cal_y_pad_frac))

    fig, ax = plt.subplots(figsize=(_cm_to_in(fig_width_cm), _cm_to_in(fig_height_cm)))
    ax2 = ax.twinx()
    fr_axis_info = None

    if bool(show_sst_fr) and fr_t_w.size > 0:
        finite_fr = fr_w[np.isfinite(fr_w)]
        if finite_fr.size > 0:
            fr_min = float(np.nanmin(finite_fr))
            fr_max = float(np.nanmax(finite_fr))
            fr_pad = float(fr_y_axis_pad_hz) if fr_y_axis_pad_hz is not None else 5.0
            if (not np.isfinite(fr_pad)) or fr_pad < 0:
                fr_pad = 5.0
            fr_lo = float(np.floor(fr_min))
            fr_hi = float(np.ceil(fr_max + fr_pad))
            if np.isfinite(fr_lo) and np.isfinite(fr_hi) and fr_hi <= fr_lo:
                fr_lo -= 1.0
                fr_hi += 1.0
            if np.isfinite(fr_lo) and np.isfinite(fr_hi) and fr_hi > fr_lo:
                band0, band1 = float(fr_band_y_frac[0]), float(fr_band_y_frac[1])
                band0 = max(0.0, min(1.0, band0))
                band1 = max(band0 + 1e-3, min(1.0, band1))
                c0, c1 = float(c_rng[0]), float(c_rng[1])
                y0 = c0 + band0 * (c1 - c0)
                y1 = c0 + band1 * (c1 - c0)
                fr_clip = np.clip(fr_w, fr_lo, fr_hi)
                fr_y = y0 + ((fr_clip - fr_lo) / (fr_hi - fr_lo)) * (y1 - y0)
                ax2.plot(fr_t_w, fr_y, color=fr_color, lw=float(fr_lw), alpha=float(fr_alpha), zorder=1)
                fr_axis_info = {
                    'fr_lo': float(fr_lo),
                    'fr_hi': float(fr_hi),
                    'y0': float(y0),
                    'y1': float(y1),
                }

    ax.plot(t_vol, vol_w, color=vol_color, lw=float(vol_lw), alpha=0.9, zorder=2)
    ax2.plot(t_cal, cal_w_smooth, color=cal_color, lw=float(cal_lw), alpha=0.95, zorder=3)
    if unchosen_spk_w.size > 0:
        ax.scatter(
            unchosen_spk_w.astype(float) / vol_sr - start_s,
            vol_plot[unchosen_spk_w],
            s=float(spike_s), color=unchosen_spike_color, marker='o',
            linewidths=0, zorder=4, clip_on=False
        )
    if chosen_spk_w.size > 0:
        if bool(color_spikes_by_type) and (
            spk_types_w["simple"].size or spk_types_w["complex"].size or spk_types_w["plateau"].size
        ):
            type_colors = {
                "simple": "black",   # simple
                "complex": "red",    # complex non-plateau
                "plateau": "#2ca02c", # plateau (green)
            }
            typed_union = np.unique(np.concatenate([v for v in spk_types_w.values() if v.size])) if any(v.size for v in spk_types_w.values()) else np.array([], dtype=int)
            untyped = chosen_spk_w[~np.isin(chosen_spk_w, typed_union)] if typed_union.size else chosen_spk_w
            if untyped.size:
                ax.scatter(
                    untyped.astype(float) / vol_sr - start_s,
                    vol_plot[untyped], s=float(spike_s), color='black', marker='o',
                    linewidths=0, zorder=4, clip_on=False
                )
            for _k in ("simple", "complex", "plateau"):
                arr = spk_types_w[_k]
                if arr.size == 0:
                    continue
                _t = arr.astype(float) / vol_sr - start_s
                _y = vol_plot[arr]
                ax.scatter(
                    _t, _y, s=float(spike_s), color=type_colors[_k], marker='o',
                    linewidths=0, zorder=5, clip_on=False
                )
        else:
            ax.scatter(spk_t, spk_y, s=float(spike_s), color=spike_color, marker='o', linewidths=0, zorder=5, clip_on=False)

    if highlight_ranges is not None:
        _ranges = np.asarray(highlight_ranges, dtype=float)
        if _ranges.ndim == 1 and _ranges.size == 2:
            _ranges = _ranges.reshape(1, 2)
        rect_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for t0, t1 in _ranges:
            if (float(t0) >= start_s) and (float(t1) <= end_s) and (float(t1) > duration_s):
                t0, t1 = float(t0) - start_s, float(t1) - start_s
            rect = plt.Rectangle((float(t0), float(highlight_ymin)), float(t1) - float(t0), float(highlight_ymax) - float(highlight_ymin), transform=rect_trans, fill=False, edgecolor=highlight_edge_color, lw=float(highlight_edge_lw), clip_on=False, zorder=20)
            ax.add_patch(rect)

    ax.set_xlim(0.0, duration_s)
    ax.set_ylim(v_rng)
    ax2.set_ylim(c_rng)

    for a in (ax, ax2):
        a.tick_params(axis='both', which='both', left=False, right=False, bottom=False, top=False,
                      labelleft=False, labelright=False, labelbottom=False)
        for spine in a.spines.values():
            spine.set_visible(False)

    # Apply layout before drawing figure-coordinate scale objects.
    left_margin = 0.14
    right_margin = 0.90
    fig.subplots_adjust(left=left_margin, right=right_margin, top=0.92, bottom=0.14)

    _add_vertical_scale_bar(
        ax, vol_scale_value, vol_scale_label, vol_color, side='left',
        y_frac=float(vol_y_scale_bar_y_frac),
        label_fontsize=20, x_offset=float(vol_y_scale_bar_x_offset),
        label_rotation=90 if str(vol_scale_label).startswith('SNR') else 0
    )
    if bool(show_sst_fr) and bool(show_fr_y_axis) and fr_axis_info is not None:
        fr_lo = fr_axis_info['fr_lo']
        fr_hi = fr_axis_info['fr_hi']
        y0 = fr_axis_info['y0']
        y1 = fr_axis_info['y1']

        def _hz_to_fr_y(hz):
            return y0 + ((np.asarray(hz) - fr_lo) / (fr_hi - fr_lo)) * (y1 - y0)

        bbox = ax.get_position()
        x_axis = bbox.x0 + float(fr_y_axis_x_offset) * bbox.width
        tick_len = 0.006
        tick_label_pad = 0.004
        label_pad = 0.032

        def _data_y_to_fig_y(y_data):
            return fig.transFigure.inverted().transform(ax2.transData.transform((0.0, float(y_data))))[1]

        y0_fig = _data_y_to_fig_y(y0)
        y1_fig = _data_y_to_fig_y(y1)
        fig.add_artist(plt.Line2D([x_axis, x_axis], [y0_fig, y1_fig],
                                  transform=fig.transFigure, color=fr_color, lw=0.8, zorder=1002))

        fr_lo_i = int(round(fr_lo))
        fr_hi_i = int(round(fr_hi))
        fr_mid_i = int(round((fr_lo_i + fr_hi_i) / 2.0))
        fr_ticks = np.array(sorted(set([fr_lo_i, fr_mid_i, fr_hi_i])), dtype=float)
        for tick in fr_ticks:
            tick_y_fig = _data_y_to_fig_y(_hz_to_fr_y(tick))
            fig.add_artist(plt.Line2D([x_axis - tick_len, x_axis], [tick_y_fig, tick_y_fig],
                                      transform=fig.transFigure, color=fr_color, lw=0.8, zorder=1003))
            fig.text(x_axis - tick_len - tick_label_pad, tick_y_fig, str(int(tick)),
                     ha='right', va='center', fontsize=20, color=fr_color, zorder=1004)

        fig.text(x_axis - label_pad, (y0_fig + y1_fig) / 2.0, str(fr_y_axis_label),
                 ha='center', va='center', rotation=90, fontsize=20, color=fr_color, zorder=1004)
    _add_vertical_scale_bar(ax2, 0.20, '20%\n\u0394F/F', cal_color, side='right', label_fontsize=20)

    # x scale bar + label in reserved figure space below the trace.
    bar_len = min(float(scale_bar_s), duration_s)
    bar_frac = bar_len / duration_s if duration_s > 0 else 0.05
    x0_fig = left_margin
    x1_fig = left_margin + (right_margin - left_margin) * min(1.0, bar_frac)
    if scale_bar_label is None:
        scale_bar_label = f'{bar_len:g} sec' if bar_len >= 1 else f'{bar_len * 1000:g} ms'
    fig.add_artist(plt.Line2D([x0_fig, x1_fig], [0.12, 0.12],
                              transform=fig.transFigure, color='black', lw=1.8, zorder=1000))
    fig.text((x0_fig + x1_fig) / 2.0, 0.070, str(scale_bar_label),
             ha='center', va='center', fontsize=float(scale_bar_fontsize), fontweight=scale_bar_fontweight, color='black', zorder=1001)


    svg_path = cell_path / f'{save_stem}.svg'
    html_path = cell_path / f'{save_stem}.html'
    fig.savefig(svg_path, format='svg', transparent=True, bbox_inches=None)
    svg_text = svg_path.read_text(encoding='utf-8')
    html_path.write_text(
        '<!doctype html><html><head><meta charset="utf-8"></head>'
        '<body style="margin:0;background:white;">' + svg_text + '</body></html>',
        encoding='utf-8',
    )
    plt.close(fig)

    pkl_name = segmented_source if segmented_source is not None else (pkl_path.name if pkl_path is not None else 'fallback_voltage_detection')
    print('Spike source:', pkl_name)
    print('Spikes in window:', int(spk_w.size))
    print('Saved SVG :', svg_path)
    print('Saved HTML:', html_path)
    return svg_path


# ===== Example usage =====
RUN_FOR_SST = True  # True -> use SST-style final_spikes.pkl
CELL_PATH = r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\rl\03-02-2026-awake\fov2\cell0'

CAL_SR = 29.1
START_S =29
WINDOW_S = 9
SPIKE_PKL_NAME = 'final_spikes.pkl' if RUN_FOR_SST else 'spike_detection_refined_new.pkl'
SPIKE_SOURCE = 'legacy' if RUN_FOR_SST else 'v9'
SHOW_SST_FR_OVERLAY = False  # True -> draw brown SST FR band from corrDict
SHOW_PYR_EVENT_DISTANCE_UNCHOSEN = False  # True -> grey spikes from event_distance events with include=False

svg_path = plot_10s_window_with_spikes_and_overlay(
    cell_path=CELL_PATH,
    cal_sr=CAL_SR,
    start_s=START_S,
    voltageTY='snr',
    duration_s=WINDOW_S,
    include_plateau=False,
    plateau_as_complex=True,
    cal_smooth_sigma_s=0.00,
    vol_sr=500.0,
    fig_width_cm=20,
    fig_height_cm=2,
    # Window-based range, but ignore extreme outliers
    # cal_y_range_source='first_60s',
    # cal_y_percentiles=(2, 98),
    # cal_y_pad_frac=0.08,
    save_stem=f'cal_vol_single_trace_with_spikes{START_S}_{WINDOW_S}',
    spike_pkl_name=('final_spikes.pkl' if RUN_FOR_SST else 'spike_detection_refined_new_rm_complex_highplateau.pkl'),
    spike_source=SPIKE_SOURCE,
    vol_color=('#1f77b4' if RUN_FOR_SST else '#d62728'),
    vol_lw=0.3,
    cal_lw=0.4,
    spike_s=3,
    color_spikes_by_type=(False if RUN_FOR_SST else True),
    mark_event_distance_unchosen_spikes=(SHOW_PYR_EVENT_DISTANCE_UNCHOSEN and not RUN_FOR_SST),
    event_distance_suffix='main',  # use 'm0', 'r0', etc. for the matching Pyr event table
    auto_choose_pkl_for_window=False,
    
    scale_bar_s=0.5,
    scale_bar_label='0.5 sec',
    scale_bar_fontweight='normal',
    vol_y_scale_bar_x_offset=0,
    vol_y_scale_bar_y_frac=0.22,
    show_sst_fr=(SHOW_SST_FR_OVERLAY and RUN_FOR_SST),
    fr_n=0.1,
    fr_cal_n=0.1,
    fr_color="#000000",
    fr_band_y_frac=(0.08, 0.34),
    fr_lw=1.3,
    fr_alpha=0.95,
    show_fr_y_axis=True,
    fr_y_axis_label='FR (Hz)',
    fr_y_axis_x_offset=-0.07,
    fr_y_axis_pad_hz=5.0,
   #highlight_ranges=[(52, 54),(54.4, 56.4)],  # example: [(25.0, 34.0)] seconds from START_S
    #highlight_edge_color='0.55',
  # highlight_edge_lw=1.5,
   # highlight_ymin=0.02,
    #highlight_ymax=0.98,
)

# %% ---- forFigure cell 3 ----
SST_CELL_FOLDERS = [r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\rl\03-02-2026-awake\fov2\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\r\08-01-2025-anst\fov3\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc27\L\13-01-2026-Anst\fov2\cell1',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc29\03-02-2026-ansa\fov2\cell1'
                    
    # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\SST\...\cell0',
]

SST_OUT_SVG = r'E:\presentation\final_figure\SST\forFigure_cellrepeatFinal.svg'

plot_multi_cell_cal_vol_svg_sst(
    cell_folders=SST_CELL_FOLDERS,
    out_svg=SST_OUT_SVG,
    default_cal_sr=30.0,
    vol_sr=500.0,
    start_s=0.0,
    duration_s=90,
    fig_width_cm=95.0,
    row_height_cm=1.4,
    cal_smooth_sigma_s=0.06,
    show_fr_trace=True,
    fr_separate_row=True,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.05,
    fr_color='black',
    voltageTY='snr',
    voltage_snr_spike_pad_frames=1,
    scale_bar_s=2.0,
    highlight_ranges_by_row={1: [(29.0, 38.0)], 2: [(38.0, 47)], 3:[],4: [(5, 14),(55, 64)]},
    highlight_edge_color='0.55',
    highlight_edge_lw=1.6,
    highlight_ymin=-0.03,
    highlight_ymax=1.06,
    sst_final_csv=r'Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\Dendrites\\SST_final.csv',
    strict_cal_sr_lookup=False,
)

# %% ---- forFigure cell 4 ----
CELL_FOLDERS = [#r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\19-11-2025-awake\fov19\cell1',
#                 r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\fov2\cell1',
                # fig3
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov7\cell1',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\l\20-08-25-ans\cell0',
               r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\04-02-2026-MOTOR\FOV1\cell2',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\05-11-2025-motor\fov16\cell0',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov6\cell0',
                
                
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell4',
                
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\RUGC44\L\12-01-2025-awake\fov18\cell1',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\RUGC44\L\12-01-2025-awake\fov18\cell2',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0'
                #fig1
               # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell0',
               #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell3',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0'

    # r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\...\cell0",
    # r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\...\cell1",
]
highlight_ranges_by_row={1: [(25, 30)],2:[(33.5,38.5)],3:[()],4:[(31.5,36.5)],5:[23.5,28.5]}
OUT_SVG = r"E:\presentation\final_figure\Pyr\forFigure_multi_cells_fig3.svg"
r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell0',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell3',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
                r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0',

PYR_SPIKE_SOURCE = 'v9'  # 'v9' or 'legacy'
# Set duration_s=None to use full overlap duration in each folder.
# Use start_s/duration_s to align a specific window across all folders.
plot_multi_cell_cal_vol_svg(
    cell_folders=CELL_FOLDERS,
    out_svg=OUT_SVG,
    spike_source=PYR_SPIKE_SOURCE,
    vol_sr=500.0,
    start_s=0.0,
    duration_s=60,
    fig_width_cm=18.5,
    row_height_cm=1.2,
    cal_smooth_sigma_s=0.00,
    show_fr_trace=True,
    fr_separate_row=True,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.05,
    fr_color='black',
    #highlight_ranges_by_row={1: [(29.5, 38.5)] ,2:[(17.5, 26.5)],3:[(50.2, 59.2)],4:[(31.5,36.5)]},
)

# %% ---- forFigure cell 6 ----
# MULTI_CELL_SVG_STACK_V1
# Build one stacked SVG from multiple cell folders.
# Figure width: 21 cm
# Row height per trace: 1.4 cm
# Each row plots Voltage + Calcium with separate y-axes.
# Axes are hidden; floating scale bars show 2 s and 20% dF/F.

from pathlib import Path
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms


def _read_trace_csv_1d(csv_path):
    arr = pd.read_csv(csv_path).to_numpy(dtype=float).ravel()
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]


def _find_existing_file(base_path, candidates):
    base_path = Path(base_path)
    for name in candidates:
        p = base_path / name
        if p.is_file():
            return p
    return None


def _gaussian_smooth_1d(x, sigma_samples):
    x = np.asarray(x, dtype=float).ravel()
    sigma_samples = float(sigma_samples)
    if x.size == 0 or (not np.isfinite(sigma_samples)) or sigma_samples <= 0:
        return x.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    k = np.arange(-radius, radius + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma_samples) ** 2)
    w /= np.sum(w)
    return np.convolve(x, w, mode='same')


def _cm_to_in(cm):
    return float(cm) / 2.54


def _norm_folder_key(path_like):
    s = str(path_like).strip().strip('"').strip("'")
    s = s.rstrip('/\\').strip()
    return os.path.normcase(os.path.normpath(s))


def _build_cal_sr_lookup_from_csv(cal_sr_csv, label='calcium metadata CSV'):
    if cal_sr_csv is None or str(cal_sr_csv).strip() == '':
        return {}
    p = Path(cal_sr_csv)
    if not p.is_file():
        print(f'[WARN] {label} not found: {p}')
        return {}

    df = pd.read_csv(p)
    need = {'Link', 'CALsr'}
    if not need.issubset(set(df.columns)):
        raise ValueError(f'{label} must include columns {need}; got {list(df.columns)}')

    lookup = {}
    for _, row in df.iterrows():
        link = row.get('Link', None)
        calsr = row.get('CALsr', np.nan)
        if not isinstance(link, str) or len(link.strip()) == 0:
            continue
        try:
            calsr = float(calsr)
        except Exception:
            continue
        if not np.isfinite(calsr) or calsr <= 0:
            continue
        lookup[_norm_folder_key(link)] = calsr
    return lookup


def _build_corr_summary_lookup(corr_summary_csv):
    if corr_summary_csv is None or str(corr_summary_csv).strip() == '':
        return {}
    p = Path(corr_summary_csv)
    if not p.is_file():
        print(f'[WARN] correlation summary CSV not found: {p}')
        return {}
    df = pd.read_csv(p)
    if 'cell_path' not in df.columns:
        print(f'[WARN] correlation summary CSV has no cell_path column: {p}')
        return {}
    lookup = {}
    for _, row in df.iterrows():
        cell_path = row.get('cell_path', None)
        if not isinstance(cell_path, str) or len(cell_path.strip()) == 0:
            continue
        lookup[_norm_folder_key(cell_path)] = row.to_dict()
    return lookup


def _resolve_cal_sr_for_cell(cell_folder, cal_sr_lookup, default_cal_sr=30.0, strict=True):
    key = _norm_folder_key(cell_folder)
    if key in cal_sr_lookup:
        return float(cal_sr_lookup[key])
    if strict:
        raise KeyError(f'No CALsr found in PyrLow/PyrAll tables for cell folder: {cell_folder}')
    return float(default_cal_sr)

def _unique_sorted_in_bounds(x, n):
    if x is None:
        return np.array([], dtype=int)
    vals = []
    try:
        arr = np.asarray(x, dtype=object).ravel()
    except Exception:
        arr = [x]
    for elem in arr:
        if isinstance(elem, dict):
            continue
        try:
            ee = np.asarray(elem, dtype=float).ravel()
        except Exception:
            continue
        vals.extend(ee[np.isfinite(ee)].tolist())
    if len(vals) == 0:
        return np.array([], dtype=int)
    out = np.unique(np.asarray(vals, dtype=float).astype(int))
    out = out[(out >= 0) & (out < int(n))]
    return out.astype(int)

def _extract_spike_indices_from_payload(payload):
    if isinstance(payload, dict):
        preferred = [
            'vm_all_spikes', 'input_spikes', 'spike_indices', 'final_spike_idx',
            'final_spikes', 'spike_idx', 'spikes', 'all_spikes',
            'spike_height_indices_global_forFigure', 'spike_height_indices',
            'vm_simple_spikes', 'vm_complex_spikes', 'simple_spikes', 'idx', 'locs'
        ]
        for key in preferred:
            if key in payload:
                return payload[key]
        for value in payload.values():
            try:
                arr = np.asarray(value)
                if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
                    return value
            except Exception:
                continue
        return None
    return payload

def _extract_spike_types_from_payload(payload, n_vol):
    empty = np.array([], dtype=int)
    if not isinstance(payload, dict):
        return {'simple': empty, 'complex': empty}

    def _first(keys):
        for key in keys:
            if key in payload:
                return payload[key]
        return None

    simple = _unique_sorted_in_bounds(_first(['vm_simple_spike', 'vm_simple_spikes', 'simple_spikes']), n_vol)
    complex_ = _unique_sorted_in_bounds(_first(['vm_complex_spike', 'vm_complex_spikes', 'complex_spikes']), n_vol)
    plateau = _unique_sorted_in_bounds(_first(['vm_plateau_spike', 'vm_plateau_spikes', 'plateau_spikes']), n_vol)
    if plateau.size == 0 and isinstance(payload.get('vm_plateaus_dict'), dict):
        plateau = _unique_sorted_in_bounds(payload['vm_plateaus_dict'].get('spike_indices', None), n_vol)
    if plateau.size:
        complex_ = np.unique(np.concatenate([complex_, plateau])).astype(int) if complex_.size else plateau
        simple = simple[~np.isin(simple, complex_)]
    return {'simple': simple.astype(int), 'complex': complex_.astype(int)}

def _looks_like_motor_folder(cell_folder):
    return 'motor' in str(cell_folder).lower()

def _folder_has_file_case_insensitive(folder, filename):
    folder = Path(folder)
    if not folder.exists():
        return False
    target = str(filename).lower()
    return any(child.is_file() and child.name.lower() == target for child in folder.iterdir())

def _has_motor_transition_files(cell_folder):
    return (
        _folder_has_file_case_insensitive(cell_folder, 'changepoint.csv')
        and _folder_has_file_case_insensitive(cell_folder, 'volTraceRest0.csv')
    )

def _motor_transition_times_s(cell_folder, vol_sr=500.0):
    if not _has_motor_transition_files(cell_folder):
        return []
    try:
        import pyr_suite2p_based as psb
        cp_vals, _cp_path = psb._extract_changepoints(str(cell_folder))
        cp_vals = np.asarray(cp_vals, dtype=float).ravel()
        cp_vals = cp_vals[np.isfinite(cp_vals)]
        if cp_vals.size == 0 or float(vol_sr) <= 0:
            return []
        return sorted(set((cp_vals / float(vol_sr)).tolist()))
    except Exception as exc:
        print(f'[WARN] failed loading motor transition points for {cell_folder}: {exc}')
        return []

def _load_merged_motor_spike_payload(cell_folder, n_vol=None):
    try:
        import pyr_event_cal3_pipeline as pe3
        pkl_paths = pe3._find_plus_plateau_pkls(str(cell_folder))
        merged_path, payload, _vol_src, _cal_src = pe3._merge_motor_chunk_payloads(str(cell_folder), pkl_paths)
        if not isinstance(payload, dict):
            return None, '', None
        spk = _unique_sorted_in_bounds(_extract_spike_indices_from_payload(payload), n_vol if n_vol is not None else 10**12)
        spike_types = _extract_spike_types_from_payload(payload, n_vol if n_vol is not None else 10**12)
        if spk.size and not spike_types['simple'].size and not spike_types['complex'].size:
            spike_types['simple'] = spk
        return spk, str(merged_path), spike_types
    except Exception as exc:
        print(f'[WARN] failed merged motor spike loading for {cell_folder}: {exc}')
        return None, '', None

def _load_spike_indices_for_snr(cell_folder, spike_pkl_names=None, n_vol=None, allow_motor_merged=True, spike_source='legacy'):
    cell_folder = Path(cell_folder)
    spike_source = str(spike_source).strip().lower()
    if spike_source not in {'legacy', 'v9'}:
        raise ValueError("spike_source must be 'legacy' or 'v9'")
    if spike_pkl_names is None:
        if spike_source == 'v9':
            spike_pkl_names = (
                r'v9\spike_detection_refined_new.pkl',
                r'v9\spike_detection_refined_new_before_complex_event_postpeak_cleanup.pkl',
            )
        else:
            spike_pkl_names = (
                'spike_detection_refined_new_rm_complex_eventpostpeak.pkl',
                'spike_detection_refined_new_rm_complex_highplateau.pkl',
                'spike_detection_refined_new.pkl',
                'final_spikes.pkl',
            )
    elif isinstance(spike_pkl_names, (str, Path)):
        spike_pkl_names = (str(spike_pkl_names),)

    first_choice = cell_folder / str(spike_pkl_names[0])
    if spike_source == 'legacy' and bool(allow_motor_merged) and _looks_like_motor_folder(cell_folder) and not first_choice.is_file():
        spk, merged_path, spike_types = _load_merged_motor_spike_payload(cell_folder, n_vol=n_vol)
        if spk is not None and spk.size:
            return spk, merged_path, spike_types

    for name in spike_pkl_names:
        p = cell_folder / str(name)
        if not p.is_file():
            continue
        try:
            with open(p, 'rb') as f:
                payload = pickle.load(f)
            spk = _unique_sorted_in_bounds(_extract_spike_indices_from_payload(payload), n_vol if n_vol is not None else 10**12)
            spike_types = _extract_spike_types_from_payload(payload, n_vol if n_vol is not None else 10**12)
            if spk.size and not spike_types['simple'].size and not spike_types['complex'].size:
                spike_types['simple'] = spk
            return spk, str(p), spike_types
        except Exception as exc:
            print(f'[WARN] failed loading spikes for SNR scale from {p}: {exc}')
    return np.array([], dtype=int), '', {'simple': np.array([], dtype=int), 'complex': np.array([], dtype=int)}

def _voltage_to_snr_trace(vol, spike_idx=None, spike_pad_frames=1):
    vol = np.asarray(vol, dtype=float).ravel()
    vol_plot = vol.copy().astype(float)
    baseline_mask = np.isfinite(vol_plot)
    exclude = np.zeros(vol_plot.shape, dtype=bool)
    pad = max(0, int(round(float(spike_pad_frames))))
    for sp in np.asarray(spike_idx if spike_idx is not None else [], dtype=int).ravel():
        if 0 <= sp < exclude.size:
            lo = max(0, sp - pad)
            hi = min(exclude.size, sp + pad + 1)
            exclude[lo:hi] = True
    baseline_mask &= ~exclude
    baseline_vals = vol_plot[baseline_mask]
    if baseline_vals.size < 5:
        baseline_vals = vol_plot[np.isfinite(vol_plot)]
    center = float(np.nanmedian(baseline_vals)) if baseline_vals.size else 0.0
    mad = float(np.nanmedian(np.abs(baseline_vals - center))) if baseline_vals.size else np.nan
    robust_std = 1.4826 * mad if np.isfinite(mad) else np.nan
    if (not np.isfinite(robust_std)) or robust_std <= 0:
        robust_std = float(np.nanstd(baseline_vals)) if baseline_vals.size else np.nan
    if np.isfinite(robust_std) and robust_std > 0:
        return (vol_plot - center) / robust_std, robust_std, center
    return vol_plot, np.nan, center

def _load_windowed_cell_traces(cell_folder, cal_sr, vol_sr, start_s=0.0, duration_s=None, cal_smooth_sigma_s=0.0, voltageTY='raw', voltage_snr_spike_pad_frames=1, spike_pkl_names=None, allow_motor_merged_spike_pkl=True, spike_source='legacy'):
    cell_folder = Path(cell_folder)
    cal_file = _find_existing_file(cell_folder, ['calDF.csv', 'calTraceDF.csv'])
    vol_file = _find_existing_file(cell_folder, ['volDF.csv', 'volTraceDF.csv'])
    if cal_file is None:
        raise FileNotFoundError(f'No calcium file found in {cell_folder}')
    if vol_file is None:
        raise FileNotFoundError(f'No voltage file found in {cell_folder}')

    cal = _read_trace_csv_1d(cal_file)
    vol = _read_trace_csv_1d(vol_file)

    voltage_mode = str(voltageTY).strip().lower()
    spike_idx, spike_pkl_used, spike_types = _load_spike_indices_for_snr(
        cell_folder, spike_pkl_names=spike_pkl_names, n_vol=len(vol),
        allow_motor_merged=allow_motor_merged_spike_pkl,
        spike_source=spike_source,
    )
    vol_scale_value = 1.00
    vol_scale_label = '100%\n\u0394F/F'
    vol_robust_std = np.nan
    vol_center = np.nan
    if voltage_mode in {'snr', 'z', 'zscore', 'robust_z'}:
        vol, vol_robust_std, vol_center = _voltage_to_snr_trace(
            vol, spike_idx=spike_idx, spike_pad_frames=voltage_snr_spike_pad_frames
        )
        if np.isfinite(vol_robust_std) and vol_robust_std > 0:
            vol_scale_value = 5.0
            vol_scale_label = 'SNR=5'
            voltage_mode = 'snr'
        else:
            print(f'[WARN] voltageTY=snr requested but robust std could not be estimated for {cell_folder}; plotting raw voltage')
            voltage_mode = 'raw'

    max_t = min(len(cal) / float(cal_sr), len(vol) / float(vol_sr))
    t0 = max(0.0, float(start_s))
    t1 = max_t if duration_s is None else min(max_t, t0 + float(duration_s))
    if t1 <= t0:
        raise ValueError(f'Invalid time window for {cell_folder}: start={t0}, end={t1}')

    ci0 = int(round(t0 * cal_sr))
    ci1 = int(round(t1 * cal_sr))
    vi0 = int(round(t0 * vol_sr))
    vi1 = int(round(t1 * vol_sr))

    cal_w = cal[ci0:ci1]
    vol_w = vol[vi0:vi1]

    cal_sigma_samples = max(0.0, float(cal_smooth_sigma_s) * float(cal_sr))
    cal_w = _gaussian_smooth_1d(cal_w, cal_sigma_samples)

    t_cal = np.arange(ci0, ci1, dtype=float) / float(cal_sr) - t0
    t_vol = np.arange(vi0, vi1, dtype=float) / float(vol_sr) - t0
    spike_idx_window = spike_idx[(spike_idx >= vi0) & (spike_idx < vi1)] - vi0
    simple_spike_window = spike_types.get('simple', np.array([], dtype=int))
    simple_spike_window = simple_spike_window[(simple_spike_window >= vi0) & (simple_spike_window < vi1)] - vi0
    complex_spike_window = spike_types.get('complex', np.array([], dtype=int))
    complex_spike_window = complex_spike_window[(complex_spike_window >= vi0) & (complex_spike_window < vi1)] - vi0

    return {
        'folder': str(cell_folder),
        'name': cell_folder.name,
        't_cal': t_cal,
        'cal': cal_w,
        't_vol': t_vol,
        'vol': vol_w,
        'spike_idx_window': spike_idx_window.astype(int),
        'simple_spike_times_window': simple_spike_window.astype(float) / float(vol_sr),
        'complex_spike_times_window': complex_spike_window.astype(float) / float(vol_sr),
        'spike_pkl_for_snr': spike_pkl_used,
        'voltage_mode': voltage_mode,
        'vol_snr_robust_std': float(vol_robust_std) if np.isfinite(vol_robust_std) else np.nan,
        'vol_snr_center': float(vol_center) if np.isfinite(vol_center) else np.nan,
        'vol_scale_value': float(vol_scale_value),
        'vol_scale_label': vol_scale_label,
        'window_s': float(t1 - t0),
    }

def _add_vertical_scale_bar(
    ax, value, label, color, side='left', y_frac=0.12, label_fontsize=14,
    x_axes=None, text_dx_axes=None, label_rotation=0, lw=1.4,
):
    value = float(value)
    if (not np.isfinite(value)) or value <= 0:
        return

    y0_lim, y1_lim = ax.get_ylim()
    yr = float(y1_lim - y0_lim)
    if (not np.isfinite(yr)) or yr <= 0:
        return

    y0 = y0_lim + float(y_frac) * yr
    y1 = y0 + value
    if y1 > y1_lim:
        y1 = y1_lim - 0.04 * yr
        y0 = y1 - value
    if y0 < y0_lim:
        y0 = y0_lim + 0.04 * yr
        y1 = y0 + value

    x = (-0.012 if side == 'left' else 1.012) if x_axes is None else float(x_axes)
    ha = 'right' if side == 'left' else 'left'
    dx = (-0.006 if side == 'left' else 0.006) if text_dx_axes is None else float(text_dx_axes)
    text_x = x + dx
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    ax.plot([x, x], [y0, y1], transform=trans, color=color, lw=float(lw), clip_on=False)
    if label:
        ax.text(text_x, (y0 + y1) / 2.0, label, transform=trans,
                ha=ha, va='center', rotation=float(label_rotation), fontsize=label_fontsize,
                color=color, linespacing=0.9, clip_on=False)

def _fr_axis_limits_and_ticks(fr, pad_hz=5.0, n_ticks=3):
    fr = np.asarray(fr, dtype=float).ravel()
    fr = fr[np.isfinite(fr)]
    lo = 0
    if fr.size == 0:
        hi = 1
    else:
        hi = int(np.ceil(float(np.nanmax(fr)) + float(pad_hz)))
        if hi <= lo:
            hi = lo + 1
    n_ticks = max(2, int(n_ticks))
    ticks = np.unique(np.rint(np.linspace(lo, hi, n_ticks)).astype(int))
    return float(lo), float(hi), ticks

def _spike_idx_window_to_fr_on_cal(spike_idx_window, n_cal, vol_sr, cal_sr, smooth_sigma_s=0.20):
    spike_idx_window = np.asarray(spike_idx_window, dtype=float).ravel()
    spike_idx_window = spike_idx_window[np.isfinite(spike_idx_window)]
    n_cal = int(n_cal)
    fr = np.zeros(max(0, n_cal), dtype=float)
    if n_cal <= 0:
        return fr
    if spike_idx_window.size:
        cal_idx = np.rint((spike_idx_window / float(vol_sr)) * float(cal_sr)).astype(int)
        cal_idx = cal_idx[(cal_idx >= 0) & (cal_idx < n_cal)]
        if cal_idx.size:
            np.add.at(fr, cal_idx, float(cal_sr))
    sigma_samples = max(0.0, float(smooth_sigma_s) * float(cal_sr))
    return _gaussian_smooth_1d(fr, sigma_samples)

def _pearson_r_local(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n < 3:
        return np.nan
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(ok)) < 3 or float(np.nanstd(x[ok])) <= 0 or float(np.nanstd(y[ok])) <= 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])

def _corr_with_lag_on_cal_timebase(fr, cal, cal_sr, lag_s=0.0):
    fr = np.asarray(fr, dtype=float).ravel()
    cal = np.asarray(cal, dtype=float).ravel()
    n = min(fr.size, cal.size)
    fr = fr[:n]
    cal = cal[:n]
    lag_frames = int(round(float(lag_s) * float(cal_sr)))
    if lag_frames > 0:
        return _pearson_r_local(fr[:-lag_frames], cal[lag_frames:])
    if lag_frames < 0:
        lag_frames = abs(lag_frames)
        return _pearson_r_local(fr[lag_frames:], cal[:-lag_frames])
    return _pearson_r_local(fr, cal)


def _format_cell_row_label(rec, row_idx):
    folder = str(rec.get('folder', '') or '')
    parts = [x for x in Path(folder).parts if x]
    if len(parts) >= 4:
        tail = '/'.join(parts[-4:])
    elif parts:
        tail = '/'.join(parts)
    else:
        tail = str(rec.get('name', 'cell'))
    return f"{int(row_idx):02d} | {tail}"

def _save_multi_cell_svg_path_table(out_svg, records, figure_kind='multi_cell_svg'):
    out_svg = Path(out_svg)
    rows = []
    keep_keys = [
        'folder', 'name', 'row_label', 'cal_sr', 'cal_sr_matched', 'window_s',
        'cal_source', 'calnf_built_now', 'pkl', 'fr_s', 'cal_s',
    ]
    for row_idx, rec in enumerate(records, start=1):
        row = {'row_idx': int(row_idx), 'figure_kind': str(figure_kind)}
        for key in keep_keys:
            if key not in rec:
                continue
            val = rec.get(key)
            if isinstance(val, Path):
                val = str(val)
            elif isinstance(val, (np.integer, np.floating)):
                val = val.item()
            elif isinstance(val, np.bool_):
                val = bool(val)
            elif isinstance(val, np.ndarray):
                continue
            row[key] = val
        row['cell_folder'] = row.get('folder', '')
        rows.append(row)

    out_csv = out_svg.with_name(out_svg.stem + '_cell_paths.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv

def _row_values(values_by_row, row_idx, rec):
    def _as_ranges(value):
        if value is None:
            return []
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, list):
            if len(value) == 0:
                return []
            # Accept a single range as [t0, t1] or (t0, t1).
            if len(value) == 2 and all(np.isscalar(v) for v in value):
                return [tuple(value)]
            # Accept multiple ranges as [(t0, t1), ...].
            out = []
            for item in value:
                if isinstance(item, np.ndarray):
                    item = item.tolist()
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    out.append((item[0], item[1]))
            return out
        return []

    if values_by_row is None:
        return []
    if isinstance(values_by_row, dict):
        for key in (row_idx, row_idx - 1, rec.get('folder'), rec.get('name')):
            if key in values_by_row:
                return _as_ranges(values_by_row[key])
        return []
    if row_idx - 1 < len(values_by_row):
        return _as_ranges(values_by_row[row_idx - 1])
    return []

def _first_spike_per_event_time(spike_times_s, event_isi_ms=20.0):
    t = np.asarray(spike_times_s, dtype=float).ravel()
    t = np.sort(t[np.isfinite(t)])
    if t.size == 0:
        return t
    gap_s = float(event_isi_ms) / 1000.0
    keep = [float(t[0])]
    for tt in t[1:]:
        if float(tt) - keep[-1] > gap_s:
            keep.append(float(tt))
    return np.asarray(keep, dtype=float)

def plot_multi_cell_cal_vol_svg(
    cell_folders,
    out_svg,
    cal_sr=30.0,
    vol_sr=500.0,
    start_s=0.0,
    duration_s=None,
    fig_width_cm=21.0,
    row_height_cm=2,
    cal_smooth_sigma_s=0.0,
    show_fr_trace=False,
    fr_separate_row=False,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.20,
    fr_color='black',
    fr_lw=1.1,
    fr_alpha=0.95,
    show_fr_y_axis=True,
    fr_axis_outward=28,
    show_corr_text=True,
    corr_text_lag_s=0.0,
    corr_text_lag_s_by_row=None,
    corr_text_fontsize=14,
    corr_text_x=0.985,
    corr_text_y=0.88,
    corr_text_color='black',
    corr_text_use_summary_csv=True,
    corr_text_summary_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC\model_compare\pyramidal_cells_calcium_fr_correlation_lag_summary_simple.csv',
    corr_text_summary_r_col='calcium_lag_corrected',
    corr_text_summary_lag_col='chosen_calcium_lag_s',
    fr_y_pad_hz=5.0,
    fr_y_n_ticks=3,
    fr_axis_label='FR (Hz)',
    fr_axis_fontsize=14,
    voltageTY='raw',
    voltage_snr_spike_pad_frames=1,
    spike_pkl_names=None,
    allow_motor_merged_spike_pkl=True,
    spike_source='legacy',
    scale_bar_s=2.0,
    vol_color='#d62728',
    cal_color='#4b0082',
    hide_y_ticks=True,
    show_y_scale_bars=True,
    vol_y_scale_bar_value=1.00,
    cal_y_scale_bar_value=0.20,
    vol_y_scale_bar_label='100%\n\u0394F/F',
    cal_y_scale_bar_label='20%\n\u0394F/F',
    vol_scale_bar_x=-0.004,
    vol_scale_bar_text_dx=-0.008,
    vol_scale_bar_label_rotation=90,
    cal_scale_bar_x=1.012,
    cal_scale_bar_text_dx=0.006,
    y_scale_bar_label_fontsize=14,
    show_cell_labels=False,
    cell_label_fontsize=14,
    cell_label_x=-0.035,
    simple_event_times_by_row=None,
    complex_event_times_by_row=None,
    highlight_ranges_by_row=None,
    show_motor_transition_lines=False,
    motor_transition_line_color='black',
    motor_transition_line_style='--',
    motor_transition_line_lw=0.8,
    motor_transition_line_alpha=0.9,
    x_pad_s=0.9,
    event_dot_y=1.06,
    event_dot_size=9,
    event_isi_ms=20.0,
    highlight_alpha=0.42,
    highlight_edge_color='0.001',
    highlight_edge_lw=1.4,
    highlight_ymin=0.12,
    highlight_ymax=0.92,
    subplot_hspace=0.18,
    pyrlow_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrLowFR.csv',
    pyrall_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv',
    strict_cal_sr_lookup=False,
):
    records = []
    skipped = []
    cal_sr_lookup = _build_cal_sr_lookup_from_csv(pyrall_csv, label='PyrAll CSV')
    cal_sr_lookup.update(_build_cal_sr_lookup_from_csv(pyrlow_csv, label='PyrLow CSV'))
    corr_summary_lookup = _build_corr_summary_lookup(corr_text_summary_csv) if bool(corr_text_use_summary_csv) else {}
    for folder in cell_folders:
        try:
            folder_clean = str(folder).strip()
            cal_sr_cell = _resolve_cal_sr_for_cell(
                folder_clean,
                cal_sr_lookup=cal_sr_lookup,
                default_cal_sr=float(locals().get('cal_sr', 30.0)),
                strict=bool(strict_cal_sr_lookup),
            )
            rec = _load_windowed_cell_traces(
                folder_clean,
                cal_sr=float(cal_sr_cell),
                vol_sr=float(vol_sr),
                start_s=float(start_s),
                duration_s=duration_s,
                cal_smooth_sigma_s=float(cal_smooth_sigma_s),
                voltageTY=voltageTY,
                voltage_snr_spike_pad_frames=voltage_snr_spike_pad_frames,
                spike_pkl_names=spike_pkl_names,
                allow_motor_merged_spike_pkl=allow_motor_merged_spike_pkl,
                spike_source=spike_source,
            )
            rec['cal_sr'] = float(cal_sr_cell)
            summary_row = corr_summary_lookup.get(_norm_folder_key(folder_clean), {})
            if summary_row:
                rec['corr_summary_r'] = pd.to_numeric(summary_row.get(corr_text_summary_r_col, np.nan), errors='coerce')
                rec['corr_summary_lag_s'] = pd.to_numeric(summary_row.get(corr_text_summary_lag_col, np.nan), errors='coerce')
                rec['corr_summary_mean_fr_hz'] = pd.to_numeric(summary_row.get('mean_true_fr_hz', np.nan), errors='coerce')
                rec['corr_summary_cv_fr'] = pd.to_numeric(summary_row.get('cv_true_fr', np.nan), errors='coerce')
                rec['corr_summary_source'] = str(corr_text_summary_csv)
            records.append(rec)
        except Exception as e:
            msg = f'[WARN] skipped {folder}: {e}'
            print(msg)
            skipped.append(msg)

    if len(records) == 0:
        details = '\n'.join(skipped[:10]) if len(skipped) else 'no folder diagnostics captured'
        raise RuntimeError('No valid folders to plot. Details:\n' + details)

    n = len(records)
    fr_separate_row = bool(show_fr_trace) and bool(fr_separate_row)
    rows_per_cell = 2 if fr_separate_row else 1
    n_plot_rows = n * rows_per_cell
    height_ratios = []
    for _rec in records:
        height_ratios.append(1.0)
        if fr_separate_row:
            height_ratios.append(float(fr_row_height_ratio))

    fig_w_in = _cm_to_in(fig_width_cm)
    fig_h_in = _cm_to_in(row_height_cm * n * (1.0 + (float(fr_row_height_ratio) if fr_separate_row else 0.0)))

    fig, axes = plt.subplots(
        nrows=n_plot_rows,
        ncols=1,
        figsize=(fig_w_in, fig_h_in),
        sharex=True,
        squeeze=False,
        gridspec_kw={'height_ratios': height_ratios},
    )

    axes = axes.ravel()
    twin_axes = []

    x_max = max(float(rec['window_s']) for rec in records)

    for i, rec in enumerate(records):
        ax = axes[i * rows_per_cell]
        fr_row_ax = axes[i * rows_per_cell + 1] if fr_separate_row else None
        rec['row_label'] = _format_cell_row_label(rec, i + 1)
        ax2 = ax.twinx()
        twin_axes.append(ax2)

        ax.plot(rec['t_vol'], rec['vol'], color=vol_color, lw=0.9, alpha=0.9)
        ax2.plot(rec['t_cal'], rec['cal'], color=cal_color, lw=0.9, alpha=0.9)

        ax_fr = None
        fr_trace = None
        if bool(show_fr_trace) or bool(show_corr_text):
            fr_trace = _spike_idx_window_to_fr_on_cal(
                rec.get('spike_idx_window', []),
                n_cal=len(rec.get('t_cal', [])),
                vol_sr=float(vol_sr),
                cal_sr=float(rec.get('cal_sr', cal_sr)),
                smooth_sigma_s=float(fr_smooth_sigma_s),
            )
        if bool(show_fr_trace):
            ax_fr = fr_row_ax if fr_separate_row else ax.twinx()
            twin_axes.append(ax_fr)
            ax_fr.patch.set_visible(False)
            ax_fr.plot(rec['t_cal'], fr_trace, color=fr_color, lw=float(fr_lw), alpha=float(fr_alpha), zorder=6)
            fr_lo, fr_hi, fr_ticks = _fr_axis_limits_and_ticks(fr_trace, pad_hz=fr_y_pad_hz, n_ticks=fr_y_n_ticks)
            ax_fr.set_ylim(fr_lo, fr_hi)
            ax_fr.set_xlim(-float(x_pad_s), x_max)
            ax_fr.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            if bool(show_fr_y_axis):
                ax_fr.spines['left'].set_position(('outward', float(fr_axis_outward) if not fr_separate_row else 0))
                ax_fr.spines['left'].set_visible(True)
                ax_fr.spines['left'].set_linewidth(0.8)
                for side in ('right', 'top', 'bottom'):
                    ax_fr.spines[side].set_visible(False)
                ax_fr.yaxis.set_label_position('left')
                ax_fr.yaxis.tick_left()
                ax_fr.set_ylabel(fr_axis_label, fontsize=float(fr_axis_fontsize), color='black')
                ax_fr.set_yticks(fr_ticks)
                ax_fr.tick_params(axis='y', which='both', left=True, right=False, labelleft=True, labelright=False, labelsize=float(fr_axis_fontsize), colors='black', length=2, width=0.8)
            else:
                ax_fr.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
                for spine in ax_fr.spines.values():
                    spine.set_visible(False)

        if bool(show_corr_text) and fr_trace is not None:
            r_val = pd.to_numeric(rec.get('corr_summary_r', np.nan), errors='coerce')
            if not np.isfinite(r_val):
                lag_values = _row_values(corr_text_lag_s_by_row, i + 1, rec)
                default_lag = rec.get('corr_summary_lag_s', corr_text_lag_s)
                lag_s = float(lag_values[0] if isinstance(lag_values, (list, tuple, np.ndarray)) and len(lag_values) else default_lag)
                r_val = _corr_with_lag_on_cal_timebase(
                    fr_trace, rec.get('cal', []), cal_sr=float(rec.get('cal_sr', cal_sr)), lag_s=lag_s
                )
            label = 'r=NA' if not np.isfinite(r_val) else f'r={r_val:.2f}'
            ax.text(
                float(corr_text_x), float(corr_text_y), label,
                transform=ax.transAxes, ha='right', va='top',
                fontsize=float(corr_text_fontsize), color=corr_text_color,
                clip_on=False, zorder=30,
            )
            if bool(fr_separate_row) and ax_fr is not None:
                mean_fr_val = pd.to_numeric(rec.get('corr_summary_mean_fr_hz', np.nan), errors='coerce')
                cv_fr_val = pd.to_numeric(rec.get('corr_summary_cv_fr', np.nan), errors='coerce')
                fr_info_parts = []
                if np.isfinite(mean_fr_val):
                    fr_info_parts.append(f'mean FR={mean_fr_val:.1f} Hz')
                if np.isfinite(cv_fr_val):
                    fr_info_parts.append(f'CV={cv_fr_val:.2f}')
                if fr_info_parts:
                    ax_fr.text(
                        float(corr_text_x), float(corr_text_y), '\n'.join(fr_info_parts),
                        transform=ax_fr.transAxes, ha='right', va='top',
                        fontsize=float(corr_text_fontsize), color=corr_text_color,
                        clip_on=False, zorder=30,
                    )

        for t0, t1 in _row_values(highlight_ranges_by_row, i + 1, rec):
            rect_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            rect = plt.Rectangle((float(t0), float(highlight_ymin)), float(t1) - float(t0), float(highlight_ymax) - float(highlight_ymin), transform=rect_trans, fill=False, edgecolor=highlight_edge_color, lw=float(highlight_edge_lw), clip_on=False, zorder=20)
            ax.add_patch(rect)

        if bool(show_motor_transition_lines) and _has_motor_transition_files(rec.get('folder', '')):
            transition_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            window_s = float(rec.get('window_s', x_max))
            for transition_s_abs in _motor_transition_times_s(rec.get('folder', ''), vol_sr=float(vol_sr)):
                transition_s = float(transition_s_abs) - float(start_s)
                if not np.isfinite(transition_s) or transition_s < 0.0 or transition_s > window_s:
                    continue
                ax.plot(
                    [transition_s, transition_s], [0.0, 1.0],
                    transform=transition_trans, color=motor_transition_line_color,
                    linestyle=motor_transition_line_style, lw=float(motor_transition_line_lw),
                    alpha=float(motor_transition_line_alpha), clip_on=False, zorder=25,
                )
                if fr_row_ax is not None:
                    transition_fr_trans = mtransforms.blended_transform_factory(fr_row_ax.transData, fr_row_ax.transAxes)
                    fr_row_ax.plot(
                        [transition_s, transition_s], [0.0, 1.0],
                        transform=transition_fr_trans, color=motor_transition_line_color,
                        linestyle=motor_transition_line_style, lw=float(motor_transition_line_lw),
                        alpha=float(motor_transition_line_alpha), clip_on=False, zorder=25,
                    )

        dot_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        simple_times = rec.get('simple_spike_times_window', []) if simple_event_times_by_row is None else _row_values(simple_event_times_by_row, i + 1, rec)
        complex_times = rec.get('complex_spike_times_window', []) if complex_event_times_by_row is None else _row_values(complex_event_times_by_row, i + 1, rec)
        simple_times = _first_spike_per_event_time(simple_times, event_isi_ms=event_isi_ms)
        complex_times = _first_spike_per_event_time(complex_times, event_isi_ms=event_isi_ms)
        for event_times, dot_color in ((simple_times, 'black'), (complex_times, 'red')):
            event_times = np.asarray(event_times, dtype=float).ravel()
            event_times = event_times[np.isfinite(event_times)]
            if event_times.size:
                ax.scatter(event_times, np.full(event_times.size, float(event_dot_y)), s=float(event_dot_size), c=dot_color, marker='o', transform=dot_trans, clip_on=False, zorder=10)

        x_pad_s = float(x_pad_s)  # seconds of empty space before trace starts

        ax.set_xlim(-x_pad_s, x_max)

        # Hide all normal axes; scale is communicated by floating bars.
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
        ax2.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for spine in ax2.spines.values():
            spine.set_visible(False)

        if bool(show_y_scale_bars):
            show_y_label = (i == n - 1)
            row_vol_scale_value = rec.get('vol_scale_value', vol_y_scale_bar_value) if str(rec.get('voltage_mode', '')).lower() == 'snr' else vol_y_scale_bar_value
            row_vol_scale_label = rec.get('vol_scale_label', vol_y_scale_bar_label) if str(rec.get('voltage_mode', '')).lower() == 'snr' else vol_y_scale_bar_label
            _add_vertical_scale_bar(
                ax, row_vol_scale_value, row_vol_scale_label if show_y_label else '',
                vol_color, side='left', label_fontsize=y_scale_bar_label_fontsize,
                x_axes=vol_scale_bar_x, text_dx_axes=vol_scale_bar_text_dx,
                label_rotation=vol_scale_bar_label_rotation,
            )
            _add_vertical_scale_bar(
                ax2, cal_y_scale_bar_value, cal_y_scale_bar_label if show_y_label else '',
                cal_color, side='right', label_fontsize=y_scale_bar_label_fontsize,
                x_axes=cal_scale_bar_x, text_dx_axes=cal_scale_bar_text_dx,
            )

        if bool(show_cell_labels):
            ax.text(
                float(cell_label_x), 0.88, rec['row_label'],
                transform=ax.transAxes,
                ha='right', va='top', fontsize=float(cell_label_fontsize),
                color='black', clip_on=False
            )

    # Add 2 s scale bar only under the last subplot
    last_ax = axes[-1]
    span = x_max
    bar_len = float(scale_bar_s)
    if span <= 0:
        bar_len = 2.0
        span = 2.5
        last_ax.set_xlim(0.0, span)

    x0 = 0.0
    x1 = min(span, bar_len)
    trans = mtransforms.blended_transform_factory(last_ax.transData, last_ax.transAxes)

    last_ax.plot([x0, x1], [-0.18, -0.18], transform=trans, color='black', lw=1.4, clip_on=False)
    last_ax.text((x0 + x1) / 2.0, -0.24, f'{bar_len:g} sec', transform=trans,
                 ha='center', va='top', fontsize=14, color='black')

    fig.subplots_adjust(left=0.18 if show_cell_labels else 0.10, right=0.90, top=0.98, bottom=0.10, hspace=float(subplot_hspace))

    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format='svg', transparent=True)
    paths_csv = _save_multi_cell_svg_path_table(out_svg, records, figure_kind='pyr_cal_vol_stack')
    plt.close(fig)
    print('Saved SVG:', out_svg)
    print('Saved path table:', paths_csv)
    return out_svg


# ------------------ Usage ------------------
CELL_FOLDERS = [#r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\19-11-2025-awake\fov19\cell1',
#                 r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\fov2\cell1',
                # fig3
                # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov7\cell1',
                # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\l\20-08-25-ans\cell0',
                 r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell3',
                 #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\l\20-08-25-ans\cell0',
                 r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
                 r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov9\cell0',
                 #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\05-11-2025-motor\fov16\cell0',
                 #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov6\cell0'

              # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell0',
              #  r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell3',
               # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0',
                
                
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell4',
                
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\RUGC44\L\12-01-2025-awake\fov18\cell1',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\RUGC44\L\12-01-2025-awake\fov18\cell2',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0'
                #fig1
               # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell0',
               #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\07-01-2025-ans\cell3',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
                #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0'

    # r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\...\cell0",
    # r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\...\cell1",
]

OUT_SVG = r"E:\presentation\final_figure\Pyr\forFigure_multi_cells_poster.svg"
PYR_SPIKE_SOURCE = 'v9'  # 'v9' or 'legacy'

# Set duration_s=None to use full overlap duration in each folder.
# Use start_s/duration_s to align a specific window across all folders.
plot_multi_cell_cal_vol_svg(
    cell_folders=CELL_FOLDERS,
    out_svg=OUT_SVG,
    vol_sr=500.0,
    start_s=0.0,
    duration_s=60,
    fig_width_cm=95,
    row_height_cm=2.5,
    cal_smooth_sigma_s=0.00,
    show_fr_trace=True,
    fr_separate_row=True,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.05,
    fr_color='black',
    #highlight_ranges_by_row={1: [(29.5, 38.5)] ,2:[(17.5, 26.5)],3:[(50.2, 59.2)],4:[(26.1, 35.1)]},  # example: {1: [(25.0, 34.0)], 2: [(20.0, 29.0)]}
    #highlight_ranges_by_row={1: [(25, 30)],2:[(33.5,38.5)],3:[()],4:[(31.5,36.5)],5:[23.5,28.5]},
    fr_alpha=0.95,
    show_fr_y_axis=True,
    fr_axis_outward=28,  # larger = FR axis farther left
    show_corr_text=False,
    corr_text_lag_s=0.0,  # set to your median lag in seconds if you want median-lag-corrected r
    corr_text_x=0.985,
    corr_text_y=0.88,
    corr_text_use_summary_csv=True,
    corr_text_summary_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC\model_compare\pyramidal_cells_calcium_fr_correlation_lag_summary_simple.csv',
    corr_text_summary_r_col='calcium_lag_corrected',
    voltageTY='snr',
    voltage_snr_spike_pad_frames=1,
    allow_motor_merged_spike_pkl=True,
    spike_source=PYR_SPIKE_SOURCE,
    scale_bar_s=2.0,
    vol_color='#d62728',
    cal_color='#4b0082',
    vol_y_scale_bar_value=5.00,
    cal_y_scale_bar_value=0.20,
    vol_y_scale_bar_label='SNR=5',
    cal_y_scale_bar_label='20%\n\u0394F/F',
    vol_scale_bar_x=-0.004,       # larger/rightward moves SNR bar right
    vol_scale_bar_label_rotation=90,
    cal_scale_bar_x=1.012,
    y_scale_bar_label_fontsize=14,
    # per row, in seconds from start_s. list order matches CELL_FOLDERS, or use dict keyed by 1-based row.
    simple_event_times_by_row=None,
    complex_event_times_by_row=None,
    show_motor_transition_lines=False,
    motor_transition_line_color='black',
    motor_transition_line_style='--',
    motor_transition_line_lw=0.8,
    motor_transition_line_alpha=0.9,
    
    x_pad_s=0.8,
    event_dot_y=1,
    event_dot_size=2,
    # vol_lw = 0.4,
    # cal_lw = 0.4,
    highlight_edge_color='0.55',
    highlight_edge_lw=1.6,
    highlight_ymin=-0.03,
    highlight_ymax=1.06,
    subplot_hspace=0.18,
    pyrlow_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrLowFR.csv',
    pyrall_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv',
    strict_cal_sr_lookup=False,
    #fr_smooth_sigma_s = 0.05
)



# %% ---- forFigure cell 7 ----
# MULTI_CELL_SVG_STACK_SST_V1
# Same layout as MULTI_CELL_SVG_STACK_V1, adapted for SST recordings.
# 1) Calcium source per cell:
#    - if calNF.csv exists: use it
#    - else: load raw calTrace, match Suite2p ROI by correlation to F.npy row,
#      build calNF = calTrace - 0.7 * Fneu[row], save calNF.csv
# 2) dF/F is computed from calNF using global 8th percentile baseline.
# 3) Spike PKL convention in SST is final_spikes.pkl (not used in this stacked trace-only plot).
# 4) Voltage color is blue.

from pathlib import Path
import os
import glob
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms


def _read_trace_csv_1d(csv_path):
    arr = pd.read_csv(csv_path).to_numpy(dtype=float).ravel()
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]

def _find_existing_file(base_path, candidates):
    base_path = Path(base_path)
    for name in candidates:
        p = base_path / name
        if p.is_file():
            return p
    return None

def _cm_to_in(cm):
    return float(cm) / 2.54

def _norm_folder_key(path_like):
    s = str(path_like).strip().strip('"').strip("'")
    s = s.rstrip('/\\').strip()
    return os.path.normcase(os.path.normpath(s))

def _build_cal_sr_lookup_from_sst_final(sst_final_csv):
    p = Path(sst_final_csv)
    if not p.is_file():
        return {}

    df = pd.read_csv(p)
    cols = {str(c).strip().lower(): c for c in df.columns}
    link_col = cols.get('link')
    cal_col = cols.get('calsr')
    if link_col is None or cal_col is None:
        return {}

    lookup = {}
    for _, row in df.iterrows():
        link = row.get(link_col, None)
        calsr = row.get(cal_col, np.nan)
        if not isinstance(link, str) or len(link.strip()) == 0:
            continue
        try:
            calsr = float(calsr)
        except Exception:
            continue
        if not np.isfinite(calsr) or calsr <= 0:
            continue
        lookup[_norm_folder_key(link)] = calsr
    return lookup

def _resolve_cal_sr_for_cell(cell_folder, cal_sr_lookup, default_cal_sr=30.0, strict=False):
    key = _norm_folder_key(cell_folder)
    if key in cal_sr_lookup:
        return float(cal_sr_lookup[key]), True
    if strict:
        raise KeyError(f'No CALsr found in SST_final table for cell folder: {cell_folder}')
    return float(default_cal_sr), False

def _gaussian_smooth_1d(x, sigma_samples):
    x = np.asarray(x, dtype=float).ravel()
    sigma_samples = float(sigma_samples)
    if x.size == 0 or (not np.isfinite(sigma_samples)) or sigma_samples <= 0:
        return x.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    k = np.arange(-radius, radius + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma_samples) ** 2)
    w /= np.sum(w)
    return np.convolve(x, w, mode='same')


def _safe_corrcoef_local(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = min(x.size, y.size)
    if n < 3:
        return -np.inf
    x = x[:n]
    y = y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) < 3:
        return -np.inf
    x = x[ok]
    y = y[ok]
    sx = float(np.nanstd(x))
    sy = float(np.nanstd(y))
    if sx <= 0 or sy <= 0:
        return -np.inf
    return float(np.corrcoef(x, y)[0, 1])


def _build_cal_nf_if_missing(cell_folder, neuropil_r=0.7):
    cell_folder = Path(cell_folder)
    calnf_path = cell_folder / 'calNF.csv'
    if calnf_path.is_file():
        cal_nf = _read_trace_csv_1d(calnf_path)
        return cal_nf, str(calnf_path), False

    raw_cal_file = _find_existing_file(cell_folder, ['calTrace.csv', 'calTraceRaw.csv', 'cal.csv'])
    if raw_cal_file is None:
        raise FileNotFoundError(f'No raw calcium trace file (calTrace.csv) in {cell_folder}')

    raw_cal = _read_trace_csv_1d(raw_cal_file)

    suite2p_dir = cell_folder.parent / 'Sync' / 'cal' / 'suite2p' / 'plane0'
    f_path = suite2p_dir / 'F.npy'
    fneu_path = suite2p_dir / 'Fneu.npy'
    if (not f_path.is_file()) or (not fneu_path.is_file()):
        raise FileNotFoundError(f'Suite2p F/Fneu not found in {suite2p_dir}')

    F = np.asarray(np.load(f_path, mmap_mode='r'))
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if F.ndim < 2 or F.shape[0] == 0:
        raise RuntimeError(f'Invalid F.npy shape: {F.shape}')

    best_idx = None
    best_corr = -np.inf
    for ridx in range(int(F.shape[0])):
        corr = _safe_corrcoef_local(raw_cal, np.asarray(F[int(ridx)], dtype=float).ravel())
        if corr > best_corr:
            best_corr = corr
            best_idx = int(ridx)

    if best_idx is None:
        raise RuntimeError(f'Could not match ROI row for {cell_folder}')

    Fneu = np.asarray(np.load(fneu_path, mmap_mode='r'))
    if Fneu.ndim == 1:
        neu = np.asarray(Fneu, dtype=float).ravel()
    else:
        neu = np.asarray(Fneu[int(best_idx)], dtype=float).ravel()

    n = min(raw_cal.size, neu.size)
    if n <= 0:
        raise RuntimeError(f'Empty cal/neu trace after align in {cell_folder}')
    raw_cal = raw_cal[:n]
    neu = neu[:n]
    cal_nf = raw_cal - float(neuropil_r) * neu

    pd.DataFrame(cal_nf, columns=['trace']).to_csv(calnf_path, index=False)
    return cal_nf, str(calnf_path), True


def _calnf_to_dff_p8(cal_nf):
    x = np.asarray(cal_nf, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.asarray([], dtype=float)
    f0 = float(np.nanpercentile(x, 8))
    if (not np.isfinite(f0)) or abs(f0) < 1e-12:
        f0 = float(np.nanmean(x))
    if (not np.isfinite(f0)) or abs(f0) < 1e-12:
        f0 = 1.0
    return (x - f0) / f0



def _unique_sorted_in_bounds(values, n=None):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=int)
    arr = np.rint(arr).astype(int)
    if n is not None:
        arr = arr[(arr >= 0) & (arr < int(n))]
    else:
        arr = arr[arr >= 0]
    return np.unique(arr)


def _extract_spike_indices_from_payload(payload):
    if isinstance(payload, dict):
        for key in ('spike_indices', 'final_spike_idx', 'final_spikes', 'spike_idx', 'spikes'):
            if key in payload:
                return _extract_spike_indices_from_payload(payload[key])
        arrays = []
        for value in payload.values():
            try:
                arr = _extract_spike_indices_from_payload(value)
            except Exception:
                continue
            if arr.size:
                arrays.append(arr)
        return np.concatenate(arrays) if arrays else np.array([], dtype=int)
    if isinstance(payload, (list, tuple)):
        arrays = []
        for value in payload:
            try:
                arr = _extract_spike_indices_from_payload(value)
            except Exception:
                continue
            if arr.size:
                arrays.append(arr)
        return np.concatenate(arrays) if arrays else np.array([], dtype=int)
    arr = np.asarray(payload).ravel()
    if arr.dtype == object:
        arrays = []
        for value in arr:
            try:
                sub = _extract_spike_indices_from_payload(value)
            except Exception:
                continue
            if sub.size:
                arrays.append(sub)
        return np.concatenate(arrays) if arrays else np.array([], dtype=int)
    return _unique_sorted_in_bounds(arr)


def _load_spike_indices_for_snr_sst(cell_folder, spike_pkl_names=None, n_vol=None):
    cell_folder = Path(cell_folder)
    if spike_pkl_names is None:
        spike_pkl_names = ('final_spikes.pkl', 'final_spikes_fullVol.pkl')
    for name in spike_pkl_names:
        pkl_path = cell_folder / name
        if not pkl_path.is_file():
            continue
        try:
            with open(pkl_path, 'rb') as f:
                payload = pickle.load(f)
            return _unique_sorted_in_bounds(_extract_spike_indices_from_payload(payload), n=n_vol), str(pkl_path)
        except Exception as exc:
            print(f'[WARN] failed loading spikes for SNR from {pkl_path}: {exc}')
    return np.array([], dtype=int), ''


def _voltage_to_snr_trace(vol, spike_idx=None, spike_pad_frames=1):
    vol = np.asarray(vol, dtype=float).ravel()
    baseline_mask = np.isfinite(vol)
    if spike_idx is not None and len(spike_idx):
        pad = max(0, int(round(float(spike_pad_frames))))
        for idx in np.asarray(spike_idx, dtype=int).ravel():
            lo = max(0, int(idx) - pad)
            hi = min(vol.size, int(idx) + pad + 1)
            baseline_mask[lo:hi] = False
    base = vol[baseline_mask]
    base = base[np.isfinite(base)]
    if base.size < 10:
        base = vol[np.isfinite(vol)]
    if base.size < 10:
        return vol, np.nan, np.nan
    center = float(np.nanmedian(base))
    mad = float(np.nanmedian(np.abs(base - center)))
    robust_std = 1.4826 * mad
    if (not np.isfinite(robust_std)) or robust_std <= 0:
        robust_std = float(np.nanstd(base))
    if (not np.isfinite(robust_std)) or robust_std <= 0:
        return vol, np.nan, center
    return (vol - center) / robust_std, robust_std, center



def _spike_idx_window_to_fr_on_cal_sst(spike_idx_window, n_cal, vol_sr, cal_sr, smooth_sigma_s=0.20):
    n_cal = int(n_cal)
    fr = np.zeros(n_cal, dtype=float)
    if n_cal <= 0:
        return fr
    sp = np.asarray(spike_idx_window, dtype=int).ravel()
    if sp.size:
        cidx = np.floor(sp.astype(float) / float(vol_sr) * float(cal_sr)).astype(int)
        cidx = cidx[(cidx >= 0) & (cidx < n_cal)]
        if cidx.size:
            counts = np.bincount(cidx, minlength=n_cal).astype(float)
            fr = counts * float(cal_sr)
    sigma = max(0.0, float(smooth_sigma_s) * float(cal_sr))
    return _gaussian_smooth_1d(fr, sigma) if sigma > 0 else fr


def _fr_axis_limits_and_ticks_sst(fr, pad_hz=5.0, n_ticks=3):
    fr = np.asarray(fr, dtype=float).ravel()
    fr = fr[np.isfinite(fr)]
    lo = 0.0
    if fr.size == 0:
        hi = 1.0
    else:
        hi = float(np.nanmax(fr))
        hi = max(1.0, np.ceil((hi + float(pad_hz)) / float(pad_hz)) * float(pad_hz)) if pad_hz > 0 else max(1.0, hi)
    ticks = np.linspace(lo, hi, max(2, int(n_ticks)))
    return lo, hi, ticks


def _load_windowed_cell_traces_sst(cell_folder, cal_sr, vol_sr, start_s=0.0, duration_s=None, cal_smooth_sigma_s=0.0, voltageTY='raw', voltage_snr_spike_pad_frames=1, spike_pkl_names=None):
    cell_folder = Path(cell_folder)

    cal_nf, cal_src, made_now = _build_cal_nf_if_missing(cell_folder, neuropil_r=0.7)
    cal = _calnf_to_dff_p8(cal_nf)

    vol_file = _find_existing_file(cell_folder, ['volDF.csv', 'volTraceDF.csv'])
    if vol_file is None:
        raise FileNotFoundError(f'No voltage file found in {cell_folder}')
    vol = _read_trace_csv_1d(vol_file)

    voltage_mode = str(voltageTY).strip().lower()
    spike_idx, spike_pkl_used = _load_spike_indices_for_snr_sst(cell_folder, spike_pkl_names=spike_pkl_names, n_vol=len(vol))
    vol_scale_value = 1.00
    vol_scale_label = '100%\n\u0394F/F'
    vol_robust_std = np.nan
    vol_center = np.nan
    if voltage_mode in {'snr', 'z', 'zscore', 'robust_z'}:
        vol, vol_robust_std, vol_center = _voltage_to_snr_trace(
            vol, spike_idx=spike_idx, spike_pad_frames=voltage_snr_spike_pad_frames
        )
        if np.isfinite(vol_robust_std) and vol_robust_std > 0:
            vol_scale_value = 5.0
            vol_scale_label = 'SNR=5'
            voltage_mode = 'snr'
        else:
            print(f'[WARN] voltageTY=snr requested but robust std could not be estimated for {cell_folder}; plotting raw voltage')
            voltage_mode = 'raw'

    max_t = min(len(cal) / float(cal_sr), len(vol) / float(vol_sr))
    t0 = max(0.0, float(start_s))
    t1 = max_t if duration_s is None else min(max_t, t0 + float(duration_s))
    if t1 <= t0:
        raise ValueError(f'Invalid time window for {cell_folder}: start={t0}, end={t1}')

    ci0 = int(round(t0 * cal_sr))
    ci1 = int(round(t1 * cal_sr))
    vi0 = int(round(t0 * vol_sr))
    vi1 = int(round(t1 * vol_sr))

    cal_w = cal[ci0:ci1]
    vol_w = vol[vi0:vi1]

    cal_sigma_samples = max(0.0, float(cal_smooth_sigma_s) * float(cal_sr))
    cal_w = _gaussian_smooth_1d(cal_w, cal_sigma_samples)

    t_cal = np.arange(ci0, ci1, dtype=float) / float(cal_sr) - t0
    t_vol = np.arange(vi0, vi1, dtype=float) / float(vol_sr) - t0

    return {
        'folder': str(cell_folder),
        'name': cell_folder.name,
        't_cal': t_cal,
        'cal': cal_w,
        't_vol': t_vol,
        'vol': vol_w,
        'spike_idx_window': spike_idx[(spike_idx >= vi0) & (spike_idx < vi1)] - vi0,
        'window_s': float(t1 - t0),
        'cal_source': cal_src,
        'calnf_built_now': bool(made_now),
        'voltage_mode': voltage_mode,
        'spike_pkl_for_snr': spike_pkl_used,
        'vol_snr_robust_std': float(vol_robust_std) if np.isfinite(vol_robust_std) else np.nan,
        'vol_snr_center': float(vol_center) if np.isfinite(vol_center) else np.nan,
        'vol_scale_value': float(vol_scale_value),
        'vol_scale_label': vol_scale_label,
    }

def _add_vertical_scale_bar(ax, value, label, color, side='left', y_frac=0.12, label_fontsize=6, label_rotation=0):
    value = float(value)
    if (not np.isfinite(value)) or value <= 0:
        return

    y0_lim, y1_lim = ax.get_ylim()
    yr = float(y1_lim - y0_lim)
    if (not np.isfinite(yr)) or yr <= 0:
        return

    y0 = y0_lim + float(y_frac) * yr
    y1 = y0 + value
    if y1 > y1_lim:
        y1 = y1_lim - 0.04 * yr
        y0 = y1 - value
    if y0 < y0_lim:
        y0 = y0_lim + 0.04 * yr
        y1 = y0 + value

    x = -0.012 if side == 'left' else 1.012
    ha = 'right' if side == 'left' else 'left'
    text_x = x - 0.006 if side == 'left' else x + 0.006
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    ax.plot([x, x], [y0, y1], transform=trans, color=color, lw=1.4, clip_on=False)
    if label:
        ax.text(text_x, (y0 + y1) / 2.0, label, transform=trans,
                ha=ha, va='center', rotation=float(label_rotation), fontsize=label_fontsize,
                color=color, linespacing=0.9, clip_on=False)

def _format_cell_row_label(rec, row_idx):
    folder = str(rec.get('folder', '') or '')
    parts = [x for x in Path(folder).parts if x]
    if len(parts) >= 4:
        tail = '/'.join(parts[-4:])
    elif parts:
        tail = '/'.join(parts)
    else:
        tail = str(rec.get('name', 'cell'))
    return f"{int(row_idx):02d} | {tail}"

def _save_multi_cell_svg_path_table(out_svg, records, figure_kind='multi_cell_svg'):
    out_svg = Path(out_svg)
    rows = []
    keep_keys = [
        'folder', 'name', 'row_label', 'cal_sr', 'cal_sr_matched', 'window_s',
        'cal_source', 'calnf_built_now', 'pkl', 'fr_s', 'cal_s',
    ]
    for row_idx, rec in enumerate(records, start=1):
        row = {'row_idx': int(row_idx), 'figure_kind': str(figure_kind)}
        for key in keep_keys:
            if key not in rec:
                continue
            val = rec.get(key)
            if isinstance(val, Path):
                val = str(val)
            elif isinstance(val, (np.integer, np.floating)):
                val = val.item()
            elif isinstance(val, np.bool_):
                val = bool(val)
            elif isinstance(val, np.ndarray):
                continue
            row[key] = val
        row['cell_folder'] = row.get('folder', '')
        rows.append(row)

    out_csv = out_svg.with_name(out_svg.stem + '_cell_paths.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv

def _row_values(values_by_row, row_idx, rec):
    def _as_ranges(value):
        if value is None:
            return []
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, list):
            if len(value) == 0:
                return []
            # Accept a single range as [t0, t1] or (t0, t1).
            if len(value) == 2 and all(np.isscalar(v) for v in value):
                return [tuple(value)]
            # Accept multiple ranges as [(t0, t1), ...].
            out = []
            for item in value:
                if isinstance(item, np.ndarray):
                    item = item.tolist()
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    out.append((item[0], item[1]))
            return out
        return []

    if values_by_row is None:
        return []
    if isinstance(values_by_row, dict):
        for key in (row_idx, row_idx - 1, rec.get('folder'), rec.get('name')):
            if key in values_by_row:
                return _as_ranges(values_by_row[key])
        return []
    if row_idx - 1 < len(values_by_row):
        return _as_ranges(values_by_row[row_idx - 1])
    return []

def plot_multi_cell_cal_vol_svg_sst(
    cell_folders,
    out_svg,
    default_cal_sr=30.0,
    vol_sr=500.0,
    voltageTY='snr',
    voltage_snr_spike_pad_frames=1,
    spike_pkl_names=None,
    start_s=0.0,
    duration_s=None,
    fig_width_cm=21.0,
    row_height_cm=1.4,
    cal_smooth_sigma_s=0.0,
    show_fr_trace=False,
    fr_separate_row=False,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.20,
    fr_color='black',
    fr_lw=1.1,
    fr_alpha=0.95,
    show_fr_y_axis=True,
    fr_axis_outward=28,
    fr_y_pad_hz=5.0,
    fr_y_n_ticks=3,
    fr_axis_label='FR (Hz)',
    fr_axis_fontsize=16,
    scale_bar_s=2.0,
    vol_color='#1f77b4',
    cal_color='#4b0082',
    show_y_scale_bars=True,
    vol_y_scale_bar_value=5.0,
    cal_y_scale_bar_value=0.20,
    vol_y_scale_bar_label='SNR=5',
    cal_y_scale_bar_label='20%\n\u0394F/F',
    vol_scale_bar_label_rotation=90,
    y_scale_bar_label_fontsize=16,
    show_cell_labels=False,
    cell_label_fontsize=16,
    cell_label_x=-0.035,
    highlight_ranges_by_row=None,
    highlight_edge_color='0.55',
    highlight_edge_lw=1.6,
    highlight_ymin=-0.03,
    highlight_ymax=1.06,
    sst_final_csv=r'Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\Dendrites\\SST_final.csv',
    strict_cal_sr_lookup=False,
):
    records = []
    cal_sr_lookup = _build_cal_sr_lookup_from_sst_final(sst_final_csv)
    for folder in cell_folders:
        try:
            cal_sr_cell, cal_sr_matched = _resolve_cal_sr_for_cell(
                folder,
                cal_sr_lookup=cal_sr_lookup,
                default_cal_sr=float(default_cal_sr),
                strict=bool(strict_cal_sr_lookup),
            )
            rec = _load_windowed_cell_traces_sst(
                folder,
                cal_sr=float(cal_sr_cell),
                vol_sr=float(vol_sr),
                start_s=float(start_s),
                duration_s=duration_s,
                cal_smooth_sigma_s=float(cal_smooth_sigma_s),
                voltageTY=voltageTY,
                voltage_snr_spike_pad_frames=voltage_snr_spike_pad_frames,
                spike_pkl_names=spike_pkl_names,
            )
            rec['cal_sr'] = float(cal_sr_cell)
            rec['cal_sr_matched'] = bool(cal_sr_matched)
            records.append(rec)
            print(f"[OK] {folder} | CALsr={rec['cal_sr']:.4g} | matched={rec['cal_sr_matched']} | cal={rec['cal_source']} | calNF_built_now={rec['calnf_built_now']}")
        except Exception as e:
            print(f'[WARN] skipped {folder}: {e}')

    if len(records) == 0:
        raise RuntimeError('No valid folders to plot in SST stack.')

    n = len(records)
    fr_separate_row = bool(show_fr_trace) and bool(fr_separate_row)
    rows_per_cell = 2 if fr_separate_row else 1
    n_plot_rows = n * rows_per_cell
    height_ratios = []
    for _rec in records:
        height_ratios.append(1.0)
        if fr_separate_row:
            height_ratios.append(float(fr_row_height_ratio))

    fig_w_in = _cm_to_in(fig_width_cm)
    fig_h_in = _cm_to_in(row_height_cm * n * (1.0 + (float(fr_row_height_ratio) if fr_separate_row else 0.0)))

    fig, axes = plt.subplots(
        nrows=n_plot_rows,
        ncols=1,
        figsize=(fig_w_in, fig_h_in),
        sharex=True,
        squeeze=False,
        gridspec_kw={'height_ratios': height_ratios},
    )

    axes = axes.ravel()
    x_max = max(float(rec['window_s']) for rec in records)

    for i, rec in enumerate(records):
        ax = axes[i * rows_per_cell]
        fr_row_ax = axes[i * rows_per_cell + 1] if fr_separate_row else None
        rec['row_label'] = _format_cell_row_label(rec, i + 1)
        ax2 = ax.twinx()

        ax.plot(rec['t_vol'], rec['vol'], color=vol_color, lw=0.7, alpha=0.9)
        ax2.plot(rec['t_cal'], rec['cal'], color=cal_color, lw=0.7, alpha=0.9)
        ax.set_xlim(0.0, x_max)

        if bool(show_fr_trace):
            fr_trace = _spike_idx_window_to_fr_on_cal_sst(
                rec.get('spike_idx_window', []),
                n_cal=len(rec.get('t_cal', [])),
                vol_sr=float(vol_sr),
                cal_sr=float(rec.get('cal_sr', default_cal_sr)),
                smooth_sigma_s=float(fr_smooth_sigma_s),
            )
            rec['fr_s'] = fr_trace
            ax_fr = fr_row_ax if fr_separate_row else ax.twinx()
            ax_fr.patch.set_visible(False)
            ax_fr.plot(rec['t_cal'], fr_trace, color=fr_color, lw=float(fr_lw), alpha=float(fr_alpha), zorder=6)
            fr_lo, fr_hi, fr_ticks = _fr_axis_limits_and_ticks_sst(fr_trace, pad_hz=fr_y_pad_hz, n_ticks=fr_y_n_ticks)
            ax_fr.set_ylim(fr_lo, fr_hi)
            ax_fr.set_xlim(0.0, x_max)
            ax_fr.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            if bool(show_fr_y_axis):
                ax_fr.spines['left'].set_position(('outward', float(fr_axis_outward) if not fr_separate_row else 0))
                ax_fr.spines['left'].set_visible(True)
                ax_fr.spines['left'].set_linewidth(0.8)
                for side in ('right', 'top', 'bottom'):
                    ax_fr.spines[side].set_visible(False)
                ax_fr.yaxis.set_label_position('left')
                ax_fr.yaxis.tick_left()
                ax_fr.set_ylabel(fr_axis_label, fontsize=float(fr_axis_fontsize), color='black')
                ax_fr.set_yticks(fr_ticks)
                ax_fr.tick_params(axis='y', which='both', left=True, right=False, labelleft=True, labelright=False, labelsize=float(fr_axis_fontsize), colors='black', length=2, width=0.8)
            else:
                ax_fr.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
                for spine in ax_fr.spines.values():
                    spine.set_visible(False)


        rect_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        for t0, t1 in _row_values(highlight_ranges_by_row, i + 1, rec):
            rect = plt.Rectangle(
                (float(t0), float(highlight_ymin)),
                float(t1) - float(t0),
                float(highlight_ymax) - float(highlight_ymin),
                transform=rect_trans, fill=False, edgecolor=highlight_edge_color,
                lw=float(highlight_edge_lw), clip_on=False, zorder=20,
            )
            ax.add_patch(rect)

        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
        ax2.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for spine in ax2.spines.values():
            spine.set_visible(False)

        if bool(show_cell_labels):
            ax.text(
                float(cell_label_x), 0.88, rec['row_label'],
                transform=ax.transAxes,
                ha='right', va='top', fontsize=float(cell_label_fontsize),
                color='black', clip_on=False
            )

        if bool(show_y_scale_bars):
            show_y_label = (i == n - 1)
            row_vol_scale_value = rec.get('vol_scale_value', vol_y_scale_bar_value) if str(rec.get('voltage_mode', '')).lower() == 'snr' else vol_y_scale_bar_value
            row_vol_scale_label = rec.get('vol_scale_label', vol_y_scale_bar_label) if str(rec.get('voltage_mode', '')).lower() == 'snr' else vol_y_scale_bar_label
            _add_vertical_scale_bar(
                ax, row_vol_scale_value, row_vol_scale_label if show_y_label else '',
                vol_color, side='left', label_fontsize=y_scale_bar_label_fontsize,
                label_rotation=vol_scale_bar_label_rotation
            )
            _add_vertical_scale_bar(
                ax2, cal_y_scale_bar_value, cal_y_scale_bar_label if show_y_label else '',
                cal_color, side='right', label_fontsize=y_scale_bar_label_fontsize
            )

    last_ax = axes[-1]
    span = x_max
    bar_len = float(scale_bar_s)
    if span <= 0:
        bar_len = 2.0
        span = 2.5
        last_ax.set_xlim(0.0, span)

    x0 = 0.0
    x1 = min(span, bar_len)
    trans = mtransforms.blended_transform_factory(last_ax.transData, last_ax.transAxes)
    last_ax.plot([x0, x1], [-0.18, -0.18], transform=trans, color='black', lw=1.4, clip_on=False)
    last_ax.text((x0 + x1) / 2.0, -0.24, f'{bar_len:g} sec', transform=trans,
                 ha='center', va='top', fontsize=16, color='black')

    fig.subplots_adjust(left=0.18 if show_cell_labels else 0.10, right=0.90, top=0.99, bottom=0.10, hspace=0.08)

    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format='svg', transparent=True)
    paths_csv = _save_multi_cell_svg_path_table(out_svg, records, figure_kind='sst_cal_vol_stack')
    plt.close(fig)
    print('Saved SST SVG:', out_svg)
    print('Saved path table:', paths_csv)
    return out_svg


# ------------------ Usage (SST) ------------------
SST_CELL_FOLDERS = [r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\rl\03-02-2026-awake\fov2\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\r\08-01-2025-anst\fov3\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc27\L\13-01-2026-Anst\fov2\cell1',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc29\03-02-2026-ansa\fov2\cell1'
                    
    # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\SST\...\cell0',
]

SST_OUT_SVG = r'E:\presentation\final_figure\SST\forFigure_cellrepeatFinal.svg'

plot_multi_cell_cal_vol_svg_sst(
    cell_folders=SST_CELL_FOLDERS,
    out_svg=SST_OUT_SVG,
    default_cal_sr=30.0,
    vol_sr=500.0,
    start_s=0.0,
    duration_s=90,
    fig_width_cm=95.0,
    row_height_cm=1.4,
    cal_smooth_sigma_s=0.06,
    show_fr_trace=True,
    fr_separate_row=True,
    fr_row_height_ratio=0.45,
    fr_smooth_sigma_s=0.05,
    fr_color='black',
    voltageTY='snr',
    voltage_snr_spike_pad_frames=1,
    scale_bar_s=2.0,
    highlight_ranges_by_row={1: [(29.0, 38.0)], 2: [(38.0, 47)], 3:[],4: [(5, 14),(55, 64)]},
    highlight_edge_color='0.55',
    highlight_edge_lw=1.6,
    highlight_ymin=-0.03,
    highlight_ymax=1.06,
    sst_final_csv=r'Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\Dendrites\\SST_final.csv',
    strict_cal_sr_lookup=False,
)



# %% ---- forFigure cell 8 ----
# MULTI_CELL_SVG_STACK_SST_FR_CAL_V2
# Stacked FR + calcium traces from corrDict*_frSm{fr_n}_calSm{cal_n}.pkl
# You can choose DIFFERENT smoothing parameters for FR and calcium.
# If exact file does not exist, nearest (frSm, calSm) pair is used and reported.

from pathlib import Path
import os
import re
import glob
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms


def _cm_to_in(cm):
    return float(cm) / 2.54

def _parse_corrdict_sigmas(path):
    name = Path(path).name
    m = re.search(r"corrDict.*_frSm(?P<fr>\d+(?:\.\d+)?)_calSm(?P<cal>\d+(?:\.\d+)?)\.pkl$", name, flags=re.IGNORECASE)
    if not m:
        return None
    return float(m.group('fr')), float(m.group('cal'))

def _find_corrdict_for_sigmas(cell_folder, fr_n, cal_n):
    files = sorted(glob.glob(os.path.join(cell_folder, 'corrDict*_frSm*_calSm*.pkl')))
    if not files:
        raise FileNotFoundError(f'No corrDict*_frSm*_calSm*.pkl found in {cell_folder}')

    fr_n = float(fr_n)
    cal_n = float(cal_n)
    scored = []
    for fp in files:
        sig = _parse_corrdict_sigmas(fp)
        if sig is None:
            continue
        fr_s, cal_s = sig
        dist = abs(fr_s - fr_n) + abs(cal_s - cal_n)
        exact = int(abs(fr_s - fr_n) < 1e-12 and abs(cal_s - cal_n) < 1e-12)
        scored.append((1 - exact, dist, abs(fr_s - fr_n), abs(cal_s - cal_n), fp, fr_s, cal_s))

    if not scored:
        raise RuntimeError(f'Could not parse frSm/calSm values in corrDict names at {cell_folder}')

    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4].lower()))
    _, _, _, _, best_fp, fr_s, cal_s = scored[0]
    return best_fp, fr_s, cal_s

def _load_fr_cal_from_corrdict(corrdict_pkl):
    with open(corrdict_pkl, 'rb') as f:
        d = pickle.load(f)
    if not isinstance(d, dict):
        raise RuntimeError(f'corrDict is not dict: {corrdict_pkl}')

    t = np.asarray(d.get('t_ca', []), dtype=float).ravel()
    cal = np.asarray(d.get('ca_used', []), dtype=float).ravel()
    fr = np.asarray(d.get('fr_on_ca', []), dtype=float).ravel()

    n = min(t.size, cal.size, fr.size)
    if n <= 0:
        raise RuntimeError(f'Empty t_ca/ca_used/fr_on_ca in {corrdict_pkl}')

    t = t[:n]
    cal = cal[:n]
    fr = fr[:n]

    ok = np.isfinite(t) & np.isfinite(cal) & np.isfinite(fr)
    t = t[ok]
    cal = cal[ok]
    fr = fr[ok]
    if t.size <= 1:
        raise RuntimeError(f'Not enough finite data in {corrdict_pkl}')

    dt = float(np.nanmedian(np.diff(t)))
    if (not np.isfinite(dt)) or dt <= 0:
        dt = None

    return t, fr, cal, dt

def _window_by_time(t, y1, y2, start_s=0.0, duration_s=None):
    t = np.asarray(t, dtype=float).ravel()
    y1 = np.asarray(y1, dtype=float).ravel()
    y2 = np.asarray(y2, dtype=float).ravel()

    n = min(t.size, y1.size, y2.size)
    t = t[:n]
    y1 = y1[:n]
    y2 = y2[:n]

    t0 = float(start_s)
    requested_window_s = None
    if duration_s is None:
        t1 = float(np.nanmax(t))
    else:
        requested_window_s = float(duration_s)
        t1 = t0 + requested_window_s

    mask = (t >= t0) & (t <= t1)
    if not np.any(mask):
        raise ValueError(f'No data in requested time window [{t0}, {t1}] s')

    tw = t[mask] - t0
    # Use the requested duration as the shared x-axis span, even if one trace
    # has fewer valid samples. This keeps every row visually aligned to 120 s.
    window_s = requested_window_s if requested_window_s is not None else float(np.nanmax(tw))
    return tw, y1[mask], y2[mask], float(window_s)

def _add_vertical_scale_bar(ax, value, label, color, side='left', y_frac=0.12, label_fontsize=6):
    value = float(value)
    if (not np.isfinite(value)) or value <= 0:
        return

    y0_lim, y1_lim = ax.get_ylim()
    yr = float(y1_lim - y0_lim)
    if (not np.isfinite(yr)) or yr <= 0:
        return

    y0 = y0_lim + float(y_frac) * yr
    y1 = y0 + value
    if y1 > y1_lim:
        y1 = y1_lim - 0.04 * yr
        y0 = y1 - value
    if y0 < y0_lim:
        y0 = y0_lim + 0.04 * yr
        y1 = y0 + value

    x = -0.012 if side == 'left' else 1.012
    ha = 'right' if side == 'left' else 'left'
    text_x = x - 0.006 if side == 'left' else x + 0.006
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    ax.plot([x, x], [y0, y1], transform=trans, color=color, lw=1.4, clip_on=False)
    if label:
        ax.text(text_x, (y0 + y1) / 2.0, label, transform=trans,
                ha=ha, va='center', rotation=0, fontsize=label_fontsize,
                color=color, linespacing=0.9, clip_on=False)


def _norm_cell_path_local(path):
    return os.path.normcase(os.path.normpath(str(path))).rstrip('\\/')


def _sigma_to_corr_col_local(sigma_s):
    sigma_s = float(sigma_s)
    if abs(sigma_s - round(sigma_s)) < 1e-12:
        tag = str(int(round(sigma_s)))
    else:
        tag = (f"{sigma_s:.12g}").rstrip('0').rstrip('.')
    return f"corr_sigma_{tag}s"


def _load_sst_median_lag_corr_lookup(csv_path, sigma_s):
    if csv_path is None or str(csv_path).strip() == '':
        return {}, None
    p = Path(csv_path)
    if not p.is_file():
        print(f"[WARN] median-lag correlation CSV not found: {p}")
        return {}, None
    df = pd.read_csv(p)
    if 'folder' not in df.columns:
        print(f"[WARN] median-lag correlation CSV has no folder column: {p}")
        return {}, None

    sigma_s = float(sigma_s)
    lookup = {}
    used_col = None
    if {'sigma_s', 'corr_meadian_lag'}.issubset(df.columns):
        work = df.copy()
        work['_sigma_diff'] = (pd.to_numeric(work['sigma_s'], errors='coerce') - sigma_s).abs()
        work = work[np.isfinite(work['_sigma_diff'])].copy()
        if len(work) == 0:
            return {}, None
        best_diff = float(work['_sigma_diff'].min())
        work = work[work['_sigma_diff'] <= best_diff + 1e-12].copy()
        for _, row in work.iterrows():
            val = pd.to_numeric(row.get('corr_meadian_lag', np.nan), errors='coerce')
            if np.isfinite(val):
                lookup[_norm_cell_path_local(row['folder'])] = float(val)
        used_col = f"corr_meadian_lag@sigma={float(work['sigma_s'].iloc[0]):.12g}s"
    else:
        col = _sigma_to_corr_col_local(sigma_s)
        if col not in df.columns:
            corr_cols = [c for c in df.columns if str(c).startswith('corr_sigma_')]
            if not corr_cols:
                print(f"[WARN] no corr_sigma_* columns in {p}")
                return {}, None
            def _col_sigma(c):
                m = re.search(r'corr_sigma_(.+)s$', str(c))
                return float(m.group(1)) if m else np.nan
            col = min(corr_cols, key=lambda c: abs(_col_sigma(c) - sigma_s) if np.isfinite(_col_sigma(c)) else np.inf)
        for _, row in df.iterrows():
            val = pd.to_numeric(row.get(col, np.nan), errors='coerce')
            if np.isfinite(val):
                lookup[_norm_cell_path_local(row['folder'])] = float(val)
        used_col = col
    return lookup, used_col

def _format_cell_row_label(rec, row_idx):
    folder = str(rec.get('folder', '') or '')
    parts = [x for x in Path(folder).parts if x]
    if len(parts) >= 4:
        tail = '/'.join(parts[-4:])
    elif parts:
        tail = '/'.join(parts)
    else:
        tail = str(rec.get('name', 'cell'))
    return f"{int(row_idx):02d} | {tail}"


def _safe_pearson_r_local(x, y):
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
    if float(np.nanstd(x)) <= 0 or float(np.nanstd(y)) <= 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])

def _save_multi_cell_svg_path_table(out_svg, records, figure_kind='multi_cell_svg'):
    out_svg = Path(out_svg)
    rows = []
    keep_keys = [
        'folder', 'name', 'row_label', 'cal_sr', 'cal_sr_matched', 'window_s',
        'cal_source', 'calnf_built_now', 'pkl', 'fr_s', 'cal_s',
    ]
    for row_idx, rec in enumerate(records, start=1):
        row = {'row_idx': int(row_idx), 'figure_kind': str(figure_kind)}
        for key in keep_keys:
            if key not in rec:
                continue
            val = rec.get(key)
            if isinstance(val, Path):
                val = str(val)
            elif isinstance(val, (np.integer, np.floating)):
                val = val.item()
            elif isinstance(val, np.bool_):
                val = bool(val)
            elif isinstance(val, np.ndarray):
                continue
            row[key] = val
        row['cell_folder'] = row.get('folder', '')
        rows.append(row)

    out_csv = out_svg.with_name(out_svg.stem + '_cell_paths.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv

def plot_multi_cell_fr_cal_svg_sst(
    cell_folders,
    out_svg,
    fr_n=0.06,
    cal_n=0.06,
    start_s=0.0,
    duration_s=None,
    fig_width_cm=18.0,
    row_height_cm=1.4,
    scale_bar_s=2.0,
    fr_color='#1f77b4',
    cal_color='#4b0082',
    show_y_scale_bars=True,
    show_fr_y_axis=True,
    fr_y_axis_pad_hz=5.0,
    fr_y_axis_n_ticks=3,
    fr_y_axis_tick_fontsize=5,
    fr_y_axis_label_fontsize=6,
    fr_y_scale_bar_value=5.0,
    cal_y_scale_bar_value=0.20,
    fr_y_scale_bar_label='5 Hz',
    cal_y_scale_bar_label='20%\ndf/f',
    y_scale_bar_label_fontsize=5,
    show_cell_labels=False,
    cell_label_fontsize=6,
    cell_label_x=-0.035,
    show_pearson_text=True,
    pearson_text_fontsize=6,
    pearson_text_color='black',
    use_median_lag_pearson_tag=False,
    median_lag_corr_csv=r'Z:\\Adam-Lab-Shared\\Data\\Michal_Rubin\\data_summery\\2026\\SST\\BasicCorr\\median_lag_sigma_response\\sst_median_lag_corr_by_cell_sigma_wide.csv',
    median_lag_corr_sigma_s=None,
):
    def _fr_axis_limits_and_ticks_local(fr, pad_hz=5.0, n_ticks=3):
        fr = np.asarray(fr, dtype=float).ravel()
        fr = fr[np.isfinite(fr)]
        if fr.size == 0:
            return -1.0, 1.0, np.array([-1, 0, 1], dtype=int)
        lo = np.max((0,int(np.floor(float(np.nanmin(fr)) - float(pad_hz)))))
        hi = int(np.ceil(float(np.nanmax(fr)) + float(pad_hz)))
        if hi <= lo:
            hi = lo + 2
        n_ticks = max(2, int(n_ticks))
        ticks = np.unique(np.rint(np.linspace(lo, hi, n_ticks)).astype(int))
        return float(lo), float(hi), ticks

    median_lag_lookup = {}
    median_lag_used_col = None
    if bool(use_median_lag_pearson_tag):
        tag_sigma = float(cal_n if median_lag_corr_sigma_s is None else median_lag_corr_sigma_s)
        median_lag_lookup, median_lag_used_col = _load_sst_median_lag_corr_lookup(median_lag_corr_csv, tag_sigma)
        print(f"[MEDIAN-LAG TAG] sigma={tag_sigma:g}s | source={median_lag_corr_csv} | column={median_lag_used_col} | n={len(median_lag_lookup)}")

    records = []
    for folder in cell_folders:
        try:
            pkl_path, fr_s, cal_s = _find_corrdict_for_sigmas(folder, fr_n=fr_n, cal_n=cal_n)
            t, fr, cal, dt = _load_fr_cal_from_corrdict(pkl_path)
            tw, frw, calw, wlen = _window_by_time(t, fr, cal, start_s=float(start_s), duration_s=duration_s)
            pearson_r = _safe_pearson_r_local(frw, calw)
            fr_finite = np.asarray(frw, dtype=float).ravel()
            fr_finite = fr_finite[np.isfinite(fr_finite)]
            mean_fr_hz = float(np.nanmean(fr_finite)) if fr_finite.size else np.nan
            std_fr_hz = float(np.nanstd(fr_finite)) if fr_finite.size else np.nan
            pearson_tag_r = pearson_r
            pearson_tag_source = 'window_zero_lag'
            if bool(use_median_lag_pearson_tag):
                saved_r = median_lag_lookup.get(_norm_cell_path_local(folder), np.nan)
                if np.isfinite(saved_r):
                    pearson_tag_r = float(saved_r)
                    pearson_tag_source = f'median_lag_saved:{median_lag_used_col}'
                else:
                    print(f"[WARN] no saved median-lag r for {folder}; using window zero-lag r")
            records.append({
                'folder': str(folder),
                'pkl': str(pkl_path),
                'fr_s': float(fr_s),
                'cal_s': float(cal_s),
                't': tw,
                'fr': frw,
                'cal': calw,
                'window_s': float(wlen),
                'pearson_r_fr_cal': float(pearson_r) if np.isfinite(pearson_r) else np.nan,
                'mean_fr_hz': float(mean_fr_hz) if np.isfinite(mean_fr_hz) else np.nan,
                'std_fr_hz': float(std_fr_hz) if np.isfinite(std_fr_hz) else np.nan,
                'pearson_tag_r': float(pearson_tag_r) if np.isfinite(pearson_tag_r) else np.nan,
                'pearson_tag_source': str(pearson_tag_source),
            })
            print(f"[OK] {folder} | file={Path(pkl_path).name} | frSm={fr_s} calSm={cal_s}")
        except Exception as e:
            print(f"[WARN] skipped {folder}: {e}")

    if len(records) == 0:
        raise RuntimeError('No valid folders to plot in FR+cal stack.')

    nrows = len(records)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=1,
        figsize=(_cm_to_in(fig_width_cm), _cm_to_in(row_height_cm * nrows)),
        sharex=True,
        squeeze=False,
    )

    axes = axes.ravel()
    x_max = max(float(r['window_s']) for r in records)
    x_axis_pad_s = 0.7  # seconds of blank space between y-axis and traces

    for i, (ax, rec) in enumerate(zip(axes, records)):
        rec['row_label'] = _format_cell_row_label(rec, i + 1)
        ax2 = ax.twinx()
        ax.plot(rec['t'], rec['fr'], color=fr_color, lw=0.7, alpha=0.9)
        ax2.plot(rec['t'], rec['cal'], color=cal_color, lw=0.7, alpha=0.9)
        ax.set_xlim(-x_axis_pad_s, x_max)
        if bool(show_fr_y_axis):
            fr_lo, fr_hi, fr_ticks = _fr_axis_limits_and_ticks_local(
                rec['fr'], pad_hz=fr_y_axis_pad_hz, n_ticks=fr_y_axis_n_ticks
            )
            ax.set_ylim(fr_lo, fr_hi)
            ax.set_yticks(fr_ticks)

        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax.tick_params(
            axis='y', which='both',
            left=bool(show_fr_y_axis), right=False,
            labelleft=bool(show_fr_y_axis), labelright=False,
            labelsize=float(fr_y_axis_tick_fontsize), length=2, pad=1,
        )
        ax2.tick_params(axis='y', which='both', left=False, right=False, labelleft=False, labelright=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for sp in ax2.spines.values():
            sp.set_visible(False)
        if bool(show_fr_y_axis):
            ax.spines['left'].set_visible(True)
            ax.spines['left'].set_linewidth(0.7)

        if bool(show_cell_labels):
            ax.text(
                float(cell_label_x), 0.88, rec['row_label'],
                transform=ax.transAxes,
                ha='right', va='top', fontsize=float(cell_label_fontsize),
                color='black', clip_on=False
            )

        if bool(show_pearson_text):
            r_value = rec.get('pearson_tag_r', rec.get('pearson_r_fr_cal', np.nan))
            r_text = f"r={r_value:.2f}" if np.isfinite(r_value) else 'r=NA'
            mean_fr_value = pd.to_numeric(rec.get('mean_fr_hz', np.nan), errors='coerce')
            std_fr_value = pd.to_numeric(rec.get('std_fr_hz', np.nan), errors='coerce')
            if np.isfinite(mean_fr_value):
                r_text += f"\nmean FR={mean_fr_value:.1f} Hz"
            if np.isfinite(std_fr_value):
                r_text += f"\nFR STD={std_fr_value:.1f} Hz"
            ax.text(
                0.995, 1.03, r_text,
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=float(pearson_text_fontsize), color=str(pearson_text_color),
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8),
                clip_on=False
            )

        if bool(show_y_scale_bars):
            show_label = (i == nrows - 1)
            if not bool(show_fr_y_axis):
                _add_vertical_scale_bar(ax, fr_y_scale_bar_value, fr_y_scale_bar_label if show_label else '', fr_color, side='left', label_fontsize=y_scale_bar_label_fontsize)
            _add_vertical_scale_bar(ax2, cal_y_scale_bar_value, cal_y_scale_bar_label if show_label else '', cal_color, side='right', label_fontsize=y_scale_bar_label_fontsize)

    last_ax = axes[-1]
    span = x_max
    bar_len = float(scale_bar_s)
    if span <= 0:
        bar_len = 2.0
        span = 2.5
        last_ax.set_xlim(0.0, span)

    x0 = 0.0
    x1 = min(span, bar_len)
    trans = mtransforms.blended_transform_factory(last_ax.transData, last_ax.transAxes)
    last_ax.plot([x0, x1], [-0.18, -0.18], transform=trans, color='black', lw=1.4, clip_on=False)
    last_ax.text((x0 + x1) / 2.0, -0.24, f'{bar_len:g} sec', transform=trans,
                 ha='center', va='top', fontsize=8, color='black')

    if bool(show_fr_y_axis):
        fig.text(0.035, 0.53, 'FR (Hz)', rotation=90, ha='center', va='center',
                 fontsize=float(fr_y_axis_label_fontsize), color='black')
    fig.subplots_adjust(left=0.07 if show_fr_y_axis else 0.03,
                    right=0.90, top=0.99, bottom=0.10, hspace=0.25)

    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format='svg', transparent=True)
    paths_csv = _save_multi_cell_svg_path_table(out_svg, records, figure_kind='sst_fr_cal_stack')
    plt.close(fig)
    print('Saved FR+cal SVG:', out_svg)
    print('Saved path table:', paths_csv)
    return out_svg


# ------------------ Usage (SST FR+cal) ------------------
SST_CELL_FOLDERS_FR = [r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\rl\03-02-2026-awake\fov2\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc28\r\08-01-2025-anst\fov3\cell0',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc27\L\13-01-2026-Anst\fov2\cell1',
                    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\srugc29\03-02-2026-ansa\fov2\cell1'
                    
    # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\SST\...\cell0',
]
    # r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\SST\...\cell0',


SST_OUT_SVG_FR = r'E:\presentation\final_figure\SST\forFigure_multi_cellreaptetFinal_fr.svg'
SMOOTH_FR_N = 0.05
SMOOTH_CAL_N = 0.05

plot_multi_cell_fr_cal_svg_sst(
    cell_folders=SST_CELL_FOLDERS_FR,
    out_svg=SST_OUT_SVG_FR,
    fr_n=SMOOTH_FR_N,
    cal_n=SMOOTH_CAL_N,
    start_s=0.0,
    duration_s=60,
    fig_width_cm=18,
    row_height_cm=1.8,
    scale_bar_s=2.0,
    show_pearson_text=True,
    pearson_text_fontsize=6,
    pearson_text_color='black',
    # Saved median-lag r table currently supports equal FR/cal smoothing only.
    use_median_lag_pearson_tag=(abs(float(SMOOTH_FR_N) - float(SMOOTH_CAL_N)) < 1e-12),
    median_lag_corr_sigma_s=SMOOTH_FR_N,
)




# %% ---- forFigure cell 9 ----
# MULTI_CELL_SVG_STACK_PYR_FR_CAL_V1
# Stacked FR + calcium traces for pyramidal cells.
# FR is rebuilt from the selected legacy or V9 spike-PKL hierarchy.
# The non-suffixed full-trace PKL is preferred; if only m/r suffix PKLs exist, the best suffix is reported.
# FR color matches the voltage color used in MULTI_CELL_SVG_STACK_V1.

import importlib
import forfigure_pyr_fr_cal_stack as pyr_fr_stack
importlib.reload(pyr_fr_stack)

PYR_CELL_FOLDERS_FR = [
    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov7\cell1',
    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\l\20-08-25-ans\cell0',
    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc46\R\04-02-2026-MOTOR\FOV1\cell2',
    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\05-11-2025-motor\fov16\cell0',
    r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc41\RW\28-10-2025-motor\fov6\cell0'

    #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\19-11-2025-awake\fov19\cell1',
    #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell5',
    #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\RL-REAL\FOV1\cell4',
    #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc42\Wh\21-10-2025-MOTOR\fov7\cell0',
    #r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\rugc43\X\01-12-2025-awake\fov9\cell1'

]

PYR_SPIKE_SOURCE = 'v9'  # 'v9' or 'legacy'
PYR_LAG_CORRECT_CALCIUM = True  # True: shift calcium by chosen lag and use saved lag-corrected r tag.
PYR_LAG_SUMMARY_CSV = r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC\model_compare\pyramidal_cells_calcium_fr_correlation_lag_summary_simple_FIXED.csv'
PYR_OUT_SVG_FR = r'E:\presentation\final_figure\Pyr\forFigure_multi_cells_fr_cal_lagcorr.svg' if PYR_LAG_CORRECT_CALCIUM else r'E:\presentation\final_figure\Pyr\forFigure_multi_cells_fr_cal_fig3.svg'
PYR_FR_SMOOTH_S = 0.05
PYR_CAL_SMOOTH_S = 0.05

pyr_fr_stack.plot_multi_cell_fr_cal_svg_pyr(
    cell_folders=PYR_CELL_FOLDERS_FR,
    out_svg=PYR_OUT_SVG_FR,
    pyr_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv',
    vol_sr=500.0,
    fr_smooth_sigma_s=PYR_FR_SMOOTH_S,
    cal_smooth_sigma_s=PYR_CAL_SMOOTH_S,
    start_s=0.0,
    duration_s=120.0,
    fig_width_cm=21.0,
    row_height_cm=2.0,
    scale_bar_s=2.0,
    fr_color='#d62728',  # matches voltage color in MULTI_CELL_SVG_STACK_V1
    cal_color='#4b0082',
    lag_correct_calcium=PYR_LAG_CORRECT_CALCIUM,
    lag_summary_csv=PYR_LAG_SUMMARY_CSV,
    use_saved_pearson_tag=True,
    spike_source=PYR_SPIKE_SOURCE,
    show_event_dots=True,
    simple_event_dot_color='black',
    complex_event_dot_color='#d62728',
    event_dot_size=5,
    event_dot_y_axes=1.20,
    fr_y_scale_bar_value=20.0,
    fr_y_scale_bar_label='20 Hz',
    cal_y_scale_bar_value=0.20,
    cal_y_scale_bar_label='20%\ndf/f',
)
