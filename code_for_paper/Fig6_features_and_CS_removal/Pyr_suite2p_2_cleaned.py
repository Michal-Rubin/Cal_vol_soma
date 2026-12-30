# Cleaned export of Pyr_suite2p_2.ipynb (code cells [0, 20, 21, 23, 24]; outputs stripped). Original notebook unchanged.
# Fig6_features_and_CS_removal

# %% ---- Pyr_suite2p_2 cell 0 ----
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

# %% ---- Pyr_suite2p_2 cell 20 ----
cells = psb.load_cells_with_spike_pkls(
    db_path=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv",
    motor_mode="full",
    spike_source="v9",
)

# %% ---- Pyr_suite2p_2 cell 21 ----
# NOTEBOOK CELL 27/27 - Suite2p analysis after removing complex-spike windows
# Removes each complex-event window from first complex spike through +1.0 s before FR/correlation calculation.
# Removed windows are physically deleted from voltage/calcium/suite2p traces and from vm_all_spikes.

import copy
import os
import numpy as np
import pandas as pd
import pickle

import importlib
import pyr_suite2p_based as psb
import pyr_event_cal3_pipeline as pe3
importlib.reload(psb)
importlib.reload(pe3)

COMPLEX_REMOVE_WINDOW_S = 1.0
MIN_LEFT_RECORDING_S = 60.0
REMOVED_OUT_SUBDIR = "suite2p_spks_eval_continuous_complex_windows_removed"
REMOVED_SUMMARY_DIR = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\suite2p_vs_realfr\countineous_aproch\complex_windows_removed"


def _first_complex_spikes_from_pkl(pkl_data, vol_len, vol_sr):
    """Return first-spike voltage indices for complex events in this state."""
    if not isinstance(pkl_data, dict):
        return np.array([], dtype=int)
    try:
        events = psb._events_from_pkl_same_as_pyr_event_cal2(
            pkl_data,
            trace_len_v=int(vol_len),
            fs_v_hz=float(vol_sr),
            isi_ms=float(getattr(psb, "EVENT_ISI_MS_DEFAULT", 30.0)),
        )
    except Exception as exc:
        print(f"[WARN] could not parse events for complex removal: {exc}")
        return np.array([], dtype=int)

    first_spikes = []
    for ev in events:
        cls, _ = psb._event_class_and_size(ev)
        if cls != "complex":
            continue
        first_spikes.append(int(psb._first_spike_or_start_v(ev)))
    first_spikes = np.asarray(first_spikes, dtype=int)
    first_spikes = first_spikes[(first_spikes >= 0) & (first_spikes < int(vol_len))]
    return np.unique(first_spikes)


def _removal_windows_from_starts(n, starts, sr_hz, window_s):
    windows = []
    win_frames = int(round(float(window_s) * float(sr_hz)))
    for s in np.asarray(starts, dtype=int).ravel():
        if s < 0 or s >= int(n):
            continue
        e = min(int(n), int(s) + win_frames + 1)  # first spike through +window_s, inclusive
        windows.append((int(s), int(e)))
    if not windows:
        return []
    windows = sorted(windows)
    merged = [windows[0]]
    for s, e in windows[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _keep_mask_from_windows(n, windows):
    keep = np.ones(int(n), dtype=bool)
    for s, e in windows:
        keep[max(0, int(s)):min(int(n), int(e))] = False
    return keep


def _cal_keep_from_vol_windows(n_cal, cal_sr, vol_sr, vol_windows):
    # Remove calcium frames whose sample time falls inside the exact voltage-time windows.
    keep = np.ones(int(n_cal), dtype=bool)
    if int(n_cal) <= 0:
        return keep
    t_cal = np.arange(int(n_cal), dtype=float) / float(cal_sr)
    for s_v, e_v in vol_windows:
        t0 = float(s_v) / float(vol_sr)
        t1 = float(e_v) / float(vol_sr)
        keep[(t_cal >= t0) & (t_cal < t1)] = False
    return keep


def _compact_spike_indices(spike_idx, keep_mask):
    sp = np.asarray(spike_idx, dtype=int).ravel()
    sp = sp[(sp >= 0) & (sp < keep_mask.size)]
    sp = sp[keep_mask[sp]]
    old_to_new = np.cumsum(keep_mask.astype(int)) - 1
    return np.unique(old_to_new[sp]).astype(int)


def _events_from_remaining_spikes(spike_idx, vol_len, vol_sr):
    """Build simple/complex event objects for overlay after removed windows are deleted."""
    sp = np.asarray(spike_idx, dtype=int).ravel()
    sp = np.unique(sp[(sp >= 0) & (sp < int(vol_len))]).astype(int)
    if sp.size == 0:
        return []
    isi_frames = max(1, int(round(float(getattr(psb, "EVENT_ISI_MS_DEFAULT", 30.0)) * 1e-3 * float(vol_sr))))
    groups = []
    current = [int(sp[0])]
    for s in sp[1:]:
        s = int(s)
        if s - current[-1] <= isi_frames:
            current.append(s)
        else:
            groups.append(np.asarray(current, dtype=int))
            current = [s]
    groups.append(np.asarray(current, dtype=int))
    events = []
    for group in groups:
        group = np.asarray(group, dtype=int)
        ev_type = "simple" if group.size == 1 else "complex"
        events.append(
            pe3.Event(
                event_type=ev_type,
                spikes=group,
                start_frame=int(group[0]),
                end_frame=int(group[-1]),
                source="complex_windows_removed",
                include=False,
                include_reason="remaining_spikes_after_complex_window_removal",
                peak_idx=-1,
            )
        )
    return events


def _cal3_gdf_for_removed_overlay(cell_path, state, original_pkl_data, fallback_cal, cal_sr):
    """Return the same calcium representation used by event_overlay_cal3_main when possible."""
    fallback_cal = np.asarray(fallback_cal, dtype=float).ravel()
    if not isinstance(original_pkl_data, dict):
        return fallback_cal, "fallback_st_calDff"
    try:
        trace_cal_pkl = np.asarray(original_pkl_data.get("trace_cal", []), dtype=float).ravel()
        if trace_cal_pkl.size == 0:
            return fallback_cal, "fallback_st_calDff_empty_pkl_trace_cal"
        trace_fluor, cal_src = pe3._load_segment_fluor(str(cell_path), str(state), trace_cal_pkl)
        gdf, _gf0 = pe3._rolling_percentile_f0(trace_fluor, float(cal_sr), win_s=pe3.GLOBAL_F0_WIN_S, p=pe3.GLOBAL_F0_PCTL)
        return np.asarray(gdf, dtype=float).ravel(), f"event_cal3_global_dff_from_{cal_src}"
    except Exception as exc:
        print(f"[WARN] cal3 calcium load failed for {cell_path} [{state}]: {exc}")
        return fallback_cal, "fallback_st_calDff_cal3_load_failed"


def _save_complex_removed_trace_layout(cell_path, state, st2, d2, cal_sr, vol_sr, removed_s, left_s, trace_cal_for_save=None, cal_source_for_save="", file_tag="complex_removed"):
    """Save compacted traces/spikes plus event_overlay_cal3-style HTML in the cell folder."""
    out_dir = os.path.join(str(cell_path), "complex_windows_removed_event_overlay_cal3_layout")
    os.makedirs(out_dir, exist_ok=True)
    tag = str(state).strip() or "main"

    # Match event_overlay_cal3_main: prefer the voltage/calcium traces stored in the spike PKL.
    trace_vol = np.asarray(d2.get("trace_vol", []), dtype=float).ravel()
    if trace_vol.size == 0:
        trace_vol = np.asarray(st2.get("volDff", st2.get("volRaw", [])), dtype=float).ravel()

    trace_cal = np.asarray(trace_cal_for_save, dtype=float).ravel() if trace_cal_for_save is not None else np.array([], dtype=float)
    if trace_cal.size == 0:
        trace_cal = np.asarray(st2.get("calDff", []), dtype=float).ravel()
    if trace_cal.size == 0:
        trace_cal = np.asarray(st2.get("calRaw", []), dtype=float).ravel()

    spikes = np.asarray(d2.get("vm_all_spikes", []), dtype=int).ravel()

    file_tag = str(file_tag).strip() or "complex_removed"
    np.savetxt(os.path.join(out_dir, f"trace_vol_{file_tag}_{tag}.csv"), trace_vol, delimiter=",")
    np.savetxt(os.path.join(out_dir, f"trace_cal_{file_tag}_{tag}.csv"), trace_cal, delimiter=",")
    np.savetxt(os.path.join(out_dir, f"vm_all_spikes_{file_tag}_{tag}.csv"), spikes, fmt="%d", delimiter=",")

    pkl_out = os.path.join(out_dir, f"event_overlay_cal3_{tag}_{file_tag}_layout.pkl")
    payload = {
        "trace_vol": trace_vol,
        "trace_cal": trace_cal,
        "vm_all_spikes": spikes,
        "vol_sr_hz": float(vol_sr),
        "cal_sr_hz": float(cal_sr),
        "removed_time_s": float(removed_s),
        "left_trace_length_s": float(left_s),
        "calcium_source": str(cal_source_for_save),
        "source": "Pyr_suite2p_2 complex-window removal cell",
    }
    with open(pkl_out, "wb") as f:
        pickle.dump(payload, f)

    events = _events_from_remaining_spikes(spikes, trace_vol.size, vol_sr)
    html_out = os.path.join(out_dir, f"event_overlay_cal3_{tag}_{file_tag}.html")
    title = f"{os.path.basename(str(cell_path))} | {tag} | complex windows removed | trace + spikes + calcium"
    pe3.save_summary_plot_html(
        trace_vol,
        trace_cal,
        events,
        html_out,
        float(vol_sr),
        float(cal_sr),
        title,
        calcium_trace_label="calcium trace after removal",
        calcium_axis_title="Calcium trace after removal",
        calcium_value_label="calcium",
        extra_note=f"removed_time_s={float(removed_s):.3f}<br>left_trace_length_s={float(left_s):.3f}",
    )
    return {"overlay_html": html_out, "layout_pkl": pkl_out, "out_dir": out_dir}


def _drop_by_keep(arr, keep):
    x = np.asarray(arr)
    if x.ndim == 0:
        return arr
    n = min(x.shape[0], keep.size)
    if x.shape[0] != keep.size:
        keep2 = np.ones(x.shape[0], dtype=bool)
        keep2[:n] = keep[:n]
        keep = keep2
    return x[keep]


def make_complex_removed_cells(loaded_cells, remove_window_s=1.0, min_left_s=60.0):
    filtered_cells = []
    audit_rows = []

    for cell in loaded_cells:
        if not bool(cell.get("loaded", False)):
            continue
        cell2 = copy.deepcopy(cell)
        cell2["states"] = []
        cell_path = str(cell.get("cell_path", ""))
        cal_sr = float(cell.get("cal_sr_hz", psb.FS_CA_HZ_FALLBACK))
        vol_sr = float(cell.get("vol_sr_hz", psb.FS_VOL_HZ_DEFAULT))

        for st in cell.get("states", []):
            state = str(st.get("state", "main"))
            pkl_data = st.get("spike_pkl_data", None)
            trace_vol_for_removal = np.asarray(pkl_data.get("trace_vol", []), dtype=float).ravel() if isinstance(pkl_data, dict) else np.array([], dtype=float)
            if trace_vol_for_removal.size == 0:
                trace_vol_for_removal = np.asarray(st.get("volRaw", []), dtype=float).ravel()
            # Analysis calcium follows pyr_suite2p_based/model-compare loader: st["calDff"] then st["calRaw"].
            trace_cal_for_removal = np.asarray(st.get("calDff", []), dtype=float).ravel()
            if trace_cal_for_removal.size == 0:
                trace_cal_for_removal = np.asarray(st.get("calRaw", []), dtype=float).ravel()
            # Saved cal3-style overlay calcium follows event_overlay_cal3_main: segment fluor -> global dF/F.
            trace_cal_for_save_full, cal_source_for_save = _cal3_gdf_for_removed_overlay(
                cell_path, state, pkl_data, trace_cal_for_removal, cal_sr
            )
            vol_len = int(trace_vol_for_removal.size)
            cal_len = int(trace_cal_for_removal.size)
            first_complex = _first_complex_spikes_from_pkl(pkl_data, vol_len, vol_sr)

            vol_windows = _removal_windows_from_starts(vol_len, first_complex, vol_sr, remove_window_s)
            vol_keep = _keep_mask_from_windows(vol_len, vol_windows)
            cal_keep = _cal_keep_from_vol_windows(cal_len, cal_sr, vol_sr, vol_windows)
            cal_keep_save = _cal_keep_from_vol_windows(int(trace_cal_for_save_full.size), cal_sr, vol_sr, vol_windows)
            trace_cal_for_save_removed = _drop_by_keep(trace_cal_for_save_full, cal_keep_save)

            left_s = float(np.sum(cal_keep)) / float(cal_sr) if cal_sr > 0 else np.nan
            removed_s = float(cal_len - np.sum(cal_keep)) / float(cal_sr) if cal_sr > 0 else np.nan
            removed_s_voltage = float(vol_len - np.sum(vol_keep)) / float(vol_sr) if vol_sr > 0 else np.nan
            used = bool(np.isfinite(left_s) and left_s >= float(min_left_s))

            audit_rows.append({
                "cell_path": cell_path,
                "cell_name": os.path.basename(cell_path),
                "state": state,
                "used": used,
                "n_complex_windows": int(first_complex.size),
                "removed_time_s": removed_s,
                "removed_time_s_voltage": removed_s_voltage,
                "left_trace_length_s": left_s,
                "left_trace_length_s_voltage": float(np.sum(vol_keep)) / float(vol_sr) if vol_sr > 0 else np.nan,
                "cal_sr_hz": cal_sr,
                "vol_sr_hz": vol_sr,
                "left_cal_frames": int(np.sum(cal_keep)),
                "original_cal_frames": int(cal_len),
                "left_vol_frames": int(np.sum(vol_keep)),
                "original_vol_frames": int(vol_len),
                "removed_voltage_windows": ";".join([f"{s}:{e}" for s, e in vol_windows]),
            })
            if not used:
                continue

            st2 = copy.deepcopy(st)
            # Force the state traces to use the same source lengths as the PKL traces before deletion.
            st2["volRaw"] = trace_vol_for_removal.copy()
            st2["volDff"] = trace_vol_for_removal.copy()
            st2["volMask"] = np.ones(vol_len, dtype=bool)
            st2["volRawMasked"] = trace_vol_for_removal.copy()
            st2["volDffMasked"] = trace_vol_for_removal.copy()
            st2["calRaw"] = trace_cal_for_removal.copy()
            st2["calDff"] = trace_cal_for_removal.copy()
            st2["calMask"] = np.ones(cal_len, dtype=bool)
            st2["calRawMasked"] = trace_cal_for_removal.copy()
            st2["calDffMasked"] = trace_cal_for_removal.copy()
            for key in ["volRaw", "volDff", "volMask", "volRawMasked", "volDffMasked"]:
                if key in st2:
                    st2[key] = _drop_by_keep(st2[key], vol_keep)
            for key in ["calRaw", "calDff", "calMask", "calRawMasked", "calDffMasked", "suite2pSpks", "suite2pSpksMasked"]:
                if key in st2:
                    st2[key] = _drop_by_keep(st2[key], cal_keep)

            save_info = {}
            if isinstance(st2.get("spike_pkl_data", None), dict):
                d2 = copy.deepcopy(st2["spike_pkl_data"])
                d2["vm_all_spikes"] = _compact_spike_indices(d2.get("vm_all_spikes", []), vol_keep)
                if "trace_vol" in d2:
                    d2["trace_vol"] = _drop_by_keep(d2["trace_vol"], vol_keep)
                d2["trace_cal"] = _drop_by_keep(trace_cal_for_removal, cal_keep)
                # Avoid stale complex labels/events after the complex windows were removed.
                for stale_key in [
                    "vm_complex_spike", "vm_complex_spikes", "vm_complex_spikes_before_spikeclicy",
                    "events", "event_list", "event_rows", "all_events",
                ]:
                    if stale_key in d2:
                        d2[stale_key] = []
                st2["spike_pkl_data"] = d2

                save_info = _save_complex_removed_trace_layout(
                    cell_path=cell_path,
                    state=state,
                    st2=st2,
                    d2=d2,
                    cal_sr=cal_sr,
                    vol_sr=vol_sr,
                    removed_s=removed_s,
                    left_s=left_s,
                    trace_cal_for_save=trace_cal_for_save_removed,
                    cal_source_for_save=cal_source_for_save,
                    file_tag="complex_removed",
                )

                analysis_cal_save_info = _save_complex_removed_trace_layout(
                    cell_path=cell_path,
                    state=state,
                    st2=st2,
                    d2=d2,
                    cal_sr=cal_sr,
                    vol_sr=vol_sr,
                    removed_s=removed_s,
                    left_s=left_s,
                    trace_cal_for_save=np.asarray(st2.get("calDff", []), dtype=float).ravel(),
                    cal_source_for_save="analysis_calDff_after_removal",
                    file_tag="complex_removed_analysis_calcium",
                )

            st2["vol_idx_bounds"] = (0, int(max(0, np.sum(vol_keep) - 1)))
            st2["cal_idx_bounds"] = (0, int(max(0, np.sum(cal_keep) - 1)))
            if save_info:
                st2["complex_removed_saved_files"] = save_info
                audit_rows[-1]["saved_overlay_html"] = save_info.get("overlay_html", "")
                audit_rows[-1]["saved_layout_pkl"] = save_info.get("layout_pkl", "")
                audit_rows[-1]["saved_trace_dir"] = save_info.get("out_dir", "")
                if "analysis_cal_save_info" in locals() and analysis_cal_save_info:
                    audit_rows[-1]["saved_analysis_calcium_overlay_html"] = analysis_cal_save_info.get("overlay_html", "")
                    audit_rows[-1]["saved_analysis_calcium_layout_pkl"] = analysis_cal_save_info.get("layout_pkl", "")
            cell2["states"].append(st2)

        if len(cell2["states"]) > 0:
            filtered_cells.append(cell2)

    return filtered_cells, pd.DataFrame(audit_rows)


cells_complex_removed, complex_removed_audit = make_complex_removed_cells(
    cells,
    remove_window_s=COMPLEX_REMOVE_WINDOW_S,
    min_left_s=MIN_LEFT_RECORDING_S,
)

os.makedirs(REMOVED_SUMMARY_DIR, exist_ok=True)
audit_csv = os.path.join(REMOVED_SUMMARY_DIR, "complex_window_removed_cells_audit.csv")
complex_removed_audit.to_csv(audit_csv, index=False)
print("saved audit:", audit_csv)
print("used states:", int(complex_removed_audit["used"].sum()) if len(complex_removed_audit) else 0, "of", len(complex_removed_audit))

display(complex_removed_audit)

# Full model-compare workflow on complex-window-removed traces.
# Output: ...\Pyr\model_compare\allC_complex_windows_removed\v9\model_compare
TRAINED_LOO_REPORT_CSV = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\cascade_training_cluster\transfer_trained\reports_leave_one_cell\f01_p8\f01_p8_loco_metrics.csv"
PYR_COMPLEX_REMOVED_MODEL_COMPARE_LAG_MODE = "median"
PYR_COMPLEX_REMOVED_MODEL_COMPARE_DIR = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC_complex_windows_removed"

res_cmp_complex_removed = psb.compare_suite2p_and_cascade_bias_metrics(
    loaded_cells=cells_complex_removed,
    summary_out_dir=PYR_COMPLEX_REMOVED_MODEL_COMPARE_DIR,
    per_cell_subdir="model_compare_complex_windows_removed",
    include_suite2p=True,
    include_cascade=False,
    cascade_model_name="GC8_EXC_30Hz_smoothing50ms_high_noise",
    cascade_model_folder=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\Pretrained_models",
    trained_loo_report_csv=TRAINED_LOO_REPORT_CSV,
    trained_loo_variant="f01_p8",
    trained_loo_label="cascade_trained_f01_p8",
    report_scaled_and_unscaled=True,
    use_lag_correction=True,
    lag_correction_mode=PYR_COMPLEX_REMOVED_MODEL_COMPARE_LAG_MODE,
    scale_pred_to_true_suite2p=True,
    scale_pred_to_true_cascade=False,
    save_svg=True,
)

print("complex-removed model-compare CSV:", res_cmp_complex_removed.attrs.get("summary_csv"))
print("complex-removed model-compare HTML:", res_cmp_complex_removed.attrs.get("summary_html"))
print("complex-removed corr vs FR stats HTML:", res_cmp_complex_removed.attrs.get("corr_vs_fr_stats_html"))
print("complex-removed calcium lag-only corr vs FR stats HTML:", res_cmp_complex_removed.attrs.get("corr_vs_fr_stats_calcium_lag_only_html"))
print("complex-removed calcium lag-only partial R2 HTML:", res_cmp_complex_removed.attrs.get("fr_driver_partial_r2_calcium_lag_only_html"))

# Same full-trace analysis, but only for the cells/states that survived complex-window removal.
# Output: ...\Pyr\model_compare\allC_complex_windows_removed\original\v9\model_compare
used_keys = set(
    zip(
        complex_removed_audit.loc[complex_removed_audit["used"] == True, "cell_path"].astype(str),
        complex_removed_audit.loc[complex_removed_audit["used"] == True, "state"].astype(str),
    )
)
original_subset_cells = []
for cell in cells:
    cell_path = str(cell.get("cell_path", ""))
    cell2 = copy.deepcopy(cell)
    cell2["states"] = [
        copy.deepcopy(st)
        for st in cell.get("states", [])
        if (cell_path, str(st.get("state", "main"))) in used_keys
    ]
    if len(cell2["states"]) > 0:
        original_subset_cells.append(cell2)

PYR_ORIGINAL_SUBSET_MODEL_COMPARE_DIR = os.path.join(PYR_COMPLEX_REMOVED_MODEL_COMPARE_DIR, "original")
res_cmp_original_subset = psb.compare_suite2p_and_cascade_bias_metrics(
    loaded_cells=original_subset_cells,
    summary_out_dir=PYR_ORIGINAL_SUBSET_MODEL_COMPARE_DIR,
    per_cell_subdir="model_compare_original_subset",
    include_suite2p=True,
    include_cascade=False,
    cascade_model_name="GC8_EXC_30Hz_smoothing50ms_high_noise",
    cascade_model_folder=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma\Pretrained_models",
    trained_loo_report_csv=TRAINED_LOO_REPORT_CSV,
    trained_loo_variant="f01_p8",
    trained_loo_label="cascade_trained_f01_p8",
    report_scaled_and_unscaled=True,
    use_lag_correction=True,
    lag_correction_mode=PYR_COMPLEX_REMOVED_MODEL_COMPARE_LAG_MODE,
    scale_pred_to_true_suite2p=True,
    scale_pred_to_true_cascade=False,
    save_svg=True,
)

print("original subset model-compare CSV:", res_cmp_original_subset.attrs.get("summary_csv"))
print("original subset model-compare HTML:", res_cmp_original_subset.attrs.get("summary_html"))
print("original subset corr vs FR stats HTML:", res_cmp_original_subset.attrs.get("corr_vs_fr_stats_html"))
print("original subset calcium lag-only corr vs FR stats HTML:", res_cmp_original_subset.attrs.get("corr_vs_fr_stats_calcium_lag_only_html"))
print("original subset calcium lag-only partial R2 HTML:", res_cmp_original_subset.attrs.get("fr_driver_partial_r2_calcium_lag_only_html"))

display(res_cmp_complex_removed)
display(res_cmp_original_subset)

# Overlay feature subplots: full original subset (red) vs complex-window removed (black).
def _load_model_compare_for_overlay(csv_path, label):
    df = pd.read_csv(csv_path)
    if 'ok' in df.columns:
        df = df[df['ok'] == True].copy()
    if 'calibration_mode' in df.columns:
        df = df[df['calibration_mode'].astype(str).str.lower().isin(['unscaled', '', 'nan'])].copy()
    df['overlay_group'] = label
    return df


def _first_existing_column(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def _add_overlay_scatter_and_fit(fig, df, x_col, y_col, label, color):
    x = pd.to_numeric(df[x_col], errors='coerce').to_numpy(dtype=float)
    y = pd.to_numeric(df[y_col], errors='coerce').to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    fig.add_trace(go.Scatter(
        x=x[ok], y=y[ok], mode='markers', name=label,
        marker=dict(color=color, size=7, opacity=0.78, line=dict(color='black', width=0.35 if color != 'black' else 0.0)),
        text=df.loc[ok, 'cell_path'].astype(str) if 'cell_path' in df.columns else None,
        hovertemplate=f'{label}<br>%{{text}}<br>%{{x:.3g}}, r=%{{y:.3f}}<extra></extra>',
    ))
    if int(ok.sum()) >= 3 and np.nanstd(x[ok]) > 0 and np.nanstd(y[ok]) > 0:
        fit = spstats.linregress(x[ok], y[ok])
        xs = np.linspace(float(np.nanmin(x[ok])), float(np.nanmax(x[ok])), 100)
        fig.add_trace(go.Scatter(
            x=xs, y=fit.intercept + fit.slope * xs, mode='lines', name=f'{label} fit',
            line=dict(color=color, width=1.6), hovertemplate=f'{label} fit<br>r={fit.rvalue:.2f}<br>p={fit.pvalue:.3g}<extra></extra>',
        ))
        return fit.rvalue, fit.pvalue, int(ok.sum())
    return np.nan, np.nan, int(ok.sum())


def _load_sst_fit_rows_for_overlay(csv_path):
    if not csv_path or not os.path.isfile(str(csv_path)):
        print(f'[WARN] SST metrics CSV not found, skipping SST dashed line: {csv_path}')
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if 'cell_type' in df.columns:
        df = df[df['cell_type'].astype(str).str.upper() == 'SST'].copy()
    return df.replace([np.inf, -np.inf], np.nan)


def _add_sst_scatter_and_fit(fig, sst_df, pyr_x_col, x_label, blue='#1f77b4'):
    sst_feature_map = {
        'mean_true_fr_hz': 'mean_fr',
        'std_true_fr_hz': 'std_fr',
        'cv_true_fr': 'cv_fr',
        'mean_isi_s': 'mean_isi_s',
        'isi_cv': 'cv_isi',
    }
    sst_x_col = sst_feature_map.get(pyr_x_col)
    if sst_x_col is None or sst_x_col not in sst_df.columns or 'correlation' not in sst_df.columns:
        return np.nan, np.nan, 0
    x = pd.to_numeric(sst_df[sst_x_col], errors='coerce').to_numpy(dtype=float)
    y = pd.to_numeric(sst_df['correlation'], errors='coerce').to_numpy(dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3 or np.nanstd(x[ok]) <= 0 or np.nanstd(y[ok]) <= 0:
        return np.nan, np.nan, int(ok.sum())
    fig.add_trace(go.Scatter(
        x=x[ok], y=y[ok], mode='markers', name='SST original',
        marker=dict(color=blue, size=7, opacity=0.78, line=dict(color='black', width=0.35)),
        text=sst_df.loc[ok, 'cell_path'].astype(str) if 'cell_path' in sst_df.columns else None,
        hovertemplate='SST original<br>%{text}<br>%{x:.3g}, r=%{y:.3f}<extra></extra>',
    ))
    fit = spstats.linregress(x[ok], y[ok])
    xs = np.linspace(float(np.nanmin(x[ok])), float(np.nanmax(x[ok])), 100)
    fig.add_trace(go.Scatter(
        x=xs,
        y=fit.intercept + fit.slope * xs,
        mode='lines',
        name='SST original fit',
        line=dict(color=blue, width=1.7, dash='dash'),
        hovertemplate=f'SST fit<br>{x_label}<br>r={fit.rvalue:.2f}<br>p={fit.pvalue:.3g}<extra></extra>',
    ))
    return fit.rvalue, fit.pvalue, int(ok.sum())


def save_original_vs_complex_removed_feature_overlay_subplots(original_csv, removed_csv, out_dir, sst_metrics_csv=r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST_Pyr_compare\all_recordings\all_cell_metrics.csv'):
    out_dir = os.path.abspath(str(out_dir))
    html_dir = os.path.join(out_dir, 'html')
    svg_dir = os.path.join(out_dir, 'svg')
    os.makedirs(html_dir, exist_ok=True)
    os.makedirs(svg_dir, exist_ok=True)

    orig_df = _load_model_compare_for_overlay(original_csv, 'Full original')
    rem_df = _load_model_compare_for_overlay(removed_csv, 'Complex removed')
    sst_df = _load_sst_fit_rows_for_overlay(sst_metrics_csv)
    y_col = _first_existing_column(rem_df, ['pearson_corr_calcium_vs_true_fr', 'calcium_lag_corrected', 'pearson_r'])
    if y_col is None:
        raise KeyError('Could not find calcium-FR correlation column in removed CSV')

    candidate_features = [
        ('mean_true_fr_hz', 'Mean FR (Hz)'),
        ('std_true_fr_hz', 'FR STD (Hz)'),
        ('cv_true_fr', 'FR CV'),
        ('mean_isi_s', 'Mean ISI (s)'),
        ('isi_cv', 'ISI CV'),
        ('calcium_noise_v_percent_hz_neg_half', 'Calcium noise v (% dF/F Hz^-1/2)'),
        ('simple_single_event_rate_hz', 'Single-spike event rate (Hz)'),
        ('simple_burst_event_rate_hz', 'Simple-burst event rate (Hz)'),
        ('complex_event_rate_hz', 'Complex/multispike event rate (Hz)'),
        ('n_complex_events_total', 'Complex events (n)'),
    ]
    features = [(c, lab) for c, lab in candidate_features if c in orig_df.columns and c in rem_df.columns]

    summary = []
    for idx, (x_col, x_label) in enumerate(features, start=1):
        fig = go.Figure()
        r_rem, p_rem, n_rem = _add_overlay_scatter_and_fit(fig, rem_df, x_col, y_col, 'Complex removed', 'black')
        r_orig, p_orig, n_orig = _add_overlay_scatter_and_fit(fig, orig_df, x_col, y_col, 'Full original', 'red')
        r_sst, p_sst, n_sst = _add_sst_scatter_and_fit(fig, sst_df, x_col, x_label, blue='#1f77b4')
        fig.add_annotation(
            x=0.98, y=0.04, xref='paper', yref='paper', showarrow=False,
            xanchor='right', yanchor='bottom', font=dict(size=11, color='black'),
            text=(f'complex removed: r={r_rem:.2f}, p={p_rem:.3g}, n={n_rem}<br>'
                  f'full original: r={r_orig:.2f}, p={p_orig:.3g}, n={n_orig}<br>'
                  f'SST original: r={r_sst:.2f}, p={p_sst:.3g}, n={n_sst}'),
        )
        fig.update_layout(
            template='simple_white', width=700, height=560,
            title='', font=dict(family='Arial', size=14),
            margin=dict(l=80, r=35, t=35, b=75),
            legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0)'),
        )
        fig.update_xaxes(title_text=x_label, showline=True, linecolor='black', linewidth=1, mirror=False, showgrid=False)
        fig.update_yaxes(title_text='Calcium-FR Pearson r', showline=True, linecolor='black', linewidth=1, mirror=False, showgrid=False)
        stem = f'subplot{idx:02d}_{x_col}'
        html_path = os.path.join(html_dir, stem + '.html')
        svg_path = os.path.join(svg_dir, stem + '.svg')
        fig.write_html(html_path, config={'displayModeBar': False})
        try:
            fig.write_image(svg_path)
        except Exception as exc:
            print(f'[WARN] overlay subplot SVG failed ({x_col}):', exc)
        summary.append(dict(feature=x_col, label=x_label, complex_removed_r=r_rem, complex_removed_p=p_rem, complex_removed_n=n_rem, original_r=r_orig, original_p=p_orig, original_n=n_orig, sst_r=r_sst, sst_p=p_sst, sst_n=n_sst, html=html_path, svg=svg_path))

    summary_df = pd.DataFrame(summary)
    summary_csv = os.path.join(out_dir, 'original_vs_complex_removed_feature_overlay_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print('saved original-vs-complex overlay feature subplots:', html_dir)
    print('saved original-vs-complex overlay feature subplot SVGs:', svg_dir)
    print('saved original-vs-complex overlay summary:', summary_csv)
    return summary_df


overlay_feature_summary = save_original_vs_complex_removed_feature_overlay_subplots(
    original_csv=res_cmp_original_subset.attrs.get('summary_csv'),
    removed_csv=res_cmp_complex_removed.attrs.get('summary_csv'),
    out_dir=os.path.join(PYR_COMPLEX_REMOVED_MODEL_COMPARE_DIR, 'original_vs_complex_removed_feature_overlay_subplots'),
)
display(overlay_feature_summary)


# %% ---- Pyr_suite2p_2 cell 23 ----
# NOTEBOOK CELL - Paired original vs complex-removed summary plots
# Uses saved CSVs from Cell 27. No trace recomputation.

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats as spstats

BASE_DIR = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC_complex_windows_removed')
REMOVED_MODEL_CSV = BASE_DIR / 'v9' / 'model_compare' / 'bias_metrics_model_compare.csv'
ORIGINAL_MODEL_CSV = BASE_DIR / 'original' / 'v9' / 'model_compare' / 'bias_metrics_model_compare.csv'
AUDIT_CSV = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\suite2p_vs_realfr\countineous_aproch\complex_windows_removed\complex_window_removed_cells_audit.csv')
SST_ALL_CELL_METRICS_CSV = Path(r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST_Pyr_compare\all_recordings\all_cell_metrics.csv')
SST_TARGET_SIGMA_FR = 0.5
SST_TARGET_SIGMA_CAL = 0.5
OUT_DIR = BASE_DIR / 'paired_original_vs_complex_removed'
OUT_DIR.mkdir(parents=True, exist_ok=True)



def _load_sst_median_lag_rows(csv_path, sigma_fr=SST_TARGET_SIGMA_FR, sigma_cal=SST_TARGET_SIGMA_CAL):
    if not Path(csv_path).is_file():
        print(f'[WARN] missing SST metrics CSV: {csv_path}')
        return pd.DataFrame(columns=['cell_path', 'state', 'corr_sst_median_lag'])
    df = pd.read_csv(csv_path)
    df = df[df.get('cell_type', '').astype(str).str.upper() == 'SST'].copy()
    if {'sigma_fr', 'sigma_cal'}.issubset(df.columns):
        target = np.isclose(pd.to_numeric(df['sigma_fr'], errors='coerce'), float(sigma_fr)) & np.isclose(pd.to_numeric(df['sigma_cal'], errors='coerce'), float(sigma_cal))
        if target.any():
            df = df[target].copy()
        else:
            available = df[['sigma_fr', 'sigma_cal']].drop_duplicates().to_dict('records')
            print(f'[WARN] no SST rows with sigma_fr={sigma_fr}, sigma_cal={sigma_cal}; using all SST rows. available={available[:8]}')
    out = df.rename(columns={'folder': 'cell_path', 'correlation': 'corr_sst_median_lag'}).copy()
    out['state'] = 'main'
    keep = ['cell_path', 'state', 'corr_sst_median_lag', 'mean_fr', 'std_fr', 'cv_fr', 'median_lag_s', 'sigma_fr', 'sigma_cal']
    return out[[c for c in keep if c in out.columns]].drop_duplicates(['cell_path', 'state'])

def _load_calcium_rows(csv_path):
    df = pd.read_csv(csv_path)
    if 'ok' in df.columns:
        df = df[df['ok'] == True].copy()
    if 'calibration_mode' in df.columns:
        df = df[df['calibration_mode'].astype(str).str.lower().isin(['unscaled', '', 'nan'])].copy()
    keep = [
        'cell_path', 'state',
        'pearson_corr_calcium_vs_true_fr',
        'mean_true_fr_hz', 'n_complex_events_total',
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    df = df.sort_values(['cell_path', 'state']).drop_duplicates(['cell_path', 'state'])
    return df

orig = _load_calcium_rows(ORIGINAL_MODEL_CSV).rename(columns={
    'pearson_corr_calcium_vs_true_fr': 'corr_original',
    'mean_true_fr_hz': 'mean_fr_original',
    'n_complex_events_total': 'n_complex_events_original',
})
rem = _load_calcium_rows(REMOVED_MODEL_CSV).rename(columns={
    'pearson_corr_calcium_vs_true_fr': 'corr_complex_removed',
    'mean_true_fr_hz': 'mean_fr_complex_removed',
    'n_complex_events_total': 'n_complex_events_after_removal',
})
paired = orig.merge(rem, on=['cell_path', 'state'], how='inner')
if AUDIT_CSV.is_file():
    audit = pd.read_csv(AUDIT_CSV)
    audit = audit[audit.get('used', False) == True].copy()
    paired = paired.merge(
        audit[['cell_path', 'state', 'n_complex_windows', 'removed_time_s', 'left_trace_length_s']].drop_duplicates(['cell_path', 'state']),
        on=['cell_path', 'state'], how='left'
    )
else:
    paired['n_complex_windows'] = np.nan
paired['delta_cal_fr_corr'] = paired['corr_complex_removed'] - paired['corr_original']
paired['delta_fr_hz'] = paired['mean_fr_complex_removed'] - paired['mean_fr_original']
paired['cell_name'] = paired['cell_path'].astype(str).map(lambda p: Path(p).name)
sst = _load_sst_median_lag_rows(SST_ALL_CELL_METRICS_CSV)
sst_csv = OUT_DIR / 'sst_median_lag_corrected_corr_for_violin.csv'
sst.to_csv(sst_csv, index=False)
paired_csv = OUT_DIR / 'paired_original_vs_complex_removed_metrics.csv'
paired.to_csv(paired_csv, index=False)

# 1) Violin/scatter: paired Pyr original/complex-removed and SST median-lag corrected correlation.
fig = go.Figure()
for _, row in paired.iterrows():
    fig.add_trace(go.Scatter(
        x=['Original', 'Complex removed'],
        y=[row['corr_original'], row['corr_complex_removed']],
        mode='lines',
        line=dict(color='rgba(80,80,80,0.35)', width=1),
        showlegend=False,
        hoverinfo='skip',
    ))
plot_groups = [
    ('Original', paired['corr_original'], paired['cell_path'].astype(str), '#555555'),
    ('Complex removed', paired['corr_complex_removed'], paired['cell_path'].astype(str), '#d62728'),
    ('SST median lag', sst['corr_sst_median_lag'] if 'corr_sst_median_lag' in sst.columns else pd.Series(dtype=float), sst['cell_path'].astype(str) if 'cell_path' in sst.columns else pd.Series(dtype=str), '#1f77b4'),
]
for label, vals_raw, hover_text, color in plot_groups:
    vals = pd.to_numeric(vals_raw, errors='coerce')
    fig.add_trace(go.Violin(
        x=[label] * len(vals),
        y=vals,
        name=label,
        points=False,
        box_visible=True,
        meanline_visible=True,
        line=dict(color=color, width=1.2),
        fillcolor=color,
        opacity=0.22,
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[label] * len(vals),
        y=vals,
        mode='markers',
        marker=dict(color=color, size=7, opacity=0.78, line=dict(color='black', width=0.4)),
        text=hover_text,
        hovertemplate='%{text}<br>%{x}: r=%{y:.3f}<extra></extra>',
        showlegend=False,
    ))
    finite_vals = vals.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if finite_vals.size:
        mean_y = float(np.nanmean(finite_vals))
        fig.add_trace(go.Scatter(
            x=[label], y=[mean_y], mode='markers',
            marker=dict(symbol='line-ew', size=42, color=color, line=dict(color='black', width=2.0)),
            hovertemplate=f'{label}<br>mean r=%{{y:.3f}}<extra></extra>',
            showlegend=False,
        ))
valid = paired[['corr_original', 'corr_complex_removed']].replace([np.inf, -np.inf], np.nan).dropna()
ann = []
if len(valid) >= 2:
    stat = spstats.ttest_rel(valid['corr_complex_removed'], valid['corr_original'])
    ann.append(f'Orig vs removed paired t p={stat.pvalue:.3g}, n={len(valid)}')
sst_vals = pd.to_numeric(sst.get('corr_sst_median_lag', pd.Series(dtype=float)), errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
orig_vals = pd.to_numeric(paired['corr_original'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
rem_vals = pd.to_numeric(paired['corr_complex_removed'], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
if len(sst_vals) >= 2 and len(orig_vals) >= 2:
    stat = spstats.ttest_ind(sst_vals, orig_vals, equal_var=False, nan_policy='omit')
    ann.append(f'SST vs orig Welch p={stat.pvalue:.3g}')
if len(sst_vals) >= 2 and len(rem_vals) >= 2:
    stat = spstats.ttest_ind(sst_vals, rem_vals, equal_var=False, nan_policy='omit')
    ann.append(f'SST vs removed Welch p={stat.pvalue:.3g}')
if ann:
    fig.add_annotation(x=0.5, y=0.98, xref='paper', yref='paper', text='<br>'.join(ann), showarrow=False)
fig.update_layout(template='simple_white', width=650, height=540, title='Calcium-FR correlation: Pyr original/complex removed and SST median-lag corrected', font=dict(family='Arial', size=14), margin=dict(l=70, r=25, t=95, b=60))
fig.update_yaxes(title_text='Calcium-FR Pearson r')
violin_html = OUT_DIR / 'paired_original_vs_complex_removed_calcium_fr_corr.html'
violin_svg = OUT_DIR / 'paired_original_vs_complex_removed_calcium_fr_corr.svg'
fig.write_html(violin_html)
try:
    fig.write_image(violin_svg)
except Exception as exc:
    print('[WARN] SVG failed:', exc)

# 2) Delta FR as a function of number of complex spikes/windows removed.
x = pd.to_numeric(paired['n_complex_windows'], errors='coerce').to_numpy(dtype=float)
y = pd.to_numeric(paired['delta_fr_hz'], errors='coerce').to_numpy(dtype=float)
ok = np.isfinite(x) & np.isfinite(y)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=x[ok], y=y[ok], mode='markers',
    marker=dict(color='#d62728', size=8, opacity=0.78, line=dict(color='black', width=0.5)),
    text=paired.loc[ok, 'cell_path'].astype(str),
    hovertemplate='%{text}<br>n complex windows=%{x}<br>delta FR=%{y:.3g} Hz<extra></extra>',
    showlegend=False,
))
if int(ok.sum()) >= 3 and np.nanstd(x[ok]) > 0 and np.nanstd(y[ok]) > 0:
    fit = spstats.linregress(x[ok], y[ok])
    xs = np.linspace(float(np.nanmin(x[ok])), float(np.nanmax(x[ok])), 100)
    fig2.add_trace(go.Scatter(x=xs, y=fit.intercept + fit.slope * xs, mode='lines', line=dict(color='black', width=1.5), showlegend=False))
    fig2.add_annotation(x=0.98, y=0.04, xref='paper', yref='paper', text=f'r={fit.rvalue:.2f}<br>p={fit.pvalue:.3g}<br>n={int(ok.sum())}', showarrow=False, xanchor='right', yanchor='bottom')
fig2.add_hline(y=0, line=dict(color='gray', dash='dash', width=1))
fig2.update_layout(template='simple_white', width=600, height=520, title='Delta FR after complex-window removal vs number of complex windows', font=dict(family='Arial', size=14), margin=dict(l=75, r=25, t=80, b=65))
fig2.update_xaxes(title_text='Number of complex windows removed')
fig2.update_yaxes(title_text='Delta mean FR (removed - original, Hz)')
scatter_html = OUT_DIR / 'delta_fr_vs_n_complex_windows.html'
scatter_svg = OUT_DIR / 'delta_fr_vs_n_complex_windows.svg'
fig2.write_html(scatter_html)
try:
    fig2.write_image(scatter_svg)
except Exception as exc:
    print('[WARN] SVG failed:', exc)

print('saved paired metrics:', paired_csv)
print('saved SST violin source:', sst_csv)
print('saved paired/SST violin:', violin_html)
print('saved delta-FR scatter:', scatter_html)
display(paired)

# %% ---- Pyr_suite2p_2 cell 24 ----
import importlib
import pyr_removed_slope_interactions as slope_tests
importlib.reload(slope_tests)

slope_interaction_results = slope_tests.run_slope_comparisons()
display(slope_interaction_results[[
    'comparison', 'feature', 'n_reference', 'n_other', 'n_mice',
    'reference_slope_fisher_z', 'other_slope_fisher_z',
    'slope_difference_other_minus_reference',
    'interaction_CI95_low', 'interaction_CI95_high',
    'interaction_p_raw', 'interaction_p_holm',
]])

feature_correlation_difference_results = slope_tests.run_correlation_difference_comparisons()
display(feature_correlation_difference_results[[
    'comparison', 'feature', 'group_a', 'group_b',
    'r_group_a', 'r_group_b', 'r_difference',
    'bootstrap_CI95_low', 'bootstrap_CI95_high',
    'bootstrap_p_raw', 'bootstrap_p_holm',
]])
