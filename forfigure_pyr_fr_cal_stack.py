from pathlib import Path
import glob
import os
import pickle
import re

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd


PYR_CAL3_PKL_HIERARCHY_TEXT = (
    "PKL priority matches run_pyr_event_cal3/_find_plus_plateau_pkls: "
    "1) spike_detection_refined_new*_rm_complex_eventpostpeak.pkl or "
    "event_spike_overlay__plus_plateau*_rm_complex_eventpostpeak.pkl, "
    "2) spike_detection_refined_new*_rm_complex_highplateau.pkl, "
    "3) spike_detection_refined_new*_rm_complex_after_peak.pkl, "
    "4) spike_detection_refined_new_plus_plateau*.pkl. "
    "Within each suffix, lower priority wins; a non-suffixed main PKL is preferred for full-trace plotting."
)
PYR_V9_PKL_HIERARCHY_TEXT = (
    "V9 PKL priority: 1) v9/spike_detection_refined_new_before_complex_event_postpeak_cleanup.pkl, "
    "2) v9/spike_detection_refined_new.pkl."
)


def _read_trace_csv_1d(csv_path):
    arr = pd.read_csv(csv_path).to_numpy(dtype=float).ravel()
    arr = np.asarray(arr, dtype=float)
    return arr[np.isfinite(arr)]


def _find_existing_file(base_path, candidates):
    base_path = Path(base_path)
    for name in candidates:
        path = base_path / name
        if path.is_file():
            return path
    return None


def _cm_to_in(cm):
    return float(cm) / 2.54


def _norm_folder_key(path_like):
    value = str(path_like).strip().strip('"').strip("'")
    value = value.rstrip("\\/").strip()
    return os.path.normcase(os.path.normpath(value))


def _find_col_case_insensitive(columns, candidates):
    cols = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in cols:
            return cols[key]
    return None


def build_cal_sr_lookup_from_pyr_csv(pyr_csv):
    path = Path(pyr_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Pyramidal CSV not found: {path}")
    df = pd.read_csv(path)
    link_col = _find_col_case_insensitive(df.columns, ["Link", "cell_folder", "path"])
    cal_col = _find_col_case_insensitive(df.columns, ["CALsr", "CalSr", "cal_sr", "cal_sr_hz"])
    if link_col is None or cal_col is None:
        raise ValueError(f"CSV must include Link and CALsr-like columns; got {list(df.columns)}")
    lookup = {}
    for _, row in df.iterrows():
        link = row.get(link_col, None)
        if not isinstance(link, str) or len(link.strip()) == 0:
            continue
        try:
            cal_sr = float(row.get(cal_col, np.nan))
        except Exception:
            continue
        if np.isfinite(cal_sr) and cal_sr > 0:
            lookup[_norm_folder_key(link)] = float(cal_sr)
    return lookup


def resolve_cal_sr_for_cell(cell_folder, cal_sr_lookup, default_cal_sr=30.0, strict=False):
    key = _norm_folder_key(cell_folder)
    if key in cal_sr_lookup:
        return float(cal_sr_lookup[key]), True
    if strict:
        raise KeyError(f"No CALsr found in table for cell folder: {cell_folder}")
    return float(default_cal_sr), False


def gaussian_smooth_1d(x, sigma_samples):
    x = np.asarray(x, dtype=float).ravel()
    sigma_samples = float(sigma_samples)
    if x.size == 0 or (not np.isfinite(sigma_samples)) or sigma_samples <= 0:
        return x.copy()
    radius = max(1, int(np.ceil(3.0 * sigma_samples)))
    k = np.arange(-radius, radius + 1, dtype=float)
    w = np.exp(-0.5 * (k / sigma_samples) ** 2)
    w /= np.sum(w)
    return np.convolve(x, w, mode="same")


def _pyr_cal3_pkl_priority(path):
    name = Path(path).name
    patterns = [
        (0, r"^spike_detection_refined_new(?P<suf>[mr]\d+)?_rm_complex_eventpostpeak\.pkl$"),
        (0, r"^event_spike_overlay__plus_plateau(?P<suf>[mr]\d+)?_rm_complex_eventpostpeak\.pkl$"),
        (1, r"^spike_detection_refined_new(?P<suf>[mr]\d+)?_rm_complex_highplateau\.pkl$"),
        (2, r"^spike_detection_refined_new(?P<suf>[mr]\d+)?_rm_complex_after_peak\.pkl$"),
        (3, r"^spike_detection_refined_new_plus_plateau(?P<suf>[mr]\d+)?\.pkl$"),
    ]
    for priority, pat in patterns:
        match = re.search(pat, name, flags=re.IGNORECASE)
        if match:
            suffix = match.group("suf")
            return int(priority), ("main" if not suffix else str(suffix).lower())
    return 99, "main"


def find_pyr_cal3_spike_pkl(cell_folder, spike_source="legacy"):
    cell_folder = Path(cell_folder)
    spike_source = str(spike_source).strip().lower()
    if spike_source not in {"legacy", "v9"}:
        raise ValueError("spike_source must be 'legacy' or 'v9'")
    if spike_source == "v9":
        for name in (
            "spike_detection_refined_new_before_complex_event_postpeak_cleanup.pkl",
            "spike_detection_refined_new.pkl",
        ):
            path = cell_folder / "v9" / name
            if path.is_file():
                return path, "main", 0, False
        raise FileNotFoundError(f"No V9 pyramidal spike PKL found in {cell_folder / 'v9'}")

    candidates = []
    candidates.extend(glob.glob(str(cell_folder / "spike_detection_refined_new*.pkl")))
    candidates.extend(glob.glob(str(cell_folder / "event_spike_overlay__plus_plateau*_rm_complex_eventpostpeak.pkl")))
    best_by_suffix = {}
    for path in sorted(set(candidates), key=lambda p: Path(p).name.lower()):
        priority, suffix = _pyr_cal3_pkl_priority(path)
        if priority >= 99:
            continue
        old = best_by_suffix.get(suffix)
        if old is None or priority < old[0]:
            best_by_suffix[suffix] = (priority, path)
    if not best_by_suffix:
        raise FileNotFoundError(f"No CAL3-compatible pyramidal spike PKL found in {cell_folder}")
    if "main" in best_by_suffix:
        priority, path = best_by_suffix["main"]
        return Path(path), "main", priority, False
    suffix, (priority, path) = sorted(best_by_suffix.items(), key=lambda kv: (kv[1][0], kv[0]))[0]
    return Path(path), suffix, priority, True


def _numeric_indices(values):
    if values is None:
        return np.array([], dtype=int)
    if isinstance(values, dict):
        for key in (
            "vm_all_spikes",
            "spike_indices",
            "final_spike_idx",
            "final_spikes",
            "spike_idx",
            "spikes",
            "all_spikes",
            "vm_simple_spike",
            "vm_complex_spike",
            "vm_plateau_spike",
        ):
            if key in values:
                out = _numeric_indices(values[key])
                if out.size:
                    return out
        arrays = []
        for value in values.values():
            out = _numeric_indices(value)
            if out.size:
                arrays.append(out)
        return np.unique(np.concatenate(arrays)).astype(int) if arrays else np.array([], dtype=int)
    if isinstance(values, (list, tuple)):
        arrays = []
        for value in values:
            out = _numeric_indices(value)
            if out.size:
                arrays.append(out)
        return np.unique(np.concatenate(arrays)).astype(int) if arrays else np.array([], dtype=int)
    arr = np.asarray(values).ravel()
    if arr.dtype == object:
        arrays = []
        for value in arr:
            out = _numeric_indices(value)
            if out.size:
                arrays.append(out)
        return np.unique(np.concatenate(arrays)).astype(int) if arrays else np.array([], dtype=int)
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    return np.unique(np.rint(arr).astype(int))


def load_pyr_spike_idx_from_cal3_pkl(cell_folder, n_vol=None, spike_source="legacy"):
    pkl_path, suffix, priority, fallback_suffix = find_pyr_cal3_spike_pkl(
        cell_folder, spike_source=spike_source
    )
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    spike_idx = _numeric_indices(payload)
    spike_idx = spike_idx[spike_idx >= 0]
    if n_vol is not None:
        spike_idx = spike_idx[spike_idx < int(n_vol)]
    if spike_idx.size == 0:
        raise RuntimeError(f"No spike indices found in {pkl_path}")
    return spike_idx.astype(int), pkl_path, suffix, priority, fallback_suffix


def spike_idx_to_fr_on_cal(spike_idx_vol, n_cal, vol_sr_hz=500.0, cal_sr_hz=30.0):
    fr = np.zeros(int(n_cal), dtype=float)
    spike_idx_vol = np.asarray(spike_idx_vol, dtype=int).ravel()
    if spike_idx_vol.size == 0 or n_cal <= 0:
        return fr
    cal_idx = np.rint(spike_idx_vol.astype(float) / float(vol_sr_hz) * float(cal_sr_hz)).astype(int)
    cal_idx = cal_idx[(cal_idx >= 0) & (cal_idx < int(n_cal))]
    if cal_idx.size:
        counts = np.bincount(cal_idx, minlength=int(n_cal)).astype(float)
        fr[: counts.size] = counts[: int(n_cal)] * float(cal_sr_hz)
    return fr


def _window_arrays(t, fr, cal, start_s=0.0, duration_s=None):
    t = np.asarray(t, dtype=float).ravel()
    fr = np.asarray(fr, dtype=float).ravel()
    cal = np.asarray(cal, dtype=float).ravel()
    n = min(t.size, fr.size, cal.size)
    t, fr, cal = t[:n], fr[:n], cal[:n]
    t0 = float(start_s)
    t1 = float(np.nanmax(t)) if duration_s is None else t0 + float(duration_s)
    mask = (t >= t0) & (t <= t1)
    if not np.any(mask):
        raise ValueError(f"No data in requested time window [{t0}, {t1}] s")
    return t[mask] - t0, fr[mask], cal[mask], float(t1 - t0)


def _add_vertical_scale_bar(ax, value, label, color, side="left", y_frac=0.12, label_fontsize=6):
    value = float(value)
    if (not np.isfinite(value)) or value <= 0:
        return
    y0_lim, y1_lim = ax.get_ylim()
    yr = float(y1_lim - y0_lim)
    if (not np.isfinite(yr)) or yr <= 0:
        return
    y0 = y0_lim + float(y_frac) * yr
    y1 = min(y0 + value, y1_lim - 0.04 * yr)
    y0 = max(y1 - value, y0_lim + 0.04 * yr)
    x = -0.012 if side == "left" else 1.012
    ha = "right" if side == "left" else "left"
    text_x = x - 0.006 if side == "left" else x + 0.006
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot([x, x], [y0, y1], transform=trans, color=color, lw=1.4, clip_on=False)
    if label:
        ax.text(
            text_x,
            (y0 + y1) / 2.0,
            label,
            transform=trans,
            ha=ha,
            va="center",
            rotation=0,
            fontsize=label_fontsize,
            color=color,
            linespacing=0.9,
            clip_on=False,
        )


def _format_cell_row_label(folder, row_idx):
    parts = [x for x in Path(folder).parts if x]
    tail = "/".join(parts[-4:]) if len(parts) >= 4 else ("/".join(parts) if parts else str(folder))
    return f"{int(row_idx):02d} | {tail}"


def _safe_pearson_r(x, y):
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


def _event_dot_times_from_cal3_payload(payload, vol_sr=500.0):
    """Return one dot per simple/complex event using the CAL3 no-plateau event logic."""
    try:
        import pyr_event_cal3_pipeline as pe3

        events = pe3.build_events_no_plateau(payload)
        simple_t = []
        complex_t = []
        for ev in events:
            first_spike = getattr(ev, "first_spike", None)
            if first_spike is None:
                continue
            event_type = str(getattr(ev, "event_type", "")).strip().lower()
            t = float(first_spike) / float(vol_sr)
            if event_type == "complex":
                complex_t.append(t)
            else:
                simple_t.append(t)
        return np.asarray(simple_t, dtype=float), np.asarray(complex_t, dtype=float)
    except Exception:
        simple = _numeric_indices(payload.get("vm_simple_spikes", [])) if isinstance(payload, dict) else np.array([], dtype=int)
        complex_spikes = _numeric_indices(payload.get("vm_complex_spikes", [])) if isinstance(payload, dict) else np.array([], dtype=int)
        return simple.astype(float) / float(vol_sr), complex_spikes.astype(float) / float(vol_sr)


def _load_lag_summary_lookup(lag_summary_csv):
    if lag_summary_csv is None:
        return {}
    path = Path(lag_summary_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Lag summary CSV not found: {path}")
    df = pd.read_csv(path)
    if "cell_path" not in df.columns:
        raise ValueError(f"Lag summary CSV must contain cell_path column: {path}")
    lookup = {}
    for _, row in df.iterrows():
        cell_path = row.get("cell_path", "")
        if not isinstance(cell_path, str) or not cell_path.strip():
            continue
        lookup[_norm_folder_key(cell_path)] = row.to_dict()
    return lookup


def _lag_correct_calcium_after_fr(cal, lag_s, cal_sr):
    cal = np.asarray(cal, dtype=float).ravel()
    lag_frames = int(round(float(lag_s) * float(cal_sr)))
    if lag_frames == 0:
        return cal.copy(), 0
    out = np.full(cal.shape, np.nan, dtype=float)
    if lag_frames > 0:
        out[:-lag_frames] = cal[lag_frames:]
    else:
        shift = abs(lag_frames)
        out[shift:] = cal[:-shift]
    return out, lag_frames


def _save_path_table(out_svg, records):
    out_svg = Path(out_svg)
    rows = []
    for row_idx, rec in enumerate(records, start=1):
        rows.append(
            {
                "row_idx": int(row_idx),
                "figure_kind": "pyr_fr_cal_stack_cal3_pkl",
                "cell_folder": rec["folder"],
                "row_label": rec.get("row_label", ""),
                "cal_sr": rec["cal_sr"],
                "cal_sr_matched": rec["cal_sr_matched"],
                "pkl": str(rec["pkl"]),
                "pkl_suffix": rec["pkl_suffix"],
                "pkl_priority": rec["pkl_priority"],
                "pkl_fallback_suffix_used": rec["pkl_fallback_suffix_used"],
                "fr_smooth_sigma_s": rec["fr_smooth_sigma_s"],
                "cal_smooth_sigma_s": rec["cal_smooth_sigma_s"],
                "cal_source": rec["cal_source"],
                "window_s": rec["window_s"],
                "pearson_r_fr_cal": rec.get("pearson_r_fr_cal", np.nan),
                "lag_correct_calcium": rec.get("lag_correct_calcium", False),
                "chosen_calcium_lag_s": rec.get("chosen_calcium_lag_s", np.nan),
                "lag_frames": rec.get("lag_frames", 0),
                "pearson_source": rec.get("pearson_source", ""),
                "n_simple_events_plotted": rec.get("n_simple_events_plotted", 0),
                "n_complex_events_plotted": rec.get("n_complex_events_plotted", 0),
            }
        )
    out_csv = out_svg.with_name(out_svg.stem + "_cell_paths.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def plot_multi_cell_fr_cal_svg_pyr(
    cell_folders,
    out_svg,
    pyr_csv=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv",
    default_cal_sr=30.0,
    strict_cal_sr_lookup=False,
    vol_sr=500.0,
    fr_smooth_sigma_s=0.10,
    cal_smooth_sigma_s=0.00,
    start_s=0.0,
    duration_s=None,
    fig_width_cm=21.0,
    row_height_cm=1.4,
    scale_bar_s=2.0,
    fr_color="#d62728",
    cal_color="#4b0082",
    show_y_scale_bars=True,
    show_fr_y_axis=True,
    fr_y_axis_pad_hz=5.0,
    fr_y_axis_n_ticks=3,
    fr_y_axis_tick_fontsize=5,
    fr_y_axis_label_fontsize=6,
    fr_y_scale_bar_value=20.0,
    cal_y_scale_bar_value=0.20,
    fr_y_scale_bar_label="20 Hz",
    cal_y_scale_bar_label="20%\ndf/f",
    y_scale_bar_label_fontsize=5,
    show_cell_labels=False,
    cell_label_fontsize=6,
    cell_label_x=-0.035,
    show_pearson_text=True,
    pearson_text_fontsize=6,
    pearson_text_color="black",
    show_event_dots=True,
    simple_event_dot_color="black",
    complex_event_dot_color="#d62728",
    event_dot_size=5,
    event_dot_y_axes=1.20,
    lag_correct_calcium=False,
    lag_summary_csv=r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\model_compare\allC\model_compare\pyramidal_cells_calcium_fr_correlation_lag_summary_simple_FIXED.csv",
    use_saved_pearson_tag=True,
    spike_source="legacy",
):
    spike_source = str(spike_source).strip().lower()
    if spike_source not in {"legacy", "v9"}:
        raise ValueError("spike_source must be 'legacy' or 'v9'")
    print(PYR_V9_PKL_HIERARCHY_TEXT if spike_source == "v9" else PYR_CAL3_PKL_HIERARCHY_TEXT)
    cal_sr_lookup = build_cal_sr_lookup_from_pyr_csv(pyr_csv)
    lag_lookup = _load_lag_summary_lookup(lag_summary_csv) if (bool(lag_correct_calcium) or bool(use_saved_pearson_tag)) else {}
    records = []
    for folder in cell_folders:
        try:
            folder = str(folder)
            cal_sr, cal_sr_matched = resolve_cal_sr_for_cell(
                folder, cal_sr_lookup, default_cal_sr=default_cal_sr, strict=strict_cal_sr_lookup
            )
            cell_folder = Path(folder)
            cal_file = _find_existing_file(cell_folder, ["calDF.csv", "calTraceDF.csv"])
            vol_file = _find_existing_file(cell_folder, ["volDF.csv", "volTraceDF.csv"])
            if cal_file is None:
                raise FileNotFoundError(f"No calcium dF/F file found in {cell_folder}")
            if vol_file is None:
                raise FileNotFoundError(f"No voltage trace file found in {cell_folder}")
            cal = _read_trace_csv_1d(cal_file)
            vol = _read_trace_csv_1d(vol_file)
            n_cal = int(min(cal.size, int(round(vol.size / float(vol_sr) * float(cal_sr)))))
            cal = cal[:n_cal]
            spike_idx, pkl_path, suffix, priority, fallback_suffix = load_pyr_spike_idx_from_cal3_pkl(
                cell_folder, n_vol=vol.size, spike_source=spike_source
            )
            with open(pkl_path, "rb") as f:
                pkl_payload = pickle.load(f)
            simple_event_t, complex_event_t = _event_dot_times_from_cal3_payload(pkl_payload, vol_sr=vol_sr)
            fr = spike_idx_to_fr_on_cal(spike_idx, n_cal=n_cal, vol_sr_hz=vol_sr, cal_sr_hz=cal_sr)
            fr = gaussian_smooth_1d(fr, float(fr_smooth_sigma_s) * float(cal_sr))
            cal = gaussian_smooth_1d(cal, float(cal_smooth_sigma_s) * float(cal_sr))
            lag_row = lag_lookup.get(_norm_folder_key(folder), {})
            chosen_lag_s = pd.to_numeric(lag_row.get("chosen_calcium_lag_s", np.nan), errors="coerce")
            lag_frames = 0
            if bool(lag_correct_calcium):
                if not np.isfinite(chosen_lag_s):
                    raise RuntimeError(f"No chosen_calcium_lag_s found in lag summary for {folder}")
                cal, lag_frames = _lag_correct_calcium_after_fr(cal, chosen_lag_s, cal_sr)
            t = np.arange(n_cal, dtype=float) / float(cal_sr)
            tw, frw, calw, window_s = _window_arrays(t, fr, cal, start_s=start_s, duration_s=duration_s)
            event_t0 = float(start_s)
            event_t1 = event_t0 + float(window_s)
            simple_event_tw = simple_event_t[(simple_event_t >= event_t0) & (simple_event_t <= event_t1)] - event_t0
            complex_event_tw = complex_event_t[(complex_event_t >= event_t0) & (complex_event_t <= event_t1)] - event_t0
            saved_r_key = "calcium_lag_corrected" if bool(lag_correct_calcium) else "raw_calcium_no_lag"
            saved_r = pd.to_numeric(lag_row.get(saved_r_key, np.nan), errors="coerce")
            if bool(use_saved_pearson_tag) and np.isfinite(saved_r):
                pearson_r = float(saved_r)
                pearson_source = f"saved:{saved_r_key}"
            else:
                pearson_r = _safe_pearson_r(frw, calw)
                pearson_source = "computed_from_plotted_window"
            records.append(
                {
                    "folder": folder,
                    "t": tw,
                    "fr": frw,
                    "cal": calw,
                    "cal_sr": float(cal_sr),
                    "cal_sr_matched": bool(cal_sr_matched),
                    "pkl": str(pkl_path),
                    "pkl_suffix": str(suffix),
                    "pkl_priority": int(priority),
                    "pkl_fallback_suffix_used": bool(fallback_suffix),
                    "fr_smooth_sigma_s": float(fr_smooth_sigma_s),
                    "cal_smooth_sigma_s": float(cal_smooth_sigma_s),
                    "cal_source": str(cal_file),
                    "window_s": float(window_s),
                    "pearson_r_fr_cal": float(pearson_r) if np.isfinite(pearson_r) else np.nan,
                    "lag_correct_calcium": bool(lag_correct_calcium),
                    "chosen_calcium_lag_s": float(chosen_lag_s) if np.isfinite(chosen_lag_s) else np.nan,
                    "lag_frames": int(lag_frames),
                    "pearson_source": str(pearson_source),
                    "simple_event_t": simple_event_tw,
                    "complex_event_t": complex_event_tw,
                    "n_simple_events_plotted": int(simple_event_tw.size),
                    "n_complex_events_plotted": int(complex_event_tw.size),
                }
            )
            note = " [suffix fallback]" if fallback_suffix else ""
            lag_note = f" | lag={chosen_lag_s:.4g}s ({lag_frames} frames)" if bool(lag_correct_calcium) else ""
            print(f"[OK] {folder} | pkl={pkl_path.name} | suffix={suffix}{note} | calSr={cal_sr:g}{lag_note}")
        except Exception as exc:
            print(f"[WARN] skipped {folder}: {exc}")
    if not records:
        raise RuntimeError("No valid folders to plot in pyramidal FR+cal stack.")

    nrows = len(records)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=1,
        figsize=(_cm_to_in(fig_width_cm), _cm_to_in(row_height_cm * nrows)),
        sharex=True,
        squeeze=False,
    )
    axes = axes.ravel()
    x_max = max(float(rec["window_s"]) for rec in records)
    x_axis_pad_s = 0.7

    def _fr_axis_limits_and_ticks(fr):
        vals = np.asarray(fr, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return -1.0, 1.0, np.array([-1, 0, 1], dtype=int)
        lo = max(0, int(np.floor(float(np.nanmin(vals)) - float(fr_y_axis_pad_hz))))
        hi = int(np.ceil(float(np.nanmax(vals)) + float(fr_y_axis_pad_hz)))
        if hi <= lo:
            hi = lo + 2
        ticks = np.unique(np.rint(np.linspace(lo, hi, max(2, int(fr_y_axis_n_ticks)))).astype(int))
        return float(lo), float(hi), ticks

    for row_idx, (ax, rec) in enumerate(zip(axes, records), start=1):
        rec["row_label"] = _format_cell_row_label(rec["folder"], row_idx)
        ax2 = ax.twinx()
        ax.plot(rec["t"], rec["fr"], color=fr_color, lw=0.7, alpha=0.9)
        ax2.plot(rec["t"], rec["cal"], color=cal_color, lw=0.7, alpha=0.9)
        if show_event_dots:
            dot_transform = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            simple_t = np.asarray(rec.get("simple_event_t", []), dtype=float)
            complex_t = np.asarray(rec.get("complex_event_t", []), dtype=float)
            if simple_t.size:
                ax.scatter(
                    simple_t,
                    np.full(simple_t.size, float(event_dot_y_axes)),
                    s=float(event_dot_size),
                    color=str(simple_event_dot_color),
                    marker="o",
                    linewidths=0,
                    transform=dot_transform,
                    clip_on=False,
                    zorder=12,
                )
            if complex_t.size:
                ax.scatter(
                    complex_t,
                    np.full(complex_t.size, float(event_dot_y_axes)),
                    s=float(event_dot_size),
                    color=str(complex_event_dot_color),
                    marker="o",
                    linewidths=0,
                    transform=dot_transform,
                    clip_on=False,
                    zorder=13,
                )
        ax.set_xlim(-x_axis_pad_s, x_max)
        if show_fr_y_axis:
            fr_lo, fr_hi, fr_ticks = _fr_axis_limits_and_ticks(rec["fr"])
            ax.set_ylim(fr_lo, fr_hi)
            ax.set_yticks(fr_ticks)
        ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
        ax.tick_params(
            axis="y",
            which="both",
            left=bool(show_fr_y_axis),
            right=False,
            labelleft=bool(show_fr_y_axis),
            labelright=False,
            labelsize=float(fr_y_axis_tick_fontsize),
            length=2,
            pad=1,
        )
        ax2.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for spine in ax2.spines.values():
            spine.set_visible(False)
        if show_fr_y_axis:
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linewidth(0.7)
        if show_cell_labels:
            ax.text(
                float(cell_label_x),
                0.88,
                rec["row_label"],
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=float(cell_label_fontsize),
                color="black",
                clip_on=False,
            )
        if show_pearson_text:
            r_value = rec.get("pearson_r_fr_cal", np.nan)
            r_text = f"r={r_value:.2f}" if np.isfinite(r_value) else "r=NA"
            ax.text(
                0.995,
                0.9,
                r_text,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=float(pearson_text_fontsize),
                color=str(pearson_text_color),
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
                clip_on=False,
            )
        if show_y_scale_bars:
            show_label = row_idx == nrows
            if not show_fr_y_axis:
                _add_vertical_scale_bar(
                    ax,
                    fr_y_scale_bar_value,
                    fr_y_scale_bar_label if show_label else "",
                    fr_color,
                    side="left",
                    label_fontsize=y_scale_bar_label_fontsize,
                )
            _add_vertical_scale_bar(
                ax2,
                cal_y_scale_bar_value,
                cal_y_scale_bar_label if show_label else "",
                cal_color,
                side="right",
                label_fontsize=y_scale_bar_label_fontsize,
            )

    last_ax = axes[-1]
    bar_len = float(scale_bar_s)
    trans = mtransforms.blended_transform_factory(last_ax.transData, last_ax.transAxes)
    last_ax.plot([0.0, min(x_max, bar_len)], [-0.18, -0.18], transform=trans, color="black", lw=1.4, clip_on=False)
    last_ax.text(
        min(x_max, bar_len) / 2.0,
        -0.24,
        f"{bar_len:g} sec",
        transform=trans,
        ha="center",
        va="top",
        fontsize=8,
        color="black",
    )
    if show_fr_y_axis:
        fig.text(
            0.035,
            0.53,
            "FR (Hz)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=float(fr_y_axis_label_fontsize),
            color="black",
        )
    fig.subplots_adjust(left=0.07 if show_fr_y_axis else 0.03, right=0.90, top=0.90, bottom=0.10, hspace=0.70)
    out_svg = Path(out_svg)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", transparent=True)
    paths_csv = _save_path_table(out_svg, records)
    plt.close(fig)
    print("Saved pyramidal FR+cal SVG:", out_svg)
    print("Saved path table:", paths_csv)
    return out_svg
