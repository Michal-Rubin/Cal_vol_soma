# Cleaned export of pyr_brainS_charectrizaion.ipynb (code cells [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; outputs stripped). Original notebook unchanged.
# FigS1_brain_states

# %% ---- pyr_brainS_charectrizaion cell 0 ----
import os
import re
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO_DIR = r"z:\Adam-Lab-Shared\Data\Michal_Rubin\code\cal_vol_soma"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import pyr_suite2p_based as psb
import pyr_event_cal3_pipeline as pe3

print("psb:", psb.__file__)
print("pe3:", pe3.__file__)

# %% ---- pyr_brainS_charectrizaion cell 1 ----
PYRALL_CSV = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv"
OUT_DIR = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\controls\brainState"
STATE_ORDER = ["anst", "awake", "motor", "rest"]

os.makedirs(OUT_DIR, exist_ok=True)
print("PyrAll.csv:", PYRALL_CSV)
print("Output dir:", OUT_DIR)

# %% ---- pyr_brainS_charectrizaion cell 2 ----
cells = psb.load_cells_with_spike_pkls(
    db_path=PYRALL_CSV,
    motor_mode="full",
    spike_source="v9",
)

n_loaded = sum(1 for c in cells if c.get("loaded", False))
n_failed = len(cells) - n_loaded
print(f"Loaded {n_loaded}/{len(cells)} cells (v9 spikes, masked voltage/calcium traces).")
for c in cells:
    if not c.get("loaded", False):
        print(f"  [FAILED] {c.get('cell_path')}: {c.get('error')}")

# %% ---- pyr_brainS_charectrizaion cell 3 ----
def _build_canonical_cell_id_lookup(pyrall_csv):
    """A physical cell's identity is (mouse+side, fov, cell number) -- NOT the recording-session
    folder (which encodes the date). The same physical cell can be imaged on two different days
    under two different brain states; that must be treated as a repeated measurement of one
    subject, not two independent cells. Rows with no 'fov' folder in their path are kept as
    their own singleton (fov='fov?') rather than guessed-matched against a fov'd session for the
    same mouse+cell -- ambiguous cases are intentionally left unmerged (conservative)."""
    db = pd.read_csv(pyrall_csv)
    db = db.dropna(subset=["Link"])
    db["Link"] = db["Link"].astype(str).str.strip()
    db = db[db["Link"] != ""]
    lookup = {}
    for _, row in db.iterrows():
        link = str(row["Link"]).strip()
        mice = str(row.get("Mice", "")).strip().lower()
        fov_m = re.search(r"fov[\s_-]*(\d+)", link, flags=re.IGNORECASE)
        cell_m = re.search(r"cell[\s_-]*(\d+)", link, flags=re.IGNORECASE)
        fov = f"fov{fov_m.group(1)}" if fov_m else "fov?"
        cell = f"cell{cell_m.group(1)}" if cell_m else "cell?"
        lookup[link.lower()] = f"{mice}__{fov}__{cell}"
    return lookup


CANONICAL_ID_LOOKUP = _build_canonical_cell_id_lookup(PYRALL_CSV)

_id_counts = pd.Series(list(CANONICAL_ID_LOOKUP.values())).value_counts()
_repeated_ids = _id_counts[_id_counts > 1]
print(f"{len(_repeated_ids)} physical cell(s) recorded across more than one session (repeated measurement across sessions):")
for cid, n in _repeated_ids.items():
    print(f"  {cid}  ({n} sessions)")
    for link, c in CANONICAL_ID_LOOKUP.items():
        if c == cid:
            print("    ", link)

# %% ---- pyr_brainS_charectrizaion cell 4 ----
def _fallback_all_spikes(d):
    """Mirrors pe3._mean_fr_hz_from_payload's spike-source fallback (vm_all_spikes, else the
    union of vm_simple_spikes/vm_complex_spikes/input_spikes), returned as an index array."""
    spikes = pe3._as_int_sorted_unique(d.get("vm_all_spikes", []))
    if spikes.size == 0:
        parts = []
        for key in ("vm_simple_spikes", "vm_complex_spikes", "input_spikes"):
            arr = pe3._as_int_sorted_unique(d.get(key, []))
            if arr.size:
                parts.append(arr)
        spikes = pe3._as_int_sorted_unique(np.concatenate(parts)) if parts else np.asarray([], dtype=int)
    return spikes


def _load_motor_id_binary(cell_folder, vol_len):
    """Ground-truth per-sample running/still vector at the 500 Hz voltage clock: the synced
    'Motor' channel from ThorSync, already thresholded to {0,1} by SyncAndFoot.py and saved to
    <FOV>/Sync/MotorId.csv (one level above the cell folder). Returns None if missing."""
    sync_path = os.path.join(os.path.dirname(cell_folder), "Sync", "MotorId.csv")
    if not os.path.isfile(sync_path):
        return None
    raw = pd.read_csv(sync_path, header=None).iloc[:, 0].to_numpy(dtype=float)
    binv = (raw >= 0.5).astype(int)
    n = int(vol_len)
    if binv.size >= n:
        return binv[:n]
    out = np.zeros(n, dtype=int)
    out[: binv.size] = binv
    out[binv.size:] = binv[-1] if binv.size else 0
    return out


def _merge_short_segments(bounds, min_frames):
    """Absorb any segment shorter than min_frames into its neighbour -- removes 1-2 sample
    sync-channel glitches without needing a special-case for the recording start/end."""
    if not bounds:
        return bounds
    merged = [list(bounds[0])]
    for v0, v1 in bounds[1:]:
        if (v1 - v0 + 1) < min_frames and merged:
            merged[-1][1] = v1
        else:
            merged.append([v0, v1])
    if len(merged) > 1 and (merged[0][1] - merged[0][0] + 1) < min_frames:
        merged[1][0] = merged[0][0]
        merged.pop(0)
    return [tuple(x) for x in merged]


def build_state_chunks(cell, vol_len, vol_sr=500.0):
    """One chunk for anst/awake cells. Motor cells are split using the ground-truth
    Sync/MotorId.csv running/still vector -- each segment labelled by its own actual majority
    state, not an assumed motor/rest/motor/rest alternation -- falling back to the cached
    changepoint.csv (pyr_suite2p_based.py's own convention) only if MotorId.csv is missing."""
    brain_state_whole = str(cell.get("brain_state", "")).strip().lower()
    vol_len = int(vol_len)
    if not cell.get("is_motor", False):
        return [{"suffix": "main", "brain_state": brain_state_whole, "v0": 0, "v1": vol_len - 1}]

    motor_bin = _load_motor_id_binary(cell["cell_path"], vol_len)
    if motor_bin is not None:
        change_idx = np.flatnonzero(np.diff(motor_bin) != 0) + 1
        bounds = []
        start = 0
        for ci in change_idx:
            bounds.append((start, int(ci) - 1))
            start = int(ci)
        bounds.append((start, vol_len - 1))
        bounds = _merge_short_segments(bounds, min_frames=int(round(vol_sr * 1.0)))

        m_i, r_i = 0, 0
        chunks = []
        for v0, v1 in bounds:
            if v1 < v0:
                continue
            is_motor_seg = bool(np.mean(motor_bin[v0:v1 + 1]) >= 0.5)
            if is_motor_seg:
                chunks.append({"suffix": f"m{m_i}", "brain_state": "motor", "v0": v0, "v1": v1})
                m_i += 1
            else:
                chunks.append({"suffix": f"r{r_i}", "brain_state": "rest", "v0": v0, "v1": v1})
                r_i += 1
        if len(chunks) > 0:
            return chunks
        print(f"[WARN empty-motor-segments] {cell['cell_path']}: MotorId.csv had no usable segments, falling back to changepoint.csv.")

    cp_vals, _cp_path = psb._extract_changepoints(cell["cell_path"])
    vol_bounds = psb._segment_bounds_from_changepoints(vol_len, cp_vals) if cp_vals else []
    if len(vol_bounds) == 0:
        print(f"[WARN no-changepoints] {cell['cell_path']}: treating whole motor recording as one 'motor' chunk (no rest recovered).")
        return [{"suffix": "m0", "brain_state": "motor", "v0": 0, "v1": vol_len - 1}]

    suffixes = psb._state_suffix_order(len(vol_bounds))
    chunks = []
    for (v0, v1), suf in zip(vol_bounds, suffixes):
        state_label = "motor" if suf.startswith("m") else "rest"
        chunks.append({"suffix": suf, "brain_state": state_label, "v0": int(v0), "v1": int(v1)})
    return chunks


def compute_chunk_stats(d, trace_vol_masked, cal_full, chunk, vol_sr, cal_sr):
    """mean_fr_hz / fr_std_hz / complex_spike_event_rate_hz for one brain-state chunk, reusing
    pe3's spike-rate and event-extraction logic restricted to the chunk's [v0, v1] vol-index
    range. `d` must already be mask-filtered (pe3._filter_payload_spikes_by_mask), and
    `trace_vol_masked` must already be NaN-masked (pe3._apply_mask_to_trace).

    `simple_t`/`complex_t` (for QC dot-plotting only) list EVERY spike in each event -- not just
    ev.first_spike -- so a 4-spike complex burst shows 4 dots, not 1. `n_complex_events` /
    `complex_spike_event_rate_hz` (the CSV columns) stay event-counts, unaffected by this."""
    v0, v1 = chunk["v0"], chunk["v1"]
    c0, c1 = psb._vol_bounds_to_cal_bounds(v0, v1, cal_len=cal_full.size, vol_sr_hz=vol_sr, cal_sr_hz=cal_sr)

    chunk_vol_trace = np.full_like(trace_vol_masked, np.nan)
    chunk_vol_trace[v0:v1 + 1] = trace_vol_masked[v0:v1 + 1]
    valid_duration_s = float(np.isfinite(chunk_vol_trace).sum()) / vol_sr
    mean_fr_hz = pe3._mean_fr_hz_from_payload(d, chunk_vol_trace, vol_sr)

    all_spikes = _fallback_all_spikes(d)
    fr_on_cal_full = psb._spike_idx_to_fr_on_cal(all_spikes, n_cal=cal_full.size, vol_sr_hz=vol_sr, cal_sr_hz=cal_sr)
    chunk_fr_cal = np.full(cal_full.size, np.nan)
    chunk_fr_cal[c0:c1 + 1] = fr_on_cal_full[c0:c1 + 1]
    chunk_fr_cal[~np.isfinite(cal_full)] = np.nan
    fr_std_hz = float(np.nanstd(chunk_fr_cal)) if np.isfinite(chunk_fr_cal).any() else np.nan

    events = pe3.build_events_no_plateau(d)
    events_in_chunk = [
        ev for ev in events
        if v0 <= ev.first_spike <= v1 and np.isfinite(chunk_vol_trace[ev.first_spike])
    ]
    simple_events = [ev for ev in events_in_chunk if ev.event_type == "simple"]
    complex_events = [ev for ev in events_in_chunk if ev.event_type == "complex"]
    n_complex_events = len(complex_events)
    complex_spike_event_rate_hz = (n_complex_events / valid_duration_s) if valid_duration_s > 0 else np.nan

    def _all_spike_times(evs):
        out = []
        for ev in evs:
            for s in np.asarray(ev.spikes, dtype=int).ravel():
                if v0 <= int(s) <= v1:
                    out.append((int(s) - v0) / vol_sr)
        return np.array(out, dtype=float)

    simple_t = _all_spike_times(simple_events)
    complex_t = _all_spike_times(complex_events)

    return {
        "mean_fr_hz": mean_fr_hz,
        "fr_std_hz": fr_std_hz,
        "complex_spike_event_rate_hz": complex_spike_event_rate_hz,
        "n_complex_events": n_complex_events,
        "valid_duration_s": valid_duration_s,
        "c0": c0, "c1": c1,
        "simple_t": simple_t, "complex_t": complex_t,
    }

# %% ---- pyr_brainS_charectrizaion cell 5 ----
n_vol_mask_mismatch = 0
raw_rows = []
qc_records_by_state = {s: [] for s in STATE_ORDER}

for cell in cells:
    if not cell.get("loaded", False):
        continue
    states = cell.get("states", [])
    if len(states) == 0:
        print(f"[SKIP no-state] {cell['cell_path']}")
        continue
    state = states[0]
    d_raw = state.get("spike_pkl_data")
    if d_raw is None:
        print(f"[SKIP no-v9-pkl] {cell['cell_path']}")
        continue

    cell_folder = cell["cell_path"]
    cell_label = os.path.basename(cell_folder.rstrip("\\/")) or cell_folder
    canonical_cell_id = CANONICAL_ID_LOOKUP.get(cell_folder.lower(), cell_folder)
    cal_sr = float(cell["cal_sr_hz"])
    vol_sr = float(cell["vol_sr_hz"])

    # Voltage: use the exact trace spike detection ran on (the v9 pkl's own 'trace_vol'),
    # masked/spike-filtered the same way pyr_event_cal3_pipeline.py's own pipeline does it --
    # not the independently reloaded volTrace.csv.
    trace_vol_pkl = np.asarray(d_raw.get("trace_vol", []), dtype=float).ravel()
    trace_cal_pkl = np.asarray(d_raw.get("trace_cal", []), dtype=float).ravel()
    if trace_vol_pkl.size == 0 or trace_cal_pkl.size == 0:
        print(f"[SKIP empty-pkl-trace] {cell_folder}")
        continue
    vol_mask = pe3._read_bool_mask_csv(os.path.join(cell_folder, "volMask.csv"), len(trace_vol_pkl))
    if vol_mask is None:
        n_vol_mask_mismatch += 1
    trace_vol_masked = pe3._apply_mask_to_trace(trace_vol_pkl, vol_mask)
    d = pe3._filter_payload_spikes_by_mask(d_raw, vol_mask)

    # Calcium: calTraceNBdf..csv (already dF/F) is what pe3._load_segment_fluor itself resolves
    # to for a full-trace 'main' pkl, so the existing psb-loaded calDffMasked is already correct.
    cal_full = state["calDffMasked"]

    pkl_name = os.path.basename(state["pkl_path"]) if state.get("pkl_path") else ""
    cal_source = cell.get("sources", {}).get("cal_dff", "")

    for chunk in build_state_chunks(cell, trace_vol_masked.size, vol_sr=vol_sr):
        stats = compute_chunk_stats(d, trace_vol_masked, cal_full, chunk, vol_sr, cal_sr)
        raw_rows.append({
            "cell_folder": cell_folder,
            "canonical_cell_id": canonical_cell_id,
            "suffix": chunk["suffix"],
            "brain_state": chunk["brain_state"],
            "mean_fr_hz": stats["mean_fr_hz"],
            "fr_std_hz": stats["fr_std_hz"],
            "complex_spike_event_rate_hz": stats["complex_spike_event_rate_hz"],
            "n_complex_events": stats["n_complex_events"],
            "valid_duration_s": stats["valid_duration_s"],
            "pkl_name": pkl_name,
            "vol_source": "trace_vol_from_pkl",
            "cal_source": cal_source,
        })

        bstate = chunk["brain_state"]
        if bstate in qc_records_by_state:
            v0, v1 = chunk["v0"], chunk["v1"]
            c0, c1 = stats["c0"], stats["c1"]
            qc_records_by_state[bstate].append({
                "label": f"{cell_label} [{chunk['suffix']}]",
                "vol": trace_vol_masked[v0:v1 + 1],
                "cal": cal_full[c0:c1 + 1],
                "vol_sr": vol_sr,
                "cal_sr": cal_sr,
                "simple_t": stats["simple_t"],
                "complex_t": stats["complex_t"],
            })

print(f"Built {len(raw_rows)} (cell x brain_state chunk) rows.")
if n_vol_mask_mismatch:
    print(f"[WARN] volMask.csv length mismatched the pkl trace_vol for {n_vol_mask_mismatch} cell(s); those cells were treated as fully valid (no masking applied).")

# %% ---- pyr_brainS_charectrizaion cell 6 ----
raw_df = pd.DataFrame(raw_rows, columns=[
    "cell_folder", "canonical_cell_id", "suffix", "brain_state", "mean_fr_hz", "fr_std_hz",
    "complex_spike_event_rate_hz", "n_complex_events", "valid_duration_s",
    "pkl_name", "vol_source", "cal_source",
])
raw_csv_path = os.path.join(OUT_DIR, "brain_state_trace_properties_raw.csv")
raw_df.to_csv(raw_csv_path, index=False)
print("[SAVED]", raw_csv_path, "-", len(raw_df), "rows")
raw_df.head()

# %% ---- pyr_brainS_charectrizaion cell 7 ----
def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(ok):
        return np.nan
    return float(np.average(values[ok], weights=weights[ok]))


cellavg_rows = []
for (cell_folder, brain_state), g in raw_df.groupby(["cell_folder", "brain_state"]):
    total_valid_duration_s = float(g["valid_duration_s"].sum())
    n_complex_events = int(g["n_complex_events"].sum())
    cellavg_rows.append({
        "cell_folder": cell_folder,
        "canonical_cell_id": g["canonical_cell_id"].iloc[0],
        "brain_state": brain_state,
        # duration-weighted average == pooled (sum of counts) / (sum of duration) for rate columns
        "mean_fr_hz": _weighted_mean(g["mean_fr_hz"], g["valid_duration_s"]),
        "fr_std_hz": _weighted_mean(g["fr_std_hz"], g["valid_duration_s"]),
        "complex_spike_event_rate_hz": (n_complex_events / total_valid_duration_s) if total_valid_duration_s > 0 else np.nan,
        "n_trace_chunks": int(len(g)),
        "total_valid_duration_s": total_valid_duration_s,
        "n_complex_events": n_complex_events,
        "cell_label": os.path.basename(str(cell_folder).rstrip("\\/")) or str(cell_folder),
    })

cellavg_df = pd.DataFrame(cellavg_rows, columns=[
    "cell_folder", "canonical_cell_id", "brain_state", "mean_fr_hz", "fr_std_hz",
    "complex_spike_event_rate_hz", "n_trace_chunks", "total_valid_duration_s",
    "n_complex_events", "cell_label",
])
cellavg_csv_path = os.path.join(OUT_DIR, "brain_state_cellavg_properties.csv")
cellavg_df.to_csv(cellavg_csv_path, index=False)
print("[SAVED]", cellavg_csv_path, "-", len(cellavg_df), "rows")
cellavg_df.groupby("brain_state").size()

# %% ---- pyr_brainS_charectrizaion cell 8 ----
summary_props = ["mean_fr_hz", "fr_std_hz", "complex_spike_event_rate_hz"]
summary_rows = []
for prop in summary_props:
    for state in STATE_ORDER:
        vals = pd.to_numeric(cellavg_df.loc[cellavg_df["brain_state"] == state, prop], errors="coerce")
        vals = vals[np.isfinite(vals)]
        summary_rows.append({
            "property": prop,
            "brain_state": state,
            "n_cells": int(vals.size),
            "mean": float(vals.mean()) if vals.size else np.nan,
            "median": float(vals.median()) if vals.size else np.nan,
            "std": float(vals.std(ddof=1)) if vals.size > 1 else np.nan,
            "sem": float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else np.nan,
        })

summary_stats_df = pd.DataFrame(summary_rows, columns=[
    "property", "brain_state", "n_cells", "mean", "median", "std", "sem",
])
summary_stats_csv = os.path.join(OUT_DIR, "brain_state_property_summary_stats.csv")
summary_stats_df.to_csv(summary_stats_csv, index=False)
print("[SAVED]", summary_stats_csv)
summary_stats_df

# %% ---- pyr_brainS_charectrizaion cell 9 ----
specs = [
    ("mean_fr_hz", "mean FR (Hz)"),
    ("fr_std_hz", "FR std (Hz; 30-Hz FR trace)"),
    ("complex_spike_event_rate_hz", "complex spike event rate (Hz)"),
]
state_order = [s for s in STATE_ORDER if s in set(cellavg_df["brain_state"].astype(str))]

# pe3._brain_state_property_mixedlm groups its random intercept by the "cell_folder" column --
# substitute the physical-cell identity so repeats across sessions (see markdown above) are
# correctly treated as one subject, not two. The saved CSVs above keep the real cell_folder.
cellavg_df_for_stats = cellavg_df.copy()
cellavg_df_for_stats["cell_folder"] = cellavg_df_for_stats["canonical_cell_id"]

pairwise_by_metric = {}
pairwise_tables = []
model_tables = []
for value_col, _label in specs:
    pairs, model = pe3._brain_state_property_mixedlm(cellavg_df_for_stats, value_col, state_order)
    pairwise_by_metric[value_col] = pairs
    pairwise_tables.append(pairs)
    model_tables.append(model)

pairwise_df = pd.concat(pairwise_tables, ignore_index=True) if pairwise_tables else pd.DataFrame()
model_df = pd.concat(model_tables, ignore_index=True) if model_tables else pd.DataFrame()
pairwise_csv = os.path.join(OUT_DIR, "brain_state_property_mixedlm_pairwise_tukey_holm.csv")
model_csv = os.path.join(OUT_DIR, "brain_state_property_mixedlm_model.csv")
pairwise_df.to_csv(pairwise_csv, index=False)
model_df.to_csv(model_csv, index=False)
print("[SAVED]", pairwise_csv)
print("[SAVED]", model_csv)

combined = pe3._brain_state_property_violin_fig(cellavg_df, specs, state_order, pairwise_by_metric)
combined_html = os.path.join(OUT_DIR, "brain_state_property_violins.html")
combined_svg = os.path.join(OUT_DIR, "brain_state_property_violins.svg")
combined.write_html(combined_html)
pe3._safe_write_svg(combined, combined_svg)
print("[SAVED]", combined_html)

for idx, spec in enumerate(specs, start=1):
    value_col, _label = spec
    fig = pe3._brain_state_property_violin_fig(cellavg_df, [spec], state_order, {value_col: pairwise_by_metric.get(value_col)})
    stem = f"brain_state_property_violins_subplot{idx:02d}_{value_col}"
    fig.write_html(os.path.join(OUT_DIR, stem + ".html"))
    pe3._safe_write_svg(fig, os.path.join(OUT_DIR, stem + ".svg"))

model_df

# %% ---- pyr_brainS_charectrizaion cell 10 ----
def save_qc_trace_figure_html(state_name, records, out_path,
                               vol_color=pe3.VOLTAGE_TRACE_COLOR, cal_color=pe3.CALCIUM_TRACE_COLOR,
                               simple_color="black", complex_color="#d62728"):
    if len(records) == 0:
        print(f"[SKIP QC] no chunks for brain_state='{state_name}'")
        return None

    n = len(records)
    fig = make_subplots(
        rows=n, cols=1,
        specs=[[{"secondary_y": True}] for _ in range(n)],
        subplot_titles=[rec["label"] for rec in records],
        vertical_spacing=min(0.4 / n, 0.02),
    )
    for i, rec in enumerate(records, start=1):
        vol = np.asarray(rec["vol"], dtype=float)
        cal = np.asarray(rec["cal"], dtype=float)
        t_vol = np.arange(vol.size) / float(rec["vol_sr"])
        t_cal = np.arange(cal.size) / float(rec["cal_sr"])

        fig.add_trace(
            go.Scatter(x=t_vol, y=vol, mode="lines", line=dict(color=vol_color, width=1),
                       name="voltage", showlegend=(i == 1), legendgroup="voltage"),
            row=i, col=1, secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=t_cal, y=cal, mode="lines", line=dict(color=cal_color, width=1),
                       name="calcium dF/F0", showlegend=(i == 1), legendgroup="calcium"),
            row=i, col=1, secondary_y=True,
        )

        simple_t = np.asarray(rec["simple_t"], dtype=float)
        if simple_t.size:
            idx = np.clip(np.round(simple_t * float(rec["vol_sr"])).astype(int), 0, vol.size - 1)
            fig.add_trace(
                go.Scatter(x=simple_t, y=vol[idx], mode="markers",
                           marker=dict(color=simple_color, size=5),
                           name="simple event", showlegend=(i == 1), legendgroup="simple"),
                row=i, col=1, secondary_y=False,
            )
        complex_t = np.asarray(rec["complex_t"], dtype=float)
        if complex_t.size:
            idx = np.clip(np.round(complex_t * float(rec["vol_sr"])).astype(int), 0, vol.size - 1)
            fig.add_trace(
                go.Scatter(x=complex_t, y=vol[idx], mode="markers",
                           marker=dict(color=complex_color, size=7, line=dict(color="black", width=1)),
                           name="complex event", showlegend=(i == 1), legendgroup="complex"),
                row=i, col=1, secondary_y=False,
            )

        fig.update_yaxes(title_text="Voltage (a.u.)", row=i, col=1, secondary_y=False)
        fig.update_yaxes(title_text="calcium dF/F0", row=i, col=1, secondary_y=True)

    fig.update_xaxes(title_text="time (s)", row=n, col=1)
    fig.update_layout(
        title=f"brain state QC traces: {state_name} (n={n} chunks)",
        template="simple_white",
        height=max(230 * n, 400),
        width=1500,
    )
    fig.write_html(out_path)
    print("[SAVED QC]", out_path)
    return out_path

# %% ---- pyr_brainS_charectrizaion cell 11 ----
for state_name in STATE_ORDER:
    stale_png = os.path.join(OUT_DIR, f"qc_traces_{state_name}.png")
    if os.path.isfile(stale_png):
        try:
            os.remove(stale_png)
        except OSError as e:
            print(f"[WARN] could not remove stale {stale_png}: {e}")

qc_paths = {}
for state_name in STATE_ORDER:
    out_path = os.path.join(OUT_DIR, f"qc_traces_{state_name}.html")
    qc_paths[state_name] = save_qc_trace_figure_html(state_name, qc_records_by_state[state_name], out_path)

# %% ---- pyr_brainS_charectrizaion cell 12 ----
print("=== Summary ===")
print(cellavg_df.groupby("brain_state").agg(
    n_cells=("cell_folder", "nunique"),
    n_chunks=("n_trace_chunks", "sum"),
    total_valid_duration_s=("total_valid_duration_s", "sum"),
).round(2))
print()
print("Output files in:", OUT_DIR)
for f in sorted(os.listdir(OUT_DIR)):
    print(" -", f)
