import os
import pickle
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd


SPIKE_KEYS = ("spike_indices", "vm_all_spikes", "spikes", "final_spikes")


def _install_numpy_core_pickle_compat():
    """Allow pickles made with NumPy 2.x to load in NumPy 1.x kernels."""
    try:
        import numpy.core as np_core
    except Exception:
        return

    sys.modules.setdefault("numpy._core", np_core)
    for name in (
        "multiarray",
        "_multiarray_umath",
        "numeric",
        "fromnumeric",
        "overrides",
        "umath",
        "shape_base",
    ):
        module = getattr(np_core, name, None)
        if module is not None:
            sys.modules.setdefault(f"numpy._core.{name}", module)


def _read_1d_csv(path):
    return np.asarray(pd.read_csv(path), dtype=float).ravel()


def _read_bool_mask(path):
    return np.asarray(pd.read_csv(path), dtype=bool).ravel()


def _clean_int_indices(values):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([], dtype=np.int64)
    return np.unique(arr.astype(np.int64))


def extract_spike_indices_from_payload(payload):
    if not isinstance(payload, dict):
        return np.array([], dtype=np.int64)
    for key in SPIKE_KEYS:
        if payload.get(key) is not None:
            return _clean_int_indices(payload.get(key))
    return np.array([], dtype=np.int64)


def payload_trace_length(payload):
    if not isinstance(payload, dict):
        return None
    for key in ("raw_trace", "vm", "voltage", "vol", "trace_raw", "filtered_trace", "spike_trace"):
        if key in payload:
            try:
                arr = np.asarray(payload[key]).ravel()
            except Exception:
                continue
            if arr.size:
                return int(arr.size)
    return None


def resolve_spike_indices_to_full_voltage(
    spike_idx,
    *,
    cell_folder,
    payload=None,
    source="",
    n_vol=None,
    vol_mask=None,
):
    """Return spike indices in full volTraceDF.csv coordinates.

    SST spike files can be saved in two coordinate systems:
    1. full-voltage coordinates: indices match len(volTraceDF.csv)
    2. compressed masked-voltage coordinates: indices match volMask=True samples

    This function detects the coordinate system using the saved payload trace length
    when available. SpikeIdxFinal.csv is treated as compressed when a nontrivial
    volMask exists because it is produced after remove_Frame_Multi cuts frames.
    """
    cell_folder = str(cell_folder)
    sp = _clean_int_indices(spike_idx)

    if n_vol is None:
        vol_path = os.path.join(cell_folder, "volTraceDF.csv")
        n_vol = int(_read_1d_csv(vol_path).size) if os.path.isfile(vol_path) else None
    if vol_mask is None:
        mask_path = os.path.join(cell_folder, "volMask.csv")
        vol_mask = _read_bool_mask(mask_path) if os.path.isfile(mask_path) else None

    info = {
        "source": str(source),
        "coordinate_system_in": "unknown",
        "coordinate_system_out": "full_voltage",
        "mapped_from_compressed_mask": False,
        "payload_trace_len": payload_trace_length(payload),
        "n_vol": None if n_vol is None else int(n_vol),
        "vol_mask_true": None,
        "n_spikes_in": int(sp.size),
        "n_spikes_out": 0,
    }

    if n_vol is None:
        info["coordinate_system_out"] = "unresolved_no_voltrace"
        info["n_spikes_out"] = int(sp.size)
        return sp, info

    n_vol = int(n_vol)
    mask_true = None
    full_from_compressed = None
    if vol_mask is not None:
        vol_mask = np.asarray(vol_mask, dtype=bool).ravel()
        if vol_mask.size == n_vol:
            full_from_compressed = np.flatnonzero(vol_mask)
            mask_true = int(full_from_compressed.size)
            info["vol_mask_true"] = mask_true

    trace_len = info["payload_trace_len"]
    source_name = os.path.basename(str(source)).lower()

    should_map_compressed = False
    if trace_len == n_vol:
        info["coordinate_system_in"] = "full_voltage"
    elif mask_true is not None and trace_len == mask_true:
        info["coordinate_system_in"] = "compressed_vol_mask"
        should_map_compressed = True
    elif mask_true is not None and source_name == "spikeidxfinal.csv" and mask_true != n_vol:
        info["coordinate_system_in"] = "compressed_vol_mask_assumed_spikeidxfinal"
        should_map_compressed = True
    elif trace_len is None and mask_true is not None and sp.size and sp.max(initial=-1) < mask_true and source_name == "spikeidxfinal.csv":
        info["coordinate_system_in"] = "compressed_vol_mask_assumed_spikeidxfinal"
        should_map_compressed = True
    else:
        info["coordinate_system_in"] = "full_voltage_assumed"

    if should_map_compressed and full_from_compressed is not None:
        sp = sp[(sp >= 0) & (sp < full_from_compressed.size)]
        sp = full_from_compressed[sp]
        info["mapped_from_compressed_mask"] = True

    sp = sp[(sp >= 0) & (sp < n_vol)]
    info["n_spikes_out"] = int(sp.size)
    return np.unique(sp.astype(np.int64)), info


def load_final_spikes_resolved(cell_folder, name=None):
    """Load final_spikes*.pkl or SpikeIdxFinal/SpikeIdx CSV as full-voltage indices."""
    cell_folder = str(cell_folder)
    candidates = []
    if name:
        candidates.append(os.path.join(cell_folder, f"final_spikes_{name}.pkl"))
        candidates.append(os.path.join(cell_folder, f"final_spikes_{name}_fullVol.pkl"))
        candidates.append(os.path.join(cell_folder, f"final_spikes_{name}_fullvol.pkl"))
    candidates.append(os.path.join(cell_folder, "final_spikes.pkl"))
    candidates.append(os.path.join(cell_folder, "final_spikes_fullVol.pkl"))
    candidates.append(os.path.join(cell_folder, "final_spikes_fullvol.pkl"))

    for path in candidates:
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as f:
            _install_numpy_core_pickle_compat()
            payload = pickle.load(f)
        sp = extract_spike_indices_from_payload(payload)
        if sp.size == 0:
            continue
        sp, info = resolve_spike_indices_to_full_voltage(
            sp,
            cell_folder=cell_folder,
            payload=payload,
            source=path,
        )
        return sp.tolist(), payload, path, info

    final_csv = os.path.join(cell_folder, "SpikeIdxFinal.csv")
    if os.path.isfile(final_csv):
        sp = _clean_int_indices(_read_1d_csv(final_csv))
        sp, info = resolve_spike_indices_to_full_voltage(
            sp,
            cell_folder=cell_folder,
            payload=None,
            source=final_csv,
        )
        return sp.tolist(), None, final_csv, info

    raw_csv = os.path.join(cell_folder, "SpikeIdx.csv")
    if os.path.isfile(raw_csv):
        sp = _clean_int_indices(_read_1d_csv(raw_csv))
        sp, info = resolve_spike_indices_to_full_voltage(
            sp,
            cell_folder=cell_folder,
            payload={"raw_trace": _read_1d_csv(os.path.join(cell_folder, "volTraceDF.csv"))}
            if os.path.isfile(os.path.join(cell_folder, "volTraceDF.csv"))
            else None,
            source=raw_csv,
        )
        return sp.tolist(), None, raw_csv, info

    return None, None, None, {"source": "", "coordinate_system_out": "missing"}


def save_full_voltage_spike_files(
    cell_folder,
    *,
    name=None,
    write_spikeidxfinal=True,
    write_fullvol_pkl=True,
    overwrite_final_spikes_pkl=False,
    backup_existing=True,
):
    """Save resolved full-voltage spike indices back to disk.

    By default this is non-destructive:
      - writes SpikeIdxFinal.csv
      - writes final_spikes_fullVol.pkl (or final_spikes_<name>_fullVol.pkl)

    If overwrite_final_spikes_pkl=True, it also replaces final_spikes.pkl
    (or final_spikes_<name>.pkl) after making a timestamped backup.
    """
    cell_folder = str(cell_folder)
    spike_idx, original_payload, source_path, info = load_final_spikes_resolved(cell_folder, name=name)
    if spike_idx is None:
        raise FileNotFoundError(f"No spike file found in {cell_folder}")

    vol_path = os.path.join(cell_folder, "volTraceDF.csv")
    if not os.path.isfile(vol_path):
        raise FileNotFoundError(f"No volTraceDF.csv found in {cell_folder}")
    raw_trace = _read_1d_csv(vol_path).astype(np.float32)
    vol_mask_path = os.path.join(cell_folder, "volMask.csv")
    vol_mask = _read_bool_mask(vol_mask_path) if os.path.isfile(vol_mask_path) else None
    if vol_mask is not None and vol_mask.size != raw_trace.size:
        fixed_mask = np.ones(raw_trace.size, dtype=bool)
        n = min(int(vol_mask.size), int(raw_trace.size))
        if n > 0:
            fixed_mask[:n] = vol_mask[:n]
        vol_mask = fixed_mask
    if vol_mask is None:
        vol_mask = np.ones(raw_trace.size, dtype=bool)

    masked_raw_trace = raw_trace.copy()
    masked_raw_trace[~vol_mask] = np.nan
    spike_idx_arr = _clean_int_indices(spike_idx)
    spike_idx_arr = spike_idx_arr[(spike_idx_arr >= 0) & (spike_idx_arr < raw_trace.size)]
    if spike_idx_arr.size:
        spike_idx_arr = spike_idx_arr[vol_mask[spike_idx_arr]]

    spike_trace = np.zeros(raw_trace.size, dtype=np.uint8)
    if spike_idx_arr.size:
        spike_trace[spike_idx_arr] = 1

    payload = {}
    if isinstance(original_payload, dict):
        payload.update(original_payload)
    payload.update({
        "spike_indices": spike_idx_arr.astype(np.int64),
        "spike_trace": spike_trace,
        "raw_trace": masked_raw_trace,
        "raw_trace_unmasked": raw_trace,
        "valid_voltage_mask": vol_mask.astype(bool),
        "invalid_voltage_mask_is_nan": True,
        "coordinate_system": "full_voltage",
        "index_reference": "volTraceDF.csv",
        "source_spike_file": str(source_path),
        "source_coordinate_system": info.get("coordinate_system_in", "unknown"),
        "source_payload_trace_len": info.get("payload_trace_len"),
        "resolved_at": datetime.now().isoformat(timespec="seconds"),
        "resolver": "spike_index_utils.save_full_voltage_spike_files",
    })

    written = {}
    if write_spikeidxfinal:
        spike_csv = os.path.join(cell_folder, "SpikeIdxFinal.csv")
        pd.DataFrame(spike_idx_arr.astype(np.int64), columns=["spike_idx"]).to_csv(spike_csv, index=False)
        written["SpikeIdxFinal.csv"] = spike_csv

    base_name = "final_spikes.pkl" if not name else f"final_spikes_{name}.pkl"
    stem, ext = os.path.splitext(base_name)

    if write_fullvol_pkl:
        fullvol_pkl = os.path.join(cell_folder, f"{stem}_fullVol{ext}")
        with open(fullvol_pkl, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        written["fullVol_pkl"] = fullvol_pkl

    if overwrite_final_spikes_pkl:
        target_pkl = os.path.join(cell_folder, base_name)
        if os.path.exists(target_pkl) and backup_existing:
            backup_path = target_pkl + ".backup_before_fullVol_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(target_pkl, backup_path)
            written["backup"] = backup_path
        with open(target_pkl, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        written["overwritten_final_spikes_pkl"] = target_pkl

    result = dict(info)
    result.update({
        "cell_folder": cell_folder,
        "source_path": source_path,
        "n_spikes_saved": int(spike_idx_arr.size),
        "n_vol": int(raw_trace.size),
        "written": written,
    })
    return result
