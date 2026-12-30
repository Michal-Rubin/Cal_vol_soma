import argparse
import glob
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd


VOL_SR = 500.0
CHUNK_ORDER = ("m0", "r0", "m1", "r1")
PKL_PATTERNS = (
    "spike_detection_refined_new{suf}_rm_complex_highplateau.pkl",
    "spike_detection_refined_new{suf}_rm_complex_after_peak.pkl",
    "spike_detection_refined_new_plus_plateau{suf}.pkl",
)


def _read_csv_1d(path):
    df = pd.read_csv(path)
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() > 0:
            return s.to_numpy(float)
    df = pd.read_csv(path, header=None)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)


def _read_bool_mask(path, target_len):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    col = "mask" if "mask" in df.columns else df.columns[0]
    vals = df[col].to_numpy()
    mask = np.asarray([str(v).strip().lower() in {"true", "1", "yes", "y"} for v in vals], dtype=bool)
    if mask.size != int(target_len):
        return None
    return mask


def _find_full_trace(cell_folder, names):
    for name in names:
        path = cell_folder / name
        if path.exists():
            return _read_csv_1d(path), name
    return None, ""


def _find_chunk_pkl(cell_folder, suffix):
    for pattern in PKL_PATTERNS:
        path = cell_folder / pattern.format(suf=suffix)
        if path.exists():
            return path
    return None


def _offset_int_array(values, offset, keep_mask=None):
    arr = np.asarray(values, dtype=int).ravel()
    if arr.size == 0:
        return arr
    out = arr + int(offset)
    if keep_mask is not None:
        ok = (out >= 0) & (out < keep_mask.size) & keep_mask[out]
        out = out[ok]
    return np.unique(out.astype(int))


def _map_int_array(values, index_map, keep_mask=None):
    arr = np.asarray(values, dtype=int).ravel()
    index_map = np.asarray(index_map, dtype=int).ravel()
    if arr.size == 0 or index_map.size == 0:
        return np.array([], dtype=int)
    ok = (arr >= 0) & (arr < index_map.size)
    out = index_map[arr[ok]]
    out = out[out >= 0]
    if keep_mask is not None:
        keep_mask = np.asarray(keep_mask, dtype=bool).ravel()
        ok = (out >= 0) & (out < keep_mask.size) & keep_mask[out]
        out = out[ok]
    return np.unique(out.astype(int))


def _concat_unique(parts):
    arrays = [np.asarray(p, dtype=int).ravel() for p in parts if np.asarray(p).size > 0]
    if not arrays:
        return np.array([], dtype=int)
    return np.unique(np.concatenate(arrays).astype(int))


def _merge_frame_dict(dicts, index_maps, keys=("starts", "ends", "locs", "complex_bursts")):
    merged = {}
    for key in keys:
        parts = []
        for dct, index_map in zip(dicts, index_maps):
            if isinstance(dct, dict) and key in dct:
                parts.append(_map_int_array(dct.get(key, []), index_map))
        if parts:
            merged[key] = _concat_unique(parts)
    spike_indices = []
    for dct, index_map in zip(dicts, index_maps):
        if not isinstance(dct, dict):
            continue
        si = dct.get("spike_indices", [])
        if isinstance(si, (list, tuple)):
            spike_indices.extend([_map_int_array(x, index_map) for x in si])
    if spike_indices:
        merged["spike_indices"] = spike_indices
    return merged


def _map_scalar_frame(value, index_map):
    index_map = np.asarray(index_map, dtype=int).ravel()
    try:
        idx = int(value)
    except Exception:
        return value
    if 0 <= idx < index_map.size and int(index_map[idx]) >= 0:
        return int(index_map[idx])
    return value


def _merge_metric_list(dicts, index_maps):
    out = []
    frame_keys = {"start", "end", "first_spike", "last_spike", "peak", "peak_idx", "loc"}
    for items, index_map in zip(dicts, index_maps):
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                out.append(item)
                continue
            new = dict(item)
            for key in frame_keys:
                if key in new:
                    new[key] = _map_scalar_frame(new[key], index_map)
            out.append(new)
    return out


def _score_trace_match(full_values, segment_trace):
    full_values = np.asarray(full_values, dtype=float).ravel()
    segment_trace = np.asarray(segment_trace, dtype=float).ravel()
    if full_values.size != segment_trace.size or full_values.size == 0:
        return np.inf
    ok = np.isfinite(full_values) & np.isfinite(segment_trace)
    if not np.any(ok):
        return np.inf
    return float(np.nanmean(np.abs(full_values[ok] - segment_trace[ok])))


def _best_trace_mapping(full_trace, segment_trace, expected_start, expected_end=None, full_mask=None):
    full = np.asarray(full_trace, dtype=float).ravel()
    seg = np.asarray(segment_trace, dtype=float).ravel()
    if full.size == 0 or seg.size == 0 or seg.size > full.size:
        index_map = np.arange(int(expected_start), int(expected_start) + seg.size, dtype=int)
        index_map[(index_map < 0) | (index_map >= full.size)] = -1
        return index_map, int(expected_start), "fallback", np.nan
    expected_start = int(max(0, min(full.size - 1, expected_start)))
    if expected_end is None:
        expected_end = min(full.size - 1, expected_start + seg.size - 1)
    expected_end = int(max(expected_start, min(full.size - 1, expected_end)))
    lo = max(0, expected_start - 10)
    hi = min(full.size - 1, expected_start + 10)
    best = None
    for off in range(lo, hi + 1):
        if off + seg.size > full.size:
            continue
        index_map = np.arange(off, off + seg.size, dtype=int)
        score = _score_trace_match(full[index_map], seg)
        if best is None or score < best[3]:
            best = (index_map, int(off), "contiguous", score)

    if full_mask is not None:
        full_mask = np.asarray(full_mask, dtype=bool).ravel()
        end_lo = max(expected_start, expected_end - 10)
        end_hi = min(full.size - 1, expected_end + 10)
        for off in range(lo, hi + 1):
            for end in range(end_lo, end_hi + 1):
                if end < off:
                    continue
                valid = np.flatnonzero(full_mask[off : end + 1]) + int(off)
                if valid.size != seg.size:
                    continue
                score = _score_trace_match(full[valid], seg)
                if best is None or score < best[3]:
                    best = (valid.astype(int), int(off), "mask_compressed", score)

    return best if best is not None else (np.arange(expected_start, expected_start + seg.size, dtype=int), int(expected_start), "fallback", np.nan)


def _expected_intervals_from_changepoints(cell_folder):
    cp_path = cell_folder / "changepoint.csv"
    if not cp_path.exists():
        return {}
    try:
        cp = pd.read_csv(cp_path)
        vals = [int(v) for v in cp["trace"].dropna().astype(int).tolist()]
    except Exception:
        return {}
    if len(vals) < 3:
        return {}
    out = {"m0": (0, vals[0]), "r0": (vals[0], vals[1]), "m1": (vals[1], vals[2])}
    if len(vals) >= 4:
        out["r1"] = (vals[2], vals[3])
    return out


def merge_motor_chunks_to_full_pkl(
    cell_folder,
    out_name="spike_detection_refined_new_rm_complex_highplateau.pkl",
    overwrite=False,
):
    cell_folder = Path(cell_folder)
    out_path = cell_folder / out_name
    if out_path.exists() and not bool(overwrite):
        raise FileExistsError(f"{out_path} already exists; pass overwrite=True or --overwrite to replace it")
    full_vol, vol_source = _find_full_trace(cell_folder, ("volTraceDF.csv", "volTrace.csv", "Vm.csv"))
    full_cal, cal_source = _find_full_trace(cell_folder, ("calTraceNB.csv", "calTrace.csv", "calTraceDF.csv"))
    if full_vol is None or full_cal is None:
        raise FileNotFoundError(f"Missing full voltage/calcium trace in {cell_folder}")

    vol_mask = _read_bool_mask(cell_folder / "volMask.csv", len(full_vol))
    cal_mask = _read_bool_mask(cell_folder / "calMask.csv", len(full_cal))
    full_vol_masked = np.asarray(full_vol, dtype=float).copy()
    full_cal_masked = np.asarray(full_cal, dtype=float).copy()
    if vol_mask is not None:
        full_vol_masked[~vol_mask] = np.nan
    if cal_mask is not None:
        full_cal_masked[~cal_mask] = np.nan

    expected_intervals = _expected_intervals_from_changepoints(cell_folder)
    chunks = []
    suffixes = []
    index_maps = []
    mapping_meta = {}
    for suffix in CHUNK_ORDER:
        pkl_path = _find_chunk_pkl(cell_folder, suffix)
        if pkl_path is None:
            continue
        with open(pkl_path, "rb") as f:
            payload = pickle.load(f)
        seg_vol = np.asarray(payload.get("trace_vol", []), dtype=float).ravel()
        expected = expected_intervals.get(suffix)
        if expected is None:
            start = 0 if not index_maps else int(np.nanmax(index_maps[-1])) + 1
            end = min(len(full_vol) - 1, start + max(0, seg_vol.size - 1))
        else:
            start, end = expected
        index_map, offset, mode, score = _best_trace_mapping(
            full_vol,
            seg_vol,
            start,
            expected_end=end,
            full_mask=vol_mask,
        )
        chunks.append(payload)
        suffixes.append(suffix)
        index_maps.append(index_map)
        mapping_meta[suffix] = {
            "pkl": str(pkl_path),
            "mapping_mode": str(mode),
            "full_start": int(offset),
            "full_min": int(np.nanmin(index_map[index_map >= 0])) if np.any(index_map >= 0) else -1,
            "full_max": int(np.nanmax(index_map[index_map >= 0])) if np.any(index_map >= 0) else -1,
            "local_len": int(index_map.size),
            "match_mean_abs": float(score) if np.isfinite(score) else np.nan,
        }
        print(f"{suffix}: {pkl_path.name} -> mode={mode}, start={offset}, match_mean_abs={score:.3g}")

    if not chunks:
        raise FileNotFoundError(f"No chunk PKLs found in {cell_folder}")

    spike_keys = (
        "input_spikes",
        "vm_simple_spikes",
        "vm_complex_spikes",
        "vm_all_spikes",
        "vm_simple_spikes_before_raw_threshold",
        "vm_simple_candidate_pool_before_raw_threshold",
    )
    merged = {
        "trace_vol": full_vol_masked,
        "trace_cal": full_cal_masked,
        "vm": full_vol_masked,
        "voltage_trace_source": vol_source,
        "calcium_trace_source": cal_source,
        "merged_from_chunk_pkls": [mapping_meta[s]["pkl"] for s in suffixes],
        "chunk_mapping": mapping_meta,
        "vol_mask_applied": bool(vol_mask is not None),
        "cal_mask_applied": bool(cal_mask is not None),
        "note": "Merged from chunk PKLs. Spikes outside chunk-covered intervals cannot be recovered without rerunning full-trace detection.",
    }

    for key in spike_keys:
        parts = [_map_int_array(c.get(key, []), index_map, keep_mask=vol_mask) for c, index_map in zip(chunks, index_maps)]
        merged[key] = _concat_unique(parts)

    if merged.get("vm_all_spikes", np.array([])).size == 0:
        merged["vm_all_spikes"] = _concat_unique([merged.get("vm_simple_spikes", []), merged.get("vm_complex_spikes", [])])

    merged["vm_burst_dict"] = _merge_frame_dict([c.get("vm_burst_dict", {}) for c in chunks], index_maps)
    merged["vm_plateaus_dict"] = _merge_frame_dict([c.get("vm_plateaus_dict", {}) for c in chunks], index_maps)
    merged["vm_burst_metrics"] = _merge_metric_list([c.get("vm_burst_metrics", []) for c in chunks], index_maps)

    removal_parts = []
    for c, index_map in zip(chunks, index_maps):
        h = c.get("highplateau_complex_removal", {})
        if isinstance(h, dict):
            removal_parts.append(_map_int_array(h.get("removed_spikes", []), index_map, keep_mask=vol_mask))
    merged["highplateau_complex_removal"] = {
        "removed_spikes": _concat_unique(removal_parts),
        "n_removed": int(_concat_unique(removal_parts).size) if removal_parts else 0,
        "source": "merged_chunk_highplateau_removal",
    }

    with open(out_path, "wb") as f:
        pickle.dump(merged, f)
    print(f"saved: {out_path}")
    print(
        "spikes:",
        "simple", int(np.asarray(merged.get("vm_simple_spikes", [])).size),
        "complex", int(np.asarray(merged.get("vm_complex_spikes", [])).size),
        "all", int(np.asarray(merged.get("vm_all_spikes", [])).size),
    )
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cell_folder", nargs="*", help="Cell folder(s) to merge")
    parser.add_argument("--csv", help="CSV with a Link column of cell folders")
    parser.add_argument("--out-name", default="spike_detection_refined_new_rm_complex_highplateau.pkl")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    folders = [Path(x) for x in args.cell_folder]
    if args.csv:
        df = pd.read_csv(args.csv)
        folders.extend(Path(str(x)) for x in df["Link"].dropna().tolist())
    folders = [f for f in folders if str(f).strip()]
    if not folders:
        raise SystemExit("Provide cell folder(s) or --csv")

    for folder in folders:
        try:
            print(f"\nMERGE {folder}")
            merge_motor_chunks_to_full_pkl(folder, out_name=args.out_name, overwrite=args.overwrite)
        except Exception as exc:
            print(f"[FAILED] {folder}: {exc}")


if __name__ == "__main__":
    main()
