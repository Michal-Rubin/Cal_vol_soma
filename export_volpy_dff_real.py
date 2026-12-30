import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd


DEFAULT_DB_PATH = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrLowFR.csv"
DEFAULT_OUTPUT_NAME = "VolTraceDFReal.csv"
DEFAULT_SUMMARY_NAME = "VolTraceDFReal_export_summary.csv"


def _install_numpy_pickle_compat():
    """Allow old pickles saved with numpy._core to load on older NumPy installs."""
    try:
        try:
            import numpy._core as numpy_core
        except Exception:
            import numpy.core as numpy_core

        sys.modules.setdefault("numpy._core", numpy_core)
        if hasattr(numpy_core, "multiarray"):
            sys.modules.setdefault("numpy._core.multiarray", numpy_core.multiarray)
        if hasattr(numpy_core, "numeric"):
            sys.modules.setdefault("numpy._core.numeric", numpy_core.numeric)
    except Exception:
        pass


def _read_bool_mask_csv(path, expected_len):
    if not os.path.isfile(path):
        return None
    try:
        vals = pd.read_csv(path).to_numpy().ravel()
    except Exception:
        vals = pd.read_csv(path, header=None).to_numpy().ravel()
    if vals.size != int(expected_len):
        return None
    if vals.dtype == bool:
        return vals.astype(bool)
    txt = np.asarray(vals).astype(str)
    if np.all(np.isin(np.char.lower(txt), ["true", "false"])):
        return np.char.lower(txt) == "true"
    num = pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy()
    if np.all(np.isfinite(num)):
        return num.astype(bool)
    return None


def _load_output_pickle(path):
    _install_numpy_pickle_compat()
    with open(path, "rb") as f:
        return pickle.load(f)


def export_volpy_dff_real(
    db_path=DEFAULT_DB_PATH,
    output_name=DEFAULT_OUTPUT_NAME,
    summary_name=DEFAULT_SUMMARY_NAME,
    apply_mask=True,
    overwrite=True,
):
    db = pd.read_csv(db_path)
    if "Link" not in db.columns:
        raise ValueError(f"DB must contain a 'Link' column: {db_path}")

    rows = []
    for row_idx, cell_path in enumerate(db["Link"].dropna().astype(str), start=1):
        cell_path = cell_path.strip()
        pkl_path = os.path.join(cell_path, "output_data.pkl")
        out_path = os.path.join(cell_path, output_name)

        rec = {
            "row": row_idx,
            "cell_path": cell_path,
            "output_path": out_path,
            "status": "unknown",
            "n_frames": np.nan,
            "n_masked_nan": 0,
            "reason": "",
        }

        if not os.path.isdir(cell_path):
            rec.update(status="skipped", reason="missing_cell_folder")
            rows.append(rec)
            continue
        if not os.path.isfile(pkl_path):
            rec.update(status="skipped", reason="missing_output_data_pkl")
            rows.append(rec)
            continue
        if os.path.isfile(out_path) and not overwrite:
            rec.update(status="skipped", reason="output_exists")
            rows.append(rec)
            continue

        try:
            payload = _load_output_pickle(pkl_path)
            if "dFF" not in payload:
                rec.update(status="skipped", reason="missing_dFF_key")
                rows.append(rec)
                continue

            dff = np.asarray(payload["dFF"], dtype=float).ravel()
            rec["n_frames"] = int(dff.size)
            if dff.size == 0:
                rec.update(status="skipped", reason="empty_dFF")
                rows.append(rec)
                continue

            if apply_mask:
                mask = _read_bool_mask_csv(os.path.join(cell_path, "volMask.csv"), dff.size)
                if mask is not None:
                    dff = dff.copy()
                    # In these cell folders volMask=True means a valid recorded frame.
                    # Frames where volMask=False are masked/bad and should become NaN.
                    dff[~mask] = np.nan
                    rec["n_masked_nan"] = int(np.sum(~mask))

            pd.DataFrame({"trace": dff}).to_csv(out_path, index=False)
            rec.update(status="saved", reason="ok")
        except Exception as exc:
            rec.update(status="error", reason=f"{type(exc).__name__}: {exc}")

        rows.append(rec)

    summary = pd.DataFrame(rows)
    summary_path = os.path.join(os.path.dirname(os.path.abspath(db_path)), summary_name)
    summary.to_csv(summary_path, index=False)
    return summary, summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Export VolPy output_data.pkl['dFF'] to VolTraceDFReal.csv for every PyrLowFR cell."
    )
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="CSV database path with a Link column.")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME, help="Output CSV filename saved inside each cell folder.")
    parser.add_argument("--summary-name", default=DEFAULT_SUMMARY_NAME, help="Summary CSV filename saved next to the DB.")
    parser.add_argument("--no-mask", action="store_true", help="Do not set volMask.csv=True frames to NaN.")
    parser.add_argument("--no-overwrite", action="store_true", help="Skip cells where output already exists.")
    args = parser.parse_args()

    summary, summary_path = export_volpy_dff_real(
        db_path=args.db,
        output_name=args.output_name,
        summary_name=args.summary_name,
        apply_mask=not args.no_mask,
        overwrite=not args.no_overwrite,
    )
    counts = summary["status"].value_counts(dropna=False).to_dict()
    print(f"Done. Summary saved to: {summary_path}")
    print(f"Status counts: {counts}")


if __name__ == "__main__":
    main()
