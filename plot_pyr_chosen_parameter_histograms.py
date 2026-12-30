"""Plot distributions of chosen complex-spike parameters for Pyr cells.

Usage:
    python plot_pyr_chosen_parameter_histograms.py Z:\path\to\pyr_final.csv
    python plot_pyr_chosen_parameter_histograms.py pyr_final.csv --path-column cell_path
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Optional: paste your pyr_final CSV path here, then run the file without arguments.
PYR_FINAL_CSV = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\pyrAll.csv"
DEFAULT_OUTPUT_DIR = Path(r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\Pyr\controls")


PATH_COLUMN_CANDIDATES = (
    "cell_path", "path", "folder", "folder_path", "cell_folder", "pathpyr", "link"
)

PARAMETERS = (
    ("simple_threshold_cs", "Simple thresh CS", ("simple_threshold_cs", "ST_cs", "threshold_CS"), np.nan),
    ("cs_height_threshold", "CS Height Thresh", ("threshold", "cs_height_threshold"), np.nan),
    ("cb_amp_threshold", "CB Amp Thresh", ("cb_amp_threshold",), np.nan),
    ("cb_duration_threshold", "CB Duration (ms)", ("cb_duration_threshold",), np.nan),
    ("minimum_spikes", "Minimum spikes", ("min_num_spikes", "minimum_spikes", "min_spikes"), 2.0),
)


class NumpyCompatibilityUnpickler(pickle.Unpickler):
    """Load NumPy-2 PKLs in environments where NumPy still uses numpy.core."""

    def find_class(self, module, name):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def choose_path_column(table, requested=None):
    if requested:
        if requested not in table.columns:
            raise KeyError(f"Path column {requested!r} not found. Columns: {list(table.columns)}")
        return requested
    lower_to_original = {str(column).strip().lower(): column for column in table.columns}
    for candidate in PATH_COLUMN_CANDIDATES:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    raise KeyError(
        "Could not identify the cell-path column. Use --path-column. "
        f"Columns: {list(table.columns)}"
    )


def find_detection_pkl(cell_path):
    path = Path(str(cell_path).strip().strip('"'))
    if path.is_file() and path.suffix.lower() == ".pkl":
        return path
    if path.is_file():
        path = path.parent
    exact_names = (
        "spike_detection_refined_new.pkl",
        "spike_classification_summary_new.pkl",
    )
    for name in exact_names:
        candidate = path / name
        if candidate.is_file():
            return candidate
    candidates = sorted(
        path.glob("spike_detection_refined_new*.pkl"),
        key=lambda candidate: candidate.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No spike_detection_refined_new*.pkl in {path}")


def extract_detection_params(data):
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("detection_params"), dict):
        return data["detection_params"]
    spike_data = data.get("spike_data")
    if isinstance(spike_data, dict) and isinstance(spike_data.get("detection_params"), dict):
        return spike_data["detection_params"]
    if isinstance(data.get("params"), dict):
        return data["params"]
    return None


def first_numeric(params, aliases, fallback):
    for key in aliases:
        if key not in params:
            continue
        try:
            value = float(params[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value, key
    return float(fallback), "pipeline_fixed_default" if np.isfinite(fallback) else "missing"


def load_parameter_table(csv_path, path_column=None):
    source = pd.read_csv(csv_path)
    selected_path_column = choose_path_column(source, path_column)
    records = []
    skipped = []
    seen_paths = set()

    for row_index, raw_path in source[selected_path_column].items():
        if pd.isna(raw_path) or not str(raw_path).strip():
            skipped.append({"csv_row": int(row_index), "cell_path": "", "reason": "empty path"})
            continue
        cell_path = str(raw_path).strip()
        normalized = str(Path(cell_path))
        if normalized.lower() in seen_paths:
            continue
        seen_paths.add(normalized.lower())
        try:
            pkl_path = find_detection_pkl(cell_path)
            with pkl_path.open("rb") as handle:
                data = NumpyCompatibilityUnpickler(handle).load()
            params = extract_detection_params(data)
            if params is None:
                raise KeyError("detection_params not found in PKL")
            record = {"cell_path": cell_path, "pkl_path": str(pkl_path)}
            for output_key, _title, aliases, fallback in PARAMETERS:
                value, source_key = first_numeric(params, aliases, fallback)
                record[output_key] = value
                record[output_key + "_source"] = source_key
            records.append(record)
        except Exception as exc:
            skipped.append({"csv_row": int(row_index), "cell_path": cell_path, "reason": str(exc)})

    return pd.DataFrame(records), pd.DataFrame(skipped), selected_path_column


def histogram_bins(values):
    unique = np.unique(values)
    if unique.size == 1:
        value = float(unique[0])
        return np.array([value - 0.5, value + 0.5])
    if unique.size <= 15:
        midpoints = (unique[:-1] + unique[1:]) / 2
        left = unique[0] - (midpoints[0] - unique[0])
        right = unique[-1] + (unique[-1] - midpoints[-1])
        return np.concatenate([[left], midpoints, [right]])
    return min(20, max(5, int(np.ceil(np.sqrt(values.size)))))


def plot_histograms(parameter_table, output_path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (column, title, _aliases, _fallback) in zip(axes.flat, PARAMETERS):
        values = pd.to_numeric(parameter_table[column], errors="coerce").to_numpy(float)
        values = values[np.isfinite(values)]
        if values.size:
            axis.hist(values, bins=histogram_bins(values), color="#2878B5", edgecolor="black", alpha=0.82)
            axis.axvline(np.median(values), color="#D62728", linestyle="--", linewidth=1.7,
                         label=f"median={np.median(values):g}")
            axis.legend(frameon=False, fontsize=9)
        else:
            axis.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(title)
        axis.set_xlabel("Chosen value")
        axis.set_ylabel("Number of cells")
        axis.grid(axis="y", alpha=0.20)
        axis.text(0.98, 0.95, f"n={values.size}", ha="right", va="top", transform=axis.transAxes)
    axes.flat[-1].axis("off")
    fig.suptitle(f"Pyr complex-spike detection parameters (n={len(parameter_table)} cells)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="pyr_final CSV database")
    parser.add_argument("--path-column", default=None, help="CSV column containing each cell folder/path")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path")
    args = parser.parse_args()

    csv_input = args.csv if args.csv is not None else (Path(PYR_FINAL_CSV) if PYR_FINAL_CSV else None)
    if csv_input is None:
        parser.error("Provide the pyr_final CSV argument or set PYR_FINAL_CSV at the top of the file")
    csv_path = csv_input.resolve()
    output_path = args.output or (DEFAULT_OUTPUT_DIR / (csv_path.stem + "_chosen_parameter_histograms.png"))
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    parameter_table, skipped, selected_column = load_parameter_table(csv_path, args.path_column)
    if parameter_table.empty:
        if not skipped.empty:
            print(skipped.to_string(index=False))
        raise RuntimeError("No cell parameter PKLs could be loaded")

    extracted_path = output_path.with_name(output_path.stem + "_values.csv")
    skipped_path = output_path.with_name(output_path.stem + "_skipped.csv")
    parameter_table.to_csv(extracted_path, index=False)
    skipped.to_csv(skipped_path, index=False)
    plot_histograms(parameter_table, output_path)

    print(f"Path column: {selected_column}")
    print(f"Loaded cells: {len(parameter_table)}")
    print(f"Skipped rows: {len(skipped)}")
    print(f"Figure: {output_path}")
    print(f"Values: {extracted_path}")
    print(f"Skipped: {skipped_path}")


if __name__ == "__main__":
    main()
