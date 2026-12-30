# Cleaned export of complex_spike_detection_9.ipynb (code cells [0, 1, 3, 4, 5, 6]; outputs stripped). Original notebook unchanged.
# Methods_spike_detection

# %% ---- complex_spike_detection_9 cell 0 ----
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import importlib
import qixin_spike_detection_9
importlib.reload(qixin_spike_detection_9)
from qixin_spike_detection_9 import (
    V9Params, detect_spikes_v9, run_cell_v9, tune_v9_gui
)

print('V9 imports loaded')

# %% ---- complex_spike_detection_9 cell 1 ----
DB_CSV = r'Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\PyrAll.csv'
DB = pd.read_csv(DB_CSV)
if 'Link' not in DB.columns:
    raise KeyError(f'Missing Link column. Available columns: {list(DB.columns)}')
valid_rows = DB['Link'].notna()
pathPyr = DB.loc[valid_rows, 'Link'].astype(str).tolist()
AllCalSR = pd.to_numeric(DB.loc[valid_rows, 'CALsr'], errors='coerce').fillna(30.0).tolist() if 'CALsr' in DB.columns else [30.0] * len(pathPyr)
print(f'Loaded {len(pathPyr)} cell paths')

# %% ---- complex_spike_detection_9 cell 3 ----
import os
from qixin_spike_detection_9 import (
    merge_v9_simple_near_complex,
    cleanup_v9_complex_plateau_spikes,
)

CELL_PATH = (
    r'Z:/Adam-Lab-Shared/Data/Michal_Rubin/rugc41/l/20-08-25-ans/cell0'
)

pkl_path = os.path.join(
    CELL_PATH,
    "v9",
    "spike_detection_refined_new.pkl",
)

print("1. Merging simple spikes near complex events...")
merge_v9_simple_near_complex(
    pkl_path,
    merge_ms=20.0,
)

print("2. Cleaning complex-event post-peak spikes...")
cleanup_v9_complex_plateau_spikes(
    pkl_path,
    high_fraction=0.90,
)

print("Completed:", pkl_path)

# %% ---- complex_spike_detection_9 cell 4 ----
# V9_GUI_PARAMETER_HISTOGRAMS
# None uses every pathPyr cell with a saved final V9 PKL.
# Set to CELL_INDICES to summarize only the cells selected above.
HIST_CELL_INDICES = None
PARAMETER_HISTOGRAM_SAVE_PATH = r'E:\presentation\final_figure\Pyr\v9_gui_parameter_histograms.svg'  # e.g. r'E:\presentation\v9_gui_parameter_histograms.svg'

import pickle

GUI_PARAMETER_LABELS = {
    'k_complex': 'k complex',
    'k2_classify_complex': 'k2 classify complex',
    'm_inside': 'm inside',
    'l_outside': 'l outside',
    'r_outside_height': 'r outside height',
    'cb_duration_ms': 'Candidate duration (ms)',
}

indices_to_scan = (
    range(len(pathPyr)) if HIST_CELL_INDICES is None
    else [int(i) for i in HIST_CELL_INDICES]
)
parameter_rows = []
loaded_cell_count = 0

for cell_index in indices_to_scan:
    cell_path = str(pathPyr[cell_index])
    pkl_path = os.path.join(cell_path, OUTPUT_SUBFOLDER, 'spike_detection_refined_new.pkl')
    if not os.path.isfile(pkl_path):
        continue
    try:
        with open(pkl_path, 'rb') as handle:
            saved = pickle.load(handle)
        detection_params = saved.get('detection_params', {}) if isinstance(saved, dict) else {}
        chunks = detection_params.get('chunk_params', None)
        if not isinstance(chunks, list) or not chunks:
            chunks = [detection_params]
        cell_loaded = False
        for chunk_index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                continue
            row = {
                'cell_index': int(cell_index),
                'cell_path': cell_path,
                'chunk_index': int(chunk_index),
            }
            for name in GUI_PARAMETER_LABELS:
                row[name] = pd.to_numeric(chunk.get(name, np.nan), errors='coerce')
            if any(np.isfinite(row[name]) for name in GUI_PARAMETER_LABELS):
                parameter_rows.append(row)
                cell_loaded = True
        loaded_cell_count += int(cell_loaded)
    except Exception as exc:
        print(f'[WARN] could not read GUI parameters from {pkl_path}: {exc}')

v9_gui_parameter_table = pd.DataFrame(parameter_rows)
if v9_gui_parameter_table.empty:
    raise RuntimeError('No saved V9 GUI parameters found for the selected cells.')

fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
for ax, (name, label) in zip(axes.ravel(), GUI_PARAMETER_LABELS.items()):
    values = pd.to_numeric(v9_gui_parameter_table[name], errors='coerce').dropna().to_numpy(dtype=float)
    ax.hist(values, bins='auto', color='#4c78a8', edgecolor='white', linewidth=0.8)
    ax.set_title(label)
    ax.set_xlabel(label)
    ax.set_ylabel('Parameter chunks')
    ax.text(
        0.98, 0.95, f'n={values.size}\nmedian={np.median(values):g}',
        transform=ax.transAxes, ha='right', va='top', fontsize=9,
    )

fig.suptitle(f'V9 GUI parameters: {loaded_cell_count} cells, {len(v9_gui_parameter_table)} chunks')
if PARAMETER_HISTOGRAM_SAVE_PATH:
    fig.savefig(PARAMETER_HISTOGRAM_SAVE_PATH, bbox_inches='tight')
    print('Saved:', PARAMETER_HISTOGRAM_SAVE_PATH)
plt.show()
v9_gui_parameter_table

# %% ---- complex_spike_detection_9 cell 5 ----
# V9_MERGE_SIMPLE_NEAR_COMPLEX_ALL_PATHS
# For every CSV cell path, move a simple spike into a complex event when it is
# strictly less than 20 ms before/after an existing complex spike. The search
# is iterative, so the event can extend through additional nearby spikes.
# The PKL/HTML are updated, with a recoverable backup and CSV audit beside them.
from qixin_spike_detection_9 import merge_v9_simple_near_complex

V9_MERGE_MS = 20.0
V9_MERGE_CELL_INDICES = CELL_INDICES  # or, for example, [12, 32, 47]
V9_MERGE_OUTPUT_SUBFOLDER = "v9"
#V9_MERGE_OUTPUT_SUBFOLDER = globals().get('OUTPUT_SUBFOLDER', 'v9')
v9_merge_results = {}
for cell_path in pathPyr:
    pkl_path = os.path.join(cell_path, V9_MERGE_OUTPUT_SUBFOLDER, 'spike_detection_refined_new.pkl')
    if not os.path.exists(pkl_path):
        print(f'[SKIP missing V9 PKL] {pkl_path}')
        continue
    try:
        v9_merge_results.append(merge_v9_simple_near_complex(pkl_path, merge_ms=V9_MERGE_MS))
    except Exception as exc:
        print(f'[MERGE ERROR] {pkl_path}: {exc}')
print(f'V9 merge completed for {len(v9_merge_results)} PKLs')

# %% ---- complex_spike_detection_9 cell 6 ----
# V9_COMPLEX_EVENT_POSTPEAK_CLEANUP_ALL_PATHS
# Apply the COMPLEX_EVENT_POSTPEAK_CLEANUP_V1 high-plateau rule to every V9 PKL.
# The high plateau begins at the first 90%-of-event-amplitude crossing. Later
# plateau spikes are deleted while at least two complex spikes remain per event.
# The PKL/HTML are updated, with a recoverable backup and CSV audit beside them.
from qixin_spike_detection_9 import cleanup_v9_complex_plateau_spikes

V9_POSTPEAK_HIGH_FRACTION = 0.90
V9_POSTPEAK_CELL_INDICES = CELL_INDICES  # or, for example, [12, 32, 47]
V9_POSTPEAK_OUTPUT_SUBFOLDER = "v9"

v9_postpeak_results = {}
#V9_POSTPEAK_OUTPUT_SUBFOLDER = globals().get('OUTPUT_SUBFOLDER', 'v9')
#v9_postpeak_results = []
for cell_path in pathPyr:
    pkl_path = os.path.join(cell_path, V9_POSTPEAK_OUTPUT_SUBFOLDER, 'spike_detection_refined_new.pkl')
    if not os.path.exists(pkl_path):
        print(f'[SKIP missing V9 PKL] {pkl_path}')
        continue
    try:
        v9_postpeak_results.append(cleanup_v9_complex_plateau_spikes(
            pkl_path, high_fraction=V9_POSTPEAK_HIGH_FRACTION
        ))
    except Exception as exc:
        print(f'[POSTPEAK ERROR] {pkl_path}: {exc}')
print(f'V9 post-peak cleanup completed for {len(v9_postpeak_results)} PKLs')
