"""Interactive calcium-transient detection GUI + summary figures.

Mirrors the interaction pattern of `detect_peaks_interactive` / `detect_peaks_mad` in
`spikes_utils.py` (threshold-factor + min-distance sliders, live-updating overlay, MAD-based
threshold, nearby-peak collapsing) but applied to a calcium trace instead of a highpassed voltage
trace. `mad_threshold`, `collapse_nearby_peaks` below are self-contained copies of the same-named
functions from `spikes_utils.py` (that module isn't importable here -- it depends on a `utils`
package, e.g. `utils.db_utils`/`utils.suite2p_utils`, that doesn't exist in this repo) so this file
has no dependency on it.
"""

import os
import pickle

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# Same master cell list and precomputed FR/calcium pickle used throughout this repo's other SST
# notebooks (SST_calcium_claster3.ipynb, SST_FR_calcium_min_change.ipynb) -- kept as one place to
# edit if either ever moves.
SST_DB_PATH = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\SST_Final.csv"
CORRDICT_FILENAME = "corrDict_frSm0.05_calSm0.05.pkl"


def _highpass_filter(trace, fps, cutoff_hz, order=3):
    nyquist = fps / 2.0
    if cutoff_hz is None or cutoff_hz <= 0:
        return np.asarray(trace, dtype=float)
    if cutoff_hz >= nyquist:
        raise ValueError(f"cutoff_hz ({cutoff_hz}) must be < Nyquist ({nyquist:.1f} Hz)")
    b, a = butter(order, cutoff_hz / nyquist, btype="high")
    return filtfilt(b, a, trace)


def mad_threshold(trace, factor):
    # Same recipe as spikes_utils.py:mad_threshold -- robust median + factor*MAD, rather than
    # mean+factor*std, since calcium traces (like voltage spike traces) are dominated by a handful
    # of large positive excursions that would otherwise inflate a plain std-based threshold.
    median = float(np.median(trace))
    sigma = float(1.4826 * np.median(np.abs(trace - median)))
    return median + factor * sigma


def collapse_nearby_peaks(trace, peaks, window_frames):
    # Same recipe as spikes_utils.py:collapse_nearby_peaks -- when find_peaks returns more than
    # one local max within `window_frames` of each other, keep only the tallest.
    peaks = np.asarray(peaks, dtype=np.int32)
    if peaks.size == 0 or int(window_frames) <= 1:
        return peaks
    kept = []
    group = [int(peaks[0])]
    for peak in peaks[1:]:
        peak = int(peak)
        if peak - group[-1] < int(window_frames):
            group.append(peak)
        else:
            kept.append(max(group, key=lambda p: trace[p]))
            group = [peak]
    kept.append(max(group, key=lambda p: trace[p]))
    return np.asarray(kept, dtype=np.int32)


def compute_calcium_peaks(threshold_factor, min_distance, cal_trace, collapse_window=15):
    # Mirrors spikes_utils.py:compute_peaks, but with a MAD threshold (see mad_threshold above)
    # instead of mean+std -- more robust to the sparse, right-skewed shape of calcium transients.
    threshold = mad_threshold(cal_trace, threshold_factor)
    distance = None if int(min_distance) <= 0 else int(min_distance)
    initial_peaks, _ = find_peaks(cal_trace, height=threshold, distance=distance)
    return collapse_nearby_peaks(cal_trace, initial_peaks, collapse_window)


def detect_calcium_transients_interactive(
    cal_trace,
    bad_segments=None,
    fps_cal=30.0,
    threshold_factor=3.5,
    min_distance=30,
    highpass_cutoff_hz=None,
):
    """Interactive calcium-transient picker -- same shape as spikes_utils.detect_peaks_interactive.

    Two sliders (threshold factor x MAD, minimum peak distance in frames) live-update the detected
    peak overlay on the plotted trace. Close the window (or run non-interactively via
    `compute_calcium_peaks` directly, e.g. in a script/CI context) to get the final peaks back.

    Parameters
    ----------
    cal_trace : 1D array
        Calcium trace (raw, dF/F, or z-scored -- whatever you want the MAD threshold computed on).
    bad_segments : list[(start_frame, end_frame)], optional
        Shaded red spans to visually flag (e.g. masked/invalid frames) -- purely cosmetic here.
    fps_cal : float
        Calcium sampling rate, only used if `highpass_cutoff_hz` is set.
    threshold_factor, min_distance : float, int
        Initial slider values.
    highpass_cutoff_hz : float or None
        If set, a zero-phase Butterworth highpass (same recipe as spikes_utils._highpass_filter)
        is applied to the trace before detection/plotting, to remove slow baseline drift
        (bleaching, slow F0 changes) that would otherwise bias the MAD threshold. Off by default
        since many dF/F traces are already baseline-corrected upstream (e.g. suite2p F_norm).

    Returns
    -------
    peaks_final : np.ndarray[int]
        Final detected transient-peak frame indices (into `cal_trace`, not the highpassed version).
    threshold_factor_final, min_distance_final : float, int
    """
    cal_trace = np.asarray(cal_trace, dtype=float).ravel()
    bad_segments = bad_segments or []
    trace_det = _highpass_filter(cal_trace, fps_cal, highpass_cutoff_hz)

    fig, ax = plt.subplots(figsize=(12, 4))
    plt.subplots_adjust(bottom=0.25)

    ax.plot(trace_det, lw=0.6, color="purple")
    ax.set_xlim(0, len(cal_trace))
    ax.set_title("Calcium transient detection (MAD threshold x factor, on trace shown)")

    for s, e in bad_segments:
        ax.axvspan(s, e, color="red", alpha=0.1)

    scat = ax.scatter([], [], c="black", s=14, zorder=5)

    ax_threshold_factor = plt.axes([0.2, 0.12, 0.55, 0.03])
    ax_min_distance = plt.axes([0.2, 0.06, 0.55, 0.03])
    ax_accept = plt.axes([0.82, 0.05, 0.12, 0.06])
    threshold_factor_slider = Slider(ax_threshold_factor, "Threshold factor (x MAD)", 0.5, 8.0,
                                      valinit=threshold_factor, valstep=0.1)
    min_distance_slider = Slider(ax_min_distance, "Min peak dist (frames)", 1, 300,
                                  valinit=min_distance, valstep=1)
    accept_button = Button(ax_accept, "Accept")

    peaks_final = np.array([], dtype=int)
    threshold_factor_final = threshold_factor
    min_distance_final = min_distance

    def update(val=None):
        nonlocal peaks_final, threshold_factor_final, min_distance_final
        threshold_factor_final = float(threshold_factor_slider.val)
        min_distance_final = int(min_distance_slider.val)
        peaks_final = compute_calcium_peaks(threshold_factor_final, min_distance_final, trace_det)
        if len(peaks_final) > 0:
            scat.set_offsets(np.c_[peaks_final, trace_det[peaks_final]])
        else:
            scat.set_offsets(np.empty((0, 2)))
        ax.set_title(f"Calcium transient detection -- {len(peaks_final)} detected "
                     "(adjust sliders, then click Accept to move to the next cell)")
        fig.canvas.draw_idle()

    threshold_factor_slider.on_changed(update)
    min_distance_slider.on_changed(update)
    update()

    # IMPORTANT: plt.show(block=True) is unreliable under %matplotlib qt inside Jupyter -- IPython's
    # own Qt event-loop integration can swallow matplotlib's internal blocking call, so the window
    # "shows" (or doesn't) and the call returns immediately without ever waiting for you. This repo's
    # own complex_spike_detection_9.ipynb / qixin_spike_detection_9.py hit exactly this and works
    # around it the same way: show non-blocking, then manually poll until the figure is actually
    # closed (by the window's X button, or the Accept button below).
    closed = {"done": False}

    def _mark_closed(_event=None):
        closed["done"] = True

    accept_button.on_clicked(_mark_closed)
    fig.canvas.mpl_connect("close_event", _mark_closed)

    plt.show(block=False)
    while plt.fignum_exists(fig.number) and not closed["done"]:
        plt.pause(0.05)
    if plt.fignum_exists(fig.number):
        plt.close(fig)

    return peaks_final, threshold_factor_final, min_distance_final


def _validate_cal_fr(cal_trace, fr_trace):
    cal_trace = np.asarray(cal_trace, dtype=float).ravel()
    fr_trace = np.asarray(fr_trace, dtype=float).ravel()
    if cal_trace.shape[0] != fr_trace.shape[0]:
        raise ValueError(
            f"cal_trace (n={cal_trace.shape[0]}) and fr_trace (n={fr_trace.shape[0]}) must be the "
            "same length -- pass FR already resampled onto the calcium time axis/sample rate "
            "(e.g. this repo's corrDict_frSm*_calSm*.pkl 'fr_on_ca')."
        )
    return cal_trace, fr_trace


def plot_transients_grid(cal_trace, fr_trace, peaks, fps_cal, window_s=5.0, ncols=4, save_path=None, show=True):
    """One subplot per detected transient: calcium (purple, left axis) + FR (blue, right axis),
    +/-window_s around each peak. Transients too close to a recording edge for a full window are
    dropped (reported via a printed warning, not silently)."""
    cal_trace, fr_trace = _validate_cal_fr(cal_trace, fr_trace)
    peaks = np.asarray(peaks, dtype=int).ravel()
    half_window = int(round(window_s * fps_cal))
    t_rel = np.arange(-half_window, half_window + 1) / fps_cal

    valid_peaks = [p for p in peaks if p - half_window >= 0 and p + half_window < len(cal_trace)]
    n_dropped = len(peaks) - len(valid_peaks)
    if n_dropped:
        print(f"[WARN] dropped {n_dropped}/{len(peaks)} transient(s) too close to a recording edge "
              f"for a +/-{window_s:g}s window")
    n = len(valid_peaks)
    if n == 0:
        raise ValueError("No transients have a full +/-window_s window within the recording.")

    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)

    for i, peak in enumerate(valid_peaks):
        r, c = divmod(i, ncols)
        ax_cal = axes[r][c]
        ax_fr = ax_cal.twinx()
        cal_seg = cal_trace[peak - half_window: peak + half_window + 1]
        fr_seg = fr_trace[peak - half_window: peak + half_window + 1]
        ax_cal.plot(t_rel, cal_seg, color="purple", lw=1.3)
        ax_fr.plot(t_rel, fr_seg, color="blue", lw=1.0, alpha=0.85)
        ax_cal.axvline(0, color="black", lw=0.6, linestyle=":")
        ax_cal.set_title(f"transient {i + 1} (frame {peak})", fontsize=9)
        ax_cal.tick_params(axis="y", labelcolor="purple", labelsize=7)
        ax_fr.tick_params(axis="y", labelcolor="blue", labelsize=7)
        if c == 0:
            ax_cal.set_ylabel("calcium", color="purple", fontsize=8)
        if c == ncols - 1:
            ax_fr.set_ylabel("FR (Hz)", color="blue", fontsize=8)
        if r == nrows - 1:
            ax_cal.set_xlabel("time from peak (s)", fontsize=8)

    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].axis("off")

    fig.suptitle(f"Detected calcium transients (n={n}), +/-{window_s:g}s window -- "
                 "calcium=purple, FR=blue", y=1.0)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_mean_transient(cal_trace, fr_trace, peaks, fps_cal, window_s=5.0, save_path=None, show=True):
    """Mean calcium transient + mean FR across all detected transients (dual axis, purple/blue),
    with every individual transient's trace shown faintly (alpha=0.15) in the background."""
    cal_trace, fr_trace = _validate_cal_fr(cal_trace, fr_trace)
    peaks = np.asarray(peaks, dtype=int).ravel()
    half_window = int(round(window_s * fps_cal))
    t_rel = np.arange(-half_window, half_window + 1) / fps_cal

    cal_snips, fr_snips = [], []
    for p in peaks:
        lo, hi = p - half_window, p + half_window + 1
        if lo < 0 or hi > len(cal_trace):
            continue
        cal_snips.append(cal_trace[lo:hi])
        fr_snips.append(fr_trace[lo:hi])
    n_dropped = len(peaks) - len(cal_snips)
    if n_dropped:
        print(f"[WARN] dropped {n_dropped}/{len(peaks)} transient(s) too close to a recording edge "
              f"for a +/-{window_s:g}s window")
    if not cal_snips:
        raise ValueError("No transients have a full +/-window_s window within the recording.")
    cal_snips = np.vstack(cal_snips)
    fr_snips = np.vstack(fr_snips)

    fig, ax_cal = plt.subplots(figsize=(7, 5))
    ax_fr = ax_cal.twinx()

    for seg in cal_snips:
        ax_cal.plot(t_rel, seg, color="purple", lw=0.8, alpha=0.15)
    for seg in fr_snips:
        ax_fr.plot(t_rel, seg, color="blue", lw=0.8, alpha=0.15)

    (line_cal,) = ax_cal.plot(t_rel, cal_snips.mean(axis=0), color="purple", lw=2.5,
                               label=f"mean calcium (n={len(cal_snips)})")
    (line_fr,) = ax_fr.plot(t_rel, fr_snips.mean(axis=0), color="blue", lw=2.5,
                             label=f"mean FR (n={len(fr_snips)})")

    ax_cal.axvline(0, color="black", lw=0.8, linestyle=":")
    ax_cal.set_xlabel("time from transient peak (s)")
    ax_cal.set_ylabel("calcium", color="purple")
    ax_fr.set_ylabel("FR (Hz)", color="blue")
    ax_cal.tick_params(axis="y", labelcolor="purple")
    ax_fr.tick_params(axis="y", labelcolor="blue")
    ax_cal.set_title(f"Mean calcium transient and mean FR (n={len(cal_snips)} transients)\n"
                      "individual transients shown faintly")
    ax_cal.legend(handles=[line_cal, line_fr], frameon=False, loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def list_sst_cells(db_path=SST_DB_PATH):
    """Print every row of SST_Final.csv with its index, so you can pick `cell_index` below by
    eye (mouse/hemisphere/fov/cell/date) instead of guessing a row number blind."""
    db = pd.read_csv(db_path)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(db[["Link", "Imaging_Date", "brainState", "CALsr"]])
    return db


def load_cell_traces(cell_index=None, folder=None, db_path=SST_DB_PATH, corrdict_filename=CORRDICT_FILENAME,
                      verbose=True):
    """Load (calcium, FR, fps) for one SST cell, straight from the same DB csv and precomputed
    pickle used everywhere else in this repo -- pass either `cell_index` (a row number into
    SST_Final.csv, see `list_sst_cells()`) or `folder` (the cell's full path) directly.

    Prints exactly which file it read from and basic sanity numbers (set verbose=False to silence
    this for batch loops over many cells), so you can SEE it matched the cell you intended rather
    than assuming it.
    """
    if (cell_index is None) == (folder is None):
        raise ValueError("pass exactly one of cell_index or folder")

    db = pd.read_csv(db_path)
    if cell_index is not None:
        if not (0 <= cell_index < len(db)):
            raise IndexError(f"cell_index {cell_index} out of range -- SST_Final.csv has {len(db)} rows (0..{len(db)-1})")
        row = db.iloc[cell_index]
        folder = str(row["Link"])
        if verbose:
            print(f"[DB] SST_Final.csv row {cell_index}: Link={folder}")
    else:
        matches = db.index[db["Link"].astype(str).str.lower() == str(folder).lower()]
        if verbose:
            print(f"[DB] folder matched {len(matches)} row(s) in SST_Final.csv at index {list(matches)}"
                  if len(matches) else "[WARN] this folder was not found in SST_Final.csv at all -- "
                                        "double check the path, or that the DB is up to date")

    pkl_path = os.path.join(folder, corrdict_filename)
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(
            f"{pkl_path} not found -- this cell may not have the precomputed FR/calcium pickle yet "
            "(run the corrDict-building step from SST_corr_analsys.ipynb for it first)."
        )
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    t_ca = np.asarray(d["t_ca"], dtype=float)
    ca_trace = np.asarray(d["ca_used"], dtype=float)
    fr_trace = np.asarray(d["fr_on_ca"], dtype=float)
    fps = 1.0 / float(np.median(np.diff(t_ca)))

    if verbose:
        print(f"[LOADED] {pkl_path}")
        print(f"  n_samples={len(ca_trace)}  fps={fps:.3f} Hz  "
              f"duration={d.get('recording_duration_s', t_ca[-1] - t_ca[0]):.1f} s")
        print(f"  calcium: {np.sum(~np.isfinite(ca_trace))} non-finite samples  "
              f"FR: {np.sum(~np.isfinite(fr_trace))} non-finite samples")

    return ca_trace, fr_trace, fps, folder


def run_all_cells(threshold_factor=3.0, min_distance_s=1.0, window_s=5.0, highpass_cutoff_hz=None,
                   db_path=SST_DB_PATH, out_dir=None, save_figures=True):
    """Batch mode: detect transients across EVERY cell in SST_Final.csv using one FIXED
    (threshold_factor, min_distance) pair -- no sliders, no per-cell tuning.

    Only use this after first checking, via `detect_calcium_transients_interactive`, that these
    fixed settings look reasonable on a handful of representative cells (a few fast-firing, a few
    slow-firing). One global threshold will not be equally good for every cell; this trades
    per-cell precision for being able to process all 82 cells in one run.

    Saves (if out_dir is given):
      - <out_dir>/cell###_grid.png and cell###_mean.png per cell with >=1 transient (unless
        save_figures=False)
      - <out_dir>/all_cells_transients.csv -- one row per detected transient
      - <out_dir>/all_cells_transient_counts.csv -- one row per cell (including 0-transient cells)

    Returns (transients_df, counts_df).
    """
    db = pd.read_csv(db_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_rows, per_cell_counts = [], []
    for idx, row in db.iterrows():
        folder = str(row["Link"])
        try:
            ca, fr, fps, folder = load_cell_traces(folder=folder, db_path=db_path, verbose=False)
        except Exception as e:
            print(f"[SKIP] row {idx} ({folder}): {e}")
            per_cell_counts.append({"row_index": idx, "folder": folder, "n_transients": np.nan,
                                     "error": str(e)})
            continue

        trace_det = _highpass_filter(ca, fps, highpass_cutoff_hz)
        min_distance = max(1, int(round(min_distance_s * fps)))
        peaks = compute_calcium_peaks(threshold_factor, min_distance, trace_det)

        per_cell_counts.append({"row_index": idx, "folder": folder, "n_transients": len(peaks), "error": ""})
        for p in peaks:
            all_rows.append({"row_index": idx, "folder": folder, "peak_frame": int(p),
                              "peak_time_s": float(p / fps)})

        if save_figures and out_dir and len(peaks) > 0:
            stem = f"cell{idx:03d}"
            try:
                plot_transients_grid(ca, fr, peaks, fps, window_s=window_s, show=False,
                                      save_path=os.path.join(out_dir, f"{stem}_grid.png"))
                plot_mean_transient(ca, fr, peaks, fps, window_s=window_s, show=False,
                                     save_path=os.path.join(out_dir, f"{stem}_mean.png"))
            except Exception as e:
                print(f"[WARN] row {idx} ({folder}): figure generation failed: {e}")

    transients_df = pd.DataFrame(all_rows)
    counts_df = pd.DataFrame(per_cell_counts)
    n_ok = int(counts_df["n_transients"].notna().sum())
    print(f"Processed {n_ok}/{len(db)} cells ({len(db) - n_ok} skipped), "
          f"{len(transients_df)} total transients detected "
          f"(threshold_factor={threshold_factor}, min_distance={min_distance_s:g}s)")
    print(counts_df["n_transients"].describe())

    if out_dir:
        transients_csv = os.path.join(out_dir, "all_cells_transients.csv")
        counts_csv = os.path.join(out_dir, "all_cells_transient_counts.csv")
        transients_df.to_csv(transients_csv, index=False)
        counts_df.to_csv(counts_csv, index=False)
        print("[SAVED]", transients_csv)
        print("[SAVED]", counts_csv)

    return transients_df, counts_df


CALCIUM_TRANSIENTS_PKL_NAME = "calcium_transients.pkl"


def run_all_cells_interactive(db_path=SST_DB_PATH, start_index=0, pkl_name=CALCIUM_TRANSIENTS_PKL_NAME,
                               window_s=5.0, save_figures=True, skip_existing=True,
                               initial_threshold_factor=3.5, initial_min_distance=30):
    """Loop through every cell in SST_Final.csv, opening the SLIDER GUI separately for each one --
    you pick threshold_factor/min_distance by eye per cell, nothing is fixed globally. After you
    close each cell's GUI window, that cell's result is saved as a .pkl **inside that cell's own
    folder** (same convention as this repo's other per-cell files: final_spikes.pkl,
    corrDict_frSm*_calSm*.pkl, etc. -- one small file living alongside the raw data it came from,
    not a centralized output folder).

    File saved per cell: ``<cell_folder>/calcium_transients.pkl`` (name set by `pkl_name`),
    containing a dict:
        {folder, row_index, peaks, threshold_factor, min_distance, fps, window_s, n_transients}

    Parameters
    ----------
    start_index : int
        Row to start from (0-based into SST_Final.csv) -- useful to resume partway through.
    skip_existing : bool
        If True (default), a cell that already has `pkl_name` in its folder is skipped without
        opening its GUI -- lets you stop and resume a long tuning session across multiple sittings
        without redoing cells you already picked thresholds for. Set False to re-do every cell.
    initial_threshold_factor, initial_min_distance : float, int
        Starting slider positions for EVERY cell's GUI (each cell's own window still lets you move
        them before closing) -- carried over from the previous cell's final choice as you go, so
        after the first cell or two you're usually just nudging, not starting from scratch.

    Close each cell's plot window to move on to the next cell; there is no way to batch this part --
    it's one window per cell, by design, so you can actually look at each trace.
    """
    db = pd.read_csv(db_path)
    thr_factor, min_dist = initial_threshold_factor, initial_min_distance

    for idx in range(start_index, len(db)):
        folder = str(db.iloc[idx]["Link"])
        out_pkl = os.path.join(folder, pkl_name)
        if skip_existing and os.path.isfile(out_pkl):
            print(f"[SKIP] row {idx}/{len(db)-1} already has {pkl_name}: {folder}")
            continue

        try:
            ca, fr, fps, folder = load_cell_traces(folder=folder, db_path=db_path, verbose=False)
        except Exception as e:
            print(f"[SKIP] row {idx}/{len(db)-1} ({folder}): {e}")
            continue

        print(f"\n=== Cell {idx}/{len(db)-1}: {folder} ===  (close the plot window to continue)")
        peaks, thr_factor, min_dist = detect_calcium_transients_interactive(
            ca, fps_cal=fps, threshold_factor=thr_factor, min_distance=min_dist)

        result = {
            "folder": folder, "row_index": int(idx), "peaks": np.asarray(peaks, dtype=int),
            "threshold_factor": float(thr_factor), "min_distance": int(min_dist),
            "fps": float(fps), "window_s": float(window_s), "n_transients": int(len(peaks)),
        }
        with open(out_pkl, "wb") as f:
            pickle.dump(result, f)
        print(f"[SAVED] {out_pkl}  ({len(peaks)} transients, threshold_factor={thr_factor}, min_distance={min_dist})")

        if save_figures and len(peaks) > 0:
            try:
                plot_transients_grid(ca, fr, peaks, fps, window_s=window_s, show=False,
                                      save_path=os.path.join(folder, "calcium_transients_grid.png"))
                plot_mean_transient(ca, fr, peaks, fps, window_s=window_s, show=False,
                                     save_path=os.path.join(folder, "calcium_transients_mean.png"))
            except Exception as e:
                print(f"[WARN] figure generation failed for row {idx} ({folder}): {e}")

    print("\nDone. Re-run with skip_existing=True (default) to resume if you stopped partway, or "
          "skip_existing=False to redo every cell from scratch.")


def load_saved_transients(folder, pkl_name=CALCIUM_TRANSIENTS_PKL_NAME):
    """Read back one cell's saved result from `run_all_cells_interactive` -- the dict described
    in that function's docstring."""
    path = os.path.join(folder, pkl_name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found -- has this cell been processed yet?")
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # Minimal end-to-end example. Run this file directly (`python calcium_transient_gui.py`) from
    # an environment with a GUI-capable matplotlib backend (e.g. a normal desktop Python, or a
    # Jupyter cell with `%matplotlib qt` / `%matplotlib widget` first -- NOT a headless terminal).
    ca, fr, fps, folder = load_cell_traces(cell_index=0)  # or: load_cell_traces(folder=r"...\cell1")

    peaks, thr_factor, min_dist = detect_calcium_transients_interactive(ca, fps_cal=fps)
    print(f"Final settings used: threshold_factor={thr_factor}, min_distance={min_dist}, "
          f"{len(peaks)} transients detected")

    if len(peaks) > 0:
        plot_transients_grid(ca, fr, peaks, fps, window_s=5.0)
        plot_mean_transient(ca, fr, peaks, fps, window_s=5.0)
