"""Memory-aware PCA/ICA worker used by PCA_ICA_HP_Michal_Raw.ipynb."""

import argparse
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.io import savemat
from scipy.ndimage import uniform_filter1d
from sklearn.decomposition import FastICA, PCA


def read_dimensions(xml_path):
    camera = ET.parse(xml_path).getroot().find(".//Camera")
    if camera is None:
        raise ValueError(f"Camera element not found in {xml_path}")
    return int(camera.attrib["height"]), int(camera.attrib["width"])


def iter_slices(length, chunk):
    for start in range(0, length, chunk):
        yield slice(start, min(start + chunk, length))


def save_component_grid(images, path, title, limit=20):
    count = min(limit, images.shape[0])
    fig, axes = plt.subplots(4, 5, figsize=(14, 10))
    for index, ax in enumerate(axes.flat):
        if index < count:
            ax.imshow(images[index], cmap="turbo")
            ax.set_title(str(index + 1))
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_trace_plot(traces, path, title, limit=20):
    shown = np.asarray(traces[:, :limit], dtype=np.float32)
    scale = np.nanpercentile(np.abs(shown), 99, axis=0)
    scale[scale == 0] = 1
    normalized = shown / scale
    offsets = np.arange(normalized.shape[1], dtype=np.float32) * 4
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.plot(normalized + offsets, linewidth=0.55)
    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_yticks(offsets)
    ax.set_yticklabels(np.arange(1, normalized.shape[1] + 1))
    ax.set_ylabel("Component")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def detrend_binned_movie_before_flip(binned, cfg):
    """Subtract exp baseline a*exp(-b*t)+c before ACE polarity flipping.

    This follows the detrend form used in SyncAndFoot.detrend_func, but avoids a
    slow nonlinear fit for every pixel by fitting b on the FOV-average trace and
    then solving each pixel's a/c by least squares.
    """
    n_frames, height, width = binned.shape
    pixels = height * width
    source = binned.reshape(n_frames, pixels)
    t = np.arange(n_frames, dtype=np.float64)
    mean_trace = np.asarray(np.nanmean(source, axis=1), dtype=np.float64)

    def exp_func(x, a, b, c):
        return a * np.exp(-b * x) + c

    p0 = [
        float(mean_trace[0] - mean_trace[-1]),
        float(cfg.get("detrend_exp_b0", 1 / 10000)),
        float(mean_trace[-1]),
    ]
    try:
        popt, _ = curve_fit(exp_func, t, mean_trace, p0=p0, maxfev=10000)
        b = float(max(popt[1], 1e-12))
    except Exception as exc:
        print(f"[WARN] global exponential detrend fit failed ({exc}); using b={p0[1]:g}", flush=True)
        b = float(p0[1])

    e = np.exp(-b * t).astype(np.float64)
    design = np.column_stack([e, np.ones_like(e)])
    pinv = np.linalg.pinv(design)
    pixel_chunk = int(cfg["filter_pixel_chunk"])
    keep_median = bool(cfg.get("detrend_keep_median", True))
    for pixel_slice in iter_slices(pixels, pixel_chunk):
        block = np.asarray(source[:, pixel_slice], dtype=np.float64)
        coef = pinv @ block
        baseline = design @ coef
        corrected = block - baseline
        if keep_median:
            corrected += np.nanmedian(baseline, axis=0, keepdims=True)
        source[:, pixel_slice] = corrected.astype(np.float32)
        print(
            f"Pre-flip exponential detrending pixels {pixel_slice.start + 1}-{pixel_slice.stop}/{pixels}",
            flush=True,
        )
    binned.flush()
    return b


def save_interactive_html(traces, path, title, limit=20):
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        from plotly.subplots import make_subplots
    except ImportError:
        trace_data = []
        component_count = min(limit, traces.shape[1])
        for index in range(component_count):
            values = np.asarray(traces[:, index], dtype=float)
            trace_data.append({
                "y": [None if not np.isfinite(value) else float(value) for value in values],
                "type": "scattergl", "mode": "lines", "name": f"IC {index + 1}",
                "line": {"width": 1},
                "xaxis": "x" if index == 0 else f"x{index + 1}",
                "yaxis": "y" if index == 0 else f"y{index + 1}",
            })
        layout = {
            "title": title,
            "height": max(900, 180 * component_count),
            "showlegend": False,
            "grid": {"rows": component_count, "columns": 1, "pattern": "independent", "roworder": "top to bottom"},
        }
        for index in range(component_count):
            yaxis_key = "yaxis" if index == 0 else f"yaxis{index + 1}"
            layout[yaxis_key] = {"title": f"IC {index + 1}"}
        xaxis_key = "xaxis" if component_count == 1 else f"xaxis{component_count}"
        layout[xaxis_key] = {"title": "Frame"}
        # Do not use old-style ``%`` interpolation here: the CSS values
        # ``100%`` and ``95vh`` otherwise make Python parse ``%;`` as a format
        # directive. Concatenation also leaves JavaScript braces untouched.
        html = (
            '<!doctype html><html><head><meta charset="utf-8">\n'
            '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head>\n'
            '<body><div id="plot" style="width:100%;height:95vh"></div><script>\n'
            'const data = ' + json.dumps(trace_data) + ';\n'
            'const layout = ' + json.dumps(layout) + ';\n'
            "Plotly.newPlot('plot', data, layout, {responsive: true});\n"
            '</script></body></html>'
        )
        Path(path).write_text(html, encoding="utf-8")
        print("Plotly Python is unavailable; saved interactive HTML using Plotly CDN", flush=True)
        return
    component_count = min(limit, traces.shape[1])
    fig = make_subplots(
        rows=component_count,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.008,
        subplot_titles=[f"IC {index + 1}" for index in range(component_count)],
    )
    for index in range(component_count):
        fig.add_trace(go.Scattergl(
            y=traces[:, index], mode="lines", name=f"IC {index + 1}",
            line={"width": 1}, showlegend=False,
        ), row=index + 1, col=1)
        fig.update_yaxes(title_text="Amplitude", row=index + 1, col=1)
    fig.update_xaxes(title_text="Frame", row=component_count, col=1)
    fig.update_layout(title=title, height=max(900, 180 * component_count), showlegend=False)
    pio.write_html(fig, file=str(path), auto_open=False, include_plotlyjs=True)


def kept_frame_indices(n_frames, exclude_ranges):
    """0-based frame indices left after removing inclusive [start, end] ranges."""
    keep = np.ones(n_frames, dtype=bool)
    for start, end in exclude_ranges or []:
        start, end = int(start), int(end)
        if start < 0 or end < start or end >= n_frames:
            raise ValueError(f"exclude_frame_ranges entry {[start, end]} must be inside [0, {n_frames - 1}]")
        keep[start:end + 1] = False
    if not keep.any():
        raise ValueError("exclude_frame_ranges removes every frame")
    return np.flatnonzero(keep)


def build_binned_movie(raw_path, height, width, n_frames, cfg, output_dir, kept_frames=None):
    bin_factor = int(cfg["bin_factor"])
    height_used = height - height % bin_factor
    width_used = width - width % bin_factor
    height_binned = height_used // bin_factor
    width_binned = width_used // bin_factor
    raw = np.memmap(raw_path, dtype="<u2", mode="r", shape=(n_frames, height, width))
    if kept_frames is None:
        kept_frames = np.arange(n_frames)
    n_frames = len(kept_frames)
    binned_path = output_dir / "_binned_float32.dat"
    binned = np.memmap(
        binned_path, dtype=np.float32, mode="w+",
        shape=(n_frames, height_binned, width_binned)
    )
    minimum = np.inf
    detrend_before_flip = bool(cfg.get("detrend_before_flip", False))
    for frame_slice in iter_slices(n_frames, int(cfg["chunk_frames"])):
        raw_index = kept_frames[frame_slice]
        block = np.asarray(raw[raw_index, :height_used, :width_used], dtype=np.float32)
        # MATLAB prctile(mov, 5) acts over rows for every column and frame.
        background = np.percentile(
            block, float(cfg["background_percentile"]), axis=1, keepdims=True
        )
        block -= background
        if bool(cfg["flip_for_ace"]) and not detrend_before_flip:
            block *= -1
        block = block.reshape(
            block.shape[0], height_binned, bin_factor, width_binned, bin_factor
        ).mean(axis=(2, 4), dtype=np.float32)
        binned[frame_slice] = block
        minimum = min(minimum, float(np.min(block)))
        print(f"Binning frames {frame_slice.start + 1}-{frame_slice.stop}/{n_frames}", flush=True)
    del raw
    binned.flush()

    detrend_exp_b = None
    if detrend_before_flip:
        detrend_exp_b = detrend_binned_movie_before_flip(binned, cfg)
        if bool(cfg["flip_for_ace"]):
            for frame_slice in iter_slices(n_frames, int(cfg["chunk_frames"])):
                binned[frame_slice] *= -1
                print(f"Flipping detrended frames {frame_slice.start + 1}-{frame_slice.stop}/{n_frames}", flush=True)
            binned.flush()
        minimum = float(np.min(binned))

    # A constant shift does not change the later HP/PCA result, but this makes min exactly zero.
    for frame_slice in iter_slices(n_frames, int(cfg["chunk_frames"])):
        binned[frame_slice] -= minimum
    binned.flush()
    return binned, binned_path, height_binned, width_binned, detrend_exp_b


def high_pass_movie(binned, cfg, output_dir):
    n_frames, height, width = binned.shape
    pixels = height * width
    source = binned.reshape(n_frames, pixels)
    hp_path = output_dir / "_high_pass_float32.dat"
    high_pass = np.memmap(hp_path, dtype=np.float32, mode="w+", shape=(n_frames, pixels))
    pixel_chunk = int(cfg["filter_pixel_chunk"])
    skip_high_pass = bool(cfg.get("skip_high_pass_after_detrend", False)) and bool(
        cfg.get("detrend_before_flip", False)
    )
    for pixel_slice in iter_slices(pixels, pixel_chunk):
        block = np.asarray(source[:, pixel_slice], dtype=np.float32)
        if skip_high_pass:
            high_pass[:, pixel_slice] = block
            action = "Copying detrended pixels without high-pass"
        else:
            baseline = uniform_filter1d(
                block, size=int(cfg["hp_window_frames"]), axis=0, mode="nearest"
            )
            high_pass[:, pixel_slice] = block - baseline
            action = "Filtering pixels"
        print(f"{action} {pixel_slice.start + 1}-{pixel_slice.stop}/{pixels}", flush=True)
    high_pass.flush()
    return high_pass, hp_path


def run_analysis(config_path):
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    recording_dir = Path(cfg["recording_dir"])
    raw_path = recording_dir / f'{cfg["raw_stem"]}.raw'
    xml_path = recording_dir / "Experiment.xml"
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    height, width = read_dimensions(xml_path)
    frame_bytes = height * width * np.dtype("<u2").itemsize
    raw_bytes = raw_path.stat().st_size
    if raw_bytes % frame_bytes:
        raise ValueError("Raw file size is incompatible with Experiment.xml dimensions")
    n_frames = raw_bytes // frame_bytes
    print(f"Movie: {height} x {width} x {n_frames} frames", flush=True)
    print(f"flip_for_ace={bool(cfg['flip_for_ace'])}", flush=True)

    n_frames_raw = n_frames
    kept_frames = kept_frame_indices(n_frames_raw, cfg.get("exclude_frame_ranges", []))
    if len(kept_frames) < n_frames_raw:
        print(f"Excluding {n_frames_raw - len(kept_frames)} frames; "
              f"{len(kept_frames)} frames go into PCA/ICA", flush=True)
    binned, binned_path, height_binned, width_binned, detrend_exp_b = build_binned_movie(
        raw_path, height, width, n_frames_raw, cfg, output_dir, kept_frames
    )
    n_frames = binned.shape[0]
    high_pass, hp_path = high_pass_movie(binned, cfg, output_dir)

    n_pcs = min(int(cfg["n_pcs"]), high_pass.shape[0], high_pass.shape[1])
    print(f"Running randomized PCA ({n_pcs} components)", flush=True)
    pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=int(cfg["random_state"]))
    pca_scores = pca.fit_transform(high_pass)
    spatial_pcs = pca.components_.reshape(n_pcs, height_binned, width_binned)

    n_eig_use = min(int(cfg["n_eig_use"]), n_pcs)
    n_ics = min(int(cfg["n_ics"]), n_eig_use)
    print(f"Running FastICA ({n_ics} components from {n_eig_use} PCs)", flush=True)
    ica = FastICA(
        n_components=n_ics, algorithm="parallel", fun="logcosh",
        whiten="unit-variance", max_iter=2000, tol=1e-4,
        random_state=int(cfg["random_state"])
    )
    ics_time = ica.fit_transform(pca_scores[:, :n_eig_use])
    mixmat = ica.mixing_
    sepmat = ica.components_

    order = np.argsort(np.var(ics_time, axis=0))[::-1]
    ics_time = ics_time[:, order]
    mixmat = mixmat[:, order]
    sepmat = sepmat[order]
    for index in range(n_ics):
        peak = np.argmax(np.abs(ics_time[:, index]))
        if ics_time[peak, index] < 0:
            ics_time[:, index] *= -1
            mixmat[:, index] *= -1
            sepmat[index] *= -1

    binned_2d = binned.reshape(n_frames, height_binned * width_binned)
    original_mean = np.mean(binned_2d, axis=0, dtype=np.float64).astype(np.float32)
    scores_original = np.empty((n_frames, n_eig_use), dtype=np.float32)
    for frame_slice in iter_slices(n_frames, int(cfg["chunk_frames"])):
        scores_original[frame_slice] = (
            np.asarray(binned_2d[frame_slice], dtype=np.float32) - original_mean
        ) @ pca.components_[:n_eig_use].T
    ics_time_original = (scores_original - ica.mean_) @ sepmat.T
    ics_space = (pca.components_[:n_eig_use].T @ sepmat.T).T.reshape(
        n_ics, height_binned, width_binned
    )

    best_ics_one_based = [int(value) for value in cfg["best_ics"]]
    if any(value < 1 or value > n_ics for value in best_ics_one_based):
        raise ValueError(f"best_ics must be between 1 and {n_ics}")
    best_indices = np.asarray(best_ics_one_based, dtype=int) - 1
    best_traces = ics_time_original[:, best_indices]
    best_images = np.moveaxis(ics_space[best_indices], 0, -1)

    np.savez_compressed(
        output_dir / "pca_ica_results.npz",
        pca_scores=pca_scores, spatial_pcs=spatial_pcs,
        ics_time=ics_time, ics_time_original=ics_time_original,
        ics_space=ics_space, mixmat=mixmat, sepmat=sepmat,
        explained_variance_ratio=pca.explained_variance_ratio_,
        best_ics=np.asarray(best_ics_one_based),
        kept_frames=kept_frames
    )
    savemat(output_dir / "BestIcs.mat", {"F": best_traces})
    savemat(output_dir / "BestIcsImgs.mat", {"Imgs": best_images})
    save_component_grid(spatial_pcs, output_dir / "PCA_spatial_components.png", "PCA spatial components")
    save_component_grid(ics_space, output_dir / "ICA_spatial_components.png", "ICA spatial components")
    save_trace_plot(ics_time_original, output_dir / "ICA_traces.png", "ICA traces on binned movie")
    save_interactive_html(
        ics_time_original, output_dir / "ICA_traces.html", "ICA traces on binned movie"
    )
    metadata = {
        "status": "complete", "raw_path": str(raw_path), "movie_shape": [n_frames_raw, height, width],
        "exclude_frame_ranges": cfg.get("exclude_frame_ranges", []),
        "binned_shape": [n_frames, height_binned, width_binned],
        "flip_for_ace": bool(cfg["flip_for_ace"]),
        "detrend_before_flip": bool(cfg.get("detrend_before_flip", False)),
        "detrend_exp_b": detrend_exp_b,
        "detrend_keep_median": bool(cfg.get("detrend_keep_median", True)),
        "skip_high_pass_after_detrend": bool(cfg.get("skip_high_pass_after_detrend", False)),
        "hp_window_frames": int(cfg["hp_window_frames"]),
        "best_ics": best_ics_one_based
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    del binned_2d, high_pass, binned
    if not bool(cfg.get("keep_intermediate", False)):
        for temporary_path in (hp_path, binned_path):
            if temporary_path.exists():
                temporary_path.unlink()
    print(f"Complete. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to PCA/ICA JSON configuration")
    run_analysis(parser.parse_args().config)
