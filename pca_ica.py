import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _find_raw_file(path):
    path = Path(str(path).strip().strip('"'))

    if path.is_dir():
        raw_files = sorted(path.glob("*.raw"))

        # Exclude ROI masks and other mask files.
        video_files = [
            item
            for item in raw_files
            if "mask" not in item.stem.lower()
        ]

        if not video_files:
            raise FileNotFoundError(
                f"No video .raw files were found in:\n{path}"
            )

        if len(video_files) > 1:
            names = "\n".join(str(item) for item in video_files)
            raise ValueError(
                "More than one video .raw file was found. "
                f"Please select one explicitly:\n{names}"
            )

        return video_files[0]

    if path.suffix.lower() != ".raw":
        path = Path(f"{path}.raw")

    if not path.is_file():
        raise FileNotFoundError(f"Raw file not found:\n{path}")

    return path


def _find_experiment_xml(start_folder):
    """Find the nearest Experiment.xml in this folder or its parents."""
    start_folder = Path(start_folder)

    for folder in (start_folder, *start_folder.parents):
        candidate = folder / "Experiment.xml"
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Experiment.xml was not found in the raw-file folder "
        f"or any parent folder starting from:\n{start_folder}"
    )


def read_raw3(file_name):
    raw_path = _find_raw_file(file_name)
    experiment_path = _find_experiment_xml(raw_path.parent)

    print(f"Raw file: {raw_path}")
    print(f"Experiment XML: {experiment_path}")

    root = ET.parse(experiment_path).getroot()

    camera = next(
        (
            element
            for element in root.iter()
            if element.tag.split("}")[-1].lower() == "camera"
        ),
        None,
    )

    if camera is None:
        raise ValueError(
            f"No Camera element was found in:\n{experiment_path}"
        )

    attributes = {
        key.split("}")[-1].lower(): value
        for key, value in camera.attrib.items()
    }

    nrow = int(attributes["height"])
    ncol = int(attributes["width"])

    raw_data = np.fromfile(raw_path, dtype="<u2")
    pixels_per_frame = nrow * ncol

    

    pixels_per_frame = nrow * ncol
    file_size = raw_path.stat().st_size

    if file_size % 2:
        raise ValueError("The raw file has an invalid odd byte count.")

    total_pixels = file_size // 2

    if total_pixels % pixels_per_frame:
        raise ValueError(
            f"The raw file contains {total_pixels} pixels, which is not "
            f"divisible by {nrow} × {ncol}."
        )

    nframe = total_pixels // pixels_per_frame

    # Read from disk on demand instead of loading the full movie into RAM.
    raw_data = np.memmap(
        raw_path,
        dtype="<u2",
        mode="r",
        shape=(nframe, nrow, ncol),
    )

    # MATLAB-compatible shape: rows × columns × frames.
    # moveaxis creates a view and does not copy the 6 GB movie.
    mov = np.moveaxis(raw_data, 0, 2)

    return mov, nframe


def compute_pca(movie):
    n_frames, n_row, n_col = movie.shape

    # Flatten
    X = movie.reshape(n_frames, -1).T.astype(np.float32, copy=False)  # [pixels x time]
    X = X - X.mean(axis=1, keepdims=True)  # center per pixel

    # PCA via SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False)  # U[pixels, k], S[k], Vt[k, time]

    return U, S, Vt


def visualize_singular_values(S):

    # Variance explained
    sing_vals = S
    var_explained = sing_vals ** 2 / np.sum(sing_vals ** 2)
    cum_var = np.cumsum(var_explained)

    # Plot variance explained
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(var_explained, 'o-')
    plt.xlabel('PC index')
    plt.ylabel('Variance explained')
    plt.title('Variance per PC')

    plt.subplot(1, 2, 2)
    plt.plot(cum_var, 'o-')
    plt.axhline(0.95, color='r', linestyle='--', label='95%')
    plt.axhline(0.99, color='g', linestyle='--', label='99%')
    plt.xlabel('PC index')
    plt.ylabel('Cumulative variance')
    plt.title('Cumulative variance explained')
    plt.legend()
    plt.tight_layout()
    plt.show()


def visualize_pca(U, S, Vt, k_keep, movie_size, vmin_percentile=1, vmax_percentile=99):
    n_row, n_col = movie_size
    U_k = U[:, :k_keep]
    S_k = np.diag(S[:k_keep])
    Vt_k = Vt[:k_keep, :]

    # Reshape U into spatial maps
    U_images = U_k.reshape(n_row, n_col, k_keep)

    # Temporal components
    Vt_scaled = Vt_k.T @ S_k  # [time Ã— k]

    fig, axes = plt.subplots(k_keep, 2, figsize=(10, 2.5 * k_keep))
    if k_keep == 1:
        axes = np.expand_dims(axes, axis=0)  # handle single component case

    for i in range(k_keep):
        # Left: spatial map
        ax_img = axes[i, 0]
        vmin = np.percentile(U_images[:, :, i], vmin_percentile)
        vmax = np.percentile(U_images[:, :, i], vmax_percentile)

        im = ax_img.imshow(U_images[:, :, i], cmap='gray', vmin=vmin, vmax=vmax)
        ax_img.set_title(f"Spatial PC {i + 1}")
        ax_img.axis('off')

        # Right: temporal trace
        ax_trace = axes[i, 1]
        ax_trace.plot(Vt_scaled[:, i], color='k', linewidth=0.8)
        ax_trace.set_title(f"Temporal PC {i + 1}")
        ax_trace.set_xlabel("Frame")
        ax_trace.set_ylabel("Amplitude")

    plt.tight_layout()
    plt.show()


def ica_from_pca(U, S, Vt, k_keep, n_ics=None, sortby='var', random_state=0, max_iter=1000, tol=1e-4):
    n_ics = n_ics or k_keep

    # reduce to top k_keep PCs
    U_k = U[:, :k_keep]
    S_k = S[:k_keep]
    Vt_k = Vt[:k_keep, :]  # (k_keep Ã— time)

    # temporal PCA signals (time Ã— k_keep)
    Vt_scaled = Vt_k.T #@ np.diag(S_k)
    Vt_scaled -= Vt_scaled.mean(axis=0, keepdims=True)

    # ICA on temporal domain
    ica = FastICA(
        n_components=n_ics,
        algorithm='parallel',
        # whiten='unit-variance',
        fun='logcosh',
        random_state=random_state,
        max_iter=max_iter,
        tol=tol,
        fun_args={'alpha': 1.0},
    )
    ics_time = ica.fit_transform(Vt_scaled)  # (time Ã— n_ics)
    mix_mat = ica.mixing_                  # (k_keep Ã— n_ics)
    sep_mat = ica.components_            # (n_ics Ã— k_keep)

    # spatial ICs
    ics_space = U_k @ np.diag(S_k) @ mix_mat          # (pixels Ã— n_ics)

    if sortby.lower() == 'var':
        scores = np.var(ics_time, axis=0)
    elif sortby.lower() == 'kurt':
        scores = np.abs(kurtosis(ics_time, fisher=True, axis=0))
    else:
        raise ValueError("sortby must be 'var' or 'kurt'.")

    order = np.argsort(scores)[::-1]
    ics_time = ics_time[:, order]
    ics_space = ics_space[:, order]
    mix_mat = mix_mat[:, order]
    sep_mat = sep_mat[order, :]

    # Fix arbitrary sign flips (make dominant peak positive)
    for i in range(ics_time.shape[1]):
        idx = np.argmax(np.abs(ics_time[:, i]))
        if ics_time[idx, i] < 0:
            ics_time[:, i] *= -1
            ics_space[:, i] *= -1
            mix_mat[:, i] *= -1
            sep_mat[i, :] *= -1

    return ics_time, ics_space, mix_mat, sep_mat, order


def visualize_ica_results(ics_time, ics_space, movie_size, vmin_percentile=1, vmax_percentile=99):
    n_row, n_col = movie_size
    n_ics = ics_time.shape[1]
    ics_space_imgs = ics_space.reshape(n_row, n_col, n_ics)

    fig, axes = plt.subplots(n_ics, 2, figsize=(10, 2.5 * n_ics))
    if n_ics == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_ics):
        # Spatial IC (signed, diverging cmap, symmetric limits)
        im = ics_space_imgs[:, :, i]
        lo = np.percentile(im, vmin_percentile)
        hi = np.percentile(im, vmax_percentile)
        vmax = max(abs(lo), abs(hi))
        vmin = -vmax

        ax_img = axes[i, 0]
        ax_img.imshow(im, cmap='seismic', vmin=vmin, vmax=vmax)
        ax_img.set_title(f"Spatial IC {i+1}")
        ax_img.axis('off')

        # Temporal IC
        ax_time = axes[i, 1]
        ax_time.plot(ics_time[:, i], color='k', linewidth=0.8)
        ax_time.set_title(f"Temporal IC {i+1}")
        ax_time.set_xlabel("Frame")
        ax_time.set_ylabel("Amplitude")

    plt.tight_layout()
    plt.show()

path = input("Enter the path to the .raw file (without extension): ")
movie, nframe = read_raw3(path)
pCA_U, pCA_S, pCA_Vt = compute_pca(movie)
visualize_singular_values(pCA_S)
icA_time, icA_space, mix_mat, sep_mat, order = ica_from_pca(pCA_U, pCA_S, pCA_Vt, k_keep=20, n_ics=10)
visualize_ica_results(icA_time, icA_space, movie.shape[:2])

