import sys
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from calcium_qc_predictor.config import Config
from calcium_qc_predictor.evaluation import psd_incremental_value
from calcium_qc_predictor.features import (
    TIME_DOMAIN_FEATURES,
    build_feature_table,
    extract_psd_features,
    extract_time_domain_features,
    shared_psd_grid_hz,
)
from calcium_qc_predictor.models import make_model_specs
from calcium_qc_predictor.preprocessing import load_my_recordings, preprocess_dff
from calcium_qc_predictor.validation import make_outer_cv_splits, model_run_status


def test_preprocess_short_nan_gap():
    config = Config(min_recording_duration_s=1, max_gap_s=0.5)
    x = np.sin(np.linspace(0, 10, 300))
    x[20:23] = np.nan
    out = preprocess_dff(x, 30.0, config)
    assert np.isfinite(out["dff_raw"][20:23]).all()
    assert "dff_detrended" in out


def test_loader_applies_cal_mask_as_nan(tmp_path):
    cell_dir = tmp_path / "sRUGC1" / "2026-01-01" / "fov1" / "cell1"
    cell_dir.mkdir(parents=True)
    dff = np.arange(10, dtype=float)
    with (cell_dir / "corrDict_meadianLag_frSm0.05_calSm0.05.pkl").open("wb") as handle:
        pickle.dump({"ca_used": dff, "pearson_r_meadianLag": 0.2, "fs_ca": 30.0}, handle)
    pd.DataFrame({"mask": [True, True, False, True, False, True, True, True, True, True]}).to_csv(
        cell_dir / "calMask.csv", index=False
    )
    csv_path = tmp_path / "SST_Final.csv"
    pd.DataFrame({"Link": [str(cell_dir)]}).to_csv(csv_path, index=False)
    records = load_my_recordings(Config(sst_final_csv=str(csv_path), calculate_segment_q=False))
    assert len(records) == 1
    assert np.isnan(records[0]["dff"][2])
    assert np.isnan(records[0]["dff"][4])
    assert records[0]["metadata"]["cal_mask_applied"]


def test_loader_creates_60s_segment_q_rows(tmp_path):
    fs = 30.0
    n = int(120 * fs)
    cell_dir = tmp_path / "sRUGC1" / "2026-01-01" / "fov1" / "cell1"
    cell_dir.mkdir(parents=True)
    dff = np.linspace(-1, 1, n)
    fr = dff.copy()
    with (cell_dir / "corrDict_meadianLag_frSm0.05_calSm0.05.pkl").open("wb") as handle:
        pickle.dump({"ca_used": dff, "fr_on_ca": fr, "pearson_r_meadianLag": 0.0, "fs_ca": fs, "median_lag_s": 0.0}, handle)
    pd.DataFrame({"mask": np.ones(n, dtype=bool)}).to_csv(cell_dir / "calMask.csv", index=False)
    csv_path = tmp_path / "SST_Final.csv"
    pd.DataFrame({"Link": [str(cell_dir)]}).to_csv(csv_path, index=False)
    records = load_my_recordings(Config(sst_final_csv=str(csv_path), use_recording_cache=False))
    assert len(records) == 2
    assert records[0]["segment_id"] == "segment_00"
    assert records[1]["segment_id"] == "segment_01"
    assert np.isclose(records[0]["Q"], 1.0)


def test_feature_extraction_no_events():
    config = Config()
    x = np.random.default_rng(2026).normal(0, 0.1, int(240 * 30))
    pre = preprocess_dff(x, 30.0, Config(min_recording_duration_s=1))
    td = extract_time_domain_features(pre["dff_raw"], pre["dff_detrended"], 30.0, config)
    psd = extract_psd_features(pre["dff_detrended"], 30.0, config)
    assert "dynamic_range_to_noise" in td
    assert "psd_bin_00" in psd
    assert "plateau_fraction" not in td
    assert "plateau_fraction" not in TIME_DOMAIN_FEATURES


def test_grouped_outer_cv_no_leakage():
    config = Config()
    table = pd.DataFrame(
        {
            "recording_id": [str(i) for i in range(8)],
            "cell_id": [f"cell{i//2}" for i in range(8)],
            "animal_id": [f"animal{i//2}" for i in range(8)],
            "zQ": np.linspace(-1, 1, 8),
        }
    )
    splits = make_outer_cv_splits(table, config)
    for split in splits:
        train_groups = set(np.asarray(split["groups"])[split["train_idx"]])
        test_groups = set(np.asarray(split["groups"])[split["test_idx"]])
        assert train_groups.isdisjoint(test_groups)


def test_feature_table_excludes_fr_values():
    config = Config(min_recording_duration_s=1)
    recs = [
        {
            "recording_id": "r0",
            "cell_id": "c0",
            "animal_id": "a0",
            "session_id": None,
            "frame_rate_hz": 30.0,
            "dff": np.random.default_rng(1).normal(size=300),
            "Q": 0.2,
            "fr": np.arange(300),
            "metadata": {},
        }
    ]
    table = build_feature_table(recs, config)
    assert "fr" not in table.columns
    assert "fr_available_diagnostic" in table.columns


def test_fixed_psd_grid_and_resolution():
    config = Config()
    grid = shared_psd_grid_hz(config)
    assert np.isclose(1.0 / config.psd_welch_window_s, 1 / 30)
    assert np.isclose(grid[0], 1 / 30)
    assert np.isclose(grid[-1], 10.0)
    assert len(grid) == 30


def test_psd_normalization_and_amplitude_invariance():
    config = Config()
    fs = 30.0
    t = np.arange(int(240 * fs)) / fs
    x = np.sin(2 * np.pi * 0.5 * t) + 0.1 * np.sin(2 * np.pi * 3.0 * t)
    psd_a = extract_psd_features(x, fs, config)
    psd_b = extract_psd_features(10 * x, fs, config)
    bins = [f"psd_bin_{idx:02d}" for idx in range(config.psd_n_bins)]
    assert psd_a["psd_supported"]
    assert np.isclose(psd_a["psd_relative_integral"], 1.0, atol=1e-6)
    assert np.allclose([psd_a[col] for col in bins], [psd_b[col] for col in bins], atol=1e-6)


def test_psd_unsupported_low_fs_and_short_duration():
    config = Config()
    low_fs = extract_psd_features(np.random.default_rng(1).normal(size=240 * 20), 20.0, config)
    short = extract_psd_features(np.random.default_rng(2).normal(size=30 * 30), 30.0, config)
    assert not low_fs["psd_supported"]
    assert low_fs["psd_unsupported_reason"] == "sampling_rate_below_minimum"
    assert not short["psd_supported"]
    assert short["psd_unsupported_reason"] == "insufficient_valid_duration"


def test_long_nan_gap_is_not_joined_for_psd():
    config = Config(max_gap_s=0.5)
    fs = 30.0
    rng = np.random.default_rng(3)
    x = np.full(int(240 * fs), np.nan)
    for start in range(0, 240, 30):
        x[int(start * fs) : int((start + 25) * fs)] = rng.normal(size=int(25 * fs))
    pre = preprocess_dff(x, fs, config)
    psd = extract_psd_features(pre["dff_detrended"], fs, config)
    assert not psd["psd_supported"]
    assert psd["psd_unsupported_reason"] == "no_contiguous_segment_supports_fixed_psd_grid"


def test_psd_subset_model_status_excludes_unsupported_rows():
    config = Config()
    table = pd.DataFrame(
        {
            "recording_id": ["r0", "r1", "r2"],
            "cell_id": ["c0", "c1", "c2"],
            "animal_id": ["a0", "a1", "a2"],
            "zQ": [0.1, 0.2, 0.3],
            "psd_supported": [True, False, True],
        }
    )
    status = model_run_status(table, make_model_specs(config))
    model1 = status[status["model_name"] == "model_1A_time_ridge"].iloc[0]
    model3 = status[status["model_name"] == "model_3A_combined_summary_ridge"].iloc[0]
    assert model1["n_recordings_used"] == 3
    assert model3["n_recordings_used"] == 2
    assert model3["n_recordings_excluded_psd_unsupported"] == 1


def test_paired_psd_comparison_uses_identical_recording_ids():
    rows = []
    for model_name, pred_offset in [
        ("model_3A_combined_summary_ridge", 0.0),
        ("model_1A_time_ridge_psd_supported_subset", 0.1),
    ]:
        for rec_id in ["r0", "r1"]:
            rows.append(
                {
                    "recording_id": rec_id,
                    "cell_id": "c" + rec_id[-1],
                    "animal_id": "a" + rec_id[-1],
                    "outer_fold": 1,
                    "true_Q": 0.5,
                    "true_zQ": 0.55,
                    "predicted_zQ": 0.55,
                    "predicted_Q": 0.5 + pred_offset,
                    "model_name": model_name,
                    "outer_train_mean_Q": 0.0,
                }
            )
    paired = psd_incremental_value(pd.DataFrame(rows))
    assert set(paired["recording_id"]) == {"r0", "r1"}
