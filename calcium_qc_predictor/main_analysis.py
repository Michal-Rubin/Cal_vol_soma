from __future__ import annotations

from pathlib import Path

import joblib

from .config import Config
from .evaluation import evaluate_outer_predictions, grouped_bootstrap_metric_ci, psd_incremental_value
import pandas as pd

from .features import PSD_QC_COLUMNS, build_feature_table, shared_psd_grid_hz
from .models import make_model_specs
from .plotting import (
    plot_calibration,
    plot_error_difference,
    plot_final_model_coefficients,
    plot_final_model_permutation_importance,
    plot_model_comparison,
    plot_observed_vs_predicted,
    plot_observed_vs_predicted_all_models,
)
from .preprocessing import load_my_recordings
from .validation import fit_final_model_bundle, model_run_status, run_nested_grouped_cv


def run_analysis(config: Config | None = None) -> dict[str, object]:
    config = config or Config()
    output_dir = Path(config.output_dir)
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_yaml(output_dir / "analysis_config.yaml")

    recordings = load_my_recordings(config)
    if not recordings:
        raise ValueError(
            "No recordings were loaded. Check Config.sst_final_csv, Config.corrdict_fr_sigma, "
            "Config.corrdict_cal_sigma, and whether frame rate is available in corrDict or SST_Final.csv CALsr."
        )
    feature_table = build_feature_table(recordings, config)
    if feature_table.empty:
        raise ValueError("Feature table is empty after preprocessing; no recordings passed basic loading/Q/frame-rate checks.")
    feature_table.to_csv(output_dir / "feature_table.csv", index=False)

    specs = make_model_specs(config)
    qc_cols = [
        "recording_id",
        "parent_recording_id",
        "segment_id",
        "cell_id",
        "animal_id",
        "segment_start_s",
        "segment_stop_s",
        "q_source",
        "source_folder",
        "cal_mask_applied",
        "cal_mask_invalid_samples",
        "cal_mask_warning",
    ] + [col for col in PSD_QC_COLUMNS if col in feature_table.columns]
    feature_table[[col for col in qc_cols if col in feature_table.columns]].to_csv(output_dir / "recording_qc.csv", index=False)
    feature_table.loc[
        feature_table["psd_supported"].astype(bool),
        ["recording_id", "parent_recording_id", "segment_id", "cell_id", "animal_id"],
    ].to_csv(
        output_dir / "psd_supported_recording_ids.csv", index=False
    )
    grid = shared_psd_grid_hz(config)
    pd.DataFrame(
        {
            "psd_bin": [f"psd_bin_{idx:02d}" for idx in range(len(grid))],
            "shared_psd_grid_hz": grid,
            "psd_fmin_hz": config.psd_fmin_hz,
            "psd_fmax_hz": config.psd_fmax_hz,
            "psd_n_bins": config.psd_n_bins,
            "welch_window_s": config.psd_welch_window_s,
            "frequency_resolution_hz": 1.0 / config.psd_welch_window_s,
            "normalization_method": "integrated_power_relative_psd_log10_bins",
        }
    ).to_csv(output_dir / "psd_grid_metadata.csv", index=False)
    run_status = model_run_status(feature_table, specs)
    run_status.to_csv(output_dir / "model_run_status.csv", index=False)
    predictions = run_nested_grouped_cv(feature_table, specs, config)
    predictions.to_csv(output_dir / "outer_fold_predictions.csv", index=False)

    metrics = evaluate_outer_predictions(predictions)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    metric_ci = grouped_bootstrap_metric_ci(predictions, config=config)
    metric_ci.to_csv(output_dir / "model_metric_bootstrap_ci.csv", index=False)
    psd_delta = psd_incremental_value(predictions, config)
    psd_delta.to_csv(output_dir / "psd_incremental_value_model3A_minus_model1A.csv", index=False)

    plot_model_comparison(metrics, figure_dir, metric_ci)
    plot_observed_vs_predicted_all_models(predictions, figure_dir)
    selected = config.selected_model_name
    plot_observed_vs_predicted(predictions, selected, figure_dir)
    plot_calibration(predictions, selected, figure_dir)
    plot_error_difference(psd_delta, figure_dir)

    selected_spec = next(spec for spec in specs if spec.name == selected)
    bundle = fit_final_model_bundle(feature_table, selected_spec, config)
    bundle.update({"metrics": metrics, "metric_ci": metric_ci, "predictions": predictions, "model_specs": specs})
    coef_table = plot_final_model_coefficients(bundle, figure_dir)
    if len(coef_table):
        coef_table.to_csv(output_dir / "selected_model_coefficients.csv", index=False)
    importance_table = plot_final_model_permutation_importance(bundle, figure_dir)
    importance_table.to_csv(output_dir / "selected_model_permutation_importance.csv", index=False)
    joblib.dump(bundle, output_dir / "selected_model.joblib")
    return bundle


if __name__ == "__main__":
    run_analysis()
