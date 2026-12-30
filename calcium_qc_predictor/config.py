from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

RANDOM_STATE = 2026


@dataclass
class Config:
    random_state: int = RANDOM_STATE
    min_recording_duration_s: float = 60.0
    baseline_window_s: float = 60.0
    min_baseline_window_s: float = 30.0
    max_gap_s: float = 1.0
    outlier_robust_z_threshold: float = 8.0
    acf_max_lag_s: float = 5.0
    epsilon: float = 1e-8
    analysis_segment_duration_s: float = 60.0
    calculate_segment_q: bool = True
    segment_q_use_median_lag: bool = True
    psd_fmin_hz: float = 1.0 / 30.0
    psd_fmax_hz: float = 10.0
    psd_welch_window_s: float = 30.0
    psd_welch_overlap_fraction: float = 0.5
    psd_n_bins: int = 30
    psd_min_valid_duration_s: float = 60.0
    psd_min_sampling_rate_hz: float = 25.0
    psd_normalize_by_integrated_power: bool = True
    psd_epsilon: float = 1e-12
    n_bootstrap: int = 200
    enable_cnn: bool = False

    sst_final_csv: str = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\Dendrites\SST_Final.csv"
    corrdict_fr_sigma: float = 0.05
    corrdict_cal_sigma: float = 0.05
    output_dir: str = r"Z:\Adam-Lab-Shared\Data\Michal_Rubin\data_summery\2026\SST\SST_cal_clasifier_outputs"
    selected_model_name: str = "model_3A_combined_summary_ridge"
    models_to_run: list[str] = field(
        default_factory=lambda: [
            "model_0_fold_mean_baseline",
            "model_1A_time_ridge",
            "model_1B_time_elastic_net",
            "model_2A_psd_summary_ridge",
            "model_3A_combined_summary_ridge",
        ]
    )
    use_recording_cache: bool = True
    force_rebuild_recording_cache: bool = False
    include_frame_rate_duration_in_psd_summary: bool = True
    include_frame_rate_in_full_psd: bool = True
    ood_fraction_threshold: float = 0.20
    ood_abs_z_threshold: float = 3.0
    ood_key_abs_z_threshold: float = 5.0
    ood_key_features: list[str] = field(
        default_factory=lambda: [
            "dynamic_range_to_noise",
            "fast_noise_mad",
            "acf_1e_timescale_s",
        ]
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls(**data)
