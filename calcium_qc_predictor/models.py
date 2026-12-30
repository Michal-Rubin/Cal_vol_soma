from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from .config import Config
from .features import PSD_SUMMARY_FEATURES, TIME_DOMAIN_FEATURES, psd_bin_columns


@dataclass
class ModelSpec:
    name: str
    feature_columns: list[str]
    estimator: Any | None
    param_grid: dict[str, list[Any]]
    purpose: str
    require_psd_supported: bool = False


RIDGE_ALPHA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]


def _ridge_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", Ridge()),
        ]
    )


def _elastic_pipeline(random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", ElasticNet(max_iter=20000, random_state=random_state)),
        ]
    )


def make_model_specs(config: Config) -> list[ModelSpec]:
    psd_bins = psd_bin_columns(config)
    psd_summary = PSD_SUMMARY_FEATURES.copy()
    full_psd = psd_bins.copy()
    combined_summary = TIME_DOMAIN_FEATURES + PSD_SUMMARY_FEATURES

    specs = [
        ModelSpec("model_0_fold_mean_baseline", [], None, {}, "Outer-fold mean zQ baseline."),
        ModelSpec(
            "model_1A_time_ridge",
            TIME_DOMAIN_FEATURES.copy(),
            _ridge_pipeline(),
            {"model__alpha": RIDGE_ALPHA_GRID},
            "Interpretable time-domain calcium trace-quality Ridge model.",
        ),
        ModelSpec(
            "model_1A_time_ridge_psd_supported_subset",
            TIME_DOMAIN_FEATURES.copy(),
            _ridge_pipeline(),
            {"model__alpha": RIDGE_ALPHA_GRID},
            "Time-domain Ridge rerun on the exact PSD-supported subset for paired PSD comparison.",
            True,
        ),
        ModelSpec(
            "model_1B_time_elastic_net",
            TIME_DOMAIN_FEATURES.copy(),
            _elastic_pipeline(config.random_state),
            {
                "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10],
                "model__l1_ratio": [0.05, 0.2, 0.5, 0.8, 0.95],
            },
            "Sparse time-domain calcium trace-quality model.",
        ),
        ModelSpec(
            "model_2A_psd_summary_ridge",
            psd_summary,
            _ridge_pipeline(),
            {"model__alpha": RIDGE_ALPHA_GRID},
            "Broad PSD summary Ridge model.",
            True,
        ),
        ModelSpec(
            "model_2B_full_psd_ridge",
            full_psd,
            _ridge_pipeline(),
            {"model__alpha": RIDGE_ALPHA_GRID},
            "Full PSD-bin Ridge model.",
            True,
        ),
        ModelSpec(
            "model_2C_full_psd_pca_ridge",
            full_psd,
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    ("pca", PCA(random_state=config.random_state)),
                    ("model", Ridge()),
                ]
            ),
            {"pca__n_components": [5, 10, 15, 20], "model__alpha": RIDGE_ALPHA_GRID},
            "Full PSD PCA plus Ridge model.",
            True,
        ),
        ModelSpec(
            "model_3A_combined_summary_ridge",
            combined_summary,
            _ridge_pipeline(),
            {"model__alpha": RIDGE_ALPHA_GRID},
            "Tests whether PSD summaries add value beyond time-domain features.",
            True,
        ),
    ]

    transformer = ColumnTransformer(
        [
            (
                "time",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())]),
                TIME_DOMAIN_FEATURES,
            ),
            (
                "psd",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", RobustScaler()),
                        ("pca", PCA(random_state=config.random_state)),
                    ]
                ),
                psd_bins,
            ),
        ]
    )
    specs.extend(
        [
            ModelSpec(
                "model_3B_combined_full_psd_pca_ridge",
                TIME_DOMAIN_FEATURES + psd_bins,
                Pipeline([("features", transformer), ("model", Ridge())]),
                {"features__psd__pca__n_components": [5, 10, 15, 20], "model__alpha": RIDGE_ALPHA_GRID},
                "Tests whether detailed PSD adds value beyond time-domain features.",
                True,
            ),
            ModelSpec(
                "model_4_hgb_time_psd_summary",
                combined_summary,
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            HistGradientBoostingRegressor(max_iter=300, random_state=config.random_state),
                        ),
                    ]
                ),
                {
                    "model__learning_rate": [0.03, 0.05, 0.1],
                    "model__max_leaf_nodes": [3, 5, 7],
                    "model__min_samples_leaf": [5, 10, 15],
                    "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
                },
                "Conservative nonlinear calcium-only model.",
                True,
            ),
        ]
    )
    requested = list(config.models_to_run)
    if "model_3A_combined_summary_ridge" in requested and "model_1A_time_ridge_psd_supported_subset" not in requested:
        requested.append("model_1A_time_ridge_psd_supported_subset")
    if requested:
        requested_set = set(requested)
        specs = [spec for spec in specs if spec.name in requested_set]
        available = {spec.name for spec in specs}
        missing = sorted(requested_set - available)
        if missing:
            raise ValueError(f"Unknown model name(s) in Config.models_to_run: {missing}")
    return specs
