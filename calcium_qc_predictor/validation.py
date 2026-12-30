from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GridSearchCV, LeaveOneGroupOut

from .config import Config
from .models import ModelSpec


def _valid_group_series(table: pd.DataFrame, preferred: str, fallback: str) -> pd.Series:
    values = table.get(preferred, pd.Series([""] * len(table))).astype(str)
    if values.replace({"nan": "", "None": ""}).str.len().gt(0).sum() >= 3:
        return values
    return table[fallback].astype(str)


def make_outer_cv_splits(feature_table: pd.DataFrame, config: Config) -> list[dict[str, object]]:
    animals = feature_table.get("animal_id", pd.Series(dtype=str)).astype(str)
    valid_animals = sorted(set(a for a in animals if a and a.lower() not in {"nan", "unknown_animal"}))
    if len(valid_animals) >= 5:
        groups = animals
        splitter = LeaveOneGroupOut()
        group_level = "animal_id"
    elif len(valid_animals) >= 3:
        groups = animals
        splitter = GroupKFold(n_splits=len(valid_animals))
        group_level = "animal_id"
    else:
        groups = feature_table["cell_id"].astype(str)
        n_groups = groups.nunique()
        if n_groups < 2:
            raise ValueError("Need at least two independent groups for grouped CV.")
        splitter = GroupKFold(n_splits=min(5, n_groups))
        group_level = "cell_id"
    splits = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(feature_table, feature_table["zQ"], groups), start=1):
        train_groups = set(groups.iloc[train_idx].astype(str))
        test_groups = set(groups.iloc[test_idx].astype(str))
        assert train_groups.isdisjoint(test_groups)
        if group_level == "animal_id":
            train_cells = set(feature_table.iloc[train_idx]["cell_id"].astype(str))
            test_cells = set(feature_table.iloc[test_idx]["cell_id"].astype(str))
            assert train_cells.isdisjoint(test_cells)
        splits.append(
            {
                "fold": fold,
                "train_idx": np.asarray(train_idx, dtype=int),
                "test_idx": np.asarray(test_idx, dtype=int),
                "group_level": group_level,
                "groups": groups.to_numpy(dtype=str),
            }
        )
    return splits


def _inner_cv(groups: pd.Series) -> GroupKFold:
    n_groups = int(pd.Series(groups).nunique())
    if n_groups < 2:
        raise ValueError("Need at least two groups for inner CV.")
    return GroupKFold(n_splits=min(3, n_groups))


def _restrict_pca_grid(param_grid: dict[str, list[object]], n_train: int) -> dict[str, list[object]]:
    out = {key: list(value) for key, value in param_grid.items()}
    max_components = max(1, int(np.floor((n_train - 1) / 3)))
    for key in list(out):
        if key.endswith("n_components"):
            out[key] = [int(v) for v in out[key] if int(v) <= max_components and int(v) < n_train]
            if not out[key]:
                out[key] = [min(1, max_components)]
    return out


def _feature_table_for_spec(feature_table: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    table = feature_table.copy()
    if spec.require_psd_supported:
        table = table[table["psd_supported"].astype(bool)].copy()
        psd_cols = [
            col
            for col in spec.feature_columns
            if col in table.columns
            and (
                col.startswith("psd_bin_")
                or col.startswith("relative_power_")
                or col in {"spectral_centroid_hz", "spectral_entropy", "psd_slope_0p1_2_hz"}
            )
        ]
        if psd_cols and table[psd_cols].isna().any().any():
            raise ValueError(f"{spec.name} has NaN PSD features after psd_supported filtering.")
    return table.reset_index(drop=True)


def model_run_status(feature_table: pd.DataFrame, model_specs: Iterable[ModelSpec]) -> pd.DataFrame:
    rows = []
    for spec in model_specs:
        table = _feature_table_for_spec(feature_table, spec)
        rows.append(
            {
                "model_name": spec.name,
                "requires_psd_supported": bool(spec.require_psd_supported),
                "n_recordings_used": int(len(table)),
                "n_recordings_excluded_psd_unsupported": int(len(feature_table) - len(table)) if spec.require_psd_supported else 0,
                "can_run": bool(len(table) >= 2 and table["cell_id"].astype(str).nunique() >= 2),
            }
        )
    return pd.DataFrame(rows)


def run_nested_grouped_cv(feature_table: pd.DataFrame, model_specs: Iterable[ModelSpec], config: Config) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for spec in model_specs:
        model_table = _feature_table_for_spec(feature_table, spec)
        if len(model_table) < 2 or model_table["cell_id"].astype(str).nunique() < 2:
            continue
        outer_splits = make_outer_cv_splits(model_table, config)
        for split in outer_splits:
            train_idx = split["train_idx"]
            test_idx = split["test_idx"]
            group_level = str(split["group_level"])
            groups = pd.Series(split["groups"])
            y_train = model_table.iloc[train_idx]["zQ"].to_numpy(float)
            train_mean_z = float(np.nanmean(y_train))
            train_mean_q = float(np.tanh(train_mean_z))
            if spec.estimator is None:
                pred_z = np.full(len(test_idx), train_mean_z)
                best_params = {}
            else:
                X_train = model_table.iloc[train_idx][spec.feature_columns]
                X_test = model_table.iloc[test_idx][spec.feature_columns]
                inner_groups = groups.iloc[train_idx]
                estimator = clone(spec.estimator)
                grid = _restrict_pca_grid(spec.param_grid, len(train_idx))
                search = GridSearchCV(
                    estimator,
                    grid,
                    cv=_inner_cv(inner_groups),
                    scoring="neg_mean_absolute_error",
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_train, y_train, groups=inner_groups)
                pred_z = search.predict(X_test)
                best_params = search.best_params_
            for row_idx, pred in zip(test_idx, pred_z):
                rr = model_table.iloc[int(row_idx)]
                rows.append(
                    {
                        "recording_id": rr["recording_id"],
                        "parent_recording_id": rr.get("parent_recording_id", rr["recording_id"]),
                        "segment_id": rr.get("segment_id", "full_recording"),
                        "cell_id": rr["cell_id"],
                        "animal_id": rr["animal_id"],
                        "outer_fold": int(split["fold"]),
                        "outer_group_level": group_level,
                        "true_Q": float(rr["Q"]),
                        "true_zQ": float(rr["zQ"]),
                        "predicted_zQ": float(pred),
                        "predicted_Q": float(np.tanh(pred)),
                        "model_name": spec.name,
                        "number_of_train_groups": int(pd.Series(groups.iloc[train_idx]).nunique()),
                        "number_of_test_groups": int(pd.Series(groups.iloc[test_idx]).nunique()),
                        "outer_train_mean_Q": train_mean_q,
                        "best_params": repr(best_params),
                    }
                )
    return pd.DataFrame(rows)


def _choose_fit_groups(feature_table: pd.DataFrame) -> tuple[str, pd.Series]:
    animals = feature_table.get("animal_id", pd.Series([""] * len(feature_table))).astype(str)
    valid_animals = animals.replace({"nan": "", "None": "", "unknown_animal": ""})
    if valid_animals.str.len().gt(0).sum() >= 3 and animals.nunique() >= 3:
        return "animal_id", animals
    return "cell_id", feature_table["cell_id"].astype(str)


def fit_final_model_bundle(feature_table: pd.DataFrame, model_spec: ModelSpec, config: Config) -> dict[str, object]:
    if model_spec.estimator is None:
        raise ValueError("Cannot fit a final bundle for the fold-mean baseline.")
    feature_table = _feature_table_for_spec(feature_table, model_spec)
    group_level, groups = _choose_fit_groups(feature_table)
    X = feature_table[model_spec.feature_columns]
    y = feature_table["zQ"].to_numpy(float)
    search = GridSearchCV(
        clone(model_spec.estimator),
        _restrict_pca_grid(model_spec.param_grid, len(feature_table)),
        cv=_inner_cv(groups),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=groups)

    bootstrap_models = []
    rng = np.random.default_rng(config.random_state)
    unique_groups = np.asarray(sorted(pd.Series(groups).dropna().astype(str).unique()))
    best_params = search.best_params_
    for _ in range(int(config.n_bootstrap)):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_idx = np.concatenate([np.where(groups.to_numpy(dtype=str) == group)[0] for group in sampled_groups])
        estimator = clone(model_spec.estimator).set_params(**best_params)
        estimator.fit(X.iloc[sampled_idx], y[sampled_idx])
        bootstrap_models.append(estimator)

    return {
        "config": config,
        "model_name": model_spec.name,
        "model": search.best_estimator_,
        "best_params": best_params,
        "feature_columns": list(model_spec.feature_columns),
        "training_feature_table": feature_table.copy(),
        "group_level": group_level,
        "bootstrap_models": bootstrap_models,
    }
