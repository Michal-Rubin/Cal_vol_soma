"""Diagnostics for feature contributions to SST hierarchical clustering."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def _prepare_feature_matrix(feature_df, feature_columns):
    matrix = feature_df.loc[:, feature_columns].copy()
    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    return matrix.fillna(matrix.median(numeric_only=True))


def _save_figure(figure, output_path):
    figure.tight_layout()
    figure.savefig(output_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _fdr_bh(p_values):
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.size, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not np.any(valid):
        return adjusted
    positions = np.flatnonzero(valid)
    ordered = positions[np.argsort(values[valid])]
    count = float(ordered.size)
    running = 1.0
    for reverse_rank, position in enumerate(ordered[::-1], start=1):
        rank = int(count - reverse_rank + 1)
        running = min(running, float(values[position]) * count / rank)
        adjusted[position] = running
    return adjusted


def _cluster_median_range(values, labels, cluster_values):
    medians = [np.nanmedian(values[labels == cluster]) for cluster in cluster_values]
    medians = np.asarray(medians, dtype=float)
    return float(np.nanmax(medians) - np.nanmin(medians)) if np.any(np.isfinite(medians)) else np.nan


def _merge_leaf_members(linkage_matrix):
    n_observations = linkage_matrix.shape[0] + 1
    members = {index: np.array([index], dtype=int) for index in range(n_observations)}
    for merge_index, row in enumerate(linkage_matrix):
        left_node, right_node = int(row[0]), int(row[1])
        members[n_observations + merge_index] = np.concatenate((members[left_node], members[right_node]))
    return members


def run_hierarchical_feature_diagnostics(
    feature_df,
    clustering_result,
    output_dir,
    n_permutations=2000,
    random_seed=0,
):
    """Save PCA, cluster-separation, stability, and merge-level diagnostics."""
    output_dir = Path(output_dir) / "hierarchy_feature_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = [column for column in feature_df.columns if column != "trace_idx"]
    if not feature_columns:
        raise ValueError("feature_df has no clustering feature columns.")

    feature_table = clustering_result["feature_table"].reset_index(drop=True)
    if "hier_cluster" not in feature_table.columns:
        raise ValueError("clustering_result['feature_table'] has no hier_cluster column.")
    labels = pd.to_numeric(feature_table["hier_cluster"], errors="coerce").to_numpy()
    if not np.all(np.isfinite(labels)):
        raise ValueError("hier_cluster contains missing or invalid labels.")
    labels = labels.astype(int)

    matrix = _prepare_feature_matrix(feature_df.reset_index(drop=True), feature_columns)
    if len(matrix) != len(labels):
        raise ValueError("feature_df and clustering_result feature_table have different row counts.")

    pca = clustering_result["pca"]
    components = np.asarray(pca.components_, dtype=float)
    explained_variance = np.asarray(pca.explained_variance_ratio_, dtype=float)
    if components.ndim != 2 or components.shape[1] != len(feature_columns):
        raise ValueError("PCA components do not match the supplied clustering features.")

    loading_rows = []
    for component_index, component_values in enumerate(components, start=1):
        for feature_name, loading in zip(feature_columns, component_values):
            loading_rows.append(
                {
                    "feature": feature_name,
                    "principal_component": f"PC{component_index}",
                    "pc_variance_explained": float(explained_variance[component_index - 1]),
                    "loading": float(loading),
                    "abs_loading": float(abs(loading)),
                    "weighted_abs_loading": float(abs(loading) * explained_variance[component_index - 1]),
                }
            )
    pca_loadings_df = pd.DataFrame(loading_rows)
    pca_loadings_df.to_csv(output_dir / "hierarchy_feature_pca_loadings.csv", index=False)

    contribution_df = (
        pca_loadings_df.groupby("feature", as_index=False)
        .agg(
            weighted_abs_loading=("weighted_abs_loading", "sum"),
            max_abs_loading=("abs_loading", "max"),
        )
        .sort_values("weighted_abs_loading", ascending=False)
        .reset_index(drop=True)
    )
    contribution_df.insert(0, "rank", np.arange(1, len(contribution_df) + 1))
    contribution_df.to_csv(output_dir / "hierarchy_feature_pca_contributions.csv", index=False)

    figure, axis = plt.subplots(figsize=(8.5, max(4.5, 0.45 * len(contribution_df))))
    ordered = contribution_df.sort_values("weighted_abs_loading", ascending=True)
    axis.barh(ordered["feature"], ordered["weighted_abs_loading"], color="#4C78A8")
    axis.set_xlabel("Sum of |PCA loading| × PC variance explained")
    axis.set_ylabel("Feature")
    axis.set_title("Feature contribution to retained PCA space")
    _save_figure(figure, output_dir / "hierarchy_feature_pca_contributions")

    loading_matrix = pca_loadings_df.pivot(index="feature", columns="principal_component", values="loading")
    loading_matrix = loading_matrix.reindex(contribution_df["feature"].tolist())
    figure, axis = plt.subplots(figsize=(max(7.0, 1.0 * loading_matrix.shape[1] + 3), max(4.5, 0.5 * loading_matrix.shape[0] + 2)))
    image = axis.imshow(loading_matrix.to_numpy(dtype=float), aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(np.arange(loading_matrix.shape[1]))
    axis.set_xticklabels(loading_matrix.columns)
    axis.set_yticks(np.arange(loading_matrix.shape[0]))
    axis.set_yticklabels(loading_matrix.index)
    axis.set_title("Original-feature loadings on retained PCs")
    figure.colorbar(image, ax=axis, label="PCA loading")
    _save_figure(figure, output_dir / "hierarchy_feature_pca_loadings_heatmap")

    scaled_matrix = StandardScaler().fit_transform(matrix)
    cluster_values = np.sort(np.unique(labels))
    global_median = matrix.median(axis=0)
    global_mad = (matrix - global_median).abs().median(axis=0).replace(0, np.nan)
    rng = np.random.default_rng(random_seed)
    median_rows = []
    separation_rows = []
    for feature_index, feature_name in enumerate(feature_columns):
        values = matrix[feature_name].to_numpy(dtype=float)
        groups = [values[labels == cluster] for cluster in cluster_values]
        groups = [group[np.isfinite(group)] for group in groups if np.sum(np.isfinite(group)) > 0]
        try:
            kruskal_stat, kruskal_p = stats.kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)
        except ValueError:
            kruskal_stat, kruskal_p = np.nan, np.nan

        medians = []
        for cluster_value in cluster_values:
            member_mask = labels == cluster_value
            raw_values = values[member_mask]
            standardized_values = scaled_matrix[member_mask, feature_index]
            median_raw = float(np.nanmedian(raw_values))
            median_standardized = float(np.nanmedian(standardized_values))
            medians.append(median_raw)
            median_rows.append(
                {
                    "cluster": int(cluster_value),
                    "feature": feature_name,
                    "n_cells": int(np.sum(member_mask)),
                    "median_raw": median_raw,
                    "median_standardized": median_standardized,
                    "robust_effect_vs_global_mad": (
                        float((median_raw - global_median[feature_name]) / global_mad[feature_name])
                        if np.isfinite(global_mad[feature_name]) and global_mad[feature_name] > 0
                        else np.nan
                    ),
                }
            )

        mad = float(global_mad[feature_name]) if np.isfinite(global_mad[feature_name]) else np.nan
        median_range = float(np.nanmax(medians) - np.nanmin(medians)) if len(medians) else np.nan
        observed_effect = float(median_range / mad) if np.isfinite(mad) and mad > 0 else np.nan
        null_effects = []
        if np.isfinite(observed_effect) and n_permutations > 0:
            for _ in range(int(n_permutations)):
                permuted_labels = rng.permutation(labels)
                null_range = _cluster_median_range(values, permuted_labels, cluster_values)
                null_effects.append(float(null_range / mad) if np.isfinite(null_range) else np.nan)
        null_effects = np.asarray(null_effects, dtype=float)
        valid_null = null_effects[np.isfinite(null_effects)]
        permutation_p = (
            float((1 + np.sum(valid_null >= observed_effect)) / (1 + valid_null.size))
            if valid_null.size > 0 and np.isfinite(observed_effect)
            else np.nan
        )
        separation_rows.append(
            {
                "feature": feature_name,
                "kruskal_h": float(kruskal_stat) if np.isfinite(kruskal_stat) else np.nan,
                "kruskal_p": float(kruskal_p) if np.isfinite(kruskal_p) else np.nan,
                "permutation_p": permutation_p,
                "median_range_raw": median_range,
                "median_range_over_global_mad": observed_effect,
                "n_permutations": int(valid_null.size),
            }
        )

    cluster_medians_df = pd.DataFrame(median_rows)
    cluster_medians_df.to_csv(output_dir / "hierarchy_feature_cluster_medians.csv", index=False)
    separation_df = pd.DataFrame(separation_rows)
    separation_df["kruskal_p_fdr_bh"] = _fdr_bh(separation_df["kruskal_p"])
    separation_df["permutation_p_fdr_bh"] = _fdr_bh(separation_df["permutation_p"])
    separation_df = separation_df.sort_values(
        ["median_range_over_global_mad", "permutation_p"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)
    separation_df.insert(0, "rank", np.arange(1, len(separation_df) + 1))
    separation_df.to_csv(output_dir / "hierarchy_feature_cluster_separation.csv", index=False)

    figure, axis = plt.subplots(figsize=(8.5, max(4.5, 0.45 * len(separation_df))))
    ordered = separation_df.sort_values("median_range_over_global_mad", ascending=True)
    colors = np.where(ordered["permutation_p_fdr_bh"].to_numpy(dtype=float) < 0.05, "#E45756", "#9D9D9D")
    axis.barh(ordered["feature"], ordered["median_range_over_global_mad"], color=colors)
    axis.set_xlabel("Cluster-median range / global MAD")
    axis.set_ylabel("Feature")
    axis.set_title("Feature separation of final hierarchical clusters")
    _save_figure(figure, output_dir / "hierarchy_feature_cluster_separation")

    median_heatmap = cluster_medians_df.pivot(index="cluster", columns="feature", values="median_standardized")
    median_heatmap = median_heatmap.reindex(columns=contribution_df["feature"].tolist())
    figure, axis = plt.subplots(figsize=(max(8, 0.85 * len(feature_columns)), max(3.5, 0.8 * len(cluster_values))))
    image = axis.imshow(median_heatmap.to_numpy(dtype=float), aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    axis.set_xticks(np.arange(len(median_heatmap.columns)))
    axis.set_xticklabels(median_heatmap.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(median_heatmap.index)))
    axis.set_yticklabels([f"Cluster {value}" for value in median_heatmap.index])
    axis.set_title("Cluster median feature values (standardized)")
    figure.colorbar(image, ax=axis, label="Median standardized feature value")
    _save_figure(figure, output_dir / "hierarchy_feature_cluster_median_heatmap")

    base_cluster_count = int(np.unique(labels).size)
    stability_rows = []
    for dropped_feature in feature_columns:
        retained_features = [feature for feature in feature_columns if feature != dropped_feature]
        reduced_matrix = _prepare_feature_matrix(feature_df.reset_index(drop=True), retained_features)
        reduced_scaled = StandardScaler().fit_transform(reduced_matrix)
        reduced_pca = PCA(n_components=0.90, random_state=0)
        reduced_scores = reduced_pca.fit_transform(reduced_scaled)
        reduced_linkage = linkage(reduced_scores, method="ward")
        reduced_labels = fcluster(reduced_linkage, t=base_cluster_count, criterion="maxclust")
        ari = float(adjusted_rand_score(labels, reduced_labels))
        stability_rows.append(
            {
                "dropped_feature": dropped_feature,
                "adjusted_rand_index_vs_full": ari,
                "ari_loss_vs_full": float(1.0 - ari),
                "n_pca_components_after_drop": int(reduced_pca.n_components_),
                "n_clusters_after_drop": int(np.unique(reduced_labels).size),
                "reference_cluster_count": base_cluster_count,
            }
        )
    stability_df = pd.DataFrame(stability_rows).sort_values("ari_loss_vs_full", ascending=False).reset_index(drop=True)
    stability_df.insert(0, "rank", np.arange(1, len(stability_df) + 1))
    stability_df.to_csv(output_dir / "hierarchy_feature_leave_one_out_stability.csv", index=False)

    figure, axis = plt.subplots(figsize=(8.5, max(4.5, 0.45 * len(stability_df))))
    ordered = stability_df.sort_values("ari_loss_vs_full", ascending=True)
    axis.barh(ordered["dropped_feature"], ordered["ari_loss_vs_full"], color="#E45756")
    axis.set_xlabel("1 − adjusted Rand index after feature removal")
    axis.set_ylabel("Removed feature")
    axis.set_title("Feature importance for hierarchical labels")
    _save_figure(figure, output_dir / "hierarchy_feature_leave_one_out_stability")

    linkage_matrix = np.asarray(clustering_result["linkage"], dtype=float)
    if linkage_matrix.shape[0] != len(labels) - 1:
        raise ValueError("Linkage matrix row count does not match the feature table.")
    leaf_members = _merge_leaf_members(linkage_matrix)
    merge_rows = []
    n_merges = linkage_matrix.shape[0]
    for merge_index, row in enumerate(linkage_matrix):
        left_node, right_node = int(row[0]), int(row[1])
        left_members = leaf_members[left_node]
        right_members = leaf_members[right_node]
        left_median = np.nanmedian(scaled_matrix[left_members], axis=0)
        right_median = np.nanmedian(scaled_matrix[right_members], axis=0)
        merge_fraction = float((merge_index + 1) / n_merges)
        merge_phase = "early" if merge_fraction <= 1 / 3 else "late" if merge_fraction >= 2 / 3 else "middle"
        for feature_index, feature_name in enumerate(feature_columns):
            median_difference = float(left_median[feature_index] - right_median[feature_index])
            merge_rows.append(
                {
                    "merge_step": int(merge_index + 1),
                    "merge_fraction": merge_fraction,
                    "merge_phase": merge_phase,
                    "merge_distance": float(row[2]),
                    "left_node": left_node,
                    "right_node": right_node,
                    "left_n_cells": int(left_members.size),
                    "right_n_cells": int(right_members.size),
                    "feature": feature_name,
                    "left_median_standardized": float(left_median[feature_index]),
                    "right_median_standardized": float(right_median[feature_index]),
                    "median_difference_standardized": median_difference,
                    "abs_median_difference_standardized": float(abs(median_difference)),
                }
            )
    merge_df = pd.DataFrame(merge_rows)
    merge_df.to_csv(output_dir / "hierarchy_feature_merge_differences.csv", index=False)

    merge_summary_df = (
        merge_df.groupby(["feature", "merge_phase"], as_index=False)
        .agg(
            mean_abs_median_difference_standardized=("abs_median_difference_standardized", "mean"),
            median_abs_median_difference_standardized=("abs_median_difference_standardized", "median"),
        )
    )
    merge_summary_df.to_csv(output_dir / "hierarchy_feature_merge_summary.csv", index=False)

    merge_heatmap = merge_df.pivot(index="merge_step", columns="feature", values="abs_median_difference_standardized")
    merge_heatmap = merge_heatmap.reindex(columns=contribution_df["feature"].tolist())
    figure, axis = plt.subplots(figsize=(max(9, 0.9 * len(feature_columns)), max(6, 0.14 * n_merges + 3)))
    image = axis.imshow(merge_heatmap.to_numpy(dtype=float), aspect="auto", cmap="magma")
    axis.set_xticks(np.arange(merge_heatmap.shape[1]))
    axis.set_xticklabels(merge_heatmap.columns, rotation=45, ha="right")
    axis.set_ylabel("Dendrogram merge step (early → late)")
    axis.set_xlabel("Feature")
    axis.set_title("Standardized feature contrast at every dendrogram merge")
    figure.colorbar(image, ax=axis, label="|child-group median difference| (standardized)")
    _save_figure(figure, output_dir / "hierarchy_feature_merge_differences_heatmap")

    merge_phase_pivot = merge_summary_df.pivot(
        index="feature", columns="merge_phase", values="mean_abs_median_difference_standardized"
    ).reindex(contribution_df["feature"].tolist())
    figure, axis = plt.subplots(figsize=(max(9, 0.9 * len(feature_columns)), 5.5))
    x_positions = np.arange(len(merge_phase_pivot.index))
    for offset, phase, color in [(-0.24, "early", "#4C78A8"), (0.0, "middle", "#72B7B2"), (0.24, "late", "#E45756")]:
        if phase in merge_phase_pivot.columns:
            axis.bar(x_positions + offset, merge_phase_pivot[phase], width=0.23, label=phase, color=color)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(merge_phase_pivot.index, rotation=45, ha="right")
    axis.set_ylabel("Mean |child-group median difference| (standardized)")
    axis.set_title("Feature contrasts across early, middle, and late dendrogram merges")
    axis.legend(title="Merge phase")
    _save_figure(figure, output_dir / "hierarchy_feature_merge_phase_summary")

    return {
        "output_dir": str(output_dir),
        "pca_loadings": pca_loadings_df,
        "pca_contributions": contribution_df,
        "cluster_medians": cluster_medians_df,
        "cluster_separation": separation_df,
        "leave_one_out_stability": stability_df,
        "merge_differences": merge_df,
        "merge_summary": merge_summary_df,
    }
