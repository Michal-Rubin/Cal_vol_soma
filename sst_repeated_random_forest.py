"""Repeated stratified Random Forest evaluation for SST cluster labels."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit


def _numeric_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "median": np.nan, "p025": np.nan, "p975": np.nan}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p025": float(np.quantile(values, 0.025)),
        "p975": float(np.quantile(values, 0.975)),
    }


def _cell_folder_from_row(row):
    for column in ("folder", "Link"):
        value = row.get(column, "")
        if isinstance(value, str) and value.strip():
            return value.strip()
    trace_path = row.get("trace_path", "")
    if isinstance(trace_path, str) and trace_path.strip():
        return str(Path(trace_path).parent)
    return ""


def _read_trace(path):
    return np.asarray(pd.read_csv(path), dtype=float).ravel()


def _read_mask(path, length):
    if not os.path.isfile(path):
        return np.ones(length, dtype=bool)
    mask = np.asarray(pd.read_csv(path), dtype=bool).ravel()
    if mask.size == length:
        return mask
    aligned = np.ones(length, dtype=bool)
    aligned[: min(length, mask.size)] = mask[: min(length, mask.size)]
    return aligned


def _downsample_xy(time_s, values, max_points):
    time_s = np.asarray(time_s, dtype=float).ravel()
    values = np.asarray(values, dtype=float).ravel()
    size = min(time_s.size, values.size)
    time_s = time_s[:size]
    values = values[:size]
    if size <= int(max_points):
        return time_s, values
    keep = np.unique(np.linspace(0, size - 1, int(max_points)).round().astype(int))
    return time_s[keep], values[keep]


def _write_ambiguous_trace_figure(
    ambiguous_df,
    output_dir,
    cal_sr_default,
    vol_sr_default,
    max_points_per_trace,
    save_svg,
):
    output_dir = Path(output_dir)
    trace_rows = []
    skipped_rows = []
    for _, record in ambiguous_df.iterrows():
        folder = _cell_folder_from_row(record)
        voltage_path = os.path.join(folder, "volTraceDF.csv")
        calcium_path = os.path.join(folder, "calTraceDF.csv")
        if not (os.path.isfile(voltage_path) and os.path.isfile(calcium_path)):
            skipped_rows.append({"folder": folder, "reason": "missing_volTraceDF_or_calTraceDF"})
            continue
        try:
            voltage = _read_trace(voltage_path)
            calcium = _read_trace(calcium_path)
            voltage_mask = _read_mask(os.path.join(folder, "volMask.csv"), voltage.size)
            calcium_mask = _read_mask(os.path.join(folder, "calMask.csv"), calcium.size)
            voltage = voltage.astype(float)
            calcium = calcium.astype(float)
            voltage[~voltage_mask] = np.nan
            calcium[~calcium_mask] = np.nan
            try:
                from spike_index_utils import load_final_spikes_resolved

                spike_indices, _payload, spike_source, spike_info = load_final_spikes_resolved(folder)
                spike_indices = np.asarray(spike_indices if spike_indices is not None else [], dtype=int)
            except Exception as exc:
                spike_indices = np.array([], dtype=int)
                spike_source = ""
                spike_info = {"error": str(exc)}
            spike_indices = spike_indices[(spike_indices >= 0) & (spike_indices < voltage.size)]
            cal_sr = pd.to_numeric(record.get("fs", np.nan), errors="coerce")
            cal_sr = float(cal_sr) if np.isfinite(cal_sr) and cal_sr > 0 else float(cal_sr_default)
            trace_rows.append(
                {
                    "record": record,
                    "folder": folder,
                    "voltage": voltage,
                    "calcium": calcium,
                    "spike_indices": spike_indices,
                    "cal_sr_hz": cal_sr,
                    "vol_sr_hz": float(vol_sr_default),
                    "spike_source": spike_source,
                    "spike_coordinate_system": spike_info.get("coordinate_system_in", "unknown"),
                }
            )
        except Exception as exc:
            skipped_rows.append({"folder": folder, "reason": f"trace_load_error:{exc}"})

    skipped_csv = output_dir / "random_forst_class_ambiguous_trace_plot_skipped.csv"
    pd.DataFrame(skipped_rows).to_csv(skipped_csv, index=False)
    row_map_rows = []
    if not trace_rows:
        return None, None, pd.DataFrame(row_map_rows), skipped_csv

    subtitles = []
    for row_index, item in enumerate(trace_rows, start=1):
        record = item["record"]
        label = str(record.get("true_label", ""))
        mean_probability = pd.to_numeric(record.get("mean_true_class_probability", np.nan), errors="coerce")
        agreement = pd.to_numeric(record.get("dominant_prediction_fraction", np.nan), errors="coerce")
        subtitles.append(
            f"{Path(item['folder']).name} | true cluster={label} | "
            f"mean P(true)={mean_probability:.2f} | prediction agreement={agreement:.2f}"
        )
        row_map_rows.append(
            {
                "subplot_row": row_index,
                "folder": item["folder"],
                "true_label": label,
                "mean_true_class_probability": mean_probability,
                "dominant_prediction_fraction": agreement,
                "ambiguous_reason": record.get("ambiguous_reason", ""),
                "spike_source": item["spike_source"],
                "spike_coordinate_system": item["spike_coordinate_system"],
            }
        )

    figure = make_subplots(
        rows=len(trace_rows),
        cols=1,
        specs=[[{"secondary_y": True}] for _ in trace_rows],
        subplot_titles=subtitles,
        vertical_spacing=min(0.04, 0.6 / max(len(trace_rows), 1)),
    )
    for row_index, item in enumerate(trace_rows, start=1):
        voltage_time = np.arange(item["voltage"].size, dtype=float) / item["vol_sr_hz"]
        calcium_time = np.arange(item["calcium"].size, dtype=float) / item["cal_sr_hz"]
        voltage_time, voltage = _downsample_xy(voltage_time, item["voltage"], max_points_per_trace)
        calcium_time, calcium = _downsample_xy(calcium_time, item["calcium"], max_points_per_trace)
        figure.add_trace(
            go.Scatter(
                x=voltage_time,
                y=voltage,
                mode="lines",
                line=dict(color="#1f77b4", width=1),
                name="voltage",
                showlegend=row_index == 1,
            ),
            row=row_index,
            col=1,
            secondary_y=False,
        )
        figure.add_trace(
            go.Scatter(
                x=calcium_time,
                y=calcium,
                mode="lines",
                line=dict(color="#7B2CBF", width=1.2),
                name="calcium",
                showlegend=row_index == 1,
            ),
            row=row_index,
            col=1,
            secondary_y=True,
        )
        spikes = item["spike_indices"]
        if spikes.size:
            figure.add_trace(
                go.Scatter(
                    x=spikes.astype(float) / item["vol_sr_hz"],
                    y=item["voltage"][spikes],
                    mode="markers",
                    marker=dict(color="black", size=4),
                    name="spikes",
                    showlegend=row_index == 1,
                ),
                row=row_index,
                col=1,
                secondary_y=False,
            )
        figure.update_yaxes(title_text="Voltage", row=row_index, col=1, secondary_y=False)
        figure.update_yaxes(title_text="Calcium", row=row_index, col=1, secondary_y=True)
        figure.update_xaxes(title_text="Time (s)", row=row_index, col=1)

    figure.update_layout(
        template="simple_white",
        width=1800,
        height=max(550, min(1000 * len(trace_rows), 6500)),
        title="Ambiguous SST Random Forest classification traces",
        showlegend=True,
    )
    html_path = output_dir / "random_forst_class_ambiguous_traces.html"
    svg_path = output_dir / "random_forst_class_ambiguous_traces.svg" if bool(save_svg) else None
    figure.write_html(html_path)
    if svg_path is not None:
        try:
            figure.write_image(svg_path)
        except Exception:
            svg_path = None
    return str(html_path), (str(svg_path) if svg_path is not None else None), pd.DataFrame(row_map_rows), skipped_csv


def run_repeated_stratified_random_forest(
    work,
    feature_columns,
    label_column,
    random_forest_model,
    output_dir,
    plot_dir,
    n_repeats=500,
    test_size=0.20,
    random_state=0,
    ambiguous_max_mean_true_probability=0.70,
    ambiguous_min_prediction_agreement=0.80,
    ambiguous_min_test_evaluations=20,
    cal_sr_default=30.0,
    vol_sr_default=500.0,
    max_points_per_trace=5000,
    save_svg=True,
):
    """Repeated stratified held-out Random Forest evaluation with ambiguity outputs."""
    output_dir = Path(output_dir)
    plot_dir = Path(plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    data = work.reset_index(drop=True).copy()
    features = data.loc[:, feature_columns].to_numpy(dtype=float)
    labels = data[label_column].astype(str).to_numpy()
    classes = np.array(sorted(np.unique(labels), key=lambda value: int(value) if value.lstrip("-").isdigit() else value))
    splitter = StratifiedShuffleSplit(
        n_splits=int(n_repeats),
        test_size=float(test_size),
        random_state=int(random_state),
    )

    split_rows = []
    class_rows = []
    prediction_rows = []
    for repeat_index, (train_indices, test_indices) in enumerate(splitter.split(features, labels), start=1):
        model = clone(random_forest_model)
        model.fit(features[train_indices], labels[train_indices])
        predicted = model.predict(features[test_indices]).astype(str)
        probabilities = model.predict_proba(features[test_indices])
        model_classes = model.classes_.astype(str)
        class_to_index = {label: index for index, label in enumerate(model_classes)}
        true_probabilities = np.asarray(
            [probabilities[row_index, class_to_index[labels[cell_index]]] for row_index, cell_index in enumerate(test_indices)],
            dtype=float,
        )
        maximum_probabilities = np.max(probabilities, axis=1)
        sorted_probabilities = np.sort(probabilities, axis=1)
        probability_margins = (
            sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
            if probabilities.shape[1] >= 2
            else np.ones(probabilities.shape[0], dtype=float)
        )
        split_rows.append(
            {
                "repeat": repeat_index,
                "n_train": int(train_indices.size),
                "n_test": int(test_indices.size),
                "accuracy": float(accuracy_score(labels[test_indices], predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(labels[test_indices], predicted)),
                "macro_f1": float(f1_score(labels[test_indices], predicted, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(labels[test_indices], predicted, average="weighted", zero_division=0)),
            }
        )
        matrix = confusion_matrix(labels[test_indices], predicted, labels=classes)
        for class_index, class_label in enumerate(classes):
            denominator = int(matrix[class_index].sum())
            class_rows.append(
                {
                    "repeat": repeat_index,
                    "class_label": class_label,
                    "n_test_class": denominator,
                    "recall": float(matrix[class_index, class_index] / denominator) if denominator else np.nan,
                }
            )
        for row_index, cell_index in enumerate(test_indices):
            prediction_rows.append(
                {
                    "repeat": repeat_index,
                    "source_row": int(cell_index),
                    "true_label": labels[cell_index],
                    "pred_label": predicted[row_index],
                    "correct": bool(predicted[row_index] == labels[cell_index]),
                    "true_class_probability": float(true_probabilities[row_index]),
                    "max_class_probability": float(maximum_probabilities[row_index]),
                    "probability_margin": float(probability_margins[row_index]),
                }
            )

    split_metrics_df = pd.DataFrame(split_rows)
    class_metrics_df = pd.DataFrame(class_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    split_metrics_csv = output_dir / "random_forst_class_split_metrics.csv"
    class_metrics_csv = output_dir / "random_forst_class_class_recall_by_split.csv"
    predictions_csv = output_dir / "random_forst_class_heldout_predictions.csv"
    split_metrics_df.to_csv(split_metrics_csv, index=False)
    class_metrics_df.to_csv(class_metrics_csv, index=False)
    predictions_df.to_csv(predictions_csv, index=False)

    summary_rows = []
    for metric_name in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]:
        summary_rows.append({"metric": metric_name, **_numeric_summary(split_metrics_df[metric_name])})
    for class_label, subset in class_metrics_df.groupby("class_label"):
        summary_rows.append({"metric": f"recall_cluster_{class_label}", **_numeric_summary(subset["recall"])})
    summary_df = pd.DataFrame(summary_rows)
    summary_df["n_repeats"] = int(n_repeats)
    summary_df["test_size"] = float(test_size)
    summary_df["random_state"] = int(random_state)
    summary_csv = output_dir / "random_forst_class_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    aggregate_rows = []
    for source_row, subset in predictions_df.groupby("source_row", sort=True):
        counts = subset["pred_label"].value_counts()
        dominant_label = str(counts.index[0])
        dominant_fraction = float(counts.iloc[0] / len(subset))
        base = data.iloc[int(source_row)].to_dict()
        mean_true_probability = float(subset["true_class_probability"].mean())
        ambiguous_reasons = []
        if mean_true_probability < float(ambiguous_max_mean_true_probability):
            ambiguous_reasons.append("low_mean_true_class_probability")
        if dominant_fraction < float(ambiguous_min_prediction_agreement):
            ambiguous_reasons.append("unstable_heldout_prediction")
        aggregate_rows.append(
            {
                **base,
                "source_row": int(source_row),
                "true_label": str(subset["true_label"].iloc[0]),
                "n_heldout_evaluations": int(len(subset)),
                "heldout_accuracy": float(subset["correct"].mean()),
                "mean_true_class_probability": mean_true_probability,
                "mean_max_class_probability": float(subset["max_class_probability"].mean()),
                "mean_probability_margin": float(subset["probability_margin"].mean()),
                "dominant_prediction": dominant_label,
                "dominant_prediction_fraction": dominant_fraction,
                "ambiguous_reason": ";".join(ambiguous_reasons),
                "is_ambiguous": bool(
                    len(subset) >= int(ambiguous_min_test_evaluations) and len(ambiguous_reasons) > 0
                ),
            }
        )
    cell_summary_df = pd.DataFrame(aggregate_rows)
    cell_summary_csv = output_dir / "random_forst_class_cell_heldout_summary.csv"
    cell_summary_df.to_csv(cell_summary_csv, index=False)
    ambiguous_df = cell_summary_df[cell_summary_df["is_ambiguous"]].copy()
    ambiguous_df = ambiguous_df.sort_values(
        ["mean_true_class_probability", "dominant_prediction_fraction", "heldout_accuracy"],
        ascending=[True, True, True],
    )
    ambiguous_csv = output_dir / "random_forst_class_ambiguous_traces.csv"
    ambiguous_df.to_csv(ambiguous_csv, index=False)

    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Balanced accuracy across stratified 80/20 splits",
            "Macro-F1 across stratified 80/20 splits",
            "Held-out recall by cluster",
            "Per-cell held-out confidence and accuracy",
        ),
    )
    figure.add_trace(go.Histogram(x=split_metrics_df["balanced_accuracy"], nbinsx=25, marker_color="#4C78A8", showlegend=False), row=1, col=1)
    figure.add_trace(go.Histogram(x=split_metrics_df["macro_f1"], nbinsx=25, marker_color="#F58518", showlegend=False), row=1, col=2)
    for class_label, subset in class_metrics_df.groupby("class_label", sort=True):
        figure.add_trace(
            go.Box(
                x=[f"Cluster {class_label}"] * len(subset),
                y=subset["recall"],
                name=f"Cluster {class_label}",
                boxpoints="all",
                jitter=0.25,
                pointpos=0.0,
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    figure.add_trace(
        go.Scatter(
            x=cell_summary_df["mean_true_class_probability"],
            y=cell_summary_df["heldout_accuracy"],
            mode="markers",
            marker=dict(
                color=np.where(cell_summary_df["is_ambiguous"], "#E45756", "#54A24B"),
                size=9,
                line=dict(color="rgba(0,0,0,0.45)", width=0.6),
            ),
            text=cell_summary_df.get("folder", pd.Series([""] * len(cell_summary_df))).astype(str),
            hovertemplate="%{text}<br>mean P(true)=%{x:.3f}<br>held-out accuracy=%{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    figure.add_vline(x=float(ambiguous_max_mean_true_probability), line_dash="dot", line_color="#E45756", row=2, col=2)
    figure.update_xaxes(title_text="Balanced accuracy", row=1, col=1)
    figure.update_xaxes(title_text="Macro-F1", row=1, col=2)
    figure.update_xaxes(title_text="Cluster", row=2, col=1)
    figure.update_xaxes(title_text="Mean held-out P(true cluster)", row=2, col=2)
    figure.update_yaxes(title_text="Count", row=1, col=1)
    figure.update_yaxes(title_text="Count", row=1, col=2)
    figure.update_yaxes(title_text="Recall", row=2, col=1)
    figure.update_yaxes(title_text="Held-out accuracy", row=2, col=2)
    figure.update_layout(
        template="simple_white",
        width=1450,
        height=950,
        title=(
            f"Repeated stratified Random Forest classification | {int(n_repeats)} repeats | "
            f"test fraction={float(test_size):.2f} | ambiguous cells={len(ambiguous_df)}"
        ),
        showlegend=False,
    )
    figure_html = output_dir / "random_forst_class.html"
    figure_svg = output_dir / "random_forst_class.svg" if bool(save_svg) else None
    figure.write_html(figure_html)
    if figure_svg is not None:
        try:
            figure.write_image(figure_svg)
        except Exception:
            figure_svg = None

    trace_html, trace_svg, row_map_df, trace_skipped_csv = _write_ambiguous_trace_figure(
        ambiguous_df=ambiguous_df,
        output_dir=plot_dir,
        cal_sr_default=cal_sr_default,
        vol_sr_default=vol_sr_default,
        max_points_per_trace=max_points_per_trace,
        save_svg=save_svg,
    )
    trace_row_map_csv = plot_dir / "random_forst_class_ambiguous_trace_row_map.csv"
    row_map_df.to_csv(trace_row_map_csv, index=False)

    return {
        "split_metrics": split_metrics_df,
        "class_metrics": class_metrics_df,
        "heldout_predictions": predictions_df,
        "summary": summary_df,
        "cell_summary": cell_summary_df,
        "ambiguous": ambiguous_df,
        "split_metrics_csv": str(split_metrics_csv),
        "class_metrics_csv": str(class_metrics_csv),
        "heldout_predictions_csv": str(predictions_csv),
        "summary_csv": str(summary_csv),
        "cell_summary_csv": str(cell_summary_csv),
        "ambiguous_csv": str(ambiguous_csv),
        "summary_html": str(figure_html),
        "summary_svg": str(figure_svg) if figure_svg is not None else None,
        "ambiguous_trace_html": trace_html,
        "ambiguous_trace_svg": trace_svg,
        "ambiguous_trace_row_map_csv": str(trace_row_map_csv),
        "ambiguous_trace_skipped_csv": str(trace_skipped_csv),
    }
