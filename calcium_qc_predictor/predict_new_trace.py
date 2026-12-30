from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .features import extract_psd_features, extract_time_domain_features
from .preprocessing import preprocess_dff


def _features_for_new_trace(dff: np.ndarray, frame_rate_hz: float, config: Config) -> pd.DataFrame:
    pre = preprocess_dff(dff, frame_rate_hz, config)
    row = {}
    row.update(extract_time_domain_features(pre["dff_raw"], pre["dff_detrended"], frame_rate_hz, config))
    row.update(extract_psd_features(pre["dff_detrended"], frame_rate_hz, config))
    return pd.DataFrame([row])


def _ood_report(X: pd.DataFrame, training_feature_table: pd.DataFrame, feature_columns: list[str], config: Config) -> dict[str, Any]:
    train = training_feature_table[feature_columns].apply(pd.to_numeric, errors="coerce")
    x = X.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    median = train.median(axis=0)
    mad = (train - median).abs().median(axis=0) * 1.4826
    z = (x.iloc[0] - median) / (mad + config.epsilon)
    high = z.abs() > config.ood_abs_z_threshold
    key_high = [name for name in config.ood_key_features if name in z.index and abs(float(z[name])) > config.ood_key_abs_z_threshold]
    return {
        "is_ood": bool(high.mean() > config.ood_fraction_threshold or len(key_high) > 0),
        "fraction_features_abs_robust_z_gt_3": float(high.mean()),
        "features_abs_robust_z_gt_3": high[high].index.tolist(),
        "key_features_abs_robust_z_gt_5": key_high,
    }


def predict_q_from_new_calcium(dff: np.ndarray, frame_rate_hz: float, fitted_model_bundle: dict[str, Any]) -> dict[str, Any]:
    config: Config = fitted_model_bundle["config"]
    model = fitted_model_bundle["model"]
    feature_columns = fitted_model_bundle["feature_columns"]
    X = _features_for_new_trace(dff, frame_rate_hz, config)
    psd_feature_columns = [
        col
        for col in feature_columns
        if col.startswith("psd_bin_")
        or col.startswith("relative_power_")
        or col in {"spectral_centroid_hz", "spectral_entropy", "psd_slope_0p1_2_hz"}
    ]
    missing_required_psd = bool(psd_feature_columns and X[psd_feature_columns].isna().any(axis=1).iloc[0])
    if missing_required_psd:
        ood = _ood_report(X, fitted_model_bundle["training_feature_table"], feature_columns, config)
        return {
            "Qhat": np.nan,
            "Qhat_median": np.nan,
            "Qhat_p10": np.nan,
            "Qhat_p90": np.nan,
            "prediction_available": False,
            "unavailable_reason": "required_model_features_missing_or_psd_unsupported",
            "psd_supported": bool(X.get("psd_supported", pd.Series([False])).iloc[0]),
            "psd_unsupported_reason": X.get("psd_unsupported_reason", pd.Series([None])).iloc[0],
            "ood": ood,
        }
    pred_z = float(model.predict(X[feature_columns])[0])
    qhat = float(np.tanh(pred_z))
    bootstrap_models = fitted_model_bundle.get("bootstrap_models", [])
    if bootstrap_models:
        boot_q = np.array([np.tanh(m.predict(X[feature_columns])[0]) for m in bootstrap_models], dtype=float)
        lo, med, hi = np.nanpercentile(boot_q, [10, 50, 90])
    else:
        lo = med = hi = qhat
    ood = _ood_report(X, fitted_model_bundle["training_feature_table"], feature_columns, config)
    return {
        "Qhat": qhat,
        "Qhat_median": float(med),
        "Qhat_p10": float(lo),
        "Qhat_p90": float(hi),
        "prediction_available": True,
        "psd_supported": bool(X.get("psd_supported", pd.Series([False])).iloc[0]),
        "psd_unsupported_reason": X.get("psd_unsupported_reason", pd.Series([None])).iloc[0],
        "ood": ood,
    }
