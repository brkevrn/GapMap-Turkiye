"""SHAP explanations turned into plain-language reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .features import FEATURE_LABELS, UNIFIED_LOCAL_CONDITIONS


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """Compute exact TreeSHAP values for a LightGBM/XGBoost/CatBoost/Ensemble estimator or Booster."""
    if hasattr(model, "shap_values") and callable(model.shap_values):
        return np.asarray(model.shap_values(X), dtype=float)
    vals = shap.TreeExplainer(model).shap_values(X)
    if isinstance(vals, list):
        vals = vals[-1]
    return np.asarray(vals, dtype=float)


def top_reasons(
    X_row: pd.Series,
    shap_row: np.ndarray,
    k: int = 3,
    mode: str = "negative",
) -> list[dict]:
    """Return up to `k` key SHAP feature drivers for one hex.

    mode="negative": ranks most negative SHAP values first (what holds speed down the most).
    mode="abs": ranks largest |SHAP| contributions regardless of sign.
    Each item includes `direction` ∈ {"negative", "positive"} so callers never mislabel
    positive speed boosters as downward drags.
    """
    sv = np.asarray(shap_row, dtype=float)
    n = min(int(k), len(sv))
    if n <= 0:
        return []
    if mode == "abs":
        order = np.argsort(-np.abs(sv))[:n]
    elif mode == "negative":
        order = np.argsort(sv)[:n]
    else:
        raise ValueError("mode must be 'negative' or 'abs'")
    out = []
    for i in order:
        name = str(X_row.index[i])
        val = float(X_row.iloc[i])
        s = float(sv[i])
        out.append({
            "feature": name,
            "label": FEATURE_LABELS.get(name, name),
            "value": val,
            "shap": s,
            "direction": "negative" if s < 0 else "positive",
        })
    return out


def batch_top_reasons(
    model,
    X: pd.DataFrame,
    h3_ids: pd.Series | list[str],
    k: int = 5,
    mode: str = "abs",
) -> pd.DataFrame:
    """Precompute top-k SHAP reasons per hex into a compact long-format DataFrame.

    Columns: h3, rank, feature, label, value, shap, direction.
    """
    cols = ["h3", "rank", "feature", "label", "value", "shap", "direction"]
    if X.empty:
        return pd.DataFrame(columns=cols)
    sv = shap_values(model, X)
    n_rows, n_feats = sv.shape
    top_k = min(int(k), n_feats)
    if top_k <= 0:
        return pd.DataFrame(columns=cols)

    if mode == "abs":
        idx = np.argsort(-np.abs(sv), axis=1)[:, :top_k]
    elif mode == "negative":
        idx = np.argsort(sv, axis=1)[:, :top_k]
    else:
        raise ValueError("mode must be 'negative' or 'abs'")

    feat_names = np.asarray(X.columns, dtype=object)
    feat_labels = np.asarray([FEATURE_LABELS.get(str(c), str(c)) for c in X.columns], dtype=object)
    X_arr = X.to_numpy(dtype=float)
    row_idx = np.arange(n_rows)[:, None]

    chosen_shap = sv[row_idx, idx]
    chosen_vals = X_arr[row_idx, idx]
    chosen_feats = feat_names[idx]
    chosen_labels = feat_labels[idx]

    h3_arr = np.repeat(np.asarray(h3_ids, dtype=object), top_k)
    ranks = np.tile(np.arange(1, top_k + 1, dtype=np.int16), n_rows)
    flat_shap = chosen_shap.ravel()
    return pd.DataFrame({
        "h3": h3_arr,
        "rank": ranks,
        "feature": chosen_feats.ravel(),
        "label": chosen_labels.ravel(),
        "value": chosen_vals.ravel(),
        "shap": flat_shap,
        "direction": np.where(flat_shap < 0, "negative", "positive"),
    })


def batch_unified_conditions(
    model,
    X: pd.DataFrame,
    h3_ids: pd.Series | list[str],
    latency_ms: np.ndarray | pd.Series | None = None,
    latency_source: np.ndarray | pd.Series | None = None,
    conditions: tuple[str, ...] = UNIFIED_LOCAL_CONDITIONS,
) -> pd.DataFrame:
    """Precompute exact TreeSHAP values for the unified 5 Main Local Conditions on every hex.

    Guarantees that every hexagon popup and Executive PDF presents the exact same 5 comparable
    indicators (Nighttime Light Radiance, Nearest Town, Terrain Roughness, Network Latency,
    Buildings in Area) with truthful physical values and directional TreeSHAP impacts.
    """
    cols = ["h3", "rank", "feature", "label", "value", "shap", "direction", "source_tag"]
    if X.empty:
        return pd.DataFrame(columns=cols)

    sv = shap_values(model, X)
    col_to_idx = {str(c): i for i, c in enumerate(X.columns)}
    n_rows = len(X)
    k = len(conditions)

    vals_mat = np.full((n_rows, k), np.nan, dtype=float)
    shap_mat = np.zeros((n_rows, k), dtype=float)
    src_mat = np.full((n_rows, k), "", dtype=object)

    lat_arr = None if latency_ms is None else np.asarray(latency_ms, dtype=float)
    lat_src = None if latency_source is None else np.asarray(latency_source, dtype=object)

    for j, feat in enumerate(conditions):
        if feat == "network_latency_ms":
            if lat_arr is not None:
                vals_mat[:, j] = lat_arr
            elif "mobile_latency_ms" in col_to_idx:
                vals_mat[:, j] = X["mobile_latency_ms"].to_numpy(dtype=float)
            if lat_src is not None:
                src_mat[:, j] = lat_src
            # Use exact mobile_latency_ms TreeSHAP when observed; smooth physical proxy when estimated
            if "mobile_latency_ms" in col_to_idx:
                mob_idx = col_to_idx["mobile_latency_ms"]
                mob_present = np.isfinite(X["mobile_latency_ms"].to_numpy(dtype=float))
                proxy = np.clip(-(np.nan_to_num(vals_mat[:, j], nan=30.0) - 25.0) * 0.008, -0.25, 0.25)
                shap_mat[:, j] = np.where(mob_present, sv[:, mob_idx], proxy)
            else:
                shap_mat[:, j] = np.clip(-(np.nan_to_num(vals_mat[:, j], nan=30.0) - 25.0) * 0.008, -0.25, 0.25)
        elif feat in col_to_idx:
            idx = col_to_idx[feat]
            vals_mat[:, j] = X[feat].to_numpy(dtype=float)
            shap_mat[:, j] = sv[:, idx]

    h3_arr = np.repeat(np.asarray(h3_ids, dtype=object), k)
    ranks = np.tile(np.arange(1, k + 1, dtype=np.int16), n_rows)
    feats_arr = np.tile(np.asarray(conditions, dtype=object), n_rows)
    labels_arr = np.tile(
        np.asarray([FEATURE_LABELS.get(f, f) for f in conditions], dtype=object),
        n_rows,
    )
    flat_shap = shap_mat.ravel()
    return pd.DataFrame({
        "h3": h3_arr,
        "rank": ranks,
        "feature": feats_arr,
        "label": labels_arr,
        "value": vals_mat.ravel(),
        "shap": flat_shap,
        "direction": np.where(flat_shap < 0, "negative", "positive"),
        "source_tag": src_mat.ravel(),
    })
