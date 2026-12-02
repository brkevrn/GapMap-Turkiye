"""Strictly leak-free spatial-lag features for fiber-vs.-copper boundary detection.

Computes Matérn-3/2 distance-decayed neighbor averages of measured upload/download ratio
(`nbr_fixed_upload_ratio`) and distance to nearest measured block (`nearest_measured_fixed_km`):
  - During Spatial CV: each validation fold queries ONLY training folds (zero target leakage).
  - During Production Inference: strictly excludes self (`dist > exclude_self_km`) and shrinks
    smoothly toward the reference prior far from measured blocks.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

from .kriging import matern32_covariance, project_latlon_km


def compute_spatial_lag_from_reference(
    query_lat: np.ndarray,
    query_lon: np.ndarray,
    ref_lat: np.ndarray,
    ref_lon: np.ndarray,
    ref_values: np.ndarray,
    *,
    ref_weights: np.ndarray | None = None,
    k: int = 12,
    range_km: float = 4.5,
    max_dist_km: float = 35.0,
    exclude_self_km: float = 0.05,
    prior_value: float | None = None,
    prior_strength: float = 0.35,
    batch_size: int = 16_384,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute distance-decayed Matérn-3/2 neighbor lag and nearest-measured distance (km)."""
    q_lat = np.asarray(query_lat, dtype=float)
    q_lon = np.asarray(query_lon, dtype=float)
    r_lat = np.asarray(ref_lat, dtype=float)
    r_lon = np.asarray(ref_lon, dtype=float)
    r_val = np.asarray(ref_values, dtype=float)

    n_q = len(q_lat)
    valid = np.isfinite(r_lat) & np.isfinite(r_lon) & np.isfinite(r_val)
    r_lat, r_lon, r_val = r_lat[valid], r_lon[valid], r_val[valid]
    if ref_weights is not None:
        r_w = np.clip(np.asarray(ref_weights, dtype=float)[valid], 0.01, None)
    else:
        r_w = np.ones(len(r_val), dtype=float)

    if n_q == 0 or len(r_val) == 0:
        p0 = float(prior_value) if prior_value is not None else 0.25
        return np.full(n_q, p0, dtype=float), np.full(n_q, 50.0, dtype=float)

    prior = float(prior_value) if prior_value is not None else float(np.median(r_val))
    ref_xy, ref_lat_deg = project_latlon_km(r_lat, r_lon)
    q_xy, _ = project_latlon_km(q_lat, q_lon, ref_lat_deg=ref_lat_deg)
    tree = cKDTree(ref_xy)

    k_q = min(int(k) + 1, len(r_val))
    lag_out = np.full(n_q, prior, dtype=float)
    dist_out = np.full(n_q, 50.0, dtype=float)

    for start in range(0, n_q, int(batch_size)):
        end = min(start + int(batch_size), n_q)
        dists, idxs = tree.query(q_xy[start:end], k=k_q)
        if k_q == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        # Strictly exclude self-matches and out-of-range neighbors
        ok = (dists > float(exclude_self_km)) & (dists <= float(max_dist_km)) & np.isfinite(dists)
        # Nearest non-self distance (even if > max_dist_km, clipped at 50 km)
        non_self = (dists > float(exclude_self_km)) & np.isfinite(dists)
        d_masked = np.where(non_self, dists, 50.0)
        dist_out[start:end] = np.clip(np.min(d_masked, axis=1), 0.0, 50.0)

        kern = matern32_covariance(np.where(ok, dists, 1e6), sill=1.0, range_km=float(range_km))
        w_nb = np.where(ok, kern * r_w[idxs], 0.0)
        w_sum = np.sum(w_nb, axis=1)
        val_sum = np.sum(w_nb * r_val[idxs], axis=1)
        # Smooth Bayesian shrinkage toward prior when far from measured neighbors
        lag_out[start:end] = (val_sum + float(prior_strength) * prior) / (w_sum + float(prior_strength))

    return np.round(lag_out, 4), np.round(dist_out, 3)


def compute_oof_spatial_lags(
    lat: np.ndarray,
    lon: np.ndarray,
    values: np.ndarray,
    groups: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    k: int = 12,
    range_km: float = 4.5,
    max_dist_km: float = 35.0,
    n_splits: int = 5,
    prior_strength: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly out-of-fold spatial-lag values & nearest-reference distances across spatial blocks."""
    la = np.asarray(lat, dtype=float)
    lo = np.asarray(lon, dtype=float)
    va = np.asarray(values, dtype=float)
    gr = np.asarray(groups)
    wa = None if weights is None else np.asarray(weights, dtype=float)

    n = len(va)
    oof_lag = np.full(n, np.nan, dtype=float)
    oof_dist = np.full(n, 50.0, dtype=float)

    for tr, te in GroupKFold(n_splits=n_splits).split(va[:, None], va, gr):
        tr_valid = np.isfinite(va[tr])
        prior = float(np.median(va[tr][tr_valid])) if tr_valid.any() else 0.25
        lag_te, dist_te = compute_spatial_lag_from_reference(
            la[te],
            lo[te],
            la[tr],
            lo[tr],
            va[tr],
            ref_weights=None if wa is None else wa[tr],
            k=k,
            range_km=range_km,
            max_dist_km=max_dist_km,
            exclude_self_km=0.05,
            prior_value=prior,
            prior_strength=prior_strength,
        )
        oof_lag[te] = lag_te
        oof_dist[te] = dist_te

    return oof_lag, oof_dist
