"""Hybrid Spatial ML: Local Matérn-3/2 Simple Regression-Kriging on LightGBM residuals.

Captures spatial autocorrelation of local ISP fiber rollouts and regional broadband
pockets on top of a clean structural LightGBM trend model without polluting TreeSHAP
feature attributions. Smoothly decays to 0.0 residual adjustment far from measured cells.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

from .model import fit

EARTH_R_KM = 6371.0088


@dataclass(frozen=True)
class VariogramParams:
    """Fitted isotropic Matérn-3/2 covariance / semivariogram parameters."""

    nugget: float
    sill: float
    range_km: float
    total_var: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


def project_latlon_km(
    lat: np.ndarray,
    lon: np.ndarray,
    ref_lat_deg: float | None = None,
) -> tuple[np.ndarray, float]:
    """Project WGS84 lat/lon arrays to local tangent-plane (x_km, y_km) coordinates."""
    lat_arr = np.asarray(lat, dtype=float)
    lon_arr = np.asarray(lon, dtype=float)
    ref = float(np.mean(lat_arr)) if ref_lat_deg is None and len(lat_arr) else float(ref_lat_deg or 39.0)
    cos_lat = float(np.cos(np.radians(ref)))
    x = np.radians(lon_arr) * cos_lat * EARTH_R_KM
    y = np.radians(lat_arr) * EARTH_R_KM
    return np.column_stack([x, y]), ref


def matern32_covariance(dist_km: np.ndarray, sill: float, range_km: float) -> np.ndarray:
    """Isotropic Matérn (nu = 3/2) spatial covariance function."""
    d = np.maximum(np.asarray(dist_km, dtype=float), 0.0)
    r = max(float(range_km), 1e-3)
    scaled = np.sqrt(3.0) * d / r
    return float(sill) * (1.0 + scaled) * np.exp(-scaled)


def _matern32_semivariogram(h: np.ndarray, nugget: float, sill: float, range_km: float) -> np.ndarray:
    cov = matern32_covariance(h, sill=sill, range_km=range_km)
    return float(nugget) + float(sill) - cov


def fit_matern_variogram(
    lat: np.ndarray,
    lon: np.ndarray,
    residuals: np.ndarray,
    max_dist_km: float = 35.0,
    n_bins: int = 14,
    max_samples: int = 6000,
    random_state: int = 42,
) -> VariogramParams:
    """Estimate isotropic Matérn-3/2 variogram parameters from spatial residuals."""
    res = np.asarray(residuals, dtype=float)
    valid = np.isfinite(res) & np.isfinite(lat) & np.isfinite(lon)
    res = res[valid]
    tot_var = float(np.var(res)) if len(res) > 1 else 0.1
    if tot_var <= 1e-8 or len(res) < 30:
        return VariogramParams(nugget=max(tot_var, 1e-4), sill=0.0, range_km=8.0, total_var=max(tot_var, 1e-4))

    xy, _ = project_latlon_km(np.asarray(lat)[valid], np.asarray(lon)[valid])
    rng = np.random.default_rng(random_state)
    if len(xy) > max_samples:
        idx = rng.choice(len(xy), size=max_samples, replace=False)
        xy = xy[idx]
        res = res[idx]

    tree = cKDTree(xy)
    # Sample up to k=16 nearest neighbors per point for fast empirical semivariogram estimation
    k_nn = min(16, len(xy) - 1)
    dists, nbrs = tree.query(xy, k=k_nn + 1)
    d_flat = dists[:, 1:].ravel()
    r_i = np.repeat(res, k_nn)
    r_j = res[nbrs[:, 1:].ravel()]
    keep = (d_flat > 0.05) & (d_flat <= float(max_dist_km))
    d_flat = d_flat[keep]
    semi_flat = 0.5 * (r_i[keep] - r_j[keep]) ** 2

    if len(d_flat) < 50:
        return VariogramParams(nugget=0.75 * tot_var, sill=0.25 * tot_var, range_km=8.0, total_var=tot_var)

    edges = np.linspace(0.0, float(max_dist_km), n_bins + 1)
    bin_h: list[float] = []
    bin_g: list[float] = []
    bin_w: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (d_flat >= lo) & (d_flat < hi)
        cnt = int(mask.sum())
        if cnt >= 15:
            bin_h.append(float(np.mean(d_flat[mask])))
            bin_g.append(float(np.mean(semi_flat[mask])))
            bin_w.append(float(np.sqrt(cnt)))

    if len(bin_h) < 4:
        return VariogramParams(nugget=0.70 * tot_var, sill=0.30 * tot_var, range_km=8.0, total_var=tot_var)

    h_arr = np.asarray(bin_h, dtype=float)
    g_arr = np.asarray(bin_g, dtype=float)
    w_arr = np.asarray(bin_w, dtype=float)
    p0 = [max(0.5 * tot_var, 1e-4), max(0.5 * tot_var, 1e-4), 8.0]
    bounds = (
        [0.05 * tot_var, 0.0, 1.5],
        [1.5 * tot_var, 1.5 * tot_var, max(float(max_dist_km) * 1.2, 25.0)],
    )
    try:
        popt, _ = curve_fit(
            _matern32_semivariogram,
            h_arr,
            g_arr,
            p0=p0,
            sigma=1.0 / np.maximum(w_arr, 1.0),
            bounds=bounds,
            maxfev=3000,
        )
        nugget, sill, range_km = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        nugget, sill, range_km = 0.70 * tot_var, 0.30 * tot_var, 8.0

    # Keep sill bounded cleanly relative to total residual variance
    if sill < 1e-5:
        sill = 0.0
    return VariogramParams(nugget=nugget, sill=sill, range_km=range_km, total_var=tot_var)


class LocalMaternKriging:
    """Fast vectorized local Simple Kriging with a Matérn-3/2 covariance kernel.

    Fits an isotropic Matérn-3/2 variogram on spatial residuals and solves exact local
    `k × k` Kriging systems in batches via `cKDTree` + batched BLAS linear solves.
    """

    def __init__(self, k_neighbors: int = 16, max_dist_km: float | None = None, batch_size: int = 4096) -> None:
        self.k_neighbors = int(k_neighbors)
        self.max_dist_km = max_dist_km
        self.batch_size = int(batch_size)
        self.params_: VariogramParams | None = None
        self.ref_lat_: float = 39.0
        self._xy: np.ndarray | None = None
        self._res: np.ndarray | None = None
        self._tree: cKDTree | None = None

    def fit(
        self,
        lat: np.ndarray | pd.Series,
        lon: np.ndarray | pd.Series,
        residuals: np.ndarray | pd.Series,
        variogram: VariogramParams | None = None,
    ) -> LocalMaternKriging:
        lat_a = np.asarray(lat, dtype=float)
        lon_a = np.asarray(lon, dtype=float)
        res_a = np.asarray(residuals, dtype=float)
        ok = np.isfinite(lat_a) & np.isfinite(lon_a) & np.isfinite(res_a)
        lat_a, lon_a, res_a = lat_a[ok], lon_a[ok], res_a[ok]
        self._xy, self.ref_lat_ = project_latlon_km(lat_a, lon_a)
        self._res = res_a - float(np.mean(res_a)) if len(res_a) else res_a
        self._tree = cKDTree(self._xy) if len(self._xy) else None
        self.params_ = variogram if variogram is not None else fit_matern_variogram(lat_a, lon_a, self._res)
        return self

    def predict(
        self,
        lat: np.ndarray | pd.Series,
        lon: np.ndarray | pd.Series,
        return_std: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        n = len(lat)
        if n == 0:
            empty = np.zeros(0, dtype=float)
            return (empty, empty) if return_std else empty
        if self._tree is None or self.params_ is None or self._xy is None or self._res is None:
            zeros = np.zeros(n, dtype=float)
            return (zeros, zeros) if return_std else zeros

        p = self.params_
        prior_var = max(p.nugget + p.sill, 1e-6)
        if p.sill <= 1e-6 or len(self._res) == 0:
            zeros = np.zeros(n, dtype=float)
            stds = np.full(n, np.sqrt(prior_var), dtype=float)
            return (zeros, stds) if return_std else zeros

        q_xy, _ = project_latlon_km(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float), self.ref_lat_)
        k = min(self.k_neighbors, len(self._res))
        cutoff = float(self.max_dist_km) if self.max_dist_km is not None else max(3.5 * p.range_km, 20.0)

        preds = np.zeros(n, dtype=float)
        stds = np.full(n, np.sqrt(prior_var), dtype=float)
        eye = np.eye(k, dtype=float)[None, :, :]
        jitter = max(p.nugget, 1e-5)

        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            batch_xy = q_xy[start:end]
            dists, idx = self._tree.query(batch_xy, k=k)
            if k == 1:
                dists = dists[:, None]
                idx = idx[:, None]
            # Only solve Kriging for queries whose nearest measured neighbor is within cutoff
            active = dists[:, 0] <= cutoff
            if not np.any(active):
                continue
            a_idx = idx[active]
            a_dists = dists[active]
            nb_xy = self._xy[a_idx]  # (B, k, 2)
            diff = nb_xy[:, :, None, :] - nb_xy[:, None, :, :]
            pair_d = np.sqrt(np.sum(diff * diff, axis=-1))  # (B, k, k)
            K = matern32_covariance(pair_d, p.sill, p.range_km) + jitter * eye
            c_vec = matern32_covariance(a_dists, p.sill, p.range_km)  # (B, k)
            # Zero out neighbors strictly past cutoff for clean decay
            c_vec = np.where(a_dists <= cutoff, c_vec, 0.0)
            w = np.linalg.solve(K, c_vec[:, :, None])[:, :, 0]  # (B, k)
            nb_res = self._res[a_idx]
            b_pred = np.sum(w * nb_res, axis=1)
            preds[start:end][active] = b_pred
            if return_std:
                b_var = np.maximum(prior_var - np.sum(w * c_vec, axis=1), jitter)
                stds[start:end][active] = np.sqrt(b_var)

        return (preds, stds) if return_std else preds


def oof_hybrid_kriging_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    lat: np.ndarray | pd.Series,
    lon: np.ndarray | pd.Series,
    groups: np.ndarray,
    lgbm_params: dict[str, Any],
    n_splits: int = 5,
    sample_weight: np.ndarray | None = None,
    k_neighbors: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict spatial-block CV for Hybrid LightGBM + Matérn-3/2 Regression-Kriging.

    Returns `(oof_lgb, oof_hybrid, oof_krige_std)`. Inside every spatial block fold,
    the Matérn variogram and Kriging model are fit strictly on training-fold residuals
    (zero leakage across spatial blocks).
    """
    n = len(y)
    oof_lgb = np.full(n, np.nan, dtype=float)
    oof_hybrid = np.full(n, np.nan, dtype=float)
    oof_std = np.full(n, np.nan, dtype=float)
    lat_a = np.asarray(lat, dtype=float)
    lon_a = np.asarray(lon, dtype=float)
    y_a = np.asarray(y, dtype=float)
    sw_a = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sw = None if sw_a is None else sw_a[tr]
        m = fit(X.iloc[tr], y.iloc[tr], lgbm_params, sample_weight=sw)
        p_te = m.predict(X.iloc[te])
        oof_lgb[te] = p_te

        # Fit Kriging strictly on training-fold residuals (zero test-block leakage)
        tr_res = y_a[tr] - m.predict(X.iloc[tr])
        kr = LocalMaternKriging(k_neighbors=k_neighbors).fit(lat_a[tr], lon_a[tr], tr_res)
        k_adj, k_std = kr.predict(lat_a[te], lon_a[te], return_std=True)
        oof_hybrid[te] = p_te + k_adj
        oof_std[te] = k_std

    return oof_lgb, oof_hybrid, oof_std
