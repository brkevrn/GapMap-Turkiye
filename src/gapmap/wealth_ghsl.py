"""Priority 4 open geospatial layers: Meta Relative Wealth Index (RWI) & EU JRC GHSL 3D Building Height.

Both extractors operate purely on Turkey's native H3 Resolution 9 grid (~400 m, 1,719,553 cells)
using 100% local files with zero external API dependencies at inference time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial import cKDTree

from .kriging import project_latlon_km

# 7-point Res-9 hex stencil in projected meters (center + 6 symmetric offsets at r = 120 m;
# a Res-9 hexagon has circumradius ~174 m / inradius ~151 m, spanning ~3x3 100 m GHSL pixels)
_HEX_STENCIL_M = np.array(
    [
        [0.0, 0.0],
        [120.0, 0.0],
        [-120.0, 0.0],
        [60.0, 103.923],
        [-60.0, 103.923],
        [60.0, -103.923],
        [-60.0, -103.923],
    ],
    dtype=float,
)


def join_meta_rwi_to_grid(
    rwi_source: str | Path | pd.DataFrame,
    grid_df: pd.DataFrame,
    *,
    k: int = 4,
    max_dist_km: float = 6.0,
    fallback_dist_km: float = 30.0,
    batch_size: int = 65_536,
) -> pd.DataFrame:
    """Inverse-distance-weighted join of Meta Relative Wealth Index (2.4 km tiles) to Res-9 cells.

    Uses a projected-km `cKDTree` (`k=4`, `w = 1 / (d + 0.5)^2`) within `max_dist_km` and falls
    back smoothly to the nearest RWI tile within `fallback_dist_km` along coastlines/islands.
    """
    rwi_df = pd.read_csv(rwi_source) if isinstance(rwi_source, (str, Path)) else rwi_source.copy()
    lat_col = "latitude" if "latitude" in rwi_df.columns else "lat"
    lon_col = "longitude" if "longitude" in rwi_df.columns else "lon"
    rwi_df = rwi_df.dropna(subset=[lat_col, lon_col, "rwi"]).reset_index(drop=True)

    n = len(grid_df)
    if n == 0 or rwi_df.empty:
        return pd.DataFrame({
            "h3": grid_df["h3"].astype(str).to_numpy() if n else np.array([], dtype=str),
            "rwi_score": np.full(n, np.nan, dtype=float),
            "rwi_error": np.full(n, np.nan, dtype=float),
        })

    r_lat = rwi_df[lat_col].to_numpy(dtype=float)
    r_lon = rwi_df[lon_col].to_numpy(dtype=float)
    r_val = rwi_df["rwi"].to_numpy(dtype=float)
    r_err = (
        rwi_df["error"].to_numpy(dtype=float)
        if "error" in rwi_df.columns
        else np.full(len(r_val), np.nan, dtype=float)
    )

    ref_xy, ref_lat_deg = project_latlon_km(r_lat, r_lon)
    q_xy, _ = project_latlon_km(
        grid_df["lat"].to_numpy(dtype=float),
        grid_df["lon"].to_numpy(dtype=float),
        ref_lat_deg=ref_lat_deg,
    )
    tree = cKDTree(ref_xy)
    k_q = min(int(k), len(r_val))

    out_rwi = np.full(n, np.nan, dtype=float)
    out_err = np.full(n, np.nan, dtype=float)

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        dists, idxs = tree.query(q_xy[start:end], k=k_q)
        if k_q == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        in_r = (dists <= float(max_dist_km)) & np.isfinite(dists)
        w = np.where(in_r, 1.0 / ((dists + 0.5) ** 2), 0.0)
        w_sum = np.sum(w, axis=1)

        vals_nb = r_val[idxs]
        errs_nb = r_err[idxs]
        has_idw = w_sum > 0.0
        batch_rwi = np.full(end - start, np.nan, dtype=float)
        batch_err = np.full(end - start, np.nan, dtype=float)

        if has_idw.any():
            batch_rwi[has_idw] = np.sum(w[has_idw] * vals_nb[has_idw], axis=1) / w_sum[has_idw]
            err_ok = np.isfinite(errs_nb[has_idw])
            w_err = np.where(err_ok, w[has_idw], 0.0)
            w_err_s = np.sum(w_err, axis=1)
            batch_err[has_idw] = np.where(
                w_err_s > 0.0,
                np.sum(w_err * np.nan_to_num(errs_nb[has_idw], nan=0.0), axis=1) / np.maximum(w_err_s, 1e-12),
                np.nan,
            )

        # Smooth nearest-tile fallback for coastal strips / border islands
        fb = (~has_idw) & (dists[:, 0] <= float(fallback_dist_km))
        if fb.any():
            batch_rwi[fb] = vals_nb[fb, 0]
            batch_err[fb] = errs_nb[fb, 0]

        out_rwi[start:end] = batch_rwi
        out_err[start:end] = batch_err

    return pd.DataFrame({
        "h3": grid_df["h3"].astype(str).to_numpy(),
        "rwi_score": np.round(out_rwi, 4),
        "rwi_error": np.round(out_err, 4),
    })


def extract_ghsl_height_to_grid(
    tif_paths: Sequence[str | Path],
    grid_df: pd.DataFrame,
    *,
    building_area_m2: pd.Series | np.ndarray | None = None,
    building_count: pd.Series | np.ndarray | None = None,
    new_building_height_floor_m: float = 3.5,
) -> pd.DataFrame:
    """Sample EU JRC GHSL 100 m 3D Building Height GeoTIFFs across Res-9 hex stencils.

    Reprojects Res-9 centroids into each raster's native CRS (e.g. `ESRI:54009` World Mollweide),
    samples a 7-point Res-9 hex footprint stencil (`center` + 6 points at 120 m radius), and
    computes `ghsl_height_mean_m`, `ghsl_height_max_m`, and `built_volume_m3`.

    Sanity guard: for cells with Overture buildings (`building_count > 0`) constructed after the
    2018 GHSL epoch where GHSL reads `< 0.5 m`, `built_volume_m3` applies `new_building_height_floor_m`
    (default 3.5 m) so modern buildings are never zeroed out.
    """
    n = len(grid_df)
    h3_arr = grid_df["h3"].astype(str).to_numpy()
    if n == 0 or not tif_paths:
        return pd.DataFrame({
            "h3": h3_arr,
            "ghsl_height_mean_m": np.zeros(n, dtype=float),
            "ghsl_height_max_m": np.zeros(n, dtype=float),
            "built_volume_m3": np.zeros(n, dtype=float),
        })

    lat = grid_df["lat"].to_numpy(dtype=float)
    lon = grid_df["lon"].to_numpy(dtype=float)

    sum_h = np.zeros(n, dtype=np.float64)
    cnt_h = np.zeros(n, dtype=np.int32)
    max_h = np.zeros(n, dtype=np.float64)

    crs_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for tp in tif_paths:
        with rasterio.open(tp) as src:
            crs_key = src.crs.to_string() if src.crs is not None else "EPSG:4326"
            if crs_key not in crs_cache:
                tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                cx, cy = tr.transform(lon, lat)
                crs_cache[crs_key] = (np.asarray(cx, dtype=np.float64), np.asarray(cy, dtype=np.float64))
            cx, cy = crs_cache[crs_key]

            bounds = src.bounds
            pad = 250.0
            in_tile = (
                (cx >= bounds.left - pad)
                & (cx <= bounds.right + pad)
                & (cy >= bounds.bottom - pad)
                & (cy <= bounds.top + pad)
            )
            idx_tile = np.flatnonzero(in_tile)
            if len(idx_tile) == 0:
                continue

            arr = src.read(1)
            nodata = src.nodata
            tf = src.transform
            nrows, ncols = arr.shape

            tx = cx[idx_tile]
            ty = cy[idx_tile]
            for dx, dy in _HEX_STENCIL_M:
                cols = np.floor((tx + dx - tf.c) / tf.a).astype(np.int64)
                rows = np.floor((ty + dy - tf.f) / tf.e).astype(np.int64)
                ok = (rows >= 0) & (rows < nrows) & (cols >= 0) & (cols < ncols)
                if not ok.any():
                    continue
                vals = arr[rows[ok], cols[ok]].astype(np.float64)
                valid = np.isfinite(vals) & (vals >= 0.0)
                if nodata is not None and np.isfinite(nodata):
                    valid &= vals != float(nodata)
                if not valid.any():
                    continue
                hit_idx = idx_tile[ok][valid]
                hit_vals = np.clip(vals[valid], 0.0, 250.0)
                sum_h[hit_idx] += hit_vals
                cnt_h[hit_idx] += 1
                np.maximum.at(max_h, hit_idx, hit_vals)

    mean_h = np.where(cnt_h > 0, sum_h / np.maximum(cnt_h, 1), 0.0)

    if building_area_m2 is not None:
        b_area = np.clip(np.nan_to_num(np.asarray(building_area_m2, dtype=float), nan=0.0), 0.0, None)
        if building_count is not None:
            has_bldg = np.nan_to_num(np.asarray(building_count, dtype=float), nan=0.0) > 0.0
        else:
            has_bldg = b_area > 0.0
        eff_h = np.where(
            mean_h >= 0.5,
            mean_h,
            np.where(has_bldg, float(new_building_height_floor_m), 0.0),
        )
        vol_m3 = b_area * eff_h
    else:
        vol_m3 = np.zeros(n, dtype=float)

    return pd.DataFrame({
        "h3": h3_arr,
        "ghsl_height_mean_m": np.round(mean_h, 2),
        "ghsl_height_max_m": np.round(max_h, 2),
        "built_volume_m3": np.round(vol_m3, 1),
    })
