"""Copernicus DEM GLO-90 terrain features (elevation, slope, roughness, build cost).

Uses open AWS Copernicus DEM 90m Cloud-Optimized GeoTIFFs (no account needed):
https://copernicus-dem-90m.s3.amazonaws.com/
Licence: Copernicus DEM licence (free & open).
"""
from __future__ import annotations

import math
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import rasterio

COPERNICUS_GLO90_BASE = "https://copernicus-dem-90m.s3.amazonaws.com"
TERRAIN_COLUMNS = [
    "h3", "elevation_m", "slope_deg", "roughness_m", "terrain_cost_weight", "terrain_cost_tier",
]


def tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_30_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def tile_url(lat_floor: int, lon_floor: int) -> str:
    name = tile_name(lat_floor, lon_floor)
    return f"{COPERNICUS_GLO90_BASE}/{name}/{name}.tif"


def required_tiles(grid: pd.DataFrame) -> list[tuple[int, int]]:
    """Unique (floor(lat), floor(lon)) 1-degree tiles covering the H3 grid."""
    if grid.empty:
        return []
    lats = np.floor(grid["lat"].to_numpy(dtype=float)).astype(int)
    lons = np.floor(grid["lon"].to_numpy(dtype=float)).astype(int)
    return sorted(set(zip(lats.tolist(), lons.tolist())))


def download_dem_tiles(
    tiles: list[tuple[int, int]],
    out_dir: Path,
    max_workers: int = 12,
    timeout: int = 45,
) -> list[Path]:
    """Download Copernicus DEM 1-degree GeoTIFF tiles concurrently; skip existing or ocean 404s."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(pair: tuple[int, int]) -> Path | None:
        la, lo = pair
        name = tile_name(la, lo)
        dst = out_dir / f"{name}.tif"
        if dst.exists() and dst.stat().st_size > 1000:
            return dst
        url = tile_url(la, lo)
        req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye-Research/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None  # ocean-only tile
            raise
        dst.write_bytes(data)
        return dst

    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch, t) for t in tiles]
        for fut in as_completed(futs):
            p = fut.result()
            if p is not None:
                paths.append(p)
    return sorted(paths)


def compute_terrain_cost_weight(
    elevation_m: np.ndarray | pd.Series,
    slope_deg: np.ndarray | pd.Series,
    roughness_m: np.ndarray | pd.Series,
) -> np.ndarray:
    """Techno-economic deployment cost multiplier in [1.0, 2.5] based on terrain difficulty.

    Inspired by Oughton et al. (2022) remote-sensing broadband deployment cost models:
    flat lowland (~1.0x) vs steep, high-altitude rugged terrain (up to 2.5x).
    """
    elev = np.maximum(np.asarray(elevation_m, dtype=float), 0.0)
    slope = np.maximum(np.asarray(slope_deg, dtype=float), 0.0)
    rough = np.maximum(np.asarray(roughness_m, dtype=float), 0.0)
    raw = 1.0 + 0.045 * slope + 0.0002 * elev + 0.002 * rough
    return np.round(np.clip(raw, 1.0, 2.5), 3)


def terrain_cost_tier(weight: float) -> str:
    """Map numeric terrain build-cost multiplier into an executive-friendly label."""
    if not math.isfinite(weight) or weight < 1.25:
        return "Low (Flat)"
    if weight < 1.55:
        return "Moderate (Rolling)"
    if weight < 1.95:
        return "High (Rugged)"
    return "Very High (Alpine)"


def extract_terrain_from_rasters(
    raster_paths: list[Path],
    resolution: int = 7,
    valid_cells: set[str] | None = None,
    stride: int = 2,
) -> pd.DataFrame:
    """Aggregate elevation (m), slope (deg), roughness (m std), and build cost per H3 cell."""
    if not raster_paths:
        return pd.DataFrame(columns=TERRAIN_COLUMNS)

    sum_e: dict[str, float] = defaultdict(float)
    sum_e2: dict[str, float] = defaultdict(float)
    sum_s: dict[str, float] = defaultdict(float)
    cnt: dict[str, int] = defaultdict(int)

    for path in raster_paths:
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float64")
            nodata = src.nodata
            t = src.transform
            if nodata is not None:
                arr = np.where(arr == nodata, np.nan, arr)

            h_rows, w_cols = arr.shape
            lat_mid = t.f + (h_rows * 0.5) * t.e
            dy_m = abs(t.e) * 111_320.0
            dx_m = abs(t.a) * 111_320.0 * max(math.cos(math.radians(lat_mid)), 0.1)

            # Fill isolated NaNs temporarily for gradient, then mask back out
            finite = np.isfinite(arr)
            if not finite.any():
                continue
            filled = np.where(finite, arr, float(np.nanmedian(arr)))
            dz_dy, dz_dx = np.gradient(filled, dy_m, dx_m)
            slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

            # Subsample by stride (~180m on GLO-90 = ~170 points per 5.6 km² res-7 hex)
            e_sub = arr[::stride, ::stride]
            s_sub = slope[::stride, ::stride]
            m_sub = finite[::stride, ::stride]
            r_idx, c_idx = np.nonzero(m_sub)
            if r_idx.size == 0:
                continue

            lons = t.c + (c_idx * stride + 0.5) * t.a
            lats = t.f + (r_idx * stride + 0.5) * t.e
            e_vals = e_sub[r_idx, c_idx]
            s_vals = s_sub[r_idx, c_idx]

            for la, lo, ev, sv in zip(lats, lons, e_vals, s_vals):
                cell = h3.latlng_to_cell(float(la), float(lo), resolution)
                if valid_cells is not None and cell not in valid_cells:
                    continue
                sum_e[cell] += float(ev)
                sum_e2[cell] += float(ev) * float(ev)
                sum_s[cell] += float(sv)
                cnt[cell] += 1

    if not cnt:
        return pd.DataFrame(columns=TERRAIN_COLUMNS)

    cells = list(cnt.keys())
    counts = np.array([cnt[c] for c in cells], dtype=float)
    mean_e = np.array([sum_e[c] for c in cells], dtype=float) / counts
    var_e = np.maximum(np.array([sum_e2[c] for c in cells], dtype=float) / counts - mean_e ** 2, 0.0)
    rough = np.sqrt(var_e)
    mean_s = np.array([sum_s[c] for c in cells], dtype=float) / counts
    weights = compute_terrain_cost_weight(mean_e, mean_s, rough)

    return pd.DataFrame({
        "h3": cells,
        "elevation_m": np.round(mean_e, 1),
        "slope_deg": np.round(mean_s, 2),
        "roughness_m": np.round(rough, 1),
        "terrain_cost_weight": weights,
        "terrain_cost_tier": [terrain_cost_tier(float(w)) for w in weights],
    })


class CopernicusDEMSampler:
    """Fast cached direct elevation sampler over local 1-degree Copernicus DEM GeoTIFFs.

    Samples exact 30 m / 90 m DEM elevation at arbitrary `(lat, lon)` points — including
    uninhabited mountain ridges between villages and cell towers — without requiring any
    coarse Res-7 or Res-8 terrain grid.
    """

    def __init__(self, dem_dir: Path, max_cached_tiles: int = 24):
        self.dem_dir = Path(dem_dir)
        self._tile_index: dict[tuple[int, int], Path] = {}
        if self.dem_dir.exists():
            for p in self.dem_dir.glob("Copernicus_DSM_COG_*_DEM.tif"):
                parts = p.stem.split("_")
                # Format: Copernicus_DSM_COG_30_N39_00_E032_00_DEM
                try:
                    ns_tok = next(tok for tok in parts if tok.startswith(("N", "S")) and len(tok) == 3)
                    ew_tok = next(tok for tok in parts if tok.startswith(("E", "W")) and len(tok) == 4)
                    la = int(ns_tok[1:]) * (1 if ns_tok[0] == "N" else -1)
                    lo = int(ew_tok[1:]) * (1 if ew_tok[0] == "E" else -1)
                    self._tile_index[(la, lo)] = p
                except StopIteration:
                    continue

        @lru_cache(maxsize=max(1, int(max_cached_tiles)))
        def _load_tile(key: tuple[int, int]):
            path = self._tile_index.get(key)
            if path is None or not path.exists():
                return None
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
                nodata = src.nodata
                if nodata is not None and math.isfinite(float(nodata)):
                    arr = np.where(arr == nodata, np.nan, arr)
                tr = src.transform
                return arr, float(tr.c), float(tr.a), float(tr.f), float(tr.e), int(src.height), int(src.width)

        self._load_tile = _load_tile

    @property
    def available(self) -> bool:
        return bool(self._tile_index)

    def sample_point(self, lat: float, lon: float) -> float | None:
        """Sample elevation (m) at a single WGS84 point; returns None if tile/pixel is missing."""
        key = (math.floor(float(lat)), math.floor(float(lon)))
        loaded = self._load_tile(key)
        if loaded is None:
            return None
        arr, c0, a, f0, e, h, w = loaded
        col = int((float(lon) - c0) / a)
        row = int((float(lat) - f0) / e)
        if row < 0 or row >= h or col < 0 or col >= w:
            return None
        val = float(arr[row, col])
        return val if math.isfinite(val) else None

    def sample_points(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Vectorized elevation lookup (m) grouped by 1-degree DEM tile (NaN where unavailable)."""
        lats_a = np.asarray(lats, dtype=np.float64)
        lons_a = np.asarray(lons, dtype=np.float64)
        out = np.full(lats_a.shape, np.nan, dtype=np.float64)
        if lats_a.size == 0 or not self._tile_index:
            return out
        lat_f = np.floor(lats_a).astype(np.int32)
        lon_f = np.floor(lons_a).astype(np.int32)
        tile_keys = lat_f * 1000 + lon_f
        uniq_keys = np.unique(tile_keys)
        for tk in uniq_keys:
            la_i = int(round(tk / 1000))
            lo_i = int(tk - la_i * 1000)
            loaded = self._load_tile((la_i, lo_i))
            if loaded is None:
                continue
            arr, c0, a, f0, e, h, w = loaded
            mask = tile_keys == tk
            cols = np.clip(((lons_a[mask] - c0) / a).astype(np.int32), 0, w - 1)
            rows = np.clip(((lats_a[mask] - f0) / e).astype(np.int32), 0, h - 1)
            out[mask] = arr[rows, cols]
        return out


def extract_7pt_terrain_for_cells(
    cells: list[str] | np.ndarray,
    dem_dir: Path,
) -> pd.DataFrame:
    """Compute exact 7-point (center + 6 vertices) elevation, slope, roughness & cost for Res-9 cells."""
    cell_list = [str(c) for c in cells]
    if not cell_list:
        return pd.DataFrame(columns=TERRAIN_COLUMNS)
    sampler = CopernicusDEMSampler(dem_dir, max_cached_tiles=32)
    n = len(cell_list)
    pts_lat = np.empty((n, 7), dtype=np.float64)
    pts_lon = np.empty((n, 7), dtype=np.float64)
    for i, c in enumerate(cell_list):
        la, lo = h3.cell_to_latlng(c)
        pts_lat[i, 0] = la
        pts_lon[i, 0] = lo
        bnd = h3.cell_to_boundary(c)
        for j in range(6):
            pts_lat[i, j + 1] = bnd[j][0]
            pts_lon[i, j + 1] = bnd[j][1]

    z = sampler.sample_points(pts_lat.ravel(), pts_lon.ravel()).reshape(n, 7)
    valid_cnt = np.sum(np.isfinite(z), axis=1)
    safe_z = np.where(np.isfinite(z), z, np.nan)
    with np.errstate(all="ignore"):
        mean_e = np.where(valid_cnt > 0, np.nanmean(safe_z, axis=1), 0.0)
        rough = np.where(valid_cnt > 1, np.nanstd(safe_z, axis=1), 0.0)
        # Radius from H3 Res-9 center to vertex is ~201 m -> estimate slope from max vertical drop over edge
        z0 = safe_z[:, 0:1]
        dz = np.abs(safe_z[:, 1:] - z0)
        mean_dz = np.where(valid_cnt > 1, np.nanmean(dz, axis=1), 0.0)
    slope_deg = np.degrees(np.arctan(mean_dz / 201.0))
    mean_e = np.nan_to_num(mean_e, nan=0.0)
    rough = np.nan_to_num(rough, nan=0.0)
    slope_deg = np.nan_to_num(slope_deg, nan=0.0)
    weights = compute_terrain_cost_weight(mean_e, slope_deg, rough)
    return pd.DataFrame({
        "h3": cell_list,
        "elevation_m": np.round(mean_e, 1),
        "slope_deg": np.round(slope_deg, 2),
        "roughness_m": np.round(rough, 1),
        "terrain_cost_weight": weights,
        "terrain_cost_tier": [terrain_cost_tier(float(w)) for w in weights],
    })
