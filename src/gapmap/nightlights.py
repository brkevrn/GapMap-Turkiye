"""VIIRS Nighttime Lights (100 m Turkey covariate, WorldPop/EOG) -> H3 Res-9 aggregation.

Source: WorldPop Open Spatial Covariates (CC BY 4.0) derived from VIIRS DNB annual cloud-free mosaics.
URL:    https://data.worldpop.org/GIS/Covariates/Global_2000_2020/TUR/VIIRS/tur_viirs_100m_2016.tif
"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import rasterio

WORLDPOP_TUR_VIIRS_URL = "https://data.worldpop.org/GIS/Covariates/Global_2000_2020/TUR/VIIRS/tur_viirs_100m_2016.tif"


def download_viirs_raster(dst: Path, url: str = WORLDPOP_TUR_VIIRS_URL, timeout: int = 300) -> Path:
    """Download the 100 m Turkey VIIRS nighttime lights GeoTIFF with resume support."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 20_000_000:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        subprocess.run(
            [
                curl_bin, "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "3",
                "--connect-timeout", "20", "-A", "GapMap-Turkiye-Research/0.6",
                "-o", str(tmp), url,
            ],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye-Research/0.6"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    tmp.replace(dst)
    return dst


def viirs_raster_to_h3(
    tif_path: Path,
    resolution: int = 8,
    valid_cells: set[str] | None = None,
    stride: int = 2,
) -> pd.DataFrame:
    """Aggregate VIIRS nighttime radiance (nW/cm²/sr) onto H3 cells in chunked streaming windows."""
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    maxs: dict[str, float] = {}

    with rasterio.open(tif_path) as src:
        nodata = src.nodata
        tr = src.transform
        h_px, w_px = src.height, src.width
        block = 512

        for r0 in range(0, h_px, block):
            r1 = min(r0 + block, h_px)
            win = rasterio.windows.Window(0, r0, w_px, r1 - r0)
            arr = src.read(1, window=win)
            sub = arr[::stride, ::stride]
            valid = np.isfinite(sub)
            if nodata is not None and np.isfinite(nodata):
                valid &= sub != nodata
            valid &= sub >= 0.0
            rr, cc = np.nonzero(valid)
            if len(rr) == 0:
                continue
            vals = sub[rr, cc].astype(np.float64)
            rows_abs = r0 + rr * stride + 0.5
            cols_abs = cc * stride + 0.5
            lons = tr.c + cols_abs * tr.a
            lats = tr.f + rows_abs * tr.e

            for la, lo, v in zip(lats, lons, vals):
                c = h3.latlng_to_cell(float(la), float(lo), resolution)
                if valid_cells is not None and c not in valid_cells:
                    continue
                sums[c] = sums.get(c, 0.0) + float(v)
                cnts[c] = cnts.get(c, 0) + 1
                prev_m = maxs.get(c, -1.0)
                if v > prev_m:
                    maxs[c] = float(v)

    if not sums:
        return pd.DataFrame(columns=["h3", "viirs_ntl_mean", "viirs_ntl_max", "viirs_ntl_log"])

    cells = sorted(sums)
    means = np.array([sums[c] / cnts[c] for c in cells], dtype=float)
    vmax = np.array([maxs[c] for c in cells], dtype=float)
    return pd.DataFrame({
        "h3": cells,
        "viirs_ntl_mean": np.round(means, 4),
        "viirs_ntl_max": np.round(vmax, 4),
        "viirs_ntl_log": np.round(np.log1p(np.clip(means, 0.0, None)), 4),
    })


def sample_viirs_for_grid(tif_path: Path, grid: pd.DataFrame) -> pd.DataFrame:
    """Fast vectorized 7-point (center + 6 hex vertices) VIIRS 100 m sampling for every Res-9 cell."""
    if grid.empty:
        return pd.DataFrame(columns=["h3", "viirs_ntl_mean", "viirs_ntl_max", "viirs_ntl_log"])

    cells = grid["h3"].astype(str).tolist()
    n = len(cells)
    lats = np.empty((n, 7), dtype=np.float64)
    lons = np.empty((n, 7), dtype=np.float64)
    for i, c in enumerate(cells):
        la, lo = h3.cell_to_latlng(c)
        lats[i, 0] = la
        lons[i, 0] = lo
        bnd = h3.cell_to_boundary(c)
        for j in range(6):
            lats[i, j + 1] = bnd[j][0]
            lons[i, j + 1] = bnd[j][1]

    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None and np.isfinite(float(nodata)):
            arr = np.where(arr == nodata, np.nan, arr)
        arr = np.where(arr < 0.0, np.nan, arr)
        tr = src.transform
        h_px, w_px = src.height, src.width
        cols = np.clip(((lons - tr.c) / tr.a).astype(np.int32), 0, w_px - 1)
        rows = np.clip(((lats - tr.f) / tr.e).astype(np.int32), 0, h_px - 1)
        vals = arr[rows, cols]

    with np.errstate(all="ignore"):
        means = np.nanmean(vals, axis=1)
        vmax = np.nanmax(vals, axis=1)
    means = np.nan_to_num(means, nan=0.0)
    vmax = np.nan_to_num(vmax, nan=0.0)
    return pd.DataFrame({
        "h3": cells,
        "viirs_ntl_mean": np.round(means, 4),
        "viirs_ntl_max": np.round(vmax, 4),
        "viirs_ntl_log": np.round(np.log1p(np.clip(means, 0.0, None)), 4),
    })
