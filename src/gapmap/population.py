"""WorldPop population raster -> population per H3 cell.

WorldPop "Population Counts, constrained, 100 m" GeoTIFFs give people per pixel (float,
WGS84). Pixels outside settlements are NoData. The raster is read in horizontal strips so
memory stays small, and each populated pixel centre is assigned to an H3 cell.
Licence: CC BY 4.0.
"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request
from collections import defaultdict
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

WORLDPOP_TUR_2025_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/TUR/v1/"
    "100m/constrained/tur_pop_2025_CN_100m_R2025A_v1.tif"
)


def download_worldpop_raster(dst: Path, url: str = WORLDPOP_TUR_2025_URL, timeout: int = 180) -> Path:
    """Download WorldPop 2025 Turkey 100 m constrained population GeoTIFF if not cached."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        subprocess.run(
            [
                curl_bin, "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "3",
                "--connect-timeout", "20", "-A", "GapMap-Turkiye-Research/0.4",
                "-o", str(tmp), url,
            ],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye-Research/0.4"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    tmp.replace(dst)
    return dst


def raster_to_h3(path, resolution: int, rows_per_strip: int = 512, valid_cells=None) -> pd.DataFrame:
    """Sum raster values per H3 cell. Returns columns h3, population, n_pixels."""
    pop: dict[str, float] = defaultdict(float)
    npx: dict[str, int] = defaultdict(int)
    with rasterio.open(path) as src:
        nodata = src.nodata
        t = src.transform
        for row0 in range(0, src.height, rows_per_strip):
            h = min(rows_per_strip, src.height - row0)
            a = src.read(1, window=Window(0, row0, src.width, h)).astype("float64")
            mask = np.isfinite(a) & (a > 0)
            if nodata is not None:
                mask &= a != nodata
            r, c = np.nonzero(mask)
            if r.size == 0:
                continue
            # pixel centres (works for north-up rasters such as WorldPop)
            lon = t.c + (c + 0.5) * t.a
            lat = t.f + (row0 + r + 0.5) * t.e
            vals = a[r, c]
            for la, lo, v in zip(lat, lon, vals):
                cell = h3.latlng_to_cell(la, lo, resolution)
                pop[cell] += v
                npx[cell] += 1
    out = pd.DataFrame({"h3": list(pop), "population": list(pop.values()), "n_pixels": [npx[k] for k in pop]})
    if valid_cells is not None:
        out = out[out["h3"].isin(valid_cells)]
    return out.reset_index(drop=True)
