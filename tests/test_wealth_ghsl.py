"""Unit tests for Priority 4 Meta Relative Wealth Index (RWI) & GHSL 3D Building Height loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_origin

from gapmap.wealth_ghsl import extract_ghsl_height_to_grid, join_meta_rwi_to_grid


def test_join_meta_rwi_idw_and_coastal_fallback():
    rwi = pd.DataFrame({
        "latitude": [41.00, 41.02, 39.00],
        "longitude": [29.00, 29.00, 35.00],
        "rwi": [1.20, 0.80, -0.50],
        "error": [0.40, 0.44, 0.52],
    })
    grid = pd.DataFrame({
        "h3": ["near_rich", "mid_rich", "coastal_fb", "far_away"],
        "lat": [41.001, 41.010, 39.10, 36.00],
        "lon": [29.000, 29.000, 35.00, 44.00],
    })
    out = join_meta_rwi_to_grid(rwi, grid, k=4, max_dist_km=6.0, fallback_dist_km=25.0).set_index("h3")
    # Near rich tile -> closer to 1.20 than 0.80
    assert 1.05 < out.loc["near_rich", "rwi_score"] <= 1.20
    # Midpoint -> ~1.00
    assert out.loc["mid_rich", "rwi_score"] == pytest.approx(1.00, abs=0.05)
    # ~11 km away (>6 km, <=25 km) -> smooth nearest fallback = -0.50
    assert out.loc["coastal_fb", "rwi_score"] == pytest.approx(-0.50, abs=1e-3)
    # >25 km away -> NaN
    assert np.isnan(out.loc["far_away", "rwi_score"])


def test_extract_ghsl_height_and_new_building_volume_floor(tmp_path: Path):
    # Create a tiny synthetic ESRI:54009 Mollweide 100 m GeoTIFF centered over Ankara (32.85, 39.92)
    moll = CRS.from_proj4("+proj=moll +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")
    tr = Transformer.from_crs("EPSG:4326", moll, always_xy=True)
    x0, y0 = tr.transform(32.85, 39.92)
    # Place raster origin 2000 m northwest of (x0, y0) with 100 m pixels (40x40)
    left = float(np.floor(x0 / 100.0) * 100.0 - 2000.0)
    top = float(np.ceil(y0 / 100.0) * 100.0 + 2000.0)
    arr = np.zeros((40, 40), dtype=np.float32)
    # Paint a tall 22 m urban core around the center pixel (row ~20, col ~20)
    arr[17:24, 17:24] = 22.0
    tif_path = tmp_path / "synthetic_ghsl.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype="float32",
        crs=moll,
        transform=from_origin(left, top, 100.0, 100.0),
        nodata=-1.0,
    ) as dst:
        dst.write(arr, 1)

    # Query 2 cells: (1) inside 22 m core, (2) outside core where GHSL=0 but 2025 Overture has a new building
    lon_out, lat_out = Transformer.from_crs(moll, "EPSG:4326", always_xy=True).transform(x0 + 1400.0, y0)
    grid = pd.DataFrame({
        "h3": ["tall_core", "new_suburb"],
        "lat": [39.92, float(lat_out)],
        "lon": [32.85, float(lon_out)],
    })
    out = extract_ghsl_height_to_grid(
        [tif_path],
        grid,
        building_area_m2=np.array([1000.0, 500.0]),
        building_count=np.array([10, 3]),
        new_building_height_floor_m=3.5,
    ).set_index("h3")

    assert out.loc["tall_core", "ghsl_height_mean_m"] == pytest.approx(22.0, abs=0.5)
    assert out.loc["tall_core", "ghsl_height_max_m"] == pytest.approx(22.0, abs=0.5)
    assert out.loc["tall_core", "built_volume_m3"] == pytest.approx(22_000.0, rel=0.05)
    # Post-2018 new building reads 0 in GHSL, yet volume applies 3.5 m floor -> 1,750 m³ (never zeroed!)
    assert out.loc["new_suburb", "ghsl_height_mean_m"] == pytest.approx(0.0)
    assert out.loc["new_suburb", "built_volume_m3"] == pytest.approx(1_750.0)
