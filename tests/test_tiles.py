"""Unit tests for the pure H3 Res-9 server-side Web-Mercator PNG tile renderer."""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
from PIL import Image

from gapmap.tiles import BLANK_TILE_PNG, PureRes9TileRenderer, latlon_to_norm_mercator


def _tile_xy_for(lat: float, lon: float, z: int) -> tuple[int, int]:
    mx, my = latlon_to_norm_mercator(np.array([lat]), np.array([lon]))
    n = 1 << z
    return int(math.floor(float(mx[0]) * n)), int(math.floor(float(my[0]) * n))


def test_pure_res9_tile_renderer_filters_and_png_output():
    df = pd.DataFrame([
        {"h3": "a", "lat": 39.92, "lon": 32.85, "status": "underserved", "province": "Ankara"},
        {"h3": "b", "lat": 39.93, "lon": 32.86, "status": "served", "province": "Ankara"},
        {"h3": "e", "lat": 39.91, "lon": 32.84, "status": "improvement", "province": "Ankara"},
        {"h3": "c", "lat": 41.01, "lon": 28.97, "status": "served", "province": "İstanbul"},
        {"h3": "d", "lat": 39.94, "lon": 32.87, "status": "uninhabited", "province": "Ankara"},
    ])
    renderer = PureRes9TileRenderer(df)

    # National & province counts exclude uninhabited cleanly and track improvement tier
    assert renderer.national_counts() == {"underserved": 1, "improvement": 1, "served": 2, "total": 4}
    assert renderer.national_counts("Ankara") == {"underserved": 1, "improvement": 1, "served": 1, "total": 3}
    assert renderer.national_counts("İstanbul") == {"underserved": 0, "improvement": 0, "served": 1, "total": 1}

    tx, ty = _tile_xy_for(39.92, 32.85, 7)
    png_all = renderer.render_tile_png(7, tx, ty, status_filter="all", theme="dark")
    assert png_all.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_all != BLANK_TILE_PNG
    img = Image.open(io.BytesIO(png_all))
    assert img.size == (256, 256)
    arr = np.asarray(img)
    assert int(np.sum(arr[:, :, 3] > 0)) > 0

    # Improvement filter renders Amber pixels for Ankara and stays blank for İstanbul
    png_imp = renderer.render_tile_png(7, tx, ty, status_filter="improvement", theme="dark")
    assert png_imp.startswith(b"\x89PNG\r\n\x1a\n") and png_imp != BLANK_TILE_PNG
    assert renderer.render_tile_png(7, tx, ty, status_filter="improvement", province="İstanbul") == BLANK_TILE_PNG

    # Dynamic multi-layer toggle (comma-separated): underserved,improvement paints Red + Amber without Green served
    png_combo = renderer.render_tile_png(7, tx, ty, status_filter="underserved,improvement", theme="dark")
    assert png_combo.startswith(b"\x89PNG\r\n\x1a\n") and png_combo != BLANK_TILE_PNG
    arr_combo = np.asarray(Image.open(io.BytesIO(png_combo)))
    non_empty = arr_combo[arr_combo[:, :, 3] > 0][:, :3]
    unique_rgbs = {tuple(int(v) for v in row) for row in non_empty}
    assert (21, 128, 61) not in unique_rgbs  # Green served excluded
    assert (197, 48, 48) in unique_rgbs or (217, 119, 6) in unique_rgbs

    # Simulated mode suppresses base tiles so only Deck.gl simulated polygons appear
    assert renderer.render_tile_png(7, tx, ty, status_filter="simulated") == BLANK_TILE_PNG

    # Filtering to İstanbul leaves Ankara tile empty
    assert renderer.render_tile_png(7, tx, ty, province="İstanbul") == BLANK_TILE_PNG

    # Out-of-bounds tile returns transparent blank PNG gracefully
    assert renderer.render_tile_png(5, 999, 999) == BLANK_TILE_PNG
