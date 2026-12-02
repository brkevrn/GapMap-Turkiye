import json
from pathlib import Path

import h3
import pytest

from gapmap.grid import build_grid, is_valid_h3, latlng_to_cells, load_boundary_geojson, to_parent

# Small square around Eskişehir city centre (~0.2° × 0.2°)
SQUARE = {
    "type": "Polygon",
    "coordinates": [[[30.4, 39.7], [30.6, 39.7], [30.6, 39.9], [30.4, 39.9], [30.4, 39.7]]],
}
SQUARE_2 = {
    "type": "Polygon",
    "coordinates": [[[30.6, 39.7], [30.8, 39.7], [30.8, 39.9], [30.6, 39.9], [30.6, 39.7]]],
}


def test_grid_cells_are_inside_and_at_resolution():
    g = build_grid(SQUARE, 7)
    assert len(g) > 0
    assert all(h3.get_resolution(c) == 7 for c in g["h3"])
    assert g["lon"].between(30.4, 30.6).all() and g["lat"].between(39.7, 39.9).all()


def test_mean_area_matches_h3_res7_and_res6():
    g7 = build_grid(SQUARE, 7)
    assert 4.0 < g7["area_km2"].mean() < 6.5   # H3 res-7 average is ~5.16 km²
    g6 = build_grid(SQUARE, 6)
    assert len(g6) > 0
    assert 30.0 < g6["area_km2"].mean() < 45.0  # H3 res-6 average is ~36–39 km²


def test_load_boundary_geojson_single_multi_feature_and_raw(tmp_path: Path):
    p_raw = tmp_path / "raw.geojson"
    p_raw.write_text(json.dumps(SQUARE), encoding="utf-8")
    assert load_boundary_geojson(p_raw)["type"] == "Polygon"

    p_feat = tmp_path / "feat.geojson"
    p_feat.write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": SQUARE}), encoding="utf-8")
    assert load_boundary_geojson(p_feat)["type"] == "Polygon"

    p_fc = tmp_path / "fc.geojson"
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"id": 1}, "geometry": SQUARE},
            {"type": "Feature", "properties": {"id": 2}, "geometry": SQUARE_2},
        ],
    }
    p_fc.write_text(json.dumps(fc), encoding="utf-8")
    merged = load_boundary_geojson(p_fc)
    assert len(build_grid(merged, 7)) > len(build_grid(SQUARE, 7))

    p_empty = tmp_path / "empty.geojson"
    p_empty.write_text(json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no geometries"):
        load_boundary_geojson(p_empty)


def test_latlng_to_cells_parent_and_validity():
    cells = latlng_to_cells([39.78, 41.01], [30.52, 28.97], 7)
    assert len(cells) == 2
    assert all(is_valid_h3(c) for c in cells)
    assert not is_valid_h3("not_an_h3_cell")
    assert not is_valid_h3("")
    parents = to_parent(cells, 4)
    assert all(h3.get_resolution(p) == 4 for p in parents)
