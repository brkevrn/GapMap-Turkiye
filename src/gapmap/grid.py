"""H3 hexagon grid for Turkey."""
from __future__ import annotations

import json
from pathlib import Path

import h3
import pandas as pd
from shapely.geometry import mapping, shape
from shapely.ops import unary_union


def load_boundary_geojson(path: str | Path) -> dict:
    """Read a GeoJSON file and return a unified GeoJSON geometry dict.

    Handles Geometry, Feature, and single- or multi-feature FeatureCollections.
    """
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    gtype = gj.get("type")
    if gtype == "FeatureCollection":
        features = [feat for feat in gj.get("features", []) if feat.get("geometry") is not None]
        if not features:
            raise ValueError(f"GeoJSON FeatureCollection at {path} has no geometries")
        if len(features) == 1:
            return features[0]["geometry"]
        merged = unary_union([shape(feat["geometry"]) for feat in features])
        return mapping(merged)
    if gtype == "Feature":
        if gj.get("geometry") is None:
            raise ValueError(f"GeoJSON Feature at {path} has null geometry")
        return gj["geometry"]
    return gj


def polygon_to_cells(geometry: dict, resolution: int) -> list[str]:
    """All H3 cells whose centre lies inside the (Multi)Polygon geometry."""
    return list(h3.geo_to_cells(geometry, resolution))


def build_grid(geometry: dict, resolution: int) -> pd.DataFrame:
    """Grid table: one row per hex with centre coordinates and area."""
    cells = polygon_to_cells(geometry, resolution)
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells)) if cells else ((), ())
    return pd.DataFrame(
        {
            "h3": list(cells),
            "lat": list(lat),
            "lon": list(lon),
            "area_km2": [h3.cell_area(c, unit="km^2") for c in cells],
        }
    )


def latlng_to_cells(lat, lon, resolution: int) -> list[str]:
    """Vectorised helper: arrays of lat/lon -> list of H3 cell ids."""
    return [h3.latlng_to_cell(float(a), float(b), resolution) for a, b in zip(lat, lon)]


def to_parent(cells, resolution: int) -> list[str]:
    return [h3.cell_to_parent(c, resolution) for c in cells]


def is_valid_h3(cell: str) -> bool:
    """Return True iff `cell` is a syntactically valid H3 index string."""
    return isinstance(cell, str) and bool(h3.is_valid_cell(cell))
