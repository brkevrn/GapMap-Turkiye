"""Overture Maps satellite-verified building footprints aggregator (pure H3 Res-9).

Streams only the lightweight `bbox` columns from Overture Maps global GeoParquet on AWS S3
(combining Google Open Buildings, Microsoft Global ML Building Footprints, and OSM),
clips strictly to Turkey's boundary, and aggregates exact building counts and built-up
roof footprint areas at H3 Res-9 (~0.105 km²).
"""
from __future__ import annotations

import math
from pathlib import Path

import duckdb
import h3
import numpy as np
import pandas as pd

OVERTURE_RELEASE = "2026-11-18.0"
TURKEY_BBOX = (25.6, 35.8, 44.9, 42.2)  # (min_lon, min_lat, max_lon, max_lat)
BBOX_TO_POLY_FILL_RATIO = 0.72  # Empirical ratio of rotated building polygon area to axis-aligned bbox
MAX_SINGLE_BUILDING_M2 = 250_000.0


def overture_buildings_s3_url(release: str = OVERTURE_RELEASE) -> str:
    """Return the public AWS S3 GeoParquet glob URL for an Overture Maps buildings release."""
    return f"s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*"


def estimate_bbox_footprint_m2(
    xmin: np.ndarray | float,
    ymin: np.ndarray | float,
    xmax: np.ndarray | float,
    ymax: np.ndarray | float,
) -> np.ndarray | float:
    """Estimate physical building roof footprint (m²) from its WGS84 bounding box."""
    lat_mid = 0.5 * (np.asarray(ymin, dtype=float) + np.asarray(ymax, dtype=float))
    dx_m = np.maximum(np.asarray(xmax, dtype=float) - np.asarray(xmin, dtype=float), 0.0) * 111_320.0 * np.cos(
        np.radians(lat_mid)
    )
    dy_m = np.maximum(np.asarray(ymax, dtype=float) - np.asarray(ymin, dtype=float), 0.0) * 111_320.0
    area = np.clip(dx_m * dy_m * BBOX_TO_POLY_FILL_RATIO, 0.0, MAX_SINGLE_BUILDING_M2)
    return float(area) if area.ndim == 0 else area


def compute_building_morphology(
    building_count: np.ndarray | pd.Series,
    building_area_m2: np.ndarray | pd.Series,
    population: np.ndarray | pd.Series,
    area_km2: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Compute leak-free satellite building morphology features for H3 Res-9 micro-blocks."""
    cnt = np.maximum(np.asarray(building_count, dtype=float), 0.0)
    b_area = np.maximum(np.asarray(building_area_m2, dtype=float), 0.0)
    pop = np.maximum(np.asarray(population, dtype=float), 0.0)
    hex_km2 = np.maximum(np.asarray(area_km2, dtype=float), 0.01)

    b_dens = np.round(cnt / hex_km2, 1)
    mean_area = np.where(cnt > 0.0, np.clip(b_area / np.maximum(cnt, 1.0), 0.0, 25_000.0), 0.0)
    pop_per_b = np.where(cnt > 0.0, np.clip(pop / np.maximum(cnt, 1.0), 0.0, 500.0), 0.0)
    return pd.DataFrame({
        "building_density_km2": np.round(b_dens, 1),
        "mean_building_area_m2": np.round(mean_area, 1),
        "pop_per_building": np.round(pop_per_b, 2),
    })


def fetch_overture_buildings_r9(
    boundary_path: Path,
    out_r9_path: Path,
    bbox: tuple[float, float, float, float] = TURKEY_BBOX,
    release: str = OVERTURE_RELEASE,
    threads: int = 8,
) -> pd.DataFrame:
    """Query Overture Maps buildings over Turkey via DuckDB httpfs + h3 and save pure Res-9 parquet."""
    import geopandas as gpd

    min_lon, min_lat, max_lon, max_lat = bbox
    url = overture_buildings_s3_url(release)
    out_r9_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        con.execute("INSTALL h3 FROM community; LOAD h3;")
        con.execute("SET s3_region='us-west-2';")
        con.execute(f"SET threads={int(max(1, threads))};")

        query = f"""
            WITH raw_b AS (
                SELECT
                    0.5 * (bbox.ymin + bbox.ymax) AS lat,
                    0.5 * (bbox.xmin + bbox.xmax) AS lon,
                    LEAST(
                        GREATEST(bbox.xmax - bbox.xmin, 0.0) * 111320.0 * COS(RADIANS(0.5 * (bbox.ymin + bbox.ymax)))
                        * GREATEST(bbox.ymax - bbox.ymin, 0.0) * 111320.0 * {BBOX_TO_POLY_FILL_RATIO},
                        {MAX_SINGLE_BUILDING_M2}
                    ) AS area_m2
                FROM read_parquet('{url}', hive_partitioning=1)
                WHERE bbox.xmin >= {min_lon}
                  AND bbox.xmax <= {max_lon}
                  AND bbox.ymin >= {min_lat}
                  AND bbox.ymax <= {max_lat}
                  AND (bbox.xmax - bbox.xmin) < 0.05
                  AND (bbox.ymax - bbox.ymin) < 0.05
            )
            SELECT
                h3_h3_to_string(h3_latlng_to_cell(lat, lon, 9)) AS h3,
                COUNT(*)::BIGINT AS building_count,
                ROUND(SUM(area_m2), 1) AS building_area_m2
            FROM raw_b
            GROUP BY 1
            ORDER BY 1
        """
        df_r9 = con.execute(query).df()
    finally:
        con.close()

    if not df_r9.empty and boundary_path.exists():
        coords = [h3.cell_to_latlng(c) for c in df_r9["h3"]]
        pts = gpd.GeoDataFrame(
            {"h3": df_r9["h3"]},
            geometry=gpd.points_from_xy([p[1] for p in coords], [p[0] for p in coords]),
            crs="EPSG:4326",
        )
        bnd = gpd.read_file(boundary_path)[["geometry"]]
        inside = set(gpd.sjoin(pts, bnd, how="inner", predicate="within")["h3"])
        df_r9 = df_r9[df_r9["h3"].isin(inside)].reset_index(drop=True)

    if not df_r9.empty:
        df_r9["building_count"] = df_r9["building_count"].astype(int)
        df_r9["building_area_m2"] = np.round(df_r9["building_area_m2"].astype(float), 1)
        r9_area_km2 = h3.average_hexagon_area(9, unit="km^2")
        df_r9["building_density_km2"] = np.round(
            df_r9["building_count"].to_numpy(dtype=float) / max(r9_area_km2, 0.01), 1
        )
    else:
        df_r9 = pd.DataFrame(columns=["h3", "building_count", "building_area_m2", "building_density_km2"])

    df_r9.to_parquet(out_r9_path, index=False)
    return df_r9


def estimate_households_from_pop_and_buildings(
    population: float,
    building_count: int = 0,
    avg_household_size: float = 3.08,
) -> int:
    """Estimate realistic local households combining TÜİK household size and satellite building counts."""
    pop = max(float(population or 0.0), 0.0)
    bldg = max(int(building_count or 0), 0)
    hh_pop = round(pop / max(avg_household_size, 1.0)) if pop > 0 else 0
    if bldg == 0:
        return max(1, hh_pop) if pop >= 1.0 else 0
    if pop < 1.0:
        return 0
    # In rural villages (single-family houses), buildings closely bound/validate households;
    # in dense multi-story towns, households can exceed building counts (apartments).
    if hh_pop <= bldg * 1.35:
        return max(1, round(0.65 * hh_pop + 0.35 * min(bldg, max(hh_pop * 1.4, 1))))
    return max(1, math.ceil(hh_pop))
