"""Download & extract real Copernicus DEM terrain + OSM public institutions/roads for Turkey.

Usage:  python scripts/build_osm_terrain.py
Writes:
  - data/interim/terrain_r7.parquet
  - data/interim/osm_public_r7.parquet
  - Updates data/processed/features_r7.parquet in-place with terrain + OSM columns
"""
from __future__ import annotations

import time

import pandas as pd

from gapmap.config import load_config
from gapmap.osm import download_osm_pbf, extract_osm_layers, extract_osm_places
from gapmap.terrain import (
    compute_terrain_cost_weight,
    download_dem_tiles,
    extract_terrain_from_rasters,
    required_tiles,
    terrain_cost_tier,
)

NEW_TERRAIN_COLS = ["elevation_m", "slope_deg", "roughness_m", "terrain_cost_weight", "terrain_cost_tier"]
NEW_OSM_COLS = [
    "schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count", "dist_road_km",
]
NEW_PLACE_COLS = ["place_name", "place_type", "place_dist_km"]


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    res = int(cfg["grid"]["analysis_resolution"])
    raw_dir = cfg["paths"]["raw"]
    inter_dir = cfg["paths"]["interim"]
    proc_dir = cfg["paths"]["processed"]

    grid = pd.read_parquet(inter_dir / f"grid_r{res}.parquet")
    valid_cells = set(grid["h3"])

    # 1) Copernicus DEM GLO-90 (reuse cached terrain_r7.parquet if already computed)
    terrain_out = inter_dir / f"terrain_r{res}.parquet"
    if terrain_out.exists() and terrain_out.stat().st_size > 100_000:
        terrain_full = pd.read_parquet(terrain_out)
        print(f"[DEM] Reusing cached {terrain_out} ({len(terrain_full):,} rows)", flush=True)
    else:
        tiles = required_tiles(grid)
        print(f"[DEM] Checking/downloading {len(tiles)} Copernicus GLO-90 1° tiles covering Turkey...", flush=True)
        dem_paths = download_dem_tiles(tiles, raw_dir / "dem", max_workers=12)
        print(f"[DEM] {len(dem_paths)} land tiles ready. Computing elevation, slope & terrain cost...", flush=True)
        terrain_df = extract_terrain_from_rasters(dem_paths, resolution=res, valid_cells=valid_cells, stride=2)
        terrain_full = grid[["h3"]].merge(terrain_df, on="h3", how="left")
        terrain_full["elevation_m"] = terrain_full["elevation_m"].fillna(0.0)
        terrain_full["slope_deg"] = terrain_full["slope_deg"].fillna(0.0)
        terrain_full["roughness_m"] = terrain_full["roughness_m"].fillna(0.0)
        terrain_full["terrain_cost_weight"] = compute_terrain_cost_weight(
            terrain_full["elevation_m"], terrain_full["slope_deg"], terrain_full["roughness_m"]
        )
        terrain_full["terrain_cost_tier"] = [terrain_cost_tier(float(w)) for w in terrain_full["terrain_cost_weight"]]
        terrain_full.to_parquet(terrain_out, index=False)
    print(
        f"[DEM] Ready {terrain_out}: mean elev {terrain_full['elevation_m'].mean():.0f} m, "
        f"mean slope {terrain_full['slope_deg'].mean():.2f}°, "
        f"tiers={terrain_full['terrain_cost_tier'].value_counts().to_dict()}",
        flush=True,
    )

    # 2) OpenStreetMap Turkey PBF -> schools, health, public institutions, main roads & named places
    pbf_path = raw_dir / "osm" / "turkey-latest.osm.pbf"
    osm_out = inter_dir / f"osm_public_r{res}.parquet"
    if osm_out.exists() and osm_out.stat().st_size > 100_000:
        osm_full = pd.read_parquet(osm_out)
        print(f"[OSM] Reusing cached {osm_out} ({len(osm_full):,} rows)", flush=True)
    else:
        print(f"[OSM] Checking/downloading Geofabrik Turkey PBF -> {pbf_path} ...", flush=True)
        download_osm_pbf(pbf_path)
        print("[OSM] Extracting schools, health facilities, public institutions & main roads...", flush=True)
        fac_df, road_df = extract_osm_layers(pbf_path, grid, resolution=res)
        osm_full = (
            grid[["h3"]]
            .merge(fac_df, on="h3", how="left")
            .merge(road_df, on="h3", how="left")
        )
        for col in ("schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count"):
            osm_full[col] = osm_full[col].fillna(0).astype(int)
        osm_full.to_parquet(osm_out, index=False)
    print(
        f"[OSM] Ready {osm_out}: {int(osm_full['schools_count'].sum()):,} schools, "
        f"{int(osm_full['health_facilities_count'].sum()):,} health, "
        f"{int(osm_full['public_institutions_count'].sum()):,} public institutions",
        flush=True,
    )

    places_out = inter_dir / f"osm_places_r{res}.parquet"
    if places_out.exists() and places_out.stat().st_size > 100_000:
        places_full = pd.read_parquet(places_out)
        print(f"[OSM] Reusing cached {places_out} ({len(places_full):,} rows)", flush=True)
    else:
        download_osm_pbf(pbf_path)
        print("[OSM] Extracting nearest Turkish cities, towns, districts & villages...", flush=True)
        places_full = extract_osm_places(pbf_path, grid)
        places_full.to_parquet(places_out, index=False)
    print(
        f"[OSM] Ready {places_out}: {places_full['place_name'].nunique():,} unique places matched, "
        f"median dist={places_full['place_dist_km'].median():.2f} km",
        flush=True,
    )

    # Also match res-6 siting grid directly to nearest named place
    siting_res = int(cfg["grid"]["siting_resolution"])
    grid_s = pd.read_parquet(inter_dir / f"grid_r{siting_res}.parquet")
    places_s_out = inter_dir / f"osm_places_r{siting_res}.parquet"
    if not (places_s_out.exists() and places_s_out.stat().st_size > 50_000):
        places_s = extract_osm_places(pbf_path, grid_s)
        places_s.to_parquet(places_s_out, index=False)
        print(f"[OSM] Saved {places_s_out} ({len(places_s):,} res-{siting_res} sites named)", flush=True)

    # 3) Merge cleanly into data/processed/features_r7.parquet
    feat_path = proc_dir / f"features_r{res}.parquet"
    feat_df = pd.read_parquet(feat_path)
    drop_existing = [c for c in (NEW_TERRAIN_COLS + NEW_OSM_COLS + NEW_PLACE_COLS) if c in feat_df.columns]
    if drop_existing:
        feat_df = feat_df.drop(columns=drop_existing)
    feat_df = (
        feat_df.merge(terrain_full, on="h3", how="left")
        .merge(osm_full, on="h3", how="left")
        .merge(places_full, on="h3", how="left")
    )
    feat_df.to_parquet(feat_path, index=False)
    print(f"[DONE] Enriched {feat_path} -> shape {feat_df.shape} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
