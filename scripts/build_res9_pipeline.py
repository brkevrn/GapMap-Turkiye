"""End-to-end resumable pure H3 Resolution 9 (~0.105 km², ~400 m) data builder.

Builds 100% pure H3 Res-9 artifacts with zero Res-7 or Res-8 dependencies:
  - data/interim/ookla_fixed_{year}_r9.parquet    (Ookla Fixed Q1-Q4 1-to-1 centroid join)
  - data/interim/ookla_mobile_{year}_r9.parquet   (Ookla Mobile Q1-Q4 1-to-1 centroid join)
  - data/interim/grid_r9.parquet                  (Inhabited/built/public-site/measured Res-9 + 81 provinces)
  - data/interim/population_r9.parquet            (WorldPop 2025 100 m constrained)
  - data/interim/overture_buildings_r9.parquet    (20.6M satellite building footprints)
  - data/interim/terrain_r9.parquet               (Copernicus 30 m DEM 7-point metrics)
  - data/interim/viirs_r9.parquet                 (100 m VIIRS nighttime lights)
  - data/interim/osm_facilities_points.parquet    (Named Turkish public sites indexed by h3_r9)
  - data/interim/osm_public_r9.parquet            (Per-block public site counts + road distance)
  - data/interim/osm_places_r9.parquet            (Nearest settlement + town/city distances)
  - data/interim/osm_landuse_r9.parquet           (400 m industrial/OSB vs residential masking)
  - data/interim/osm_urban_r9.parquet             (Road network segments + commercial POIs)
  - data/processed/features_r9.parquet            (Complete model-ready Res-9 feature table)

Usage:
  python scripts/build_res9_pipeline.py [--year 2025] [--step all|download_mobile|ookla|grid|dem|viirs|osm|assemble]
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import geopandas as gpd
import h3
import numpy as np
import pandas as pd

from gapmap.build import build_feature_table
from gapmap.buildings import compute_building_morphology
from gapmap.config import load_config
from gapmap.features import compute_los_obstruction
from gapmap.nightlights import download_viirs_raster, sample_viirs_for_grid
from gapmap.ookla import add_centroids, aggregate_to_h3, combine_periods, filter_bbox, ookla_url
from gapmap.osm import (
    OSM_FACILITY_POINT_COLUMNS,
    OSM_LANDUSE_COLUMNS,
    aggregate_facilities_to_h3,
    classify_and_adjust_non_residential,
    download_osm_pbf,
    extract_osm_facility_points,
    extract_osm_landuse,
    extract_osm_layers,
    extract_osm_places_and_distances,
    extract_osm_urban_density,
)
from gapmap.population import download_worldpop_raster, raster_to_h3
from gapmap.terrain import CopernicusDEMSampler, extract_7pt_terrain_for_cells


def _ensure_ookla_raw_bbox(cfg: dict, year: int, kind: str) -> list[Path]:
    """Ensure raw quarterly Turkey-bbox Ookla parquet files exist locally (fetching only missing quarters)."""
    raw_dir = cfg["paths"]["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = cfg["ookla"]["bbox"]
    paths: list[Path] = []
    missing_q: list[int] = []
    for q in (1, 2, 3, 4):
        p = raw_dir / f"ookla_{kind}_{year}q{q}_tur_bbox.parquet"
        paths.append(p)
        if not (p.exists() and p.stat().st_size > 20_000):
            missing_q.append(q)

    if not missing_q:
        return paths

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    try:
        for q in missing_q:
            raw_q = raw_dir / f"ookla_{kind}_{year}q{q}_tur_bbox.parquet"
            url = ookla_url(kind, year, q)
            print(f"[Ookla-{kind}] Q{q}: fetching Turkey bbox from {url} ...", flush=True)
            tiles = con.execute(f"""
                SELECT * FROM read_parquet('{url}')
                WHERE tile_x BETWEEN {min_lon} AND {max_lon}
                  AND tile_y BETWEEN {min_lat} AND {max_lat}
            """).df()
            tiles = filter_bbox(add_centroids(tiles), cfg["ookla"]["bbox"])
            tiles.to_parquet(raw_q, index=False)
            print(f"[Ookla-{kind}] Q{q}: {len(tiles):,} tiles saved -> {raw_q.name}", flush=True)
    finally:
        con.close()
    return paths


def _build_ookla_r9(
    cfg: dict,
    year: int,
    kind: str,
    valid_cells: set[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Aggregate Q1-Q4 raw Ookla tiles 1-to-1 by centroid onto H3 Res-9."""
    inter = cfg["paths"]["interim"]
    combined_path = inter / f"ookla_{kind}_{year}_r9.parquet"
    if not force and combined_path.exists() and combined_path.stat().st_size > 50_000:
        df = pd.read_parquet(combined_path)
        if valid_cells is not None:
            df = df[df["h3"].isin(valid_cells)].reset_index(drop=True)
        print(f"[Ookla-{kind}] Reusing cached {combined_path.name} ({len(df):,} res-9 hexes)", flush=True)
        return df

    raw_paths = _ensure_ookla_raw_bbox(cfg, year, kind)
    frames: list[pd.DataFrame] = []
    for q, raw_q in enumerate(raw_paths, start=1):
        tiles = pd.read_parquet(raw_q)
        hexes = aggregate_to_h3(tiles, 9, valid_cells=valid_cells)
        print(f"[Ookla-{kind}] Q{q}: {len(tiles):,} tiles -> {len(hexes):,} res-9 hexes", flush=True)
        frames.append(hexes)

    combined = combine_periods(frames)
    combined.to_parquet(combined_path, index=False)
    print(
        f"[Ookla-{kind}] Combined {year}: {len(combined):,} res-9 hexes, "
        f"{int(combined['tests'].sum()):,} total tests -> {combined_path.name}",
        flush=True,
    )
    return combined


def _smooth_mobile_r9(
    grid: pd.DataFrame,
    mobile_r9: pd.DataFrame,
    k_ring: int = 3,
) -> pd.DataFrame:
    """Attach direct Res-9 Ookla Mobile speeds + pure Res-9 k-ring (~1.1 km) rural smoothing.

    Cells with direct mobile measurements keep their exact Res-9 value; adjacent unmeasured
    Res-9 cells borrow a test-weighted average of Res-9 mobile neighbors within `k_ring`
    (zero Res-7 dependency).
    """
    cols = ["h3", "download_kbps", "upload_kbps", "latency_ms", "tests"]
    if mobile_r9.empty:
        return pd.DataFrame(columns=cols)

    direct = mobile_r9.set_index("h3")
    w_dl: dict[str, float] = defaultdict(float)
    w_ul: dict[str, float] = defaultdict(float)
    w_lat: dict[str, float] = defaultdict(float)
    w_tot: dict[str, float] = defaultdict(float)

    for row in mobile_r9.itertuples(index=False):
        t = float(row.tests)
        if t <= 0.0:
            continue
        dl = float(row.download_kbps) if np.isfinite(row.download_kbps) else 0.0
        ul = float(row.upload_kbps) if np.isfinite(row.upload_kbps) else 0.0
        lat_v = float(row.latency_ms) if np.isfinite(row.latency_ms) else 0.0
        if dl <= 0.0:
            continue
        for nb in h3.grid_disk(str(row.h3), k_ring):
            w_dl[nb] += dl * t
            w_ul[nb] += ul * t
            w_lat[nb] += lat_v * t
            w_tot[nb] += t

    out_h3: list[str] = []
    out_dl: list[float] = []
    out_ul: list[float] = []
    out_lat: list[float] = []
    out_tests: list[int] = []
    direct_idx = set(direct.index)

    for c in grid["h3"].astype(str):
        if c in direct_idx:
            r = direct.loc[c]
            out_h3.append(c)
            out_dl.append(float(r["download_kbps"]))
            out_ul.append(float(r["upload_kbps"]))
            out_lat.append(float(r["latency_ms"]))
            out_tests.append(int(r["tests"]))
        elif c in w_tot and w_tot[c] > 0.0:
            wt = w_tot[c]
            out_h3.append(c)
            out_dl.append(round(w_dl[c] / wt, 1))
            out_ul.append(round(w_ul[c] / wt, 1))
            out_lat.append(round(w_lat[c] / wt, 1))
            out_tests.append(0)  # smoothed neighbor context, not direct cell tests

    return pd.DataFrame({
        "h3": out_h3,
        "download_kbps": out_dl,
        "upload_kbps": out_ul,
        "latency_ms": out_lat,
        "tests": out_tests,
    })


def _assign_provinces_r9(grid: pd.DataFrame, provinces_geojson: Path) -> pd.Series:
    """Assign all Res-9 cells directly to Turkey's 81 provinces via vectorized polygon sjoin."""
    provs = gpd.read_file(provinces_geojson)[["shapeName", "geometry"]].rename(columns={"shapeName": "province"})
    pts = gpd.GeoDataFrame(
        {"h3": grid["h3"].to_numpy()},
        geometry=gpd.points_from_xy(grid["lon"].to_numpy(dtype=float), grid["lat"].to_numpy(dtype=float)),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, provs, how="left", predicate="within").drop_duplicates(subset=["h3"], keep="first")
    prov_map = dict(zip(joined["h3"], joined["province"]))
    prov_series = grid["h3"].map(prov_map)

    missing = prov_series.isna()
    if missing.any():
        sub_m = grid.loc[missing, ["h3", "lon", "lat"]]
        rem_pts = gpd.GeoDataFrame(
            {"h3": sub_m["h3"].to_numpy()},
            geometry=gpd.points_from_xy(sub_m["lon"].to_numpy(dtype=float), sub_m["lat"].to_numpy(dtype=float)),
            crs="EPSG:4326",
        ).to_crs("EPSG:3857")
        provs_m = provs.to_crs("EPSG:3857")
        nearest = gpd.sjoin_nearest(rem_pts, provs_m, how="left").drop_duplicates(subset=["h3"], keep="first")
        near_map = dict(zip(nearest["h3"], nearest["province"]))
        prov_series.loc[missing] = sub_m["h3"].map(near_map).to_numpy()

    return prov_series.fillna("Türkiye")


def _build_inhabited_grid_r9(cfg: dict, year: int) -> pd.DataFrame:
    """Build pure H3 Res-9 inhabited/built/public-site/measured grid clipped strictly to Turkey."""
    inter = cfg["paths"]["interim"]
    raw_dir = cfg["paths"]["raw"]

    # 1) WorldPop 2025 100 m -> Res-9
    pop_path = inter / "population_r9.parquet"
    if not (pop_path.exists() and pop_path.stat().st_size > 1_000_000):
        wp_tif = raw_dir / "worldpop" / "tur_pop_2025_CN_100m_R2025A_v1.tif"
        download_worldpop_raster(wp_tif)
        print(f"[WorldPop] Aggregating {wp_tif.name} onto H3 Res-9...", flush=True)
        pop_df = raster_to_h3(wp_tif, resolution=9)
        pop_df.to_parquet(pop_path, index=False)
    else:
        pop_df = pd.read_parquet(pop_path)
    pop_cells = set(pop_df.loc[pop_df["population"] >= 0.5, "h3"].astype(str))
    print(f"[Grid-R9] WorldPop cells (>=0.5 pop): {len(pop_cells):,}", flush=True)

    # 2) Overture Maps 20.6M buildings -> Res-9
    ov_path = inter / "overture_buildings_r9.parquet"
    ov_df = pd.read_parquet(ov_path)
    if "h3_r8" in ov_df.columns:
        ov_df = ov_df.drop(columns=["h3_r8"])
        ov_df.to_parquet(ov_path, index=False)
    bldg_cells = set(ov_df.loc[ov_df["building_count"] >= 1, "h3"].astype(str))
    print(f"[Grid-R9] Overture building cells: {len(bldg_cells):,}", flush=True)

    # 3) Named OSM public facility points -> Res-9
    fac_path = inter / "osm_facilities_points.parquet"
    fac_cells: set[str] = set()
    if fac_path.exists():
        fac = pd.read_parquet(fac_path, columns=["lat", "lon"])
        fac_cells = {h3.latlng_to_cell(float(la), float(lo), 9) for la, lo in zip(fac["lat"], fac["lon"])}
        print(f"[Grid-R9] Public facility cells: {len(fac_cells):,}", flush=True)

    # 4) Ookla Fixed 2025 measured cells (unclipped first, then clipped to Turkey ADM0 below)
    ookla_fixed_raw = _build_ookla_r9(cfg, year, kind="fixed", valid_cells=None)
    ookla_cells = set(ookla_fixed_raw["h3"].astype(str))
    print(f"[Grid-R9] Ookla Fixed measured cells: {len(ookla_cells):,}", flush=True)

    all_cells = sorted(pop_cells | bldg_cells | fac_cells | ookla_cells)
    coords = [h3.cell_to_latlng(c) for c in all_cells]
    cand = pd.DataFrame({
        "h3": all_cells,
        "lat": [pt[0] for pt in coords],
        "lon": [pt[1] for pt in coords],
    })

    # Clip strictly to Turkey ADM0 polygon (excludes Northern Cyprus & border neighbors)
    print(f"[Grid-R9] Clipping {len(cand):,} candidate Res-9 cells to Turkey ADM0 boundary...", flush=True)
    bnd = gpd.read_file(cfg["paths"]["boundary"])[["geometry"]]
    pts = gpd.GeoDataFrame(
        {"h3": cand["h3"].to_numpy()},
        geometry=gpd.points_from_xy(cand["lon"].to_numpy(dtype=float), cand["lat"].to_numpy(dtype=float)),
        crs="EPSG:4326",
    )
    inside = set(gpd.sjoin(pts, bnd, how="inner", predicate="within")["h3"])
    grid = cand[cand["h3"].isin(inside)].reset_index(drop=True)
    grid["area_km2"] = [round(h3.cell_area(c, unit="km^2"), 6) for c in grid["h3"]]

    print(f"[Grid-R9] Assigning 81 Turkish provinces to {len(grid):,} Res-9 cells...", flush=True)
    grid["province"] = _assign_provinces_r9(grid, cfg["paths"]["provinces"])
    print(
        f"[Grid-R9] Built {len(grid):,} Turkey Res-9 cells "
        f"(mean area {grid['area_km2'].mean():.4f} km², {grid['province'].nunique()} provinces)",
        flush=True,
    )
    return grid


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=int(cfg["ookla"]["year"]))
    ap.add_argument(
        "--step",
        choices=("all", "download_mobile", "grid", "ookla", "dem", "viirs", "osm", "assemble"),
        default="all",
    )
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    step = a.step

    raw_dir = cfg["paths"]["raw"]
    inter_dir = cfg["paths"]["interim"]
    proc_dir = cfg["paths"]["processed"]
    inter_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # 0) Download Ookla Mobile raw bbox tiles (only network step if not already cached)
    if step == "download_mobile":
        _ensure_ookla_raw_bbox(cfg, a.year, kind="mobile")
        print(f"[DONE] Step 'download_mobile' finished in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    # 1) Pure Res-9 inhabited grid + 81 provinces
    grid_path = inter_dir / "grid_r9.parquet"
    if step in ("all", "grid") or not grid_path.exists():
        if not a.force and grid_path.exists() and grid_path.stat().st_size > 1_000_000:
            grid = pd.read_parquet(grid_path)
            print(f"[Grid-R9] Reusing cached {grid_path.name} ({len(grid):,} cells)", flush=True)
        else:
            grid = _build_inhabited_grid_r9(cfg, a.year)
            grid.to_parquet(grid_path, index=False)
            print(f"[Grid-R9] Saved {grid_path}", flush=True)
    else:
        grid = pd.read_parquet(grid_path)
    if step == "grid":
        print(f"[DONE] Step 'grid' finished in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    valid_cells = set(grid["h3"].astype(str))

    # 2) Pure Res-9 Ookla Fixed & Mobile (clipped strictly to Turkey Res-9 grid)
    if step in ("all", "ookla"):
        ookla_fixed = _build_ookla_r9(cfg, a.year, kind="fixed", valid_cells=valid_cells, force=True)
        ookla_mobile = _build_ookla_r9(cfg, a.year, kind="mobile", valid_cells=valid_cells, force=a.force)
        if step == "ookla":
            print(f"[DONE] Step 'ookla' finished in {time.perf_counter() - t0:.1f}s", flush=True)
            return

    # 3) Native 7-point Copernicus 30 m DEM on Res-9 (reuse cached + fill any new measured cells)
    terrain_path = inter_dir / "terrain_r9.parquet"
    if step in ("all", "dem"):
        dem_dir = raw_dir / "dem"
        if terrain_path.exists() and not a.force:
            terr = pd.read_parquet(terrain_path)
            terr = terr[terr["h3"].isin(valid_cells)].drop_duplicates(subset=["h3"], keep="first")
            missing_cells = sorted(valid_cells - set(terr["h3"].astype(str)))
            if missing_cells:
                print(
                    f"[DEM-R9] Sampling 7-pt Copernicus 30 m DEM for {len(missing_cells):,} new Res-9 cells...",
                    flush=True,
                )
                extra = extract_7pt_terrain_for_cells(missing_cells, dem_dir)
                terr = pd.concat([terr, extra], ignore_index=True).sort_values("h3").reset_index(drop=True)
                terr.to_parquet(terrain_path, index=False)
            print(
                f"[DEM-R9] Ready {terrain_path.name}: {len(terr):,} cells, "
                f"mean elev={terr['elevation_m'].mean():.0f} m, mean slope={terr['slope_deg'].mean():.2f}°",
                flush=True,
            )
        else:
            print(f"[DEM-R9] Extracting 7-pt Copernicus 30 m DEM for {len(grid):,} Res-9 cells...", flush=True)
            terr = extract_7pt_terrain_for_cells(grid["h3"].tolist(), dem_dir)
            terr.to_parquet(terrain_path, index=False)
            print(f"[DEM-R9] Saved {terrain_path.name} ({len(terr):,} cells)", flush=True)
        if step == "dem":
            print(f"[DONE] Step 'dem' finished in {time.perf_counter() - t0:.1f}s", flush=True)
            return

    # 4) Native 100 m VIIRS Nighttime Lights on Res-9 (7-point vectorized sampling)
    viirs_path = inter_dir / "viirs_r9.parquet"
    if step in ("all", "viirs"):
        if not a.force and viirs_path.exists() and viirs_path.stat().st_size > 1_000_000:
            viirs_r9 = pd.read_parquet(viirs_path)
            print(f"[VIIRS-R9] Reusing cached {viirs_path.name} ({len(viirs_r9):,} rows)", flush=True)
        else:
            viirs_tif = raw_dir / "viirs" / "tur_viirs_100m_2016.tif"
            download_viirs_raster(viirs_tif)
            print(f"[VIIRS-R9] Sampling 100 m VIIRS radiance onto {len(grid):,} Res-9 cells...", flush=True)
            viirs_r9 = sample_viirs_for_grid(viirs_tif, grid)
            viirs_r9.to_parquet(viirs_path, index=False)
            print(
                f"[VIIRS-R9] Saved {viirs_path.name}: mean={viirs_r9['viirs_ntl_mean'].mean():.2f} nW",
                flush=True,
            )
        if step == "viirs":
            print(f"[DONE] Step 'viirs' finished in {time.perf_counter() - t0:.1f}s", flush=True)
            return

    # 5) Pure Res-9 OSM layers (facilities h3_r9, roads, places, 400 m landuse/OSB, urban density)
    pbf_path = raw_dir / "osm" / "turkey-latest.osm.pbf"
    fac_pts_path = inter_dir / "osm_facilities_points.parquet"
    osm_pub_path = inter_dir / "osm_public_r9.parquet"
    places_path = inter_dir / "osm_places_r9.parquet"
    landuse_path = inter_dir / "osm_landuse_r9.parquet"
    urban_path = inter_dir / "osm_urban_r9.parquet"
    if step in ("all", "osm"):
        download_osm_pbf(pbf_path)

        # Upgrade cached osm_facilities_points.parquet directly to h3_r9 (zero PBF rescan if already present)
        if fac_pts_path.exists() and fac_pts_path.stat().st_size > 200_000 and not a.force:
            fac_pts = pd.read_parquet(fac_pts_path)
            if list(fac_pts.columns) != OSM_FACILITY_POINT_COLUMNS:
                print("[OSM-R9] Upgrading osm_facilities_points.parquet to pure h3_r9 schema...", flush=True)
                fac_pts["h3_r9"] = [
                    h3.latlng_to_cell(float(la), float(lo), 9) for la, lo in zip(fac_pts["lat"], fac_pts["lon"])
                ]
                fac_pts = fac_pts[fac_pts["h3_r9"].isin(valid_cells)].copy()
                fac_pts = fac_pts[OSM_FACILITY_POINT_COLUMNS].sort_values(
                    ["h3_r9", "category", "name"]
                ).reset_index(drop=True)
                fac_pts.to_parquet(fac_pts_path, index=False)
            print(f"[OSM-R9] Ready {fac_pts_path.name}: {len(fac_pts):,} POIs (pure h3_r9)", flush=True)
        else:
            print("[OSM-R9] Extracting named Turkish public facility points...", flush=True)
            fac_pts = extract_osm_facility_points(pbf_path, valid_cells_r9=valid_cells)
            fac_pts.to_parquet(fac_pts_path, index=False)
            print(f"[OSM-R9] Saved {fac_pts_path.name}: {len(fac_pts):,} POIs", flush=True)

        if not a.force and osm_pub_path.exists() and osm_pub_path.stat().st_size > 1_000_000:
            osm_pub = pd.read_parquet(osm_pub_path)
            print(f"[OSM-R9] Reusing cached {osm_pub_path.name} ({len(osm_pub):,} rows)", flush=True)
        else:
            print("[OSM-R9] Computing Res-9 facility counts & nearest major road distances...", flush=True)
            fac_counts = aggregate_facilities_to_h3(
                fac_pts[["lat", "lon", "amenity"]], resolution=9, valid_cells=valid_cells
            )
            _, road_df = extract_osm_layers(pbf_path, grid[["h3", "lat", "lon"]], resolution=9)
            osm_pub = grid[["h3"]].merge(fac_counts, on="h3", how="left").merge(road_df, on="h3", how="left")
            for col in (
                "schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
            ):
                osm_pub[col] = osm_pub[col].fillna(0).astype(int)
            osm_pub.to_parquet(osm_pub_path, index=False)
            print(
                f"[OSM-R9] Saved {osm_pub_path.name}: {int(osm_pub['schools_count'].sum()):,} schools, "
                f"{int(osm_pub['health_facilities_count'].sum()):,} health, "
                f"{int(osm_pub['commercial_hubs_count'].sum()):,} commercial hubs, "
                f"median dist_road={osm_pub['dist_road_km'].median():.2f} km",
                flush=True,
            )

        if not a.force and places_path.exists() and places_path.stat().st_size > 1_000_000:
            places_r9 = pd.read_parquet(places_path)
            print(f"[OSM-R9] Reusing cached {places_path.name} ({len(places_r9):,} rows)", flush=True)
        else:
            print(f"[OSM-R9] Matching {len(grid):,} Res-9 cells to nearest city/town/mahalle/village...", flush=True)
            places_r9 = extract_osm_places_and_distances(pbf_path, grid[["h3", "lat", "lon"]])
            places_r9.to_parquet(places_path, index=False)
            print(
                f"[OSM-R9] Saved {places_path.name}: {places_r9['place_name'].nunique():,} unique places, "
                f"median place_dist={places_r9['place_dist_km'].median():.2f} km",
                flush=True,
            )

        if not a.force and landuse_path.exists() and landuse_path.stat().st_size > 100_000:
            landuse_r9 = pd.read_parquet(landuse_path)
            print(f"[OSM-R9] Reusing cached {landuse_path.name} ({len(landuse_r9):,} touched cells)", flush=True)
        else:
            print("[OSM-R9] Extracting 400 m industrial, OSB, airport, military & residential landuse...", flush=True)
            landuse_r9 = extract_osm_landuse(pbf_path, grid[["h3"]], resolution=9)
            landuse_r9.to_parquet(landuse_path, index=False)
            print(
                f"[OSM-R9] Saved {landuse_path.name}: {len(landuse_r9):,} touched cells "
                f"({int((landuse_r9['industrial_share'] >= 0.20).sum()):,} industrial >=20%)",
                flush=True,
            )

        if not a.force and urban_path.exists() and urban_path.stat().st_size > 1_000_000:
            urban_r9 = pd.read_parquet(urban_path)
            print(f"[OSM-R9] Reusing cached {urban_path.name} ({len(urban_r9):,} rows)", flush=True)
        else:
            print("[OSM-R9] Extracting road network density & commercial POIs per Res-9 block...", flush=True)
            urban_r9 = extract_osm_urban_density(pbf_path, grid[["h3"]], resolution=9)
            urban_r9.to_parquet(urban_path, index=False)
            print(
                f"[OSM-R9] Saved {urban_path.name}: {int(urban_r9['osm_road_segments'].sum()):,} road segs, "
                f"{int(urban_r9['commercial_poi_count'].sum()):,} commercial POIs",
                flush=True,
            )
        if step == "osm":
            print(f"[DONE] Step 'osm' finished in {time.perf_counter() - t0:.1f}s", flush=True)
            return

    # 6) Assemble final pure Res-9 data/processed/features_r9.parquet
    print(f"\n[Assemble-R9] Building canonical Res-9 feature table ({len(grid):,} rows)...", flush=True)
    pop = pd.read_parquet(inter_dir / "population_r9.parquet")
    cells = pd.read_parquet(inter_dir / "opencellid_tur.parquet")
    ookla_fixed = pd.read_parquet(inter_dir / f"ookla_fixed_{a.year}_r9.parquet")
    mob_path = inter_dir / f"ookla_mobile_{a.year}_r9.parquet"
    ookla_mobile_raw = pd.read_parquet(mob_path) if mob_path.exists() else pd.DataFrame()
    if not ookla_mobile_raw.empty:
        print(
            f"[Assemble-R9] Pure Res-9 k=3 mobile smoothing ({len(ookla_mobile_raw):,} direct mobile cells)...",
            flush=True,
        )
        ookla_mobile = _smooth_mobile_r9(grid, ookla_mobile_raw, k_ring=3)
        print(f"[Assemble-R9] Mobile context covers {len(ookla_mobile):,} Res-9 cells", flush=True)
    else:
        ookla_mobile = None

    table = build_feature_table(
        grid=grid,
        population=pop,
        cells=cells,
        fixed=ookla_fixed,
        mobile=ookla_mobile,
        site_radius_km=float(cfg["features"]["site_count_radius_km"]),
    )
    table = table.merge(grid[["h3", "province"]], on="h3", how="left")

    # Merge native Res-9 terrain, VIIRS, OSM public/places/landuse/urban, and Overture satellite buildings
    terr = pd.read_parquet(terrain_path)
    viirs_r9 = pd.read_parquet(viirs_path)
    osm_pub = pd.read_parquet(osm_pub_path)
    places_r9 = pd.read_parquet(places_path)
    landuse_r9 = (
        pd.read_parquet(landuse_path) if landuse_path.exists() else pd.DataFrame(columns=OSM_LANDUSE_COLUMNS)
    )
    urban_r9 = pd.read_parquet(urban_path)
    overture_r9 = pd.read_parquet(inter_dir / "overture_buildings_r9.parquet")[
        ["h3", "building_count", "building_area_m2"]
    ]

    for extra_df in (terr, viirs_r9, osm_pub, places_r9, landuse_r9, urban_r9, overture_r9):
        table = table.merge(extra_df, on="h3", how="left")

    # Fill defaults cleanly
    for col in ("elevation_m", "slope_deg", "roughness_m", "viirs_ntl_mean", "viirs_ntl_max", "viirs_ntl_log"):
        table[col] = table[col].fillna(0.0)
    table["terrain_cost_weight"] = table["terrain_cost_weight"].fillna(1.0)
    table["terrain_cost_tier"] = table["terrain_cost_tier"].fillna("Low (Flat)")
    for col in (
        "schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
        "osm_building_count", "osm_road_segments", "commercial_poi_count",
        "building_count", "industrial_buildings_count", "residential_buildings_count",
    ):
        if col in table.columns:
            table[col] = table[col].fillna(0).astype(int)
    for col in ("industrial_share", "non_residential_share", "residential_share", "building_area_m2"):
        if col in table.columns:
            table[col] = table[col].fillna(0.0).astype(float)

    # Upgrade osm_building_count with satellite-verified Overture Maps footprints (keeps max of Overture & OSM)
    table["osm_building_count"] = np.maximum(
        table["osm_building_count"].to_numpy(dtype=int),
        table["building_count"].to_numpy(dtype=int),
    )

    # 400 m industrial/OSB/airport/military non-residential adjustment (preserves worldpop_population)
    table = classify_and_adjust_non_residential(table)
    n_non_res = int(table["is_non_residential"].sum())
    print(f"[Assemble-R9] Non-residential/OSB Res-9 blocks masked: {n_non_res:,}", flush=True)

    # Leak-free Overture satellite building morphology features
    morph = compute_building_morphology(
        building_count=table["osm_building_count"],
        building_area_m2=table["building_area_m2"],
        population=table["population"],
        area_km2=table["area_km2"],
    )
    for col in morph.columns:
        table[col] = morph[col].to_numpy()

    # True 30 m Copernicus DEM Line-of-Sight ridge obstruction (accurate across uninhabited mountain ridges!)
    print("[Assemble-R9] Computing true 30 m Copernicus DEM Line-of-Sight ridge obstruction...", flush=True)
    t_los = time.perf_counter()
    dem_sampler = CopernicusDEMSampler(raw_dir / "dem", max_cached_tiles=32)
    table["los_obstruction_m"] = compute_los_obstruction(
        grid=table[["h3", "lat", "lon", "elevation_m"]],
        cells=cells,
        radio="LTE",
        resolution=9,
        dem_sampler=dem_sampler,
    )
    n_blocked = int((table["los_obstruction_m"] >= 15.0).sum())
    print(
        f"[Assemble-R9] 30 m DEM LoS done in {time.perf_counter() - t_los:.1f}s "
        f"({n_blocked:,} mountain-obstructed >=15 m blocks)",
        flush=True,
    )

    out_path = proc_dir / "features_r9.parquet"
    table = table.sort_values("h3").reset_index(drop=True)
    table.to_parquet(out_path, index=False)

    m = int(cfg["labels"]["min_tests"])
    inh = table[table["population"] >= 1.0]
    meas = inh[inh["fixed_tests"] >= m]
    print(
        f"\n[DONE] Saved {out_path} ({len(table):,} rows × {table.shape[1]} cols, "
        f"{out_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s\n"
        f"  Inhabited (>=1 pop): {len(inh):,} Res-9 blocks ({inh['population'].sum():,.0f} people)\n"
        f"  Reliable Ookla Fixed (>={m} tests): {len(meas):,} Res-9 blocks "
        f"({int((meas['fixed_download_kbps'] < 10_000).sum()):,} slow < 10 Mb/s)\n"
        f"  Overture buildings coverage on inhabited blocks: "
        f"{100.0 * (inh['osm_building_count'] > 0).mean():.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
