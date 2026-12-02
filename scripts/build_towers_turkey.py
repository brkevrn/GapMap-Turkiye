"""Build Turkey's unified, strictly border-clipped 81-province physical cell-tower registry.

Fuses:
  1. Mozilla Location Service (MLS) 10-year Turkey MCC 286 archive (Public Domain) -> all 81 provinces
  2. Cached OpenCelliD 2025–2026 Turkey MCC 286 updates (CC BY-SA 4.0) -> fresh sites
  3. OpenStreetMap physically surveyed mobile telecom masts (incl. 626 ULAK rural 4.5G stations)
Deduplicates multi-sector LTE eNodeBs (`cell // 256`) to physical towers and clips strictly inside
`data/external/turkey_boundary.geojson` (zero Northern Cyprus or cross-border spillover).
"""
from __future__ import annotations

import shutil
import time

import geopandas as gpd
import pandas as pd

from gapmap.config import load_config
from gapmap.grid import load_boundary_geojson
from gapmap.opencellid import (
    clip_cells_to_boundary,
    deduplicate_physical_towers,
    stream_mls_turkey_cells,
)
from gapmap.osm import extract_osm_telecom_masts


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    inter = cfg["paths"]["interim"]
    raw_dir = cfg["paths"]["raw"]
    oc_cfg = cfg["opencellid"]
    boundary = load_boundary_geojson(cfg["paths"]["boundary"])

    # Preserve original OpenCelliD 2025-2026 file once so re-runs stay idempotent
    oc_path = inter / "opencellid_tur.parquet"
    oc_bak = inter / "opencellid_2026_raw.parquet"
    if not oc_bak.exists() and oc_path.exists():
        shutil.copy2(oc_path, oc_bak)
        print(f"[Backup] Saved original OpenCelliD snapshot -> {oc_bak.name}", flush=True)

    oc_df = pd.read_parquet(oc_bak) if oc_bak.exists() else pd.DataFrame()
    if not oc_df.empty and "source" not in oc_df.columns:
        oc_df["source"] = "OpenCelliD"

    # 1) Stream Mozilla Location Service (MLS) 10-year archive for Turkey MCC 286 (cached!)
    mls_path = inter / "mls_tur.parquet"
    if mls_path.exists() and mls_path.stat().st_size > 100_000:
        mls_df = pd.read_parquet(mls_path)
        print(f"[MLS] Reusing cached {mls_path.name} ({len(mls_df):,} raw Turkey MCC 286 cells)", flush=True)
    else:
        print("[MLS] Streaming Mozilla Location Service final archive for Turkey MCC 286...", flush=True)
        mls_df = stream_mls_turkey_cells(
            operators=oc_cfg["operators"],
            radios=oc_cfg["radios"],
            mcc=int(oc_cfg["mcc"]),
        )
        mls_df.to_parquet(mls_path, index=False)
        print(f"[MLS] Extracted {len(mls_df):,} raw Turkey MCC 286 cells -> {mls_path.name}", flush=True)

    # 2) Merge MLS + fresh OpenCelliD (keep fresher OpenCelliD on identical sector) -> deduplicate physical eNodeBs
    keep_cols = [
        "radio", "mcc", "net", "area", "cell", "lon", "lat",
        "range", "samples", "updated", "operator", "source",
    ]
    frames = []
    if not mls_df.empty:
        frames.append(mls_df[[c for c in keep_cols if c in mls_df.columns]])
    if not oc_df.empty:
        frames.append(oc_df[[c for c in keep_cols if c in oc_df.columns]])
    combined_crowd = pd.concat(frames, ignore_index=True)
    combined_crowd = (
        combined_crowd.sort_values("updated", ascending=False)
        .drop_duplicates(subset=["operator", "radio", "area", "cell"], keep="first")
        .reset_index(drop=True)
    )
    print(f"[Merge] Combined unique crowdsourced sectors: {len(combined_crowd):,}", flush=True)

    phys_crowd = deduplicate_physical_towers(combined_crowd)
    phys_crowd["source"] = "Crowdsourced (MLS + OpenCelliD)"
    print(f"[Dedup] Deduplicated physical eNodeB/site towers: {len(phys_crowd):,}", flush=True)

    # 3) Extract physically surveyed OSM mobile telecom masts (incl. ULAK 4.5G rural stations)
    osm_masts_path = inter / "osm_telecom_masts.parquet"
    pbf_path = raw_dir / "osm" / "turkey-latest.osm.pbf"
    if osm_masts_path.exists() and osm_masts_path.stat().st_size > 50_000:
        osm_masts = pd.read_parquet(osm_masts_path)
        print(f"[OSM] Reusing cached {osm_masts_path.name} ({len(osm_masts):,} masts)", flush=True)
    else:
        print("[OSM] Extracting physically surveyed mobile telecom & ULAK masts from Turkey PBF...", flush=True)
        osm_masts = extract_osm_telecom_masts(pbf_path)
        osm_masts.to_parquet(osm_masts_path, index=False)
        print(f"[OSM] Extracted {len(osm_masts):,} physical telecom masts -> {osm_masts_path.name}", flush=True)

    # 4) Combine & strictly clip to Turkey national boundary polygon (removes Northern Cyprus & border spillover!)
    unified = pd.concat([phys_crowd, osm_masts], ignore_index=True)
    before_clip = len(unified)
    clipped = clip_cells_to_boundary(unified, boundary)
    removed = before_clip - len(clipped)
    print(
        f"[Clip] Strictly inside Turkey boundary: {len(clipped):,} towers "
        f"(removed {removed:,} non-Turkey / Northern Cyprus / cross-border points)",
        flush=True,
    )

    # Audit 81-province coverage
    provs = gpd.read_file(cfg["paths"]["provinces"])[["shapeName", "geometry"]].rename(
        columns={"shapeName": "province"}
    )
    pts = gpd.GeoDataFrame(clipped, geometry=gpd.points_from_xy(clipped["lon"], clipped["lat"]), crs="EPSG:4326")
    joined = gpd.sjoin(pts, provs, how="inner", predicate="within")
    n_provs = int(joined["province"].nunique())
    west = int((clipped["lon"] < 32).sum())
    cent = int(((clipped["lon"] >= 32) & (clipped["lon"] < 38)).sum())
    east = int((clipped["lon"] >= 38).sum())
    print(f"[Audit] Provinces covered: {n_provs}/81 | West={west:,}, Central={cent:,}, East/SE={east:,}", flush=True)
    print(clipped.groupby(["operator", "radio"]).size().unstack(fill_value=0), flush=True)
    for p_chk in ("Diyarbakır", "Erzurum", "Van", "Malatya", "Şanlıurfa", "Batman", "Kahramanmaraş", "Adıyaman"):
        print(f"  {p_chk}: {int((joined['province'] == p_chk).sum()):,} towers", flush=True)

    clipped.to_parquet(oc_path, index=False)
    print(f"[DONE] Saved unified Turkey towers -> {oc_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
