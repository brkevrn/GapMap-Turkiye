"""Build pure H3 Res-9 Meta Relative Wealth Index (RWI) & EU JRC GHSL 3D Building Height features.

Usage:  python scripts/build_wealth_ghsl.py
Needs:
  - data/raw/rwi/turkey_relative_wealth_index.csv
  - data/raw/ghsl/GHS_BUILT_H_*.tif
  - data/processed/features_r9.parquet
Writes:
  - data/interim/rwi_r9.parquet
  - data/interim/ghsl_height_r9.parquet
  - data/processed/features_r9.parquet (enriched with 5 Priority 4 columns)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from gapmap.config import load_config
from gapmap.wealth_ghsl import extract_ghsl_height_to_grid, join_meta_rwi_to_grid


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    raw_dir = cfg["paths"]["raw"]
    inter_dir = cfg["paths"]["interim"]
    proc_dir = cfg["paths"]["processed"]

    feat_path = proc_dir / "features_r9.parquet"
    feat_df = pd.read_parquet(feat_path)
    grid = feat_df[["h3", "lat", "lon"]]
    print(f"[P4] Loaded features_r9.parquet: {feat_df.shape}", flush=True)

    # 1) Meta Relative Wealth Index (2.4 km -> Res-9 IDW)
    rwi_csv = raw_dir / "rwi" / "turkey_relative_wealth_index.csv"
    rwi_df = join_meta_rwi_to_grid(rwi_csv, grid, k=4, max_dist_km=6.0, fallback_dist_km=30.0)
    rwi_out = inter_dir / "rwi_r9.parquet"
    rwi_df.to_parquet(rwi_out, index=False)
    cov_pct = 100.0 * float(rwi_df["rwi_score"].notna().mean())
    print(
        f"[P4-RWI] Saved {rwi_out.name}: coverage={cov_pct:.2f}% | "
        f"median={rwi_df['rwi_score'].median():.3f} | "
        f"p10={rwi_df['rwi_score'].quantile(0.10):.3f} | p90={rwi_df['rwi_score'].quantile(0.90):.3f}",
        flush=True,
    )

    # 2) EU JRC GHSL 100m 3D Building Height (ESRI:54009 -> Res-9 7-point stencil)
    tif_paths = sorted((raw_dir / "ghsl").glob("GHS_BUILT_H_*.tif"))
    if not tif_paths:
        raise FileNotFoundError(f"No GHSL GeoTIFFs found in {raw_dir / 'ghsl'}")
    ghsl_df = extract_ghsl_height_to_grid(
        tif_paths,
        grid,
        building_area_m2=feat_df["building_area_m2"],
        building_count=feat_df["osm_building_count"],
        new_building_height_floor_m=3.5,
    )
    ghsl_out = inter_dir / "ghsl_height_r9.parquet"
    ghsl_df.to_parquet(ghsl_out, index=False)

    # Sanity guard: Istanbul high-rise core vs. rural low-density blocks
    ist_m = feat_df["lat"].between(40.95, 41.15) & feat_df["lon"].between(28.90, 29.15)
    rural_m = (feat_df["population"] >= 1.0) & (feat_df["pop_density_km2"] < 50.0)
    ist_h_p95 = float(np.quantile(ghsl_df.loc[ist_m, "ghsl_height_max_m"], 0.95))
    rur_h_med = float(np.median(ghsl_df.loc[rural_m & (ghsl_df["ghsl_height_mean_m"] > 0), "ghsl_height_mean_m"]))
    ist_rwi = float(np.nanmedian(rwi_df.loc[ist_m, "rwi_score"]))
    rur_rwi = float(np.nanmedian(rwi_df.loc[rural_m, "rwi_score"]))
    print(
        f"[P4-GHSL] Saved {ghsl_out.name}: non-zero cells={(ghsl_df['ghsl_height_mean_m'] > 0).sum():,} | "
        f"Istanbul max_h p95={ist_h_p95:.1f} m (RWI med={ist_rwi:+.3f}) vs. "
        f"Rural built mean_h med={rur_h_med:.1f} m (RWI med={rur_rwi:+.3f})",
        flush=True,
    )
    assert ist_h_p95 > 12.0, f"Sanity check failed: Istanbul p95 building height too low ({ist_h_p95:.1f} m)"
    assert ist_rwi > rur_rwi + 0.3, f"Sanity check failed: Istanbul RWI ({ist_rwi:.3f}) <= Rural ({rur_rwi:.3f})"

    # 3) Merge cleanly into features_r9.parquet
    new_cols = ["rwi_score", "rwi_error", "ghsl_height_mean_m", "ghsl_height_max_m", "built_volume_m3"]
    drop_existing = [c for c in new_cols if c in feat_df.columns]
    if drop_existing:
        feat_df = feat_df.drop(columns=drop_existing)

    feat_df = feat_df.merge(rwi_df, on="h3", how="left").merge(ghsl_df, on="h3", how="left")
    feat_df.to_parquet(feat_path, index=False)
    print(
        f"[Done] Enriched {feat_path.name} -> shape={feat_df.shape} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
