"""Fetch Overture Maps satellite building footprints for all of Turkey (pure H3 Res-9).

Usage:  python scripts/build_overture_buildings.py [--release 2026-11-18.0] [--force]
Writes:
  - data/interim/overture_buildings_r9.parquet
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from gapmap.buildings import OVERTURE_RELEASE, fetch_overture_buildings_r9
from gapmap.config import load_config


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=OVERTURE_RELEASE)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    inter = cfg["paths"]["interim"]
    out_r9 = inter / "overture_buildings_r9.parquet"

    if not a.force and out_r9.exists() and out_r9.stat().st_size > 100_000:
        r9 = pd.read_parquet(out_r9)
        if "h3_r8" in r9.columns:
            r9 = r9.drop(columns=["h3_r8"])
            r9.to_parquet(out_r9, index=False)
        print(
            f"[Overture] Reusing cached Res-9 ({len(r9):,} hexes, {int(r9['building_count'].sum()):,} buildings)",
            flush=True,
        )
        return

    t0 = time.perf_counter()
    print(f"[Overture] Streaming Turkey buildings from release {a.release} via DuckDB S3 pushdown...", flush=True)
    r9 = fetch_overture_buildings_r9(
        boundary_path=cfg["paths"]["boundary"],
        out_r9_path=out_r9,
        release=a.release,
        threads=a.threads,
    )
    dt = time.perf_counter() - t0
    print(
        f"[Overture] Done in {dt:.1f}s -> Res-9: {len(r9):,} hexes | "
        f"Total Turkey satellite buildings: {int(r9['building_count'].sum()):,} | "
        f"Total built roof area: {r9['building_area_m2'].sum() / 1e6:.1f} km²",
        flush=True,
    )


if __name__ == "__main__":
    main()
