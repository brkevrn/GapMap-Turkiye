"""Download multiple years/quarters of Ookla tiles clipped to Turkey bbox via DuckDB httpfs.

Usage:  python scripts/download_ookla_panel.py --years 2024,2025 --types fixed,mobile
"""
from __future__ import annotations

import argparse
import time

import duckdb

from gapmap.config import load_config
from gapmap.ookla import add_centroids, filter_bbox, ookla_url


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    o = cfg["ookla"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2024,2025", help="Comma-separated years")
    ap.add_argument("--types", default="fixed,mobile", help="Comma-separated kinds (fixed,mobile)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    years = [int(y.strip()) for y in a.years.split(",") if y.strip()]
    kinds = [k.strip() for k in a.types.split(",") if k.strip()]
    min_lon, min_lat, max_lon, max_lat = o["bbox"]
    raw_dir = cfg["paths"]["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    try:
        for kind in kinds:
            for year in years:
                for q in (1, 2, 3, 4):
                    dst = raw_dir / f"ookla_{kind}_{year}q{q}_tur_bbox.parquet"
                    if dst.exists() and dst.stat().st_size > 100_000 and not a.force:
                        print(f"[Skip] Cached {dst.name}", flush=True)
                        continue
                    url = ookla_url(kind, year, q)
                    t_q = time.perf_counter()
                    print(f"[Fetch] {kind} {year} Q{q} -> {url}", flush=True)
                    df = con.execute(f"""
                        SELECT * FROM read_parquet('{url}')
                        WHERE tile_x BETWEEN {min_lon} AND {max_lon}
                          AND tile_y BETWEEN {min_lat} AND {max_lat}
                    """).df()
                    df = filter_bbox(add_centroids(df), o["bbox"])
                    df.to_parquet(dst, index=False)
                    elapsed_q = time.perf_counter() - t_q
                    print(f"  -> {len(df):,} Turkey tiles saved to {dst.name} ({elapsed_q:.1f}s)", flush=True)
    finally:
        con.close()
    print(f"[Done] Ookla panel ready in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
