"""Download one quarter of Ookla tiles, keep Turkey only, aggregate to H3.

Usage:  python scripts/download_ookla.py [--type fixed|mobile] [--year 2025] [--quarter 4]
The global file is large (hundreds of MB); DuckDB reads it remotely and filters to the
Turkey bounding box so only the needed rows are kept.
"""
import argparse

import duckdb
import pandas as pd

from gapmap.config import load_config
from gapmap.ookla import add_centroids, aggregate_to_h3, filter_bbox, ookla_url


def main() -> None:
    cfg = load_config()
    o = cfg["ookla"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default=o["type"])
    ap.add_argument("--year", type=int, default=o["year"])
    ap.add_argument("--quarter", type=int, default=o["quarter"])
    a = ap.parse_args()

    url = ookla_url(a.type, a.year, a.quarter)
    min_lon, min_lat, max_lon, max_lat = o["bbox"]
    print("Reading", url)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    schema_cols = set(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{url}')").df()["column_name"])
    if {"tile_x", "tile_y"}.issubset(schema_cols):
        df = con.execute(f"""
            SELECT * FROM read_parquet('{url}')
            WHERE tile_x BETWEEN {min_lon} AND {max_lon} AND tile_y BETWEEN {min_lat} AND {max_lat}
        """).df()
    else:
        print("Notice: pre-Q2 2023 file without tile_x/tile_y; reading full table for WKT centroid fallback.")
        df = con.execute(f"SELECT * FROM read_parquet('{url}')").df()
    df = filter_bbox(add_centroids(df), o["bbox"])

    raw = cfg["paths"]["raw"] / f"ookla_{a.type}_{a.year}q{a.quarter}_tur_bbox.parquet"
    raw.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw, index=False)
    print(f"{len(df):,} tiles in bbox -> {raw}")

    res = cfg["grid"]["analysis_resolution"]
    grid_path = cfg["paths"]["interim"] / f"grid_r{res}.parquet"
    valid = set(pd.read_parquet(grid_path)["h3"]) if grid_path.exists() else None
    if valid is None:
        print("Warning: grid not built yet (run scripts/build_grid.py); not clipping to Turkey.")
    hexes = aggregate_to_h3(df, res, valid)
    out = cfg["paths"]["interim"] / f"ookla_{a.type}_{a.year}q{a.quarter}_r{res}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    hexes.to_parquet(out, index=False)
    print(f"{len(hexes):,} hexes with tests -> {out}")


if __name__ == "__main__":
    main()
