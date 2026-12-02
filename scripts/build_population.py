"""Aggregate the WorldPop raster to the H3 grid.

Usage:  python scripts/build_population.py [path/to/worldpop.tif]
Default input: the first .tif found in data/raw/worldpop/
Writes  data/interim/population_r{res}.parquet  (hexes with no people get population 0)
"""
import sys

import pandas as pd

from gapmap.config import load_config
from gapmap.population import raster_to_h3


def main() -> None:
    cfg = load_config()
    res = cfg["grid"]["analysis_resolution"]
    if len(sys.argv) > 1:
        tif = sys.argv[1]
    else:
        tifs = sorted((cfg["paths"]["raw"] / "worldpop").glob("*.tif"))
        if not tifs:
            raise SystemExit("No .tif in data/raw/worldpop/ – see README.md (Data Setup)")
        tif = tifs[0]
    grid = pd.read_parquet(cfg["paths"]["interim"] / f"grid_r{res}.parquet")
    print("Reading", tif)
    pop = raster_to_h3(tif, res, valid_cells=set(grid["h3"]))
    out = grid[["h3"]].merge(pop, on="h3", how="left").fillna({"population": 0, "n_pixels": 0})
    path = cfg["paths"]["interim"] / f"population_r{res}.parquet"
    out.to_parquet(path, index=False)
    inhabited = (out.population >= 1).sum()
    print(f"Total population: {out.population.sum():,.0f}")
    print(f"Inhabited hexes (>= 1 person): {inhabited:,} of {len(out):,} ({100 * inhabited / len(out):.1f}%)")
    print("->", path)


if __name__ == "__main__":
    main()
