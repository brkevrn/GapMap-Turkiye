"""Build the model table data/processed/features_r{res}.parquet.

Usage:  python scripts/build_features.py [--year 2025]
Needs:  grid_r7, population_r7, opencellid_tur and ookla_{fixed,mobile}_{year}_r7 parquet files
        in data/interim/ (a missing Ookla file is skipped with a warning).
"""
import argparse

import pandas as pd

from gapmap.build import build_feature_table
from gapmap.config import load_config


def _read(path, required=True):
    if path.exists():
        return pd.read_parquet(path)
    if required:
        raise SystemExit(f"Missing {path} – run the earlier scripts first (see README quick start)")
    print(f"Warning: {path.name} not found, skipping")
    return None


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=cfg["ookla"]["year"])
    a = ap.parse_args()
    res = cfg["grid"]["analysis_resolution"]
    inter = cfg["paths"]["interim"]

    table = build_feature_table(
        grid=_read(inter / f"grid_r{res}.parquet"),
        population=_read(inter / f"population_r{res}.parquet"),
        cells=_read(inter / "opencellid_tur.parquet"),
        fixed=_read(inter / f"ookla_fixed_{a.year}_r{res}.parquet", required=False),
        mobile=_read(inter / f"ookla_mobile_{a.year}_r{res}.parquet", required=False),
        site_radius_km=cfg["features"]["site_count_radius_km"],
    )
    for opt_name in (f"terrain_r{res}.parquet", f"osm_public_r{res}.parquet"):
        opt_df = _read(inter / opt_name, required=False)
        if opt_df is not None:
            table = table.merge(opt_df, on="h3", how="left")
    out = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    m = cfg["labels"]["min_tests"]
    inhabited = table[table.population >= 1]
    print(f"{len(table):,} hexes × {table.shape[1]} columns -> {out}")
    for kind in ("fixed", "mobile"):
        if f"{kind}_tests" in table:
            ok = inhabited[f"{kind}_tests"] >= m
            print(f"{kind:6s}: reliable in {ok.sum():,} inhabited hexes "
                  f"({100 * inhabited.population[ok].sum() / inhabited.population.sum():.1f}% of population)")
    if {"fixed_tests", "mobile_tests"} <= set(table.columns):
        either = (inhabited.fixed_tests >= m) | (inhabited.mobile_tests >= m)
        none = (inhabited.fixed_tests == 0) & (inhabited.mobile_tests == 0)
        pop = inhabited.population
        print(f"either : reliable in {either.sum():,} hexes ({100 * pop[either].sum() / pop.sum():.1f}% of population)")
        print(f"no test of any kind: {none.sum():,} inhabited hexes, {pop[none].sum():,.0f} people "
              f"({100 * pop[none].sum() / pop.sum():.1f}%)")
    print("\nMissing values per column (should be 0 except speed columns):")
    print(table.isna().sum()[table.isna().sum() > 0].to_string())


if __name__ == "__main__":
    main()
