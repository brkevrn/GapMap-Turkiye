"""Combine several quarters of per-hex Ookla data into one table.

Usage:  python scripts/combine_ookla.py --type fixed --year 2025
Reads   data/interim/ookla_{type}_{year}q{1..4}_r{res}.parquet (whichever exist)
Writes  data/interim/ookla_{type}_{year}_r{res}.parquet
Note: `devices` is summed over quarters, so the same device can be counted more than once.
"""
import argparse

import pandas as pd

from gapmap.config import load_config
from gapmap.ookla import combine_periods


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default=cfg["ookla"]["type"])
    ap.add_argument("--year", type=int, default=cfg["ookla"]["year"])
    a = ap.parse_args()
    res = cfg["grid"]["analysis_resolution"]
    inter = cfg["paths"]["interim"]

    frames = []
    for q in (1, 2, 3, 4):
        p = inter / f"ookla_{a.type}_{a.year}q{q}_r{res}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            frames.append(df)
            print(f"Q{q}: {len(df):,} hexes, {int(df.tests.sum()):,} tests")
        else:
            print(f"Q{q}: missing ({p.name})")
    if not frames:
        raise SystemExit("No quarterly files found – run scripts/download_ookla.py first")

    out = combine_periods(frames)
    path = inter / f"ookla_{a.type}_{a.year}_r{res}.parquet"
    out.to_parquet(path, index=False)
    min_tests = cfg["labels"]["min_tests"]
    print(f"Combined: {len(out):,} hexes, {int(out.tests.sum()):,} tests, "
          f"{int((out.tests >= min_tests).sum()):,} hexes with >= {min_tests} tests -> {path}")


if __name__ == "__main__":
    main()
