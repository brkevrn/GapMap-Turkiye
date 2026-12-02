"""Build Turkey's unified broadband backbone & telecom communication infrastructure layer.

Outputs:
  - `data/interim/telecom_infra_points.parquet`
    (IXPs, Submarine Cable Landings, Data Centers, Telecom Exchanges / Santral,
     Fiber Distribution Nodes / Cabinets, and Major Communications Relay Towers)

Usage:
    python scripts/build_telecom_infra.py
"""
from __future__ import annotations

import time

from gapmap.config import load_config
from gapmap.grid import load_boundary_geojson
from gapmap.telecom_infra import build_unified_telecom_infra


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    pbf_path = cfg["paths"]["raw"] / "osm" / "turkey-latest.osm.pbf"
    boundary = load_boundary_geojson(cfg["paths"]["boundary"])
    provs_path = cfg["paths"]["provinces"]
    out_path = cfg["paths"]["interim"] / "telecom_infra_points.parquet"

    print(f"[TelecomInfra] Extracting backbone & OSM telecom infrastructure from {pbf_path.name}...", flush=True)
    df = build_unified_telecom_infra(
        pbf_path=pbf_path,
        boundary_geojson=boundary,
        provinces_path=provs_path,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(
        f"[TelecomInfra] Saved {len(df):,} verified + OSM broadband infrastructure sites -> {out_path.name} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if not df.empty:
        print(df["category"].value_counts().to_string(), flush=True)


if __name__ == "__main__":
    main()
