"""Build Checkpoint A pure H3 Res-9 features: 8-quarter Ookla panel, mobile upload, OSM corridors, IXP & 2km context.

Usage:  python scripts/build_checkpoint_a_features.py
"""
from __future__ import annotations

import time
from collections import defaultdict

import h3
import numpy as np
import pandas as pd

from gapmap.config import load_config
from gapmap.features import compute_dist_ixp_km, compute_mesoscale_context_2km
from gapmap.ookla import aggregate_to_h3, combine_periods, combine_periods_recency
from gapmap.osm import extract_osm_corridors

# Exponential recency decay weights across 8 quarters (2024 Q1 -> 2025 Q4)
QUARTER_WEIGHTS: list[tuple[int, int, float]] = [
    (2025, 4, 1.00),
    (2025, 3, 0.90),
    (2025, 2, 0.80),
    (2025, 1, 0.72),
    (2024, 4, 0.45),
    (2024, 3, 0.38),
    (2024, 2, 0.32),
    (2024, 1, 0.27),
]


def _smooth_mobile_upload_r9(grid_h3: pd.Series, mobile_r9: pd.DataFrame, k_ring: int = 3) -> pd.DataFrame:
    """Smooth mobile upload speed & upload/download ratio across k=3 Res-9 neighbors (matching mobile_download)."""
    direct = mobile_r9.set_index("h3")
    w_ul: dict[str, float] = defaultdict(float)
    w_dl: dict[str, float] = defaultdict(float)
    w_tot: dict[str, float] = defaultdict(float)

    for row in mobile_r9.itertuples(index=False):
        t = float(row.tests)
        dl = float(row.download_kbps) if np.isfinite(row.download_kbps) else 0.0
        ul = float(row.upload_kbps) if np.isfinite(row.upload_kbps) else 0.0
        if t <= 0.0 or dl <= 0.0 or ul <= 0.0:
            continue
        for nb in h3.grid_disk(str(row.h3), k_ring):
            w_ul[nb] += ul * t
            w_dl[nb] += dl * t
            w_tot[nb] += t

    direct_idx = set(direct.index)
    out_ul = np.full(len(grid_h3), np.nan, dtype=float)
    out_ratio = np.full(len(grid_h3), np.nan, dtype=float)
    for i, c in enumerate(grid_h3.astype(str)):
        if c in direct_idx:
            r = direct.loc[c]
            dl_v = float(r["download_kbps"])
            ul_v = float(r["upload_kbps"])
            if dl_v > 0 and ul_v > 0:
                out_ul[i] = round(ul_v, 1)
                out_ratio[i] = round(float(np.clip(ul_v / dl_v, 0.01, 2.0)), 4)
        elif c in w_tot and w_tot[c] > 0.0:
            ul_v = w_ul[c] / w_tot[c]
            dl_v = w_dl[c] / w_tot[c]
            if dl_v > 0 and ul_v > 0:
                out_ul[i] = round(ul_v, 1)
                out_ratio[i] = round(float(np.clip(ul_v / dl_v, 0.01, 2.0)), 4)

    return pd.DataFrame({
        "h3": grid_h3.astype(str).to_numpy(),
        "mobile_upload_kbps": out_ul,
        "mobile_upload_ratio": out_ratio,
    })


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    raw_dir = cfg["paths"]["raw"]
    inter_dir = cfg["paths"]["interim"]
    proc_dir = cfg["paths"]["processed"]

    grid = pd.read_parquet(inter_dir / "grid_r9.parquet", columns=["h3", "lat", "lon"])
    valid_cells = set(grid["h3"].astype(str))
    print(f"[Chk-A] Pure Res-9 grid: {len(grid):,} cells", flush=True)

    # 1) Priority 1: Recency-weighted 8-quarter Ookla Fixed & Mobile panels (2024 Q1 - 2025 Q4)
    for kind in ("fixed", "mobile"):
        weighted_frames: list[tuple[pd.DataFrame, float]] = []
        frames_2025: list[pd.DataFrame] = []
        for yr, q, rw in QUARTER_WEIGHTS:
            raw_p = raw_dir / f"ookla_{kind}_{yr}q{q}_tur_bbox.parquet"
            if not raw_p.exists():
                print(f"  [Warn] Missing {raw_p.name}", flush=True)
                continue
            df_q = pd.read_parquet(raw_p)
            agg_q = aggregate_to_h3(df_q, resolution=9, valid_cells=valid_cells)
            weighted_frames.append((agg_q, rw))
            if yr == 2025:
                frames_2025.append(agg_q)
        recent_2025 = combine_periods(frames_2025)
        panel_8q = combine_periods_recency(
            weighted_frames,
            recent_override_df=recent_2025,
            recent_min_tests=5,
            align_drift_to_recent=(kind == "fixed"),
        )
        out_p = inter_dir / f"ookla_{kind}_2024_2025_r9.parquet"
        panel_8q.to_parquet(out_p, index=False)
        n_low = int(((panel_8q["tests"] >= 1) & (panel_8q["tests"] < 5)).sum())
        print(
            f"[P1-Ookla] Saved {out_p.name}: {len(panel_8q):,} total Res-9 hexes "
            f"(>=5 tests: {(panel_8q['tests'] >= 5).sum():,}; 1-4 tests: {n_low:,}; "
            f"2025-only >=5: {(recent_2025['tests'] >= 5).sum():,})",
            flush=True,
        )

    # 2) Priority 3a: OSM Power, Railway, Motorway & Telecom Corridors from cached Turkey PBF
    corr_out = inter_dir / "osm_corridors_r9.parquet"
    if corr_out.exists() and corr_out.stat().st_size > 1_000_000:
        corr_df = pd.read_parquet(corr_out)
        print(f"[P3-OSM] Reusing cached {corr_out.name} ({len(corr_df):,} rows)", flush=True)
    else:
        pbf_path = raw_dir / "osm" / "turkey-latest.osm.pbf"
        print(f"[P3-OSM] Extracting power/railway/motorway/telecom corridors from {pbf_path.name}...", flush=True)
        corr_df = extract_osm_corridors(pbf_path, grid)
        corr_df["dist_ixp_km"] = compute_dist_ixp_km(grid)
        corr_df.to_parquet(corr_out, index=False)
        print(
            f"[P3-OSM] Saved {corr_out.name}: median power={corr_df['dist_power_line_km'].median():.2f} km, "
            f"rail={corr_df['dist_railway_km'].median():.1f} km, mway={corr_df['dist_motorway_km'].median():.1f} km, "
            f"telecom={corr_df['dist_telecom_node_km'].median():.2f} km, ixp={corr_df['dist_ixp_km'].median():.1f} km",
            flush=True,
        )

    # 3) Merge into features_r9.parquet + Priority 3b 2km non-population mesoscale context
    feat_path = proc_dir / "features_r9.parquet"
    feat_df = pd.read_parquet(feat_path)

    # 3a) 8-quarter fixed columns (preserving exact 2025 fixed_download_kbps & fixed_tests!)
    fix_8q = pd.read_parquet(inter_dir / "ookla_fixed_2024_2025_r9.parquet").rename(columns={
        "download_kbps": "fixed_download_kbps_8q",
        "upload_kbps": "fixed_upload_kbps_8q",
        "upload_ratio": "fixed_upload_ratio_8q",
        "latency_ms": "fixed_latency_ms_8q",
        "tests": "fixed_tests_8q",
        "n_periods": "fixed_n_periods_8q",
    })[
        [
            "h3", "fixed_download_kbps_8q", "fixed_upload_kbps_8q", "fixed_upload_ratio_8q",
            "fixed_latency_ms_8q", "fixed_tests_8q", "fixed_n_periods_8q",
        ]
    ]

    # 3b) 8-quarter smoothed mobile upload features (cross-network, 100% leak-free)
    mob_8q = pd.read_parquet(inter_dir / "ookla_mobile_2024_2025_r9.parquet")
    mob_ul = _smooth_mobile_upload_r9(feat_df["h3"], mob_8q, k_ring=3)

    # 3c) 2 km non-population mesoscale context rings (purely physical/institutional)
    ctx_2km = compute_mesoscale_context_2km(feat_df)
    ctx_out = inter_dir / "context_2km_r9.parquet"
    ctx_2km.to_parquet(ctx_out, index=False)
    print(f"[P3-Ctx] Saved {ctx_out.name} ({len(ctx_2km):,} rows)", flush=True)

    new_cols = (
        list(fix_8q.columns[1:])
        + list(mob_ul.columns[1:])
        + list(corr_df.columns[1:])
        + list(ctx_2km.columns[1:])
    )
    drop_existing = [c for c in new_cols if c in feat_df.columns]
    if drop_existing:
        feat_df = feat_df.drop(columns=drop_existing)

    feat_df = (
        feat_df.merge(fix_8q, on="h3", how="left")
        .merge(mob_ul, on="h3", how="left")
        .merge(corr_df, on="h3", how="left")
        .merge(ctx_2km, on="h3", how="left")
    )
    feat_df["fixed_tests_8q"] = feat_df["fixed_tests_8q"].fillna(0).astype(int)
    feat_df["fixed_n_periods_8q"] = feat_df["fixed_n_periods_8q"].fillna(0).astype(int)

    feat_df.to_parquet(feat_path, index=False)
    print(
        f"[Done] Enriched {feat_path.name} -> shape={feat_df.shape} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
