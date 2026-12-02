"""Ookla Speedtest open data: download URL, Turkey filter, aggregation to H3.

Ookla publishes zoom-16 web-Mercator tiles (~610 m) per quarter with the fields
quadkey, tile (WKT), avg_d_kbps, avg_u_kbps, avg_lat_ms, tests, devices (+ tile_x, tile_y
since Q2 2023). Note: speeds are *averages* of all tests in the tile, not medians.
Licence: CC BY-NC-SA 4.0 – attribution required, non-commercial use only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely import wkt

from .grid import latlng_to_cells

BASE = "https://ookla-open-data.s3.amazonaws.com/parquet/performance"
QUARTER_MONTH = {1: "01", 2: "04", 3: "07", 4: "10"}

AGG_COLUMNS = [
    "h3", "download_kbps", "upload_kbps", "latency_ms", "log_download",
    "tests", "devices", "n_tiles",
]
COMBINE_COLUMNS = [*AGG_COLUMNS, "n_periods"]


def ookla_url(kind: str, year: int, quarter: int) -> str:
    """HTTPS URL of a quarterly Ookla parquet file (kind = 'fixed' or 'mobile')."""
    if kind not in {"fixed", "mobile"}:
        raise ValueError("kind must be 'fixed' or 'mobile'")
    if quarter not in QUARTER_MONTH:
        raise ValueError("quarter must be 1, 2, 3, or 4")
    m = QUARTER_MONTH[quarter]
    return (
        f"{BASE}/type={kind}/year={year}/quarter={quarter}/"
        f"{year}-{m}-01_performance_{kind}_tiles.parquet"
    )


def add_centroids(df: pd.DataFrame) -> pd.DataFrame:
    """Add lon/lat tile centroids (uses tile_x/tile_y when present, else the WKT polygon)."""
    out = df.copy()
    if out.empty:
        out["lon"] = pd.Series(dtype="float64")
        out["lat"] = pd.Series(dtype="float64")
        return out
    if {"tile_x", "tile_y"}.issubset(out.columns) and out["tile_x"].notna().all() and out["tile_y"].notna().all():
        out["lon"], out["lat"] = out["tile_x"].astype(float), out["tile_y"].astype(float)
    else:
        cents = [wkt.loads(t).centroid for t in out["tile"]]
        out["lon"] = [c.x for c in cents]
        out["lat"] = [c.y for c in cents]
    return out


def filter_bbox(df: pd.DataFrame, bbox) -> pd.DataFrame:
    min_lon, min_lat, max_lon, max_lat = bbox
    m = df["lon"].between(min_lon, max_lon) & df["lat"].between(min_lat, max_lat)
    return df.loc[m].copy()


def aggregate_to_h3(df: pd.DataFrame, resolution: int, valid_cells=None) -> pd.DataFrame:
    """Test-weighted mean speed/latency per H3 cell plus total tests/devices.

    `valid_cells` (set of H3 ids) drops tiles outside the country grid.
    Rows with non-positive test counts are dropped to avoid division by zero.
    """
    if df.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    d = df.copy()
    d = d[d["tests"] > 0]
    if d.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    d["h3"] = latlng_to_cells(d["lat"].to_numpy(), d["lon"].to_numpy(), resolution)
    if valid_cells is not None:
        d = d[d["h3"].isin(valid_cells)]
    if d.empty:
        return pd.DataFrame(columns=AGG_COLUMNS)
    w = d["tests"].astype(float)
    agg = pd.DataFrame({
        "h3": d["h3"],
        "w": w,
        "wd": d["avg_d_kbps"] * w,
        "wu": d["avg_u_kbps"] * w,
        "wl": d["avg_lat_ms"] * w,
        "tests": d["tests"].astype(int),
        "devices": d["devices"].astype(int),
        "n_tiles": 1,
    }).groupby("h3", as_index=False).sum()
    agg["download_kbps"] = agg["wd"] / agg["w"]
    agg["upload_kbps"] = agg["wu"] / agg["w"]
    agg["latency_ms"] = agg["wl"] / agg["w"]
    agg["log_download"] = np.log1p(agg["download_kbps"])
    return agg[AGG_COLUMNS]


def combine_periods(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge several per-hex tables (e.g. four quarters) into one.

    Speeds and latency are re-weighted by the number of tests, so the result equals the
    test-weighted mean over all periods. `n_periods` counts in how many periods a hex had tests.
    """
    non_empty = [f for f in frames if f is not None and not f.empty]
    if not non_empty:
        return pd.DataFrame(columns=COMBINE_COLUMNS)
    d = pd.concat(non_empty, ignore_index=True)
    d = d[d["tests"] > 0]
    if d.empty:
        return pd.DataFrame(columns=COMBINE_COLUMNS)
    w = d["tests"].astype(float)
    agg = pd.DataFrame({
        "h3": d["h3"],
        "w": w,
        "wd": d["download_kbps"] * w,
        "wu": d["upload_kbps"] * w,
        "wl": d["latency_ms"] * w,
        "tests": d["tests"].astype(int),
        "devices": d["devices"].astype(int),
        "n_tiles": d["n_tiles"].astype(int),
        "n_periods": 1,
    }).groupby("h3", as_index=False).sum()
    agg["download_kbps"] = agg["wd"] / agg["w"]
    agg["upload_kbps"] = agg["wu"] / agg["w"]
    agg["latency_ms"] = agg["wl"] / agg["w"]
    agg["log_download"] = np.log1p(agg["download_kbps"])
    return agg[COMBINE_COLUMNS]


def combine_periods_recency(
    weighted_frames: list[tuple[pd.DataFrame, float]],
    *,
    recent_override_df: pd.DataFrame | None = None,
    recent_min_tests: int = 5,
    align_drift_to_recent: bool = False,
    drift_min_overlap_tests: int = 5,
    drift_align_max_weight: float = 0.65,
) -> pd.DataFrame:
    """Recency-weighted multi-quarter Ookla pooling with freshness & temporal-drift guards.

    - Pools all quarters weighted by `tests * recency_weight` to stabilize low-test rural blocks
      and recover previously unmeasured blocks.
    - When `align_drift_to_recent=True` and `recent_override_df` is supplied, older periods
      (`recency_weight <= drift_align_max_weight`) are multiplicatively calibrated to the recent
      speed scale using the empirical median ratio across overlapping `>= drift_min_overlap_tests`
      blocks (eliminating nationwide YoY fiber-rollout speed drift).
    - Any block with `recent_tests >= recent_min_tests` keeps its exact recent speeds/latency so
      prior-year measurements never distort well-measured current-year blocks.
    """
    out_cols = [*COMBINE_COLUMNS, "upload_ratio", "tests_recent"]
    valid_pairs = [
        (f, float(rw)) for f, rw in weighted_frames if f is not None and not f.empty and float(rw) > 0.0
    ]
    if not valid_pairs:
        return pd.DataFrame(columns=out_cols)

    ref_clean: pd.DataFrame | None = None
    if align_drift_to_recent and recent_override_df is not None and not recent_override_df.empty:
        ref_clean = (
            recent_override_df.loc[
                recent_override_df["tests"] >= int(drift_min_overlap_tests),
                ["h3", "download_kbps", "upload_kbps"],
            ]
            .assign(h3=lambda d: d["h3"].astype(str))
            .rename(columns={"download_kbps": "_ref_dl", "upload_kbps": "_ref_ul"})
        )

    parts: list[pd.DataFrame] = []
    for f, rw in valid_pairs:
        sub = f[f["tests"] > 0].copy()
        if sub.empty:
            continue
        sub["h3"] = sub["h3"].astype(str)
        dl_vals = sub["download_kbps"].astype(float)
        ul_vals = sub["upload_kbps"].astype(float)
        if ref_clean is not None and not ref_clean.empty and rw <= float(drift_align_max_weight):
            ov = sub.loc[
                sub["tests"] >= int(drift_min_overlap_tests), ["h3", "download_kbps", "upload_kbps"]
            ].merge(ref_clean, on="h3", how="inner")
            ov_dl = ov[(ov["download_kbps"] > 0) & (ov["_ref_dl"] > 0)]
            if len(ov_dl) >= 20:
                scale_dl = float(np.clip(np.median(ov_dl["_ref_dl"] / ov_dl["download_kbps"]), 0.5, 3.0))
                dl_vals = dl_vals * scale_dl
                ov_ul = ov[(ov["upload_kbps"] > 0) & (ov["_ref_ul"] > 0)]
                scale_ul = (
                    float(np.clip(np.median(ov_ul["_ref_ul"] / ov_ul["upload_kbps"]), 0.5, 3.0))
                    if len(ov_ul) >= 20
                    else scale_dl
                )
                ul_vals = ul_vals * scale_ul
        w_eff = sub["tests"].astype(float) * rw
        parts.append(pd.DataFrame({
            "h3": sub["h3"],
            "w_eff": w_eff,
            "wd": dl_vals * w_eff,
            "wu": ul_vals * w_eff,
            "wl": sub["latency_ms"].astype(float) * w_eff,
            "tests": sub["tests"].astype(int),
            "devices": sub["devices"].astype(int),
            "n_tiles": sub["n_tiles"].astype(int),
            "n_periods": 1,
        }))
    if not parts:
        return pd.DataFrame(columns=out_cols)

    agg = pd.concat(parts, ignore_index=True).groupby("h3", as_index=False).sum()
    agg["download_kbps"] = agg["wd"] / agg["w_eff"]
    agg["upload_kbps"] = agg["wu"] / agg["w_eff"]
    agg["latency_ms"] = agg["wl"] / agg["w_eff"]
    agg["tests_recent"] = 0

    if recent_override_df is not None and not recent_override_df.empty:
        rec = recent_override_df[["h3", "download_kbps", "upload_kbps", "latency_ms", "tests"]].copy()
        rec["h3"] = rec["h3"].astype(str)
        rec = rec.rename(columns={
            "download_kbps": "_rec_dl",
            "upload_kbps": "_rec_ul",
            "latency_ms": "_rec_lat",
            "tests": "_rec_tests",
        })
        agg = agg.merge(rec, on="h3", how="left")
        rec_t = agg["_rec_tests"].fillna(0).astype(int)
        agg["tests_recent"] = rec_t
        use_rec = (rec_t >= int(recent_min_tests)) & agg["_rec_dl"].notna()
        agg.loc[use_rec, "download_kbps"] = agg.loc[use_rec, "_rec_dl"]
        agg.loc[use_rec, "upload_kbps"] = agg.loc[use_rec, "_rec_ul"]
        agg.loc[use_rec, "latency_ms"] = agg.loc[use_rec, "_rec_lat"]

    agg["log_download"] = np.log1p(np.clip(agg["download_kbps"], 0.0, None))
    agg["upload_ratio"] = np.clip(
        agg["upload_kbps"] / np.maximum(agg["download_kbps"], 1.0), 0.01, 2.0
    ).round(4)
    return agg[out_cols]
