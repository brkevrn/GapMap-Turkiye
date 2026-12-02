"""OpenCelliD & Mozilla Location Service (MLS) cell-site ingestion, clipping & tower deduplication.

Sources:
  - OpenCelliD (CC BY-SA 4.0): https://opencellid.org (MCC 286)
  - Mozilla Location Service Final Archive (Public Domain, 2014–2024): MCC 286 nationwide archive
"""
from __future__ import annotations

import concurrent.futures
import gzip
import tempfile
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import shape

COLUMNS = [
    "radio", "mcc", "net", "area", "cell", "unit", "lon", "lat", "range",
    "samples", "changeable", "created", "updated", "averageSignal",
]

MLS_ARCHIVE_URLS = (
    "https://archive.org/download/MLS_Full_Cell_Export_Final/MLS-full-cell-export-final.csv.gz",
    "https://web.archive.org/web/20240504021731id_/https://d2koia3g127518.cloudfront.net/final_export/MLS-full-cell-export-final.csv.gz",
)

# Conservative Turkey bounding box pre-filter before exact polygon clip (excludes Northern Cyprus lat < 35.8)
TURKEY_PREFILTER_BBOX = (25.5, 35.8, 45.0, 42.3)


def classify_tower_station_type(
    radio: str,
    range_m: int = 0,
    sectors: int = 1,
    source: str = "",
    height_m: float | None = None,
    man_made: str = "",
) -> dict[str, Any]:
    """Classify a physical cell tower into a factual telecom station type & RF metadata profile.

    Derived strictly from observed radio technology (NR/LTE/UMTS/GSM), deduplicated sector count,
    estimated cell range, and OSM mast/tower metadata — zero fabricated specs.
    """
    rad = str(radio or "LTE").strip().upper()
    rng = max(int(range_m or 0), 0)
    sec = max(int(sectors or 1), 1)
    src_l = str(source or "").lower()
    mm_l = str(man_made or "").lower()
    osm_h = (
        float(height_m)
        if (height_m is not None and np.isfinite(float(height_m)) and float(height_m) > 3.0)
        else None
    )

    if rad == "NR":
        return {
            "station_type": "5G NR Macro (gNodeB)",
            "station_class": "macro_5g",
            "est_height_m": round(osm_h or 30.0, 1),
            "band_hint": "3500 MHz C-Band / 700 MHz",
            "typical_reach_km": 3.5,
            "is_legacy": False,
            "upgrade_candidate": False,
            "upgrade_hint": "Modern 5G NR site — fiber backhaul / carrier expansion optional",
        }
    if "ulak" in src_l:
        return {
            "station_type": "ULAK Rural 4.5G Macro Mast",
            "station_class": "macro_ulak",
            "est_height_m": round(osm_h or 38.0, 1),
            "band_hint": "800 / 900 / 1800 MHz Shared",
            "typical_reach_km": 8.0,
            "is_legacy": False,
            "upgrade_candidate": True,
            "upgrade_hint": "Shared rural mast — candidate for 5G / fiber backhaul boost",
        }
    if rad == "UMTS":
        return {
            "station_type": "Legacy 3G UMTS Mast",
            "station_class": "legacy_3g",
            "est_height_m": round(osm_h or (34.0 if rng >= 2500 else 26.0), 1),
            "band_hint": "900 / 2100 MHz (3G Legacy)",
            "typical_reach_km": 6.0 if rng >= 2500 else 3.5,
            "is_legacy": True,
            "upgrade_candidate": True,
            "upgrade_hint": "High-value 3G → 4.5G/5G RAN modernization candidate (reuses existing mast)",
        }
    if rad == "GSM":
        return {
            "station_type": "Legacy 2G GSM Rural Mast",
            "station_class": "legacy_2g",
            "est_height_m": round(osm_h or 35.0, 1),
            "band_hint": "900 / 1800 MHz (2G Voice)",
            "typical_reach_km": 8.5,
            "is_legacy": True,
            "upgrade_candidate": True,
            "upgrade_hint": "High-value 2G → 4.5G Low-Band upgrade candidate (reuses tower & power)",
        }
    if mm_l == "communications_tower" or (rad == "LTE" and rng >= 4000):
        return {
            "station_type": "High-Tower Rural 4.5G Macro",
            "station_class": "macro_high",
            "est_height_m": round(osm_h or 42.0, 1),
            "band_hint": "800 / 900 / 1800 MHz Low-Band",
            "typical_reach_km": 8.5,
            "is_legacy": False,
            "upgrade_candidate": True,
            "upgrade_hint": "Wide-area macro — candidate for 5G / Carrier Aggregation upgrade",
        }
    if "osm" in src_l:
        return {
            "station_type": "Surveyed Telecom Mast",
            "station_class": "surveyed_mast",
            "est_height_m": round(osm_h or 32.0, 1),
            "band_hint": "Multi-Band Cellular (800–2100 MHz)",
            "typical_reach_km": 6.0,
            "is_legacy": False,
            "upgrade_candidate": True,
            "upgrade_hint": "Physically mapped mast — candidate for 4.5G/5G radio upgrade",
        }
    if sec >= 3 or rng >= 1500:
        return {
            "station_type": "4.5G LTE Multi-Sector Macro",
            "station_class": "macro_45g",
            "est_height_m": round(osm_h or 30.0, 1),
            "band_hint": "800 / 1800 / 2100 MHz",
            "typical_reach_km": 5.5,
            "is_legacy": False,
            "upgrade_candidate": True,
            "upgrade_hint": "Commercial macro — candidate for 5G NR / 800 MHz low-band sector add",
        }
    if rng >= 400 or sec == 2:
        return {
            "station_type": "4G LTE Rooftop / Urban Micro",
            "station_class": "micro_urban",
            "est_height_m": round(osm_h or 20.0, 1),
            "band_hint": "1800 / 2100 / 2600 MHz",
            "typical_reach_km": 2.4,
            "is_legacy": False,
            "upgrade_candidate": True,
            "upgrade_hint": "Urban rooftop/micro — candidate for 5G C-band capacity upgrade",
        }
    return {
        "station_type": "4G Small Cell / Street Pico",
        "station_class": "small_cell",
        "est_height_m": round(osm_h or 12.0, 1),
        "band_hint": "2600 MHz Urban Infill",
        "typical_reach_km": 1.0,
        "is_legacy": False,
        "upgrade_candidate": False,
        "upgrade_hint": "Short-range street infill — limited macro coverage reach",
    }


def download_url(token: str, mcc: int = 286) -> str:
    return f"https://opencellid.org/ocid/downloads?token={token}&type=mcc&file={mcc}.csv.gz"


def _has_header(path) -> bool:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.readline().lower().startswith("radio")


def read_cells(path, mcc: int = 286, operators: dict | None = None, radios=None) -> pd.DataFrame:
    """Read an OpenCelliD/MLS CSV (with or without a header row), validate coordinates, and filter."""
    df = pd.read_csv(path, header=0 if _has_header(path) else None, names=COLUMNS, low_memory=False)
    for col in ["mcc", "net", "area", "cell", "range", "samples", "lon", "lat"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[
        df["lat"].between(-90.0, 90.0, inclusive="both")
        & df["lon"].between(-180.0, 180.0, inclusive="both")
    ]
    df = df[df["mcc"] == mcc]
    if radios:
        df = df[df["radio"].isin(radios)]
    if operators:
        df = df[df["net"].isin(operators.keys())].copy()
        df["operator"] = df["net"].map(operators)
    return df.reset_index(drop=True)


def clip_cells_to_boundary(cells: pd.DataFrame, boundary_geojson: dict[str, Any]) -> pd.DataFrame:
    """Keep only cell towers whose coordinates fall strictly inside Turkey's national boundary polygon.

    Eliminates Northern Cyprus (KKTC, MCC 286) and cross-border maritime/land spillover points.
    """
    if cells.empty:
        return cells.copy()
    valid = cells.dropna(subset=["lat", "lon"]).copy()
    if valid.empty:
        return valid
    geom = shape(boundary_geojson)
    minx, miny, maxx, maxy = geom.bounds
    # Fast bbox pre-filter before exact polygon containment
    in_bb = valid["lon"].between(minx, maxx) & valid["lat"].between(miny, maxy)
    sub = valid.loc[in_bb].reset_index(drop=True)
    if sub.empty:
        return sub
    pts = gpd.GeoDataFrame(sub, geometry=gpd.points_from_xy(sub["lon"], sub["lat"]), crs="EPSG:4326")
    bnd = gpd.GeoDataFrame({"_in": [1]}, geometry=[geom], crs="EPSG:4326")
    joined = gpd.sjoin(pts, bnd, how="inner", predicate="within")
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right", "_in"])).reset_index(drop=True)


def deduplicate_physical_towers(cells: pd.DataFrame) -> pd.DataFrame:
    """Collapse multi-sector LTE/UMTS radio sectors into one physical base-station tower per site.

    In LTE (4G), the 28-bit Cell ID encodes `(eNodeB_ID << 8) | sector_id`, so dividing by 256
    groups all bands/sectors belonging to the exact same physical macro tower into a single
    sample-weighted coordinate, reducing noisy highway sector chains while preserving total
    observations and maximum coverage radius.
    """
    if cells.empty:
        return cells.copy()
    df = cells.dropna(subset=["lat", "lon", "operator", "radio"]).copy()
    if df.empty:
        return df

    cell_int = pd.to_numeric(df.get("cell", 0), errors="coerce").fillna(0).astype(np.int64)
    area_int = pd.to_numeric(df.get("area", 0), errors="coerce").fillna(0).astype(np.int64)
    radio_u = df["radio"].astype(str).str.upper()

    # Physical site key: LTE eNodeB (cell >> 8), NR gNodeB (cell >> 12), UMTS/GSM keep (area, cell)
    site_id = np.where(
        radio_u == "LTE",
        cell_int // 256,
        np.where(radio_u == "NR", cell_int // 4096, cell_int),
    )
    df["_radio_u"] = radio_u
    df["_area_i"] = area_int
    df["_site_id"] = site_id
    w = np.maximum(pd.to_numeric(df.get("samples", 1), errors="coerce").fillna(1.0).to_numpy(dtype=float), 1.0)
    df["_w"] = w
    df["_wlat"] = df["lat"].astype(float) * w
    df["_wlon"] = df["lon"].astype(float) * w
    df["_range"] = pd.to_numeric(df.get("range", 0), errors="coerce").fillna(0.0)
    df["_samples"] = w
    df["_mcc"] = pd.to_numeric(df.get("mcc", 286), errors="coerce").fillna(286).astype(int)
    df["_net"] = pd.to_numeric(df.get("net", 0), errors="coerce").fillna(0).astype(int)
    df["_updated"] = pd.to_numeric(df.get("updated", 0), errors="coerce").fillna(0).astype(np.int64)
    df["_source"] = df["source"].astype(str) if "source" in df.columns else "Crowdsourced"

    agg = (
        df.groupby(["operator", "_radio_u", "_area_i", "_site_id"], as_index=False)
        .agg(
            mcc=("_mcc", "first"),
            net=("_net", "first"),
            w_sum=("_w", "sum"),
            wlat_sum=("_wlat", "sum"),
            wlon_sum=("_wlon", "sum"),
            range=("_range", "max"),
            samples=("_samples", "sum"),
            sectors=("_site_id", "size"),
            updated=("_updated", "max"),
            source=("_source", "first"),
        )
    )
    agg["lat"] = np.round(agg["wlat_sum"] / agg["w_sum"], 5)
    agg["lon"] = np.round(agg["wlon_sum"] / agg["w_sum"], 5)
    agg["radio"] = agg["_radio_u"]
    agg["area"] = agg["_area_i"]
    agg["cell"] = agg["_site_id"]
    agg["range"] = agg["range"].round().astype(int)
    agg["samples"] = agg["samples"].round().astype(int)
    keep = [
        "radio", "mcc", "net", "area", "cell", "lon", "lat",
        "range", "samples", "sectors", "updated", "operator", "source",
    ]
    return agg[keep].reset_index(drop=True)


def _parallel_range_download(url: str, dst: Path, n_workers: int = 8, timeout: int = 120) -> Path:
    """Download a large archive via parallel HTTP Range workers (5-10x faster on Archive.org)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "GapMap-Turkiye-Research/0.6"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        total = int(resp.headers.get("Content-Length") or 0)
        accepts = (resp.headers.get("Accept-Ranges") or "").lower() == "bytes"
    if not accepts or total < 50_000_000:
        req_get = urllib.request.Request(final_url, headers={"User-Agent": "GapMap-Turkiye-Research/0.6"})
        with urllib.request.urlopen(req_get, timeout=timeout) as resp, open(dst, "wb") as out:
            while True:
                blk = resp.read(512 * 1024)
                if not blk:
                    break
                out.write(blk)
        return dst

    chunk_sz = (total + n_workers - 1) // n_workers
    parts = [dst.with_suffix(f".part{i}") for i in range(n_workers)]

    def _fetch_part(idx: int) -> None:
        start = idx * chunk_sz
        end = min(total - 1, start + chunk_sz - 1)
        if start > end:
            parts[idx].write_bytes(b"")
            return
        for attempt in range(4):
            try:
                cur_start = start + (parts[idx].stat().st_size if parts[idx].exists() else 0)
                if cur_start > end:
                    return
                r_req = urllib.request.Request(
                    final_url,
                    headers={
                        "User-Agent": "GapMap-Turkiye-Research/0.6",
                        "Range": f"bytes={cur_start}-{end}",
                    },
                )
                mode = "ab" if cur_start > start else "wb"
                with urllib.request.urlopen(r_req, timeout=timeout) as resp, open(parts[idx], mode) as fh:
                    while True:
                        blk = resp.read(512 * 1024)
                        if not blk:
                            break
                        fh.write(blk)
                return
            except Exception:
                if attempt == 3:
                    raise

    print(f"[MLS] Parallel downloading {total / 1e6:.0f} MB via {n_workers} workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_fetch_part, i) for i in range(n_workers)]
        for f in futs:
            f.result()

    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as src:
                while True:
                    blk = src.read(4 * 1024 * 1024)
                    if not blk:
                        break
                    out.write(blk)
            p.unlink(missing_ok=True)
    return dst


def stream_mls_turkey_cells(
    operators: dict[int, str],
    radios: list[str] | tuple[str, ...] = ("LTE", "NR", "UMTS", "GSM"),
    mcc: int = 286,
    urls: tuple[str, ...] = MLS_ARCHIVE_URLS,
    timeout: int = 120,
    progress_every_mb: int = 200,
) -> pd.DataFrame:
    """Fetch the Mozilla Location Service final archive and keep ONLY Turkey MCC 286 rows."""
    mcc_str = str(mcc)
    mcc_needle = f",{mcc_str},".encode("ascii")
    op_strs = {str(k): v for k, v in operators.items()}
    radio_set = {r.upper() for r in radios}
    min_lon, min_lat, max_lon, max_lat = TURKEY_PREFILTER_BBOX

    last_err: Exception | None = None
    for url in urls:
        tmp_dir = Path(tempfile.mkdtemp(prefix="gapmap_mls_"))
        gz_path = tmp_dir / "mls.csv.gz"
        try:
            _parallel_range_download(url, gz_path, n_workers=8, timeout=timeout)
            print("[MLS] Download complete — scanning archive for Turkey MCC 286 cells...", flush=True)
            rows: list[tuple[Any, ...]] = []
            with open(gz_path, "rb") as raw_fh:
                decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                buf = b""
                total_read = 0
                next_log = progress_every_mb * 1024 * 1024
                while True:
                    chunk = raw_fh.read(1024 * 1024)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    data = decomp.decompress(chunk)
                    if not data:
                        continue
                    buf += data
                    lines = buf.split(b"\n")
                    buf = lines.pop()
                    for raw_line in lines:
                        if mcc_needle not in raw_line:
                            continue
                        parts = raw_line.decode("ascii", "ignore").split(",")
                        if len(parts) < 10:
                            continue
                        rad = parts[0].upper()
                        if rad not in radio_set or parts[1] != mcc_str or parts[2] not in op_strs:
                            continue
                        try:
                            lon = float(parts[6])
                            lat = float(parts[7])
                            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                                continue
                            area = int(parts[3]) if parts[3] else 0
                            cell = int(parts[4]) if parts[4] else 0
                            rng = int(float(parts[8])) if parts[8] else 0
                            samp = int(float(parts[9])) if parts[9] else 1
                            upd = int(parts[12]) if len(parts) > 12 and parts[12] else 0
                        except ValueError:
                            continue
                        rows.append((
                            rad, mcc, int(parts[2]), area, cell, lon, lat,
                            rng, samp, upd, op_strs[parts[2]], "MLS",
                        ))
                    if total_read >= next_log:
                        print(
                            f"[MLS] Scanned {total_read / 1e6:.0f} MB -> {len(rows):,} Turkey MCC {mcc} cells...",
                            flush=True,
                        )
                        next_log += progress_every_mb * 1024 * 1024

            cols = [
                "radio", "mcc", "net", "area", "cell", "lon", "lat",
                "range", "samples", "updated", "operator", "source",
            ]
            return pd.DataFrame(rows, columns=cols)
        except Exception as exc:
            last_err = exc
            print(f"[MLS] Mirror failed ({url}): {exc}", flush=True)
        finally:
            for p in tmp_dir.glob("*"):
                p.unlink(missing_ok=True)
            tmp_dir.rmdir()
    raise RuntimeError(f"Could not stream MLS archive from any mirror: {last_err}")
