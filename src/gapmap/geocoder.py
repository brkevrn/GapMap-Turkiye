"""Hybrid zero-API-key Turkish Address & Place Geocoder with H3 Res-9 Hexagon Snapping.

Combines:
  1. Direct H3 Res-9 cell ID & decimal coordinate (`lat, lon`) parsing
  2. Instant offline Turkish index over 81 provinces, ~45k+ settlements (`predictions.parquet`),
     named public/commercial POIs (`osm_facilities_points.parquet`), and broadband backbone hubs
     (`telecom_infra_points.parquet`) with full Turkish accent folding (`ç/ğ/ı/İ/ö/ş/ü`)
  3. Live street-level Turkish address lookup via free OpenStreetMap Nominatim (`countrycodes=tr`),
     LRU-cached with strict timeout and silent offline degradation.
"""
from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from functools import lru_cache
from typing import Any, Callable

import h3
import pandas as pd

from .features import EARTH_R_KM

_TR_FOLD = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "I": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})

_COORD_RE = re.compile(
    r"^\s*([+-]?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*([+-]?\d{1,2}(?:\.\d+)?)\s*$"
)


def fold_turkish(text: str | None) -> str:
    """Normalize Turkish diacritics and whitespace for fast accent-insensitive search."""
    if not text:
        return ""
    s = str(text).translate(_TR_FOLD).lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_turkey_coordinates(query: str) -> tuple[float, float] | None:
    """Parse a `'lat, lon'` coordinate pair if it falls within Turkey's bounding box."""
    m = _COORD_RE.match(str(query or ""))
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    if 35.4 <= a <= 42.6 and 25.2 <= b <= 45.4:
        return a, b
    # Also tolerate lon, lat order if unambiguous for Turkey (lon in 25..45, lat in 35..42)
    if 35.4 <= b <= 42.6 and 25.2 <= a <= 45.4 and a < 35.4:
        return b, a
    return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


@lru_cache(maxsize=512)
def _nominatim_cached_query(query_norm: str, province_norm: str, limit: int) -> tuple[dict[str, Any], ...]:
    """LRU-cached free OpenStreetMap Nominatim lookup restricted strictly to Turkey."""
    q_full = f"{query_norm}, {province_norm}, Turkey" if province_norm else f"{query_norm}, Turkey"
    params = urllib.parse.urlencode({
        "q": q_full,
        "countrycodes": "tr",
        "format": "jsonv2",
        "addressdetails": "1",
        "limit": str(max(1, min(int(limit), 8))),
        "accept-language": "tr,en",
    })
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "GapMap-Turkiye-Broadband-Planner/2.0 (academic capstone research)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return ()

    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return ()
    for item in raw:
        try:
            lat = float(item["lat"])
            lon = float(item["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (35.5 <= lat <= 42.5 and 25.4 <= lon <= 45.2):
            continue
        addr = item.get("address") or {}
        prov = str(addr.get("province") or addr.get("state") or addr.get("city") or "").strip()
        disp = str(item.get("display_name") or "").strip()
        # Clean overly long Nominatim tail (", Türkiye")
        disp = re.sub(r",\s*(?:Türkiye|Turkey)\s*$", "", disp, flags=re.IGNORECASE)
        out.append({
            "display_name": disp or f"{lat:.4f}°N, {lon:.4f}°E",
            "kind": str(item.get("type") or item.get("class") or "address").replace("_", " ").title(),
            "province": prov,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "source": "OpenStreetMap Nominatim",
            "priority_score": 88.0,
        })
    return tuple(out)


class LocalTurkeyPlaceIndex:
    """Fast in-memory accent-folded search index over Turkish places, POIs & telecom hubs."""

    def __init__(
        self,
        pred_df: pd.DataFrame | None = None,
        facilities_df: pd.DataFrame | None = None,
        infra_df: pd.DataFrame | None = None,
    ) -> None:
        records: list[dict[str, Any]] = []

        if pred_df is not None and not pred_df.empty:
            inh = pred_df[pred_df["status"] != "uninhabited"] if "status" in pred_df.columns else pred_df
            # 1) Provinces (81 cities)
            if "province" in inh.columns:
                p_grp = (
                    inh.dropna(subset=["province"])
                    .sort_values("population", ascending=False)
                    .groupby("province", as_index=False)
                    .first()
                )
                for r in p_grp.itertuples(index=False):
                    prov = str(r.province).strip()
                    if not prov:
                        continue
                    records.append({
                        "display_name": f"{prov} (Province Center)",
                        "search_key": fold_turkish(prov),
                        "prov_key": fold_turkish(prov),
                        "kind": "Province",
                        "province": prov,
                        "lat": round(float(r.lat), 5),
                        "lon": round(float(r.lon), 5),
                        "h3_hint": str(r.h3),
                        "pop_rank": float(getattr(r, "population", 100.0) or 100.0) + 5000.0,
                        "source": "GapMap Local Index",
                    })

            # 2) Unique (place_name, province) settlements picking highest-pop block
            if "place_name" in inh.columns and "province" in inh.columns:
                sub = inh.dropna(subset=["place_name"]).copy()
                sub["pn_clean"] = sub["place_name"].astype(str).str.strip()
                sub["pv_clean"] = sub["province"].fillna("").astype(str).str.strip()
                sub = sub[sub["pn_clean"] != ""]
                if not sub.empty:
                    top_places = (
                        sub.sort_values("population", ascending=False)
                        .drop_duplicates(subset=["pn_clean", "pv_clean"], keep="first")
                    )
                    for r in top_places.itertuples(index=False):
                        pn = str(r.pn_clean)
                        pv = str(r.pv_clean)
                        disp = f"{pn}, {pv}" if pv and pv.lower() != pn.lower() else pn
                        records.append({
                            "display_name": disp,
                            "search_key": fold_turkish(f"{pn} {pv}"),
                            "prov_key": fold_turkish(pv),
                            "kind": "Settlement",
                            "province": pv,
                            "lat": round(float(r.lat), 5),
                            "lon": round(float(r.lon), 5),
                            "h3_hint": str(r.h3),
                            "pop_rank": float(getattr(r, "population", 10.0) or 10.0),
                            "source": "GapMap Local Index",
                        })

        # 3) Named public & commercial facilities (universities, hospitals, malls, banks, schools)
        if facilities_df is not None and not facilities_df.empty:
            dedup_fac = facilities_df.dropna(subset=["name", "lat", "lon"]).drop_duplicates(
                subset=["name", "h3_r9"], keep="first"
            )
            for r in dedup_fac.itertuples(index=False):
                nm = str(r.name).strip()
                if len(nm) < 3:
                    continue
                lbl = str(getattr(r, "amenity_label", "") or getattr(r, "category", "Facility"))
                addr = str(getattr(r, "address", "") or "").strip()
                disp = f"{nm} ({lbl})" + (f" · {addr}" if addr else "")
                records.append({
                    "display_name": disp,
                    "search_key": fold_turkish(f"{nm} {addr} {lbl}"),
                    "prov_key": fold_turkish(addr),
                    "kind": lbl,
                    "province": "",
                    "lat": round(float(r.lat), 5),
                    "lon": round(float(r.lon), 5),
                    "h3_hint": str(getattr(r, "h3_r9", "")),
                    "pop_rank": 40.0,
                    "source": "GapMap Local POI",
                })

        # 4) Broadband backbone & telecom infrastructure (IXPs, Data Centers, Exchanges)
        if infra_df is not None and not infra_df.empty:
            for r in infra_df.itertuples(index=False):
                nm = str(getattr(r, "name", "") or "").strip()
                if not nm:
                    continue
                pv = str(getattr(r, "province", "") or "").strip()
                lbl = str(getattr(r, "category_label", "Telecom Infra"))
                disp = f"{nm} ({lbl})" + (f" · {pv}" if pv else "")
                records.append({
                    "display_name": disp,
                    "search_key": fold_turkish(f"{nm} {pv} {lbl}"),
                    "prov_key": fold_turkish(pv),
                    "kind": lbl,
                    "province": pv,
                    "lat": round(float(r.lat), 5),
                    "lon": round(float(r.lon), 5),
                    "h3_hint": str(getattr(r, "h3_r9", "")),
                    "pop_rank": 120.0,
                    "source": "GapMap Telecom Backbone",
                })

        self.records = records
        self._keys = [r["search_key"] for r in records]

    def search(self, query: str, province: str = "", limit: int = 6) -> list[dict[str, Any]]:
        """Rank local matches by exact/prefix/token match, province preference, and population."""
        q_norm = fold_turkish(query)
        if len(q_norm) < 2 or not self.records:
            return []
        tokens = [t for t in q_norm.split(" ") if t]
        prov_norm = fold_turkish(province)

        scored: list[tuple[float, dict[str, Any]]] = []
        for rec, key in zip(self.records, self._keys):
            if not all(tok in key for tok in tokens):
                continue
            score = 0.0
            if key == q_norm:
                score += 120.0
            elif key.startswith(q_norm):
                score += 95.0
            elif f" {q_norm}" in key:
                score += 75.0
            else:
                score += 50.0
            if prov_norm and (prov_norm in rec["prov_key"] or prov_norm in key):
                score += 22.0
            if rec["kind"] == "Province":
                score += 14.0
            elif rec["kind"] == "Settlement":
                score += 8.0
            score += min(18.0, math.log1p(max(rec["pop_rank"], 0.0)) * 2.1)
            scored.append((score, rec))

        scored.sort(key=lambda pair: (-pair[0], len(pair[1]["display_name"])))
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, float, float]] = set()
        for sc, rec in scored:
            k = (rec["display_name"].lower(), round(rec["lat"], 3), round(rec["lon"], 3))
            if k in seen:
                continue
            seen.add(k)
            out.append({
                "display_name": rec["display_name"],
                "kind": rec["kind"],
                "province": rec["province"],
                "lat": rec["lat"],
                "lon": rec["lon"],
                "source": rec["source"],
                "priority_score": round(sc, 1),
            })
            if len(out) >= limit:
                break
        return out


def geocode_turkiye(
    query: str,
    local_index: LocalTurkeyPlaceIndex | None,
    nearest_hex_fn: Callable[[float, float], Any],
    province: str = "",
    limit: int = 6,
    allow_remote: bool = True,
) -> list[dict[str, Any]]:
    """Resolve an address, place, facility, coordinate, or H3 ID and snap to nearest Res-9 hex."""
    q_raw = str(query or "").strip()
    if len(q_raw) < 2:
        return []

    raw_hits: list[dict[str, Any]] = []

    # 1) Direct H3 Res-9 cell ID
    q_low = q_raw.lower()
    if len(q_low) >= 15 and h3.is_valid_cell(q_low):
        la, lo = h3.cell_to_latlng(q_low)
        raw_hits.append({
            "display_name": f"H3 Cell {q_low}",
            "kind": "H3 Micro-Block",
            "province": "",
            "lat": round(la, 6),
            "lon": round(lo, 6),
            "source": "Direct H3 Cell",
            "priority_score": 200.0,
        })

    # 2) Direct decimal coordinate pair
    coord = parse_turkey_coordinates(q_raw)
    if coord is not None:
        la, lo = coord
        raw_hits.append({
            "display_name": f"Coordinates ({la:.5f}°N, {lo:.5f}°E)",
            "kind": "Coordinates",
            "province": "",
            "lat": round(la, 6),
            "lon": round(lo, 6),
            "source": "Direct Coordinates",
            "priority_score": 195.0,
        })

    # 3) Instant Local Offline Turkish Index
    local_hits = local_index.search(q_raw, province=province, limit=limit) if local_index is not None else []
    raw_hits.extend(local_hits)

    # 4) Free OSM Nominatim for street-level Turkish addresses (when enabled & query looks street-like)
    q_norm = fold_turkish(q_raw)
    looks_street = (
        any(ch.isdigit() for ch in q_raw)
        or " " in q_norm
        or len(local_hits) < 2
    )
    is_direct_h3 = len(q_low) >= 15 and h3.is_valid_cell(q_low)
    if allow_remote and not coord and not is_direct_h3 and len(q_norm) >= 3 and looks_street:
        nom_hits = list(_nominatim_cached_query(q_norm, fold_turkish(province), min(limit, 5)))
        raw_hits.extend(nom_hits)

    # Deduplicate spatially close duplicates (keep highest score) and snap every result to nearest inhabited Res-9 hex
    raw_hits.sort(key=lambda d: -float(d.get("priority_score", 0.0)))
    final_results: list[dict[str, Any]] = []
    accepted_pts: list[tuple[float, float, str]] = []

    for item in raw_hits:
        lat = float(item["lat"])
        lon = float(item["lon"])
        # Avoid returning two identical points <120 m apart with nearly identical labels
        is_dup = False
        for a_la, a_lo, a_src in accepted_pts:
            if _haversine_km(lat, lon, a_la, a_lo) < 0.12 and a_src == item.get("source"):
                is_dup = True
                break
        if is_dup:
            continue

        snap = nearest_hex_fn(lat, lon)
        if isinstance(snap, dict):
            s_found = bool(snap.get("found", False))
            s_h3 = snap.get("h3")
            s_lat = snap.get("lat")
            s_lon = snap.get("lon")
            s_dist = snap.get("dist_km", 0.0)
        else:
            s_found = bool(getattr(snap, "found", False))
            s_h3 = getattr(snap, "h3", None)
            s_lat = getattr(snap, "lat", None)
            s_lon = getattr(snap, "lon", None)
            s_dist = getattr(snap, "dist_km", 0.0)
        if not s_found or not s_h3 or s_lat is None or s_lon is None:
            continue

        accepted_pts.append((lat, lon, str(item.get("source", ""))))
        final_results.append({
            "display_name": str(item["display_name"]),
            "kind": str(item.get("kind", "Location")),
            "province": str(item.get("province", "")),
            "source": str(item.get("source", "")),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "h3": str(s_h3),
            "hex_lat": round(float(s_lat), 5),
            "hex_lon": round(float(s_lon), 5),
            "snap_dist_km": round(float(s_dist or 0.0), 2),
        })
        if len(final_results) >= limit:
            break

    return final_results
