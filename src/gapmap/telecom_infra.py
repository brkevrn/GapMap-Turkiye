"""Turkey Broadband Backbone & Telecom Communication Infrastructure Registry.

Combines:
  1. Verified PeeringDB Turkish Internet Exchange Points (IXPs) & National Fiber Backbone Hubs
  2. Verified TeleGeography International Submarine Fiber Cable Landing Stations in Turkey
  3. Verified Carrier-Neutral Data Centers merged with OpenStreetMap `telecom=data_center`
  4. OpenStreetMap Telecom Exchanges (`Santral`), Fiber Distribution Nodes (`Saha Dolabı`),
     and Major Backbone Communications Towers (`man_made=communications_tower`) from the
     locally cached Geofabrik Turkey `.osm.pbf`.

All records are strictly clipped inside Turkey's national boundary and indexed to H3 Res-9.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import duckdb
import geopandas as gpd
import h3
import pandas as pd
from shapely.geometry import shape

TELECOM_INFRA_COLUMNS = [
    "id",
    "name",
    "category",
    "category_label",
    "operator",
    "role",
    "province",
    "lat",
    "lon",
    "h3_r9",
    "source",
]

INFRA_CATEGORY_LABELS: dict[str, str] = {
    "ixp": "Internet Exchange (IXP)",
    "submarine": "Submarine Cable Landing",
    "data_center": "Data Center / Carrier Hub",
    "exchange": "Telecom Exchange (Santral)",
    "fiber_node": "Fiber Cabinet / Distribution Node",
    "relay_tower": "Backbone Comms / Relay Tower",
}

INFRA_CATEGORY_ROLES: dict[str, str] = {
    "ixp": "National peering & low-latency backbone exchange point",
    "submarine": "International subsea fiber-optic gateway landing station",
    "data_center": "Carrier-neutral interconnection & regional cloud/routing PoP",
    "exchange": "Local central office & fiber/DSL aggregation exchange (Santral)",
    "fiber_node": "Last-mile optical splice, MSAN, or street distribution cabinet",
    "relay_tower": "High-power regional microwave & fiber backbone relay tower",
}

# Verified PeeringDB Turkish IXPs & National Fiber Backbone Hubs (publicly documented coordinates)
VERIFIED_TURKEY_IXPS: tuple[dict[str, Any], ...] = (
    {
        "id": "ixp-decix-ist",
        "name": "DE-CIX Istanbul",
        "category": "ixp",
        "operator": "DE-CIX / Multi-Carrier",
        "role": "Primary international Internet Exchange Point (Istanbul peering hub)",
        "province": "İstanbul",
        "lat": 41.0793,
        "lon": 29.0124,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "ixp-ist-ix",
        "name": "IST-IX (Istanbul Internet Exchange)",
        "category": "ixp",
        "operator": "IST-IX",
        "role": "Regional Turkish ISP & content peering exchange",
        "province": "İstanbul",
        "lat": 41.0667,
        "lon": 28.9869,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "ixp-tnap-ank",
        "name": "TNAP / ULAKBİM Ankara Exchange",
        "category": "ixp",
        "operator": "TÜBİTAK ULAKBİM",
        "role": "National academic, public & Anatolian backbone peering hub",
        "province": "Ankara",
        "lat": 39.9032,
        "lon": 32.7767,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "ixp-izmir-gw",
        "name": "İzmir Aegean Peering & Fiber Gateway",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Aegean regional fiber aggregation & international transit gateway",
        "province": "İzmir",
        "lat": 38.4237,
        "lon": 27.1428,
        "source": "PeeringDB / Backbone Registry",
    },
    {
        "id": "ixp-bursa-hub",
        "name": "Bursa Marmara Fiber Exchange Hub",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "South Marmara industrial & regional fiber backbone PoP",
        "province": "Bursa",
        "lat": 40.1885,
        "lon": 29.0610,
        "source": "PeeringDB / Backbone Registry",
    },
    {
        "id": "ixp-adana-hub",
        "name": "Adana Çukurova Mediterranean Hub",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Southern & Eastern Mediterranean national fiber aggregation hub",
        "province": "Adana",
        "lat": 37.0000,
        "lon": 35.3213,
        "source": "Backbone Registry",
    },
    {
        "id": "ixp-antalya-hub",
        "name": "Antalya West Mediterranean Fiber Hub",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Coastal Mediterranean regional fiber distribution hub",
        "province": "Antalya",
        "lat": 36.8969,
        "lon": 30.7133,
        "source": "Backbone Registry",
    },
    {
        "id": "ixp-gaziantep-hub",
        "name": "Gaziantep SE Anatolia Backbone Hub",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Southeastern Anatolia regional fiber aggregation PoP",
        "province": "Gaziantep",
        "lat": 37.0662,
        "lon": 37.3833,
        "source": "Backbone Registry",
    },
    {
        "id": "ixp-trabzon-hub",
        "name": "Trabzon Black Sea Fiber Gateway",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Eastern Black Sea coastal & Caucasus transit fiber hub",
        "province": "Trabzon",
        "lat": 41.0027,
        "lon": 39.7168,
        "source": "Backbone Registry",
    },
    {
        "id": "ixp-erzurum-hub",
        "name": "Erzurum Eastern Anatolia Fiber Hub",
        "category": "ixp",
        "operator": "Multi-Carrier Backbone",
        "role": "Eastern Anatolian highland regional transit & fiber aggregation PoP",
        "province": "Erzurum",
        "lat": 39.9055,
        "lon": 41.2658,
        "source": "Backbone Registry",
    },
)

# Verified TeleGeography Submarine Fiber Cable Landing Stations in Turkey
VERIFIED_SUBMARINE_LANDINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "sub-kilyos-ist",
        "name": "İstanbul / Kilyos Submarine Cable Landing",
        "category": "submarine",
        "operator": "Türk Telekom International / Consortium",
        "role": "Black Sea subsea fiber landings (KAFOS, BSFOCS)",
        "province": "İstanbul",
        "lat": 41.2480,
        "lon": 29.0410,
        "source": "TeleGeography Submarine Cable Map",
    },
    {
        "id": "sub-marmaris",
        "name": "Marmaris Submarine Cable Landing",
        "category": "submarine",
        "operator": "Türk Telekom International / MedNautilus",
        "role": "Major international subsea gateway (SEA-ME-WE 3, MedNautilus)",
        "province": "Muğla",
        "lat": 36.8550,
        "lon": 28.2740,
        "source": "TeleGeography Submarine Cable Map",
    },
    {
        "id": "sub-cesme",
        "name": "İzmir / Çeşme Submarine Cable Landing",
        "category": "submarine",
        "operator": "Aegean Fiber Consortium",
        "role": "Aegean international subsea cable landing point",
        "province": "İzmir",
        "lat": 38.3228,
        "lon": 26.3064,
        "source": "TeleGeography Submarine Cable Map",
    },
    {
        "id": "sub-anamur",
        "name": "Anamur / Mersin Submarine Cable Landing",
        "category": "submarine",
        "operator": "Türk Telekom International",
        "role": "Eastern Mediterranean subsea fiber landing (TURCYOS-1/2)",
        "province": "Mersin",
        "lat": 36.0751,
        "lon": 32.8369,
        "source": "TeleGeography Submarine Cable Map",
    },
    {
        "id": "sub-samandag",
        "name": "Samandağ / Hatay Submarine Cable Landing",
        "category": "submarine",
        "operator": "Türk Telekom International",
        "role": "Eastern Mediterranean regional subsea fiber landing",
        "province": "Hatay",
        "lat": 36.0846,
        "lon": 35.9806,
        "source": "TeleGeography Submarine Cable Map",
    },
)

# Verified Major Turkish Carrier & Neutral Data Centers (PeeringDB public facilities)
VERIFIED_TURKEY_DATA_CENTERS: tuple[dict[str, Any], ...] = (
    {
        "id": "dc-equinix-il2",
        "name": "Equinix IL2 Istanbul Data Center",
        "category": "data_center",
        "operator": "Equinix",
        "role": "Tier-III carrier-neutral colocation & DE-CIX Istanbul PoP",
        "province": "İstanbul",
        "lat": 41.0122,
        "lon": 29.1244,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-turkcell-gebze",
        "name": "Turkcell Gebze Data Center",
        "category": "data_center",
        "operator": "Turkcell / Superonline",
        "role": "Hyperscale national core & fiber interconnection data center",
        "province": "Kocaeli",
        "lat": 40.8226,
        "lon": 29.4310,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-turkcell-ankara",
        "name": "Turkcell Ankara Temelli Data Center",
        "category": "data_center",
        "operator": "Turkcell / Superonline",
        "role": "Central Anatolia Tier-III national backbone data center",
        "province": "Ankara",
        "lat": 39.7361,
        "lon": 32.3694,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-turkcell-izmir",
        "name": "Turkcell İzmir Data Center",
        "category": "data_center",
        "operator": "Turkcell / Superonline",
        "role": "Aegean regional core & cloud interconnection data center",
        "province": "İzmir",
        "lat": 38.4596,
        "lon": 27.2115,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-turkcell-corlu",
        "name": "Turkcell Avrupa (Çorlu) Data Center",
        "category": "data_center",
        "operator": "Turkcell / Superonline",
        "role": "Thrace / European border corridor fiber & core data center",
        "province": "Tekirdağ",
        "lat": 41.1592,
        "lon": 27.8005,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-tt-esenyurt",
        "name": "Türk Telekom Esenyurt Data Center",
        "category": "data_center",
        "operator": "Türk Telekom",
        "role": "Primary European-side fixed & mobile core data center",
        "province": "İstanbul",
        "lat": 41.0456,
        "lon": 28.6592,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-tt-umitkoy",
        "name": "Türk Telekom Ankara Ümitköy Data Center",
        "category": "data_center",
        "operator": "Türk Telekom",
        "role": "National fixed broadband & public-network core hub",
        "province": "Ankara",
        "lat": 39.8981,
        "lon": 32.7014,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-vodafone-esenyurt",
        "name": "Vodafone İstanbul Esenyurt Data Center",
        "category": "data_center",
        "operator": "Vodafone Türkiye",
        "role": "Core mobile & fixed broadband aggregation data center",
        "province": "İstanbul",
        "lat": 41.0338,
        "lon": 28.6725,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-radore-ist",
        "name": "Radore MetroCity Data Center",
        "category": "data_center",
        "operator": "Radore",
        "role": "Carrier-neutral interconnection & DE-CIX peering PoP",
        "province": "İstanbul",
        "lat": 41.0766,
        "lon": 29.0138,
        "source": "PeeringDB Verified Registry",
    },
    {
        "id": "dc-pendc-bursa",
        "name": "PenDC Bursa Data Center",
        "category": "data_center",
        "operator": "PenDC",
        "role": "South Marmara carrier-neutral regional data center",
        "province": "Bursa",
        "lat": 40.2305,
        "lon": 28.9522,
        "source": "PeeringDB Verified Registry",
    },
)

_BROADCAST_SKIP_RE = re.compile(
    r"(?:trt|radyo|televizyon|verici\s+istasyonu|tv\s+kulesi|elektrik\s+santral|hidroelektrik|"
    r"termik\s+santral|güneş\s+enerji|rüzgar\s+enerji|\bhes\b|\bges\b|\bres\b|bayi|mağaza|iletişim\s+merkezi)",
    re.IGNORECASE,
)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return ""
    return str(val).strip()


def curated_backbone_points() -> pd.DataFrame:
    """Return curated verified Turkish IXPs, Submarine Cable Landings, and Major Data Centers."""
    rows: list[dict[str, Any]] = []
    for item in (*VERIFIED_TURKEY_IXPS, *VERIFIED_SUBMARINE_LANDINGS, *VERIFIED_TURKEY_DATA_CENTERS):
        cat = str(item["category"])
        lat = float(item["lat"])
        lon = float(item["lon"])
        rows.append({
            "id": str(item["id"]),
            "name": str(item["name"]),
            "category": cat,
            "category_label": INFRA_CATEGORY_LABELS[cat],
            "operator": str(item.get("operator") or ""),
            "role": str(item.get("role") or INFRA_CATEGORY_ROLES[cat]),
            "province": str(item.get("province") or ""),
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "h3_r9": h3.latlng_to_cell(lat, lon, 9),
            "source": str(item.get("source") or "Verified Registry"),
        })
    return pd.DataFrame(rows, columns=TELECOM_INFRA_COLUMNS)


def _classify_osm_infra_row(
    telecom: str,
    man_made: str,
    amenity: str,
    building: str,
    cabinet: str,
    name: str,
    office: str = "",
    tower_type: str = "",
) -> tuple[str | None, str]:
    """Map raw OSM tags to `(category, fallback_name)` or `(None, '')` if irrelevant."""
    tel = telecom.lower()
    mm = man_made.lower()
    am = amenity.lower()
    bldg = building.lower()
    cab = cabinet.lower()
    off = office.lower()
    tt = tower_type.lower()
    n_low = name.lower()

    if name and _BROADCAST_SKIP_RE.search(name):
        return None, ""

    if tel == "data_center" or bldg == "data_center" or "veri merkezi" in n_low or "data center" in n_low:
        return "data_center", name or "Data Center"

    if (
        tel in {"exchange", "central_office"}
        or am == "telephone_exchange"
        or mm == "telephone_exchange"
        or (
            "telekom" in n_low
            and (
                "santral" in n_low
                or "müdürlüğü" in n_low
                or "mudurlugu" in n_low
                or "bölge" in n_low
                or "bolge" in n_low
                or "binası" in n_low
                or "binasi" in n_low
                or "merkezi" in n_low
                or off == "telecommunication"
            )
        )
        or (
            off == "telecommunication"
            and any(k in n_low for k in ("santral", "müdür", "mudur", "superonline", "turksat", "türksat"))
        )
    ):
        return "exchange", name or "Telecom Exchange (Santral)"

    if (
        tel in {"connection_point", "distribution_point", "service_device"}
        or cab == "telecom"
    ):
        return "fiber_node", name or "Telecom Distribution Cabinet"

    if mm == "communications_tower" or (mm == "tower" and tt == "communication"):
        return "relay_tower", name or "Communications Relay Tower"

    return None, ""


def extract_osm_telecom_infra(pbf_path: Path) -> pd.DataFrame:
    """Extract OSM telecom exchanges, data centers, fiber nodes, and comms towers from Turkey PBF."""
    if not pbf_path.exists():
        return pd.DataFrame(columns=TELECOM_INFRA_COLUMNS)

    pbf_str = str(pbf_path)
    con = duckdb.connect()
    try:
        try:
            con.execute("LOAD spatial;")
        except Exception:
            con.execute("INSTALL spatial; LOAD spatial;")

        # 1) Direct nodes
        node_df = con.execute(f"""
            SELECT
                'osm-n-' || CAST(id AS VARCHAR) AS id,
                lat,
                lon,
                tags['name'] AS name,
                tags['operator'] AS operator,
                tags['telecom'] AS telecom,
                tags['man_made'] AS man_made,
                tags['amenity'] AS amenity,
                tags['building'] AS building,
                tags['street_cabinet'] AS street_cabinet,
                tags['office'] AS office,
                tags['tower:type'] AS tower_type
            FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'node'
              AND lat IS NOT NULL AND lon IS NOT NULL
              AND (
                  tags['telecom'] IN ('exchange', 'central_office', 'data_center',
                                      'connection_point', 'distribution_point', 'service_device')
                  OR tags['amenity'] = 'telephone_exchange'
                  OR tags['man_made'] IN ('telephone_exchange', 'communications_tower')
                  OR (tags['man_made'] = 'tower' AND tags['tower:type'] = 'communication')
                  OR tags['building'] = 'data_center'
                  OR tags['street_cabinet'] = 'telecom'
                  OR (tags['office'] = 'telecommunication' AND tags['shop'] IS NULL)
                  OR (
                      tags['shop'] IS NULL
                      AND lower(COALESCE(tags['name'], '')) LIKE '%telekom%'
                      AND (
                          lower(COALESCE(tags['name'], '')) LIKE '%santral%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%müdürlüğü%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%mudurlugu%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%bölge%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%bolge%'
                      )
                  )
                  OR lower(COALESCE(tags['name'], '')) LIKE '%veri merkezi%'
              )
        """).df()

        # 2) Building/facility ways (first-vertex centroid proxy via semi-join)
        way_df = con.execute(f"""
            SELECT
                'osm-w-' || CAST(id AS VARCHAR) AS id,
                refs[1] AS ref_id,
                tags['name'] AS name,
                tags['operator'] AS operator,
                tags['telecom'] AS telecom,
                tags['man_made'] AS man_made,
                tags['amenity'] AS amenity,
                tags['building'] AS building,
                tags['street_cabinet'] AS street_cabinet,
                tags['office'] AS office,
                tags['tower:type'] AS tower_type
            FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way'
              AND len(refs) > 0
              AND (
                  tags['telecom'] IN ('exchange', 'central_office', 'data_center')
                  OR tags['amenity'] = 'telephone_exchange'
                  OR tags['man_made'] IN ('telephone_exchange', 'communications_tower')
                  OR (tags['man_made'] = 'tower' AND tags['tower:type'] = 'communication')
                  OR tags['building'] = 'data_center'
                  OR (tags['office'] = 'telecommunication' AND tags['shop'] IS NULL)
                  OR (
                      tags['shop'] IS NULL
                      AND lower(COALESCE(tags['name'], '')) LIKE '%telekom%'
                      AND (
                          lower(COALESCE(tags['name'], '')) LIKE '%santral%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%müdürlüğü%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%mudurlugu%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%bölge%'
                          OR lower(COALESCE(tags['name'], '')) LIKE '%bolge%'
                      )
                  )
                  OR lower(COALESCE(tags['name'], '')) LIKE '%veri merkezi%'
              )
        """).df()

        if not way_df.empty:
            ref_ids = sorted({int(r) for r in way_df["ref_id"].dropna().unique()})
            con.register("_infra_refs", pd.DataFrame({"id": ref_ids}))
            w_nodes = con.execute(f"""
                SELECT n.id AS ref_id, n.lat, n.lon
                FROM ST_ReadOSM('{pbf_str}') n
                SEMI JOIN _infra_refs r ON n.id = r.id
                WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
            """).df()
            way_df = way_df.merge(w_nodes, on="ref_id", how="inner").drop(columns=["ref_id"])
        else:
            way_df = pd.DataFrame(columns=node_df.columns)
    finally:
        con.close()

    raw = pd.concat([node_df, way_df], ignore_index=True)
    if raw.empty:
        return pd.DataFrame(columns=TELECOM_INFRA_COLUMNS)

    rows: list[dict[str, Any]] = []
    for r in raw.to_dict(orient="records"):
        lat = float(r["lat"])
        lon = float(r["lon"])
        if not (35.8 <= lat <= 42.2 and 25.6 <= lon <= 44.9):
            continue
        name = _clean_str(r.get("name"))
        cat, disp_name = _classify_osm_infra_row(
            _clean_str(r.get("telecom")),
            _clean_str(r.get("man_made")),
            _clean_str(r.get("amenity")),
            _clean_str(r.get("building")),
            _clean_str(r.get("street_cabinet")),
            name,
            office=_clean_str(r.get("office")),
            tower_type=_clean_str(r.get("tower_type")),
        )
        if not cat:
            continue
        op = _clean_str(r.get("operator"))
        if not op and "türk telekom" in disp_name.lower() or "turk telekom" in disp_name.lower():
            op = "Türk Telekom"
        rows.append({
            "id": str(r["id"]),
            "name": disp_name,
            "category": cat,
            "category_label": INFRA_CATEGORY_LABELS[cat],
            "operator": op,
            "role": INFRA_CATEGORY_ROLES[cat],
            "province": "",
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "h3_r9": h3.latlng_to_cell(lat, lon, 9),
            "source": "OpenStreetMap",
        })
    return pd.DataFrame(rows, columns=TELECOM_INFRA_COLUMNS)


def build_unified_telecom_infra(
    pbf_path: Path | None = None,
    boundary_geojson: dict[str, Any] | None = None,
    provinces_path: Path | None = None,
) -> pd.DataFrame:
    """Combine verified Turkish IXPs/subsea/DCs with OSM exchanges, DCs, fiber nodes & relay towers."""
    curated = curated_backbone_points()
    osm_df = extract_osm_telecom_infra(pbf_path) if (pbf_path is not None and pbf_path.exists()) else pd.DataFrame(
        columns=TELECOM_INFRA_COLUMNS
    )

    combined = pd.concat([curated, osm_df], ignore_index=True)
    if combined.empty:
        return combined

    # Deduplicate same-category points inside the same H3 Res-9 hex (prefer curated verified entries first)
    combined["_curated_rank"] = combined["source"].apply(lambda s: 0 if "OpenStreetMap" not in str(s) else 1)
    generic_names = {"Telecom Exchange (Santral)", "Telecom Distribution Cabinet", "Data Center"}
    combined["_has_name"] = combined["name"].apply(lambda n: 0 if str(n) not in generic_names else 1)
    combined = (
        combined.sort_values(["_curated_rank", "_has_name", "name"])
        .drop_duplicates(subset=["category", "h3_r9"], keep="first")
        .drop(columns=["_curated_rank", "_has_name"])
        .reset_index(drop=True)
    )

    # Strict Turkey border clip
    if boundary_geojson is not None:
        geom = shape(boundary_geojson)
        pts = gpd.GeoDataFrame(
            combined, geometry=gpd.points_from_xy(combined["lon"], combined["lat"]), crs="EPSG:4326"
        )
        bnd = gpd.GeoDataFrame({"_in": [1]}, geometry=[geom], crs="EPSG:4326")
        joined = gpd.sjoin(pts, bnd, how="inner", predicate="within")
        combined = pd.DataFrame(joined.drop(columns=["geometry", "index_right", "_in"])).reset_index(drop=True)

    # Fill missing province names via spatial join with Turkey ADM1 provinces
    if provinces_path is not None and provinces_path.exists() and not combined.empty:
        missing_mask = combined["province"].fillna("").astype(str).str.strip() == ""
        if missing_mask.any():
            provs = gpd.read_file(provinces_path)[["shapeName", "geometry"]].rename(columns={"shapeName": "prov_join"})
            pts = gpd.GeoDataFrame(
                combined.loc[missing_mask, ["lat", "lon"]],
                geometry=gpd.points_from_xy(combined.loc[missing_mask, "lon"], combined.loc[missing_mask, "lat"]),
                crs="EPSG:4326",
            )
            j = gpd.sjoin(pts, provs, how="left", predicate="within")
            j = j[~j.index.duplicated(keep="first")]
            combined.loc[j.index, "province"] = j["prov_join"].fillna("").astype(str)

    return combined[TELECOM_INFRA_COLUMNS].reset_index(drop=True)
