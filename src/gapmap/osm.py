"""OpenStreetMap public institutions (schools, health, civic) and main roads via DuckDB ST_ReadOSM.

Source: Geofabrik Turkey extract (https://download.geofabrik.de/europe/turkey-latest.osm.pbf).
Licence: Open Database License (ODbL), © OpenStreetMap contributors.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import duckdb
import h3
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from .features import nearest_site_km

GEOFABRIK_TURKEY_URL = "https://download.geofabrik.de/europe/turkey-latest.osm.pbf"

SCHOOL_AMENITIES = ("school", "university", "college", "kindergarten", "research_institute")
HEALTH_AMENITIES = ("hospital", "clinic", "doctors", "pharmacy")
CIVIC_AMENITIES = (
    "townhall", "community_centre", "library", "public_building",
    "post_office", "courthouse", "police", "social_facility", "government",
)
COMMERCIAL_AMENITIES = ("bank", "marketplace")
COMMERCIAL_SHOPS = ("mall", "department_store")
COMMERCIAL_HUB_TYPES = COMMERCIAL_AMENITIES + COMMERCIAL_SHOPS
GOVERNMENT_OFFICES = ("government", "administrative")
ALL_PUBLIC_AMENITIES = SCHOOL_AMENITIES + HEALTH_AMENITIES + CIVIC_AMENITIES
ALL_ANCHOR_TYPES = ALL_PUBLIC_AMENITIES + COMMERCIAL_HUB_TYPES
MAJOR_HIGHWAYS = ("motorway", "trunk", "primary", "secondary")
PLACE_TYPES = ("city", "town", "suburb", "quarter", "neighbourhood", "village", "hamlet")
PLACE_TYPE_LABELS = {
    "city": "City",
    "town": "Town",
    "suburb": "District",
    "quarter": "Neighborhood",
    "neighbourhood": "Neighborhood",
    "village": "Village",
    "hamlet": "Hamlet",
}

OSM_FACILITY_COLUMNS = [
    "h3",
    "schools_count",
    "health_facilities_count",
    "public_institutions_count",
    "commercial_hubs_count",
]
OSM_PLACE_COLUMNS = ["h3", "place_name", "place_type", "place_dist_km"]
OSM_FACILITY_POINT_COLUMNS = [
    "id", "name", "category", "amenity", "amenity_label",
    "address", "phone", "website", "lat", "lon", "h3_r9",
]

NON_RESIDENTIAL_LANDUSE = (
    "industrial", "quarry", "military", "landfill", "port", "depot", "railway", "brownfield", "garages",
)
NON_RESIDENTIAL_AEROWAY = ("aerodrome", "runway", "apron", "terminal", "heliport")
INDUSTRIAL_BUILDINGS = ("industrial", "warehouse", "factory", "manufacture", "hangar")
RESIDENTIAL_BUILDINGS = (
    "residential", "apartments", "house", "detached", "dormitory", "terrace", "semidetached_house",
)
OSM_LANDUSE_COLUMNS = [
    "h3",
    "industrial_share",
    "non_residential_share",
    "residential_share",
    "industrial_buildings_count",
    "residential_buildings_count",
]
NON_RESIDENTIAL_NAME_RE = re.compile(
    r"(?:organize\s+sanayi|\bosb\b|sanayi\s+(?:sitesi|bölgesi|bolgesi)|serbest\s+(?:bölge|bolge)"
    r"|havaliman[ıi]|havaalan[ıi])",
    re.IGNORECASE,
)

AMENITY_LABELS = {
    "school": "School",
    "university": "University",
    "college": "College",
    "research_institute": "Research Institute",
    "kindergarten": "Kindergarten",
    "hospital": "Hospital",
    "clinic": "Health Clinic",
    "doctors": "Medical Practice",
    "pharmacy": "Pharmacy",
    "townhall": "Municipality",
    "government": "Government Building",
    "courthouse": "Courthouse",
    "police": "Police Station",
    "social_facility": "Social Facility",
    "community_centre": "Community Centre",
    "library": "Public Library",
    "public_building": "Public Building",
    "post_office": "Post Office (PTT)",
    "bank": "Bank",
    "mall": "Shopping Centre",
    "marketplace": "Marketplace",
    "department_store": "Department Store",
}

# Priority weight so high-bandwidth public & commercial sites (universities, hospitals, malls, banks) sort first
FACILITY_NEED_PRIORITY: dict[str, int] = {
    "university": 100,
    "research_institute": 95,
    "hospital": 92,
    "college": 88,
    "library": 85,
    "mall": 84,
    "government": 82,
    "courthouse": 80,
    "townhall": 78,
    "bank": 76,
    "public_building": 75,
    "school": 72,
    "clinic": 68,
    "marketplace": 64,
    "department_store": 62,
    "community_centre": 60,
    "post_office": 55,
    "police": 52,
    "social_facility": 50,
    "doctors": 45,
    "kindergarten": 42,
    "pharmacy": 20,
}


def amenity_to_category(amenity: str | None) -> str:
    """Map an OSM tag into one of the four UI pin categories: school | health | civic | commercial."""
    am = str(amenity or "").strip().lower()
    if am in SCHOOL_AMENITIES:
        return "school"
    if am in HEALTH_AMENITIES:
        return "health"
    if am in COMMERCIAL_HUB_TYPES:
        return "commercial"
    return "civic"


def format_osm_address(
    full_addr: str | None = None,
    street: str | None = None,
    housenumber: str | None = None,
    neighbourhood: str | None = None,
    suburb: str | None = None,
    district: str | None = None,
    city: str | None = None,
) -> str:
    """Assemble a clean human-readable Turkish street/district address from OSM addr:* tags."""
    def _clean(val: str | None) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        return str(val).strip()

    full = _clean(full_addr)
    if full:
        return full

    parts: list[str] = []
    st = _clean(street)
    hn = _clean(housenumber)
    if st and hn:
        parts.append(f"{st} No: {hn}")
    elif st:
        parts.append(st)
    for field in (neighbourhood, suburb, district, city):
        txt = _clean(field)
        if txt and txt not in parts:
            parts.append(txt)
    return ", ".join(parts)


def download_osm_pbf(dst: Path, url: str = GEOFABRIK_TURKEY_URL, timeout: int = 300) -> Path:
    """Download Geofabrik Turkey .osm.pbf with HTTP resume support if not already cached locally."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000_000:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        subprocess.run(
            [
                curl_bin, "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "3",
                "--connect-timeout", "20", "--speed-limit", "50000", "--speed-time", "20",
                "-A", "GapMap-Turkiye-Research/0.2",
                "-o", str(tmp), url,
            ],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye-Research/0.2"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    tmp.replace(dst)
    return dst


def aggregate_facilities_to_h3(
    facilities: pd.DataFrame,
    resolution: int = 7,
    valid_cells: set[str] | None = None,
) -> pd.DataFrame:
    """Count schools, health facilities, and total public institutions per H3 cell.

    facilities: DataFrame with columns lat, lon, amenity.
    """
    if facilities.empty:
        return pd.DataFrame(columns=OSM_FACILITY_COLUMNS)
    df = facilities.dropna(subset=["lat", "lon", "amenity"]).copy()
    if df.empty:
        return pd.DataFrame(columns=OSM_FACILITY_COLUMNS)

    df["h3"] = [h3.latlng_to_cell(float(la), float(lo), resolution) for la, lo in zip(df["lat"], df["lon"])]
    if valid_cells is not None:
        df = df[df["h3"].isin(valid_cells)]
    if df.empty:
        return pd.DataFrame(columns=OSM_FACILITY_COLUMNS)

    am = df["amenity"].astype(str).str.lower()
    df["schools_count"] = am.isin(SCHOOL_AMENITIES).astype(int)
    df["health_facilities_count"] = am.isin(HEALTH_AMENITIES).astype(int)
    df["public_institutions_count"] = am.isin(ALL_PUBLIC_AMENITIES).astype(int)
    df["commercial_hubs_count"] = am.isin(COMMERCIAL_HUB_TYPES).astype(int)

    agg = df.groupby("h3", as_index=False)[
        ["schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count"]
    ].sum()
    return agg[OSM_FACILITY_COLUMNS]


def extract_osm_layers(
    pbf_path: Path,
    grid: pd.DataFrame,
    resolution: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract (1) public & commercial anchor counts per H3 cell and (2) distance to nearest major road (km).

    Uses DuckDB's C++ ST_ReadOSM reader in memory-efficient semi-join passes so only
    referenced facility/highway node IDs are kept in RAM.
    """
    pbf_str = str(pbf_path)
    valid_cells = set(grid["h3"])
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    am_list = ", ".join(f"'{a}'" for a in (ALL_PUBLIC_AMENITIES + COMMERCIAL_AMENITIES))
    shop_list = ", ".join(f"'{s}'" for s in COMMERCIAL_SHOPS)
    hw_list = ", ".join(f"'{h}'" for h in MAJOR_HIGHWAYS)

    # Pass 1: collect small reference tables from ways (~30k facility ways + ~120k highway ways)
    con.execute(f"""
        CREATE TEMP TABLE way_fac_refs AS
        SELECT
            refs[1] AS ref_id,
            CASE
                WHEN tags['amenity'] IN ({am_list}) THEN tags['amenity']
                ELSE tags['shop']
            END AS amenity
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0
          AND (tags['amenity'] IN ({am_list}) OR tags['shop'] IN ({shop_list}))
    """)
    con.execute(f"""
        CREATE TEMP TABLE road_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT refs[1] AS ref_id
            FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 0 AND tags['highway'] IN ({hw_list})
            UNION ALL
            SELECT refs[CAST((len(refs) + 1) / 2 AS INTEGER)] AS ref_id
            FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 1 AND tags['highway'] IN ({hw_list})
        )
    """)

    # Pass 2: stream nodes directly with tiny hash semi-joins (no full-node materialisation)
    node_fac = con.execute(f"""
        SELECT
            lat,
            lon,
            CASE
                WHEN tags['amenity'] IN ({am_list}) THEN tags['amenity']
                ELSE tags['shop']
            END AS amenity
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node' AND lat IS NOT NULL AND lon IS NOT NULL
          AND (tags['amenity'] IN ({am_list}) OR tags['shop'] IN ({shop_list}))
    """).df()

    way_fac = con.execute(f"""
        SELECT n.lat, n.lon, w.amenity
        FROM ST_ReadOSM('{pbf_str}') n
        JOIN way_fac_refs w ON n.id = w.ref_id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()

    fac_df = pd.concat([node_fac, way_fac], ignore_index=True)
    facilities_h3 = aggregate_facilities_to_h3(fac_df, resolution=resolution, valid_cells=valid_cells)

    road_pts = con.execute(f"""
        SELECT n.lat, n.lon
        FROM ST_ReadOSM('{pbf_str}') n
        SEMI JOIN road_refs r ON n.id = r.ref_id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()
    con.close()

    road_df = pd.DataFrame({
        "h3": grid["h3"],
        "dist_road_km": np.round(nearest_site_km(grid, road_pts), 3),
    })
    return facilities_h3, road_df


def format_place_label(
    place_name: str | None,
    place_type: str | None = None,
    place_dist_km: float | None = None,
) -> str | None:
    """Format a human-readable locality string like 'Harran (Town, 1.8 km)'."""
    if not place_name:
        return None
    kind = PLACE_TYPE_LABELS.get(str(place_type or "").lower(), str(place_type or "").title())
    parts: list[str] = []
    if kind:
        parts.append(kind)
    if place_dist_km is not None and np.isfinite(place_dist_km):
        parts.append(f"{float(place_dist_km):.1f} km")
    return f"{place_name} ({', '.join(parts)})" if parts else str(place_name)


def match_nearest_places(grid: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    """Assign each grid cell to its nearest named Turkish settlement using BallTree haversine."""
    from sklearn.neighbors import BallTree

    from .features import EARTH_R_KM

    if grid.empty or places.empty:
        return pd.DataFrame(columns=OSM_PLACE_COLUMNS)
    valid = places.dropna(subset=["lat", "lon", "name"]).copy()
    valid["name"] = valid["name"].astype(str).str.strip()
    valid = valid[valid["name"] != ""].reset_index(drop=True)
    # Exclude industrial park place nodes (e.g. "1. Organize Sanayi Bölgesi") so nearby villages keep real names
    non_ind = valid[~valid["name"].str.contains(NON_RESIDENTIAL_NAME_RE, regex=True)]
    if not non_ind.empty:
        valid = non_ind.reset_index(drop=True)
    if valid.empty:
        return pd.DataFrame(columns=OSM_PLACE_COLUMNS)

    tree = BallTree(np.radians(valid[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
    dist_rad, idx = tree.query(np.radians(grid[["lat", "lon"]].to_numpy(dtype=float)), k=1)
    nearest = idx[:, 0]
    return pd.DataFrame({
        "h3": grid["h3"].to_numpy(),
        "place_name": valid["name"].iloc[nearest].to_numpy(),
        "place_type": valid["place"].iloc[nearest].to_numpy(),
        "place_dist_km": np.round(dist_rad[:, 0] * EARTH_R_KM, 2),
    })


def extract_osm_places(pbf_path: Path, grid: pd.DataFrame) -> pd.DataFrame:
    """Extract named cities, towns, districts, villages & hamlets from Turkey .osm.pbf."""
    pbf_str = str(pbf_path)
    pl_list = ", ".join(f"'{p}'" for p in PLACE_TYPES)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    places_df = con.execute(f"""
        SELECT lat, lon, tags['name'] AS name, tags['place'] AS place
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node'
          AND lat IS NOT NULL AND lon IS NOT NULL
          AND tags['place'] IN ({pl_list})
          AND tags['name'] IS NOT NULL
          AND length(trim(tags['name'])) > 0
    """).df()
    con.close()
    return match_nearest_places(grid, places_df)


def extract_osm_places_and_distances(pbf_path: Path, grid: pd.DataFrame) -> pd.DataFrame:
    """Extract nearest named settlement plus distances (km) to nearest town and nearest city."""
    pbf_str = str(pbf_path)
    pl_list = ", ".join(f"'{p}'" for p in PLACE_TYPES)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    places_df = con.execute(f"""
        SELECT lat, lon, tags['name'] AS name, tags['place'] AS place
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node'
          AND lat IS NOT NULL AND lon IS NOT NULL
          AND tags['place'] IN ({pl_list})
          AND tags['name'] IS NOT NULL
          AND length(trim(tags['name'])) > 0
    """).df()
    con.close()
    matched = match_nearest_places(grid, places_df)
    towns = places_df[places_df["place"].isin(["town", "city"])]
    cities = places_df[places_df["place"] == "city"]
    matched["dist_town_km"] = np.round(nearest_site_km(grid, towns), 3)
    matched["dist_city_km"] = np.round(nearest_site_km(grid, cities), 3)
    return matched


def build_facility_points_df(
    raw: pd.DataFrame,
    valid_cells_r9: set[str] | None = None,
) -> pd.DataFrame:
    """Normalize raw OSM facility rows into the canonical point table for map logo pins (H3 Res-9)."""
    if raw.empty:
        return pd.DataFrame(columns=OSM_FACILITY_POINT_COLUMNS)
    df = raw.dropna(subset=["lat", "lon", "amenity"]).copy()
    if df.empty:
        return pd.DataFrame(columns=OSM_FACILITY_POINT_COLUMNS)

    df["amenity"] = df["amenity"].astype(str).str.strip().str.lower()
    df = df[df["amenity"].isin(ALL_ANCHOR_TYPES)].copy()
    if df.empty:
        return pd.DataFrame(columns=OSM_FACILITY_POINT_COLUMNS)

    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    df["h3_r9"] = [h3.latlng_to_cell(la, lo, 9) for la, lo in zip(df["lat"], df["lon"])]
    if valid_cells_r9 is not None:
        df = df[df["h3_r9"].isin(valid_cells_r9)].copy()
    if df.empty:
        return pd.DataFrame(columns=OSM_FACILITY_POINT_COLUMNS)

    df["category"] = [amenity_to_category(a) for a in df["amenity"]]
    df["amenity_label"] = [AMENITY_LABELS.get(a, a.replace("_", " ").title()) for a in df["amenity"]]

    def _str_col(col_name: str) -> list[str]:
        if col_name not in df.columns:
            return [""] * len(df)
        return [
            "" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).strip()
            for v in df[col_name]
        ]

    raw_names = _str_col("name")
    df["has_name"] = [bool(n) for n in raw_names]
    df["name"] = [n if n else lbl for n, lbl in zip(raw_names, df["amenity_label"])]
    df["address"] = [
        format_osm_address(fa, st, hn, nb, sb, dt, ct)
        for fa, st, hn, nb, sb, dt, ct in zip(
            _str_col("addr_full"),
            _str_col("addr_street"),
            _str_col("addr_housenumber"),
            _str_col("addr_neighbourhood"),
            _str_col("addr_suburb"),
            _str_col("addr_district"),
            _str_col("addr_city"),
        )
    ]
    df["phone"] = _str_col("phone")
    df["website"] = _str_col("website")
    if "id" not in df.columns:
        df["id"] = [f"fac_{i}" for i in range(len(df))]
    else:
        df["id"] = df["id"].astype(str)

    # Deduplicate same-name/same-amenity node+way pairs in the same res-8 cell, keeping richest metadata
    df["_richness"] = (
        df["has_name"].astype(int) * 4
        + (df["address"] != "").astype(int) * 2
        + (df["phone"] != "").astype(int)
        + (df["website"] != "").astype(int)
    )
    df["_need_prio"] = [FACILITY_NEED_PRIORITY.get(a, 40) for a in df["amenity"]]
    df["_dedup_key"] = df["h3_r9"] + "|" + df["amenity"] + "|" + df["name"].str.lower()
    df = (
        df.sort_values(["_richness", "id"], ascending=[False, True])
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .sort_values(
            ["h3_r9", "_need_prio", "_richness", "category", "name"],
            ascending=[True, False, False, True, True],
        )
        .reset_index(drop=True)
    )
    return df[OSM_FACILITY_POINT_COLUMNS]


def extract_osm_facility_points(
    pbf_path: Path,
    valid_cells_r9: set[str] | None = None,
) -> pd.DataFrame:
    """Extract Turkish public institutions (schools, hospitals, civic) & commercial hubs (banks, malls, markets)."""
    pbf_str = str(pbf_path)
    am_list = ", ".join(f"'{a}'" for a in (ALL_PUBLIC_AMENITIES + COMMERCIAL_AMENITIES) if a != "government")
    shop_list = ", ".join(f"'{s}'" for s in COMMERCIAL_SHOPS)
    off_list = ", ".join(f"'{o}'" for o in GOVERNMENT_OFFICES)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    con.execute(f"""
        CREATE TEMP TABLE way_fac_meta AS
        SELECT
            'w' || CAST(id AS VARCHAR) AS id,
            refs[1] AS ref_id,
            CASE
                WHEN tags['amenity'] IN ({am_list}) THEN tags['amenity']
                WHEN tags['shop'] IN ({shop_list}) THEN tags['shop']
                ELSE 'government'
            END AS amenity,
            tags['name'] AS name,
            tags['addr:full'] AS addr_full,
            tags['addr:street'] AS addr_street,
            tags['addr:housenumber'] AS addr_housenumber,
            tags['addr:neighbourhood'] AS addr_neighbourhood,
            tags['addr:suburb'] AS addr_suburb,
            tags['addr:district'] AS addr_district,
            tags['addr:city'] AS addr_city,
            COALESCE(tags['phone'], tags['contact:phone']) AS phone,
            COALESCE(tags['website'], tags['contact:website']) AS website
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0
          AND (
              tags['amenity'] IN ({am_list})
              OR tags['shop'] IN ({shop_list})
              OR tags['office'] IN ({off_list})
          )
    """)

    node_pts = con.execute(f"""
        SELECT
            'n' || CAST(id AS VARCHAR) AS id,
            lat,
            lon,
            CASE
                WHEN tags['amenity'] IN ({am_list}) THEN tags['amenity']
                WHEN tags['shop'] IN ({shop_list}) THEN tags['shop']
                ELSE 'government'
            END AS amenity,
            tags['name'] AS name,
            tags['addr:full'] AS addr_full,
            tags['addr:street'] AS addr_street,
            tags['addr:housenumber'] AS addr_housenumber,
            tags['addr:neighbourhood'] AS addr_neighbourhood,
            tags['addr:suburb'] AS addr_suburb,
            tags['addr:district'] AS addr_district,
            tags['addr:city'] AS addr_city,
            COALESCE(tags['phone'], tags['contact:phone']) AS phone,
            COALESCE(tags['website'], tags['contact:website']) AS website
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node' AND lat IS NOT NULL AND lon IS NOT NULL
          AND (
              tags['amenity'] IN ({am_list})
              OR tags['shop'] IN ({shop_list})
              OR tags['office'] IN ({off_list})
          )
    """).df()

    way_pts = con.execute(f"""
        SELECT
            w.id,
            n.lat,
            n.lon,
            w.amenity,
            w.name,
            w.addr_full,
            w.addr_street,
            w.addr_housenumber,
            w.addr_neighbourhood,
            w.addr_suburb,
            w.addr_district,
            w.addr_city,
            w.phone,
            w.website
        FROM ST_ReadOSM('{pbf_str}') n
        JOIN way_fac_meta w ON n.id = w.ref_id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()
    con.close()

    raw = pd.concat([node_pts, way_pts], ignore_index=True)
    return build_facility_points_df(raw, valid_cells_r9=valid_cells_r9)


def _clean_polygons(polys: list[Polygon]) -> list[Polygon]:
    out: list[Polygon] = []
    for p in polys:
        if p is None or p.is_empty:
            continue
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 0:
            out.append(p)
    return out


def _overlap_shares(
    hex_ids: list[str],
    hex_polys: list[Polygon],
    hex_tree: STRtree,
    target_polys: list[Polygon],
) -> dict[str, float]:
    """Compute fraction [0, 1] of each touching H3 hex covered by the union of target polygons."""
    clean = _clean_polygons(target_polys)
    if not clean or not hex_polys:
        return {}
    # Group intersecting polygons per hex index via STRtree batch query (C++ GEOS)
    hits_by_hex: dict[int, list[Polygon]] = {}
    for poly in clean:
        idxs = hex_tree.query(poly, predicate="intersects")
        for idx in idxs:
            hits_by_hex.setdefault(int(idx), []).append(poly)

    shares: dict[str, float] = {}
    for h_idx, plist in hits_by_hex.items():
        h_poly = hex_polys[h_idx]
        h_area = h_poly.area
        if h_area <= 0:
            continue
        geom = plist[0] if len(plist) == 1 else unary_union(plist)
        inter = h_poly.intersection(geom)
        if not inter.is_empty:
            sh = min(1.0, max(0.0, float(inter.area / h_area)))
            if sh > 1e-4:
                shares[hex_ids[h_idx]] = round(sh, 4)
    return shares


def compute_landuse_shares_for_hexes(
    grid: pd.DataFrame,
    industrial_polys: list[Polygon],
    other_nonres_polys: list[Polygon],
    residential_polys: list[Polygon],
    ind_bldg_pts: pd.DataFrame | None = None,
    res_bldg_pts: pd.DataFrame | None = None,
    resolution: int = 8,
) -> pd.DataFrame:
    """Compute per-hex industrial/non-residential/residential overlap shares & building counts."""
    if grid.empty:
        return pd.DataFrame(columns=OSM_LANDUSE_COLUMNS)

    hex_ids = grid["h3"].astype(str).tolist()
    valid_cells = set(hex_ids)
    hex_polys = [
        Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(c)])
        for c in hex_ids
    ]
    hex_tree = STRtree(hex_polys)

    ind_clean = _clean_polygons(industrial_polys)
    other_clean = _clean_polygons(other_nonres_polys)
    res_clean = _clean_polygons(residential_polys)

    ind_shares = _overlap_shares(hex_ids, hex_polys, hex_tree, ind_clean)
    nonres_shares = _overlap_shares(hex_ids, hex_polys, hex_tree, ind_clean + other_clean)
    res_shares = _overlap_shares(hex_ids, hex_polys, hex_tree, res_clean)

    ind_b_counts: dict[str, int] = {}
    if ind_bldg_pts is not None and not ind_bldg_pts.empty:
        pts = ind_bldg_pts.dropna(subset=["lat", "lon"])
        cells = [h3.latlng_to_cell(float(la), float(lo), resolution) for la, lo in zip(pts["lat"], pts["lon"])]
        for c in cells:
            if c in valid_cells:
                ind_b_counts[c] = ind_b_counts.get(c, 0) + 1

    res_b_counts: dict[str, int] = {}
    if res_bldg_pts is not None and not res_bldg_pts.empty:
        pts = res_bldg_pts.dropna(subset=["lat", "lon"])
        cells = [h3.latlng_to_cell(float(la), float(lo), resolution) for la, lo in zip(pts["lat"], pts["lon"])]
        for c in cells:
            if c in valid_cells:
                res_b_counts[c] = res_b_counts.get(c, 0) + 1

    touched = sorted(
        set(ind_shares) | set(nonres_shares) | set(res_shares) | set(ind_b_counts) | set(res_b_counts)
    )
    if not touched:
        return pd.DataFrame(columns=OSM_LANDUSE_COLUMNS)

    return pd.DataFrame({
        "h3": touched,
        "industrial_share": [ind_shares.get(c, 0.0) for c in touched],
        "non_residential_share": [nonres_shares.get(c, 0.0) for c in touched],
        "residential_share": [res_shares.get(c, 0.0) for c in touched],
        "industrial_buildings_count": [ind_b_counts.get(c, 0) for c in touched],
        "residential_buildings_count": [res_b_counts.get(c, 0) for c in touched],
    })[OSM_LANDUSE_COLUMNS]


def classify_and_adjust_non_residential(df: pd.DataFrame) -> pd.DataFrame:
    """Flag purely industrial/non-residential hexes and correct phantom WorldPop factory population.

    WorldPop 2025 Constrained allocates district totals across satellite roof footprints, causing
    large factory/warehouse roofs in Organize Sanayi Bölgeleri (OSBs), ports, quarries, and airports
    to receive spurious residential population. This function preserves raw `worldpop_population`
    and computes residential-adjusted `population`, `pop_density_km2`, `log_population`, and
    `is_non_residential`.
    """
    out = df.copy()
    raw_pop = (
        out["worldpop_population"].fillna(0.0).to_numpy(dtype=float)
        if "worldpop_population" in out.columns
        else out["population"].fillna(0.0).to_numpy(dtype=float)
    )
    out["worldpop_population"] = np.round(raw_pop, 3)

    ind_sh = (
        out["industrial_share"].fillna(0.0).to_numpy(dtype=float)
        if "industrial_share" in out.columns
        else np.zeros(len(out), dtype=float)
    )
    non_res = (
        out["non_residential_share"].fillna(0.0).to_numpy(dtype=float)
        if "non_residential_share" in out.columns
        else ind_sh.copy()
    )
    non_res = np.maximum(non_res, ind_sh)
    res_sh = (
        out["residential_share"].fillna(0.0).to_numpy(dtype=float)
        if "residential_share" in out.columns
        else np.zeros(len(out), dtype=float)
    )
    ind_b = (
        out["industrial_buildings_count"].fillna(0).to_numpy(dtype=int)
        if "industrial_buildings_count" in out.columns
        else np.zeros(len(out), dtype=int)
    )
    res_b = (
        out["residential_buildings_count"].fillna(0).to_numpy(dtype=int)
        if "residential_buildings_count" in out.columns
        else np.zeros(len(out), dtype=int)
    )

    if "place_name" in out.columns:
        p_dist = (
            out["place_dist_km"].fillna(99.0).to_numpy(dtype=float)
            if "place_dist_km" in out.columns
            else np.zeros(len(out), dtype=float)
        )
        osb_name = (
            out["place_name"].fillna("").astype(str).str.contains(NON_RESIDENTIAL_NAME_RE, regex=True).to_numpy()
            & (p_dist <= 1.0)
        )
    else:
        osb_name = np.zeros(len(out), dtype=bool)

    is_non_res = (
        ((non_res >= 0.30) & (res_sh < 0.20) & (res_b < 15))
        | ((ind_sh >= 0.20) & (res_sh < 0.10) & (res_b < 10))
        | ((ind_b >= 5) & (res_b == 0) & (res_sh < 0.05))
        | (osb_name & (res_sh < 0.15) & (res_b < 10))
    )
    out["is_non_residential"] = is_non_res

    adj_pop = raw_pop.copy()
    # Mixed edge hexes with partial industrial footprint: keep only the non-industrial fraction
    mixed = (~is_non_res) & (non_res > 0.05) & (res_sh < 0.50)
    adj_pop[mixed] = raw_pop[mixed] * np.clip(1.0 - non_res[mixed], 0.15, 1.0)
    adj_pop[is_non_res] = 0.0

    out["population"] = np.round(adj_pop, 3)
    if "area_km2" in out.columns:
        area = np.maximum(out["area_km2"].fillna(0.105).to_numpy(dtype=float), 1e-6)
        out["pop_density_km2"] = out["population"] / area
    if "log_population" in out.columns:
        out["log_population"] = np.log1p(out["population"])
    return out


def extract_osm_landuse(
    pbf_path: Path,
    grid: pd.DataFrame,
    resolution: int = 9,
) -> pd.DataFrame:
    """Extract industrial, non-residential, and residential land-use overlaps from Turkey .osm.pbf.

    Handles both closed OSM ways AND multipolygon relations (such as large Organize Sanayi Bölgeleri)
    plus industrial vs residential building footprints in memory-efficient DuckDB passes.
    """
    pbf_str = str(pbf_path)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    nonres_lu_sql = ", ".join(f"'{x}'" for x in NON_RESIDENTIAL_LANDUSE)
    nonres_ae_sql = ", ".join(f"'{x}'" for x in NON_RESIDENTIAL_AEROWAY)
    ind_b_sql = ", ".join(f"'{x}'" for x in INDUSTRIAL_BUILDINGS)
    res_b_sql = ", ".join(f"'{x}'" for x in RESIDENTIAL_BUILDINGS)

    # 1) Relations (multipolygons): e.g., Diyarbakır Organize Sanayi Bölgesi (relation 8360606)
    rel_df = con.execute(f"""
        SELECT
            id AS rel_id,
            CASE
                WHEN tags['landuse'] = 'industrial' OR tags['industrial'] IS NOT NULL
                     OR (COALESCE(tags['landuse'], '') <> 'residential' AND (
                         lower(COALESCE(tags['name'], '')) LIKE '%organize sanayi%'
                         OR lower(COALESCE(tags['name'], '')) LIKE '%sanayi sitesi%'
                         OR lower(COALESCE(tags['name'], '')) LIKE '%sanayi bölgesi%'
                     )) THEN 'industrial'
                WHEN tags['landuse'] IN ({nonres_lu_sql})
                     OR tags['aeroway'] IN ({nonres_ae_sql})
                     OR tags['military'] IS NOT NULL THEN 'other_nonres'
                WHEN tags['landuse'] = 'residential' THEN 'residential'
                ELSE NULL
            END AS zone_cat,
            refs,
            ref_roles,
            ref_types
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'relation'
          AND len(refs) > 0
          AND (
              tags['landuse'] IN ({nonres_lu_sql}, 'residential')
              OR tags['aeroway'] IN ({nonres_ae_sql})
              OR tags['industrial'] IS NOT NULL
              OR tags['military'] IS NOT NULL
              OR lower(COALESCE(tags['name'], '')) LIKE '%organize sanayi%'
              OR lower(COALESCE(tags['name'], '')) LIKE '%sanayi sitesi%'
          )
    """).df()

    rel_way_map: dict[int, list[tuple[int, str]]] = {}
    needed_rel_ways: set[int] = set()
    for row in rel_df.itertuples(index=False):
        if not row.zone_cat:
            continue
        refs = list(row.refs)
        roles = list(row.ref_roles) if row.ref_roles is not None else [""] * len(refs)
        types = list(row.ref_types) if row.ref_types is not None else [1] * len(refs)
        for wid, role, rtype in zip(refs, roles, types):
            if int(rtype) == 1 and str(role or "") in {"outer", ""}:
                wid_int = int(wid)
                needed_rel_ways.add(wid_int)
                rel_way_map.setdefault(wid_int, []).append((int(row.rel_id), str(row.zone_cat)))

    # 2) Direct closed ways + relation member ways
    con.execute("CREATE TEMP TABLE rel_way_ids (id BIGINT)")
    if needed_rel_ways:
        con.register("_rw_df", pd.DataFrame({"id": sorted(needed_rel_ways)}))
        con.execute("INSERT INTO rel_way_ids SELECT id FROM _rw_df")

    ways_df = con.execute(f"""
        SELECT
            w.id AS way_id,
            CASE
                WHEN w.tags['landuse'] = 'industrial' OR w.tags['industrial'] IS NOT NULL
                     OR (COALESCE(w.tags['landuse'], '') <> 'residential' AND (
                         lower(COALESCE(w.tags['name'], '')) LIKE '%organize sanayi%'
                         OR lower(COALESCE(w.tags['name'], '')) LIKE '%sanayi sitesi%'
                         OR lower(COALESCE(w.tags['name'], '')) LIKE '%sanayi bölgesi%'
                     )) THEN 'industrial'
                WHEN w.tags['landuse'] IN ({nonres_lu_sql})
                     OR w.tags['aeroway'] IN ({nonres_ae_sql})
                     OR w.tags['military'] IS NOT NULL THEN 'other_nonres'
                WHEN w.tags['landuse'] = 'residential' THEN 'residential'
                ELSE NULL
            END AS direct_cat,
            w.refs
        FROM ST_ReadOSM('{pbf_str}') w
        WHERE w.kind = 'way'
          AND len(w.refs) >= 2
          AND (
              w.id IN (SELECT id FROM rel_way_ids)
              OR (
                  len(w.refs) >= 4 AND w.refs[1] = w.refs[len(w.refs)] AND (
                      w.tags['landuse'] IN ({nonres_lu_sql}, 'residential')
                      OR w.tags['aeroway'] IN ({nonres_ae_sql})
                      OR w.tags['industrial'] IS NOT NULL
                      OR w.tags['military'] IS NOT NULL
                      OR lower(COALESCE(w.tags['name'], '')) LIKE '%organize sanayi%'
                      OR lower(COALESCE(w.tags['name'], '')) LIKE '%sanayi sitesi%'
                  )
              )
          )
    """).df()

    # 3) Building centroid refs (industrial vs residential)
    bldg_df = con.execute(f"""
        SELECT
            refs[1] AS ref_id,
            CASE
                WHEN tags['building'] IN ({ind_b_sql}) THEN 'ind'
                ELSE 'res'
            END AS b_kind
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0
          AND tags['building'] IN ({ind_b_sql}, {res_b_sql})
    """).df()

    # 4) Single streaming node resolution for all polygon vertices + building centroids
    poly_nids: set[int] = set()
    for refs in ways_df["refs"]:
        poly_nids.update(int(x) for x in refs)
    all_nids = sorted(poly_nids | set(int(x) for x in bldg_df["ref_id"].dropna().unique()))

    con.register("_need_nodes", pd.DataFrame({"id": all_nids}))
    nodes_df = con.execute(f"""
        SELECT n.id, n.lat, n.lon
        FROM ST_ReadOSM('{pbf_str}') n
        SEMI JOIN _need_nodes k ON n.id = k.id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()
    con.close()

    coord_map: dict[int, tuple[float, float]] = dict(
        zip(nodes_df["id"].astype(int), zip(nodes_df["lon"].astype(float), nodes_df["lat"].astype(float)))
    )

    ind_polys: list[Polygon] = []
    other_polys: list[Polygon] = []
    res_polys: list[Polygon] = []
    rel_lines: dict[tuple[int, str], list[LineString]] = {}

    def _add_poly(cat: str, poly: Polygon) -> None:
        if cat == "industrial":
            ind_polys.append(poly)
        elif cat == "other_nonres":
            other_polys.append(poly)
        elif cat == "residential":
            res_polys.append(poly)

    for row in ways_df.itertuples(index=False):
        pts = [coord_map[int(nid)] for nid in row.refs if int(nid) in coord_map]
        if len(pts) < 2:
            continue
        if row.direct_cat and len(pts) >= 4 and pts[0] == pts[-1]:
            _add_poly(str(row.direct_cat), Polygon(pts))
        wid = int(row.way_id)
        if wid in rel_way_map:
            for rel_id, r_cat in rel_way_map[wid]:
                if len(pts) >= 4 and pts[0] == pts[-1]:
                    _add_poly(r_cat, Polygon(pts))
                else:
                    rel_lines.setdefault((rel_id, r_cat), []).append(LineString(pts))

    # Stitch multi-segment relation rings (e.g., 3-way outer boundaries of Turkish OSBs)
    for (_, r_cat), segs in rel_lines.items():
        for poly in polygonize(segs):
            _add_poly(r_cat, poly)

    # Resolve building centroids
    ind_pts_rows = [
        (coord_map[int(nid)][1], coord_map[int(nid)][0])
        for nid in bldg_df.loc[bldg_df["b_kind"] == "ind", "ref_id"]
        if int(nid) in coord_map
    ]
    res_pts_rows = [
        (coord_map[int(nid)][1], coord_map[int(nid)][0])
        for nid in bldg_df.loc[bldg_df["b_kind"] == "res", "ref_id"]
        if int(nid) in coord_map
    ]
    ind_bldg_pts = pd.DataFrame(ind_pts_rows, columns=["lat", "lon"])
    res_bldg_pts = pd.DataFrame(res_pts_rows, columns=["lat", "lon"])

    return compute_landuse_shares_for_hexes(
        grid=grid,
        industrial_polys=ind_polys,
        other_nonres_polys=other_polys,
        residential_polys=res_polys,
        ind_bldg_pts=ind_bldg_pts,
        res_bldg_pts=res_bldg_pts,
        resolution=resolution,
    )


_NON_MOBILE_MAST_OPS = ("trt", "tcdd", "afad", "meteoroloji", "orman", "dsi", "teias", "teiaş", "jandarma", "polis")


def _normalize_mast_operator(raw_op: str | None) -> str | None:
    """Normalize OSM telecom mast operator tag to Turkcell | Vodafone | Türk Telekom | Shared / ULAK."""
    if raw_op is None or (isinstance(raw_op, float) and np.isnan(raw_op)):
        return "Shared / ULAK"
    s = str(raw_op).strip()
    if not s:
        return "Shared / ULAK"
    low = s.lower()
    if any(skip in low for skip in _NON_MOBILE_MAST_OPS):
        return None
    if "turkcell" in low or "türkcell" in low:
        return "Turkcell"
    if "vodafone" in low:
        return "Vodafone"
    if "telekom" in low or "avea" in low or low == "tt":
        return "Türk Telekom"
    return "Shared / ULAK"


def extract_osm_telecom_masts(pbf_path: Path) -> pd.DataFrame:
    """Extract physically surveyed mobile telecom masts (incl. ULAK rural 4.5G stations) from Turkey .osm.pbf."""
    pbf_str = str(pbf_path)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    raw = con.execute(f"""
        SELECT
            id,
            lat,
            lon,
            tags['operator'] AS raw_op,
            tags['name'] AS name,
            tags['man_made'] AS man_made,
            tags['tower:type'] AS tower_type
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node'
          AND lat IS NOT NULL AND lon IS NOT NULL
          AND (
              (tags['man_made'] = 'mast' AND tags['tower:type'] = 'communication')
              OR tags['man_made'] = 'communications_tower'
              OR tags['tower:type'] = 'communication'
              OR tags['telecom'] IN ('antenna', 'tower', 'base_station')
          )
    """).df()
    con.close()
    if raw.empty:
        return pd.DataFrame(columns=[
            "radio", "mcc", "net", "area", "cell", "lon", "lat",
            "range", "samples", "sectors", "updated", "operator", "source",
        ])

    ops = [_normalize_mast_operator(v) for v in raw["raw_op"]]
    raw["operator"] = ops
    raw = raw.dropna(subset=["operator"]).reset_index(drop=True)
    # Also drop obvious TV/radio broadcast towers by name
    name_low = raw["name"].fillna("").astype(str).str.lower()
    broadcast_re = r"(?:trt|radyo|televizyon|verici\s+istasyonu|tv\s+kulesi)"
    raw = raw[~name_low.str.contains(broadcast_re, regex=True)].reset_index(drop=True)

    is_ulak = raw["raw_op"].fillna("").astype(str).str.lower().str.contains("ulak")
    return pd.DataFrame({
        "radio": "LTE",
        "mcc": 286,
        "net": 0,
        "area": 0,
        "cell": raw["id"].astype(np.int64),
        "lon": np.round(raw["lon"].astype(float), 5),
        "lat": np.round(raw["lat"].astype(float), 5),
        "range": 2500,
        "samples": 1,
        "sectors": 1,
        "updated": 0,
        "operator": raw["operator"].astype(str),
        "source": np.where(is_ulak, "OSM Surveyed Mast (ULAK 4.5G)", "OSM Surveyed Mast"),
    })


def extract_osm_urban_density(
    pbf_path: Path,
    grid: pd.DataFrame,
    resolution: int = 9,
) -> pd.DataFrame:
    """Extract per-hex OSM building count, road-network density, and commercial POI count.

    Uses single-pass semi-joins over Turkey .osm.pbf (zero external downloads).
    """
    pbf_str = str(pbf_path)
    valid_cells = set(grid["h3"].astype(str))
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    # 1) All building ways (refs[1] centroid proxy)
    con.execute(f"""
        CREATE TEMP TABLE all_bldg_refs AS
        SELECT refs[1] AS ref_id
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0 AND tags['building'] IS NOT NULL
    """)

    # 2) All navigable road ways (start + midpoint nodes -> proportional to road network length/density)
    road_types_a = (
        "'motorway','trunk','primary','secondary','tertiary',"
        "'residential','unclassified','living_street','service'"
    )
    road_types_b = (
        "'motorway','trunk','primary','secondary','tertiary',"
        "'residential','unclassified','living_street'"
    )
    con.execute(f"""
        CREATE TEMP TABLE all_road_refs AS
        SELECT refs[1] AS ref_id FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0 AND tags['highway'] IN ({road_types_a})
        UNION ALL
        SELECT refs[CAST((len(refs) + 1) / 2 AS INTEGER)] AS ref_id FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 2 AND tags['highway'] IN ({road_types_b})
    """)

    # 3) Commercial / economic activity POIs (shops, banks, cafes, offices, hotels, markets)
    comm_nodes = con.execute(f"""
        SELECT lat, lon
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node' AND lat IS NOT NULL AND lon IS NOT NULL
          AND (
              tags['shop'] IS NOT NULL
              OR tags['office'] IS NOT NULL
              OR tags['amenity'] IN ('bank','atm','restaurant','cafe','fuel','marketplace','fast_food','hotel')
              OR tags['tourism'] IN ('hotel','motel','guest_house')
          )
    """).df()

    # Resolve building + road node refs in one unified streaming node pass
    con.execute("""
        CREATE TEMP TABLE uniq_density_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT ref_id FROM all_bldg_refs
            UNION ALL
            SELECT ref_id FROM all_road_refs
        )
    """)
    _nodes = con.execute(f"""
        SELECT n.id, n.lat, n.lon
        FROM ST_ReadOSM('{pbf_str}') n
        SEMI JOIN uniq_density_refs r ON n.id = r.ref_id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()

    bldg_pts = con.execute("""
        SELECT n.lat, n.lon FROM all_bldg_refs b JOIN _nodes n ON b.ref_id = n.id
    """).df()
    road_pts = con.execute("""
        SELECT n.lat, n.lon FROM all_road_refs r JOIN _nodes n ON r.ref_id = n.id
    """).df()
    con.close()

    def _count_per_hex(pts_df: pd.DataFrame) -> dict[str, int]:
        if pts_df.empty:
            return {}
        counts: dict[str, int] = {}
        for la, lo in zip(pts_df["lat"].to_numpy(dtype=float), pts_df["lon"].to_numpy(dtype=float)):
            c = h3.latlng_to_cell(la, lo, resolution)
            if c in valid_cells:
                counts[c] = counts.get(c, 0) + 1
        return counts

    b_cnt = _count_per_hex(bldg_pts)
    r_cnt = _count_per_hex(road_pts)
    c_cnt = _count_per_hex(comm_nodes)

    return pd.DataFrame({
        "h3": grid["h3"].astype(str),
        "osm_building_count": [b_cnt.get(c, 0) for c in grid["h3"].astype(str)],
        "osm_road_segments": [r_cnt.get(c, 0) for c in grid["h3"].astype(str)],
        "commercial_poi_count": [c_cnt.get(c, 0) for c in grid["h3"].astype(str)],
    })


def extract_osm_corridors(
    pbf_path: Path,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """Extract distances (km) to OSM power grid, railway, motorway/trunk & telecom corridor nodes.

    Uses memory-safe semi-joins over Turkey's cached `.osm.pbf` (zero external downloads).
    """
    pbf_str = str(pbf_path)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    # Collect start + midpoint node refs for power lines, railways, and motorways/trunks
    con.execute(f"""
        CREATE TEMP TABLE pwr_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT refs[1] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 0 AND tags['power'] IN ('line','minor_line','substation','plant')
            UNION ALL
            SELECT refs[CAST((len(refs) + 1) / 2 AS INTEGER)] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 1 AND tags['power'] IN ('line','minor_line','substation','plant')
        )
    """)
    con.execute(f"""
        CREATE TEMP TABLE rail_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT refs[1] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 0 AND tags['railway'] IN ('rail','light_rail','subway','tram')
            UNION ALL
            SELECT refs[CAST((len(refs) + 1) / 2 AS INTEGER)] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 1 AND tags['railway'] IN ('rail','light_rail','subway','tram')
        )
    """)
    con.execute(f"""
        CREATE TEMP TABLE mway_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT refs[1] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 0 AND tags['highway'] IN ('motorway','trunk')
            UNION ALL
            SELECT refs[CAST((len(refs) + 1) / 2 AS INTEGER)] AS ref_id FROM ST_ReadOSM('{pbf_str}')
            WHERE kind = 'way' AND len(refs) > 1 AND tags['highway'] IN ('motorway','trunk')
        )
    """)
    con.execute(f"""
        CREATE TEMP TABLE tel_refs AS
        SELECT DISTINCT refs[1] AS ref_id FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'way' AND len(refs) > 0
          AND (tags['telecom'] IS NOT NULL OR tags['man_made'] IN ('mast','communications_tower'))
    """)

    # Single unified node pass for all way refs + direct corridor nodes
    con.execute("""
        CREATE TEMP TABLE all_corr_refs AS
        SELECT DISTINCT ref_id FROM (
            SELECT ref_id FROM pwr_refs
            UNION ALL SELECT ref_id FROM rail_refs
            UNION ALL SELECT ref_id FROM mway_refs
            UNION ALL SELECT ref_id FROM tel_refs
        )
    """)
    _way_nodes = con.execute(f"""
        SELECT n.id, n.lat, n.lon
        FROM ST_ReadOSM('{pbf_str}') n
        SEMI JOIN all_corr_refs r ON n.id = r.ref_id
        WHERE n.kind = 'node' AND n.lat IS NOT NULL AND n.lon IS NOT NULL
    """).df()

    direct_nodes = con.execute(f"""
        SELECT
            lat,
            lon,
            CASE WHEN tags['power'] IN ('tower','substation','plant') THEN 1 ELSE 0 END AS is_pwr,
            CASE WHEN tags['telecom'] IS NOT NULL OR tags['man_made'] IN ('mast','communications_tower')
                 THEN 1 ELSE 0 END AS is_tel
        FROM ST_ReadOSM('{pbf_str}')
        WHERE kind = 'node' AND lat IS NOT NULL AND lon IS NOT NULL
          AND (
              tags['power'] IN ('tower','substation','plant')
              OR tags['telecom'] IS NOT NULL
              OR tags['man_made'] IN ('mast','communications_tower')
          )
    """).df()

    pwr_way = con.execute("SELECT n.lat, n.lon FROM pwr_refs r JOIN _way_nodes n ON r.ref_id = n.id").df()
    rail_way = con.execute("SELECT n.lat, n.lon FROM rail_refs r JOIN _way_nodes n ON r.ref_id = n.id").df()
    mway_way = con.execute("SELECT n.lat, n.lon FROM mway_refs r JOIN _way_nodes n ON r.ref_id = n.id").df()
    tel_way = con.execute("SELECT n.lat, n.lon FROM tel_refs r JOIN _way_nodes n ON r.ref_id = n.id").df()
    con.close()

    pwr_pts = pd.concat([pwr_way, direct_nodes.loc[direct_nodes["is_pwr"] == 1, ["lat", "lon"]]], ignore_index=True)
    tel_pts = pd.concat([tel_way, direct_nodes.loc[direct_nodes["is_tel"] == 1, ["lat", "lon"]]], ignore_index=True)

    return pd.DataFrame({
        "h3": grid["h3"].astype(str),
        "dist_power_line_km": np.round(nearest_site_km(grid, pwr_pts), 3),
        "dist_railway_km": np.round(nearest_site_km(grid, rail_way), 3),
        "dist_motorway_km": np.round(nearest_site_km(grid, mway_way), 3),
        "dist_telecom_node_km": np.round(nearest_site_km(grid, tel_pts), 3),
    })
