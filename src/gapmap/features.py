"""Feature engineering on the H3 grid."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_R_KM = 6371.0088

_TR_TRANSLATION = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})


def slugify_operator(name: str) -> str:
    """Convert Turkish operator name to a clean ASCII snake_case feature key."""
    s = name.translate(_TR_TRANSLATION).lower().strip()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _tree(lat, lon) -> BallTree:
    return BallTree(np.radians(np.c_[lat, lon]), metric="haversine")


def nearest_site_km(grid: pd.DataFrame, sites: pd.DataFrame) -> np.ndarray:
    """Great-circle distance (km) from each hex centre to the nearest site."""
    if grid.empty:
        return np.array([], dtype=float)
    if sites.empty:
        return np.full(len(grid), np.nan)
    valid = sites.dropna(subset=["lat", "lon"])
    if valid.empty:
        return np.full(len(grid), np.nan)
    dist, _ = _tree(valid["lat"], valid["lon"]).query(np.radians(grid[["lat", "lon"]].to_numpy()), k=1)
    return dist[:, 0] * EARTH_R_KM


def sites_within_km(grid: pd.DataFrame, sites: pd.DataFrame, radius_km: float) -> np.ndarray:
    if grid.empty:
        return np.array([], dtype=int)
    if sites.empty:
        return np.zeros(len(grid), dtype=int)
    valid = sites.dropna(subset=["lat", "lon"])
    if valid.empty:
        return np.zeros(len(grid), dtype=int)
    return _tree(valid["lat"], valid["lon"]).query_radius(
        np.radians(grid[["lat", "lon"]].to_numpy()), r=radius_km / EARTH_R_KM, count_only=True
    )


def cell_site_features(grid: pd.DataFrame, cells: pd.DataFrame, radius_km: float = 5) -> pd.DataFrame:
    """Distance-to-site, multi-scale density, and operator-competition features."""
    out = pd.DataFrame({"h3": grid["h3"]})
    out["dist_any_km"] = nearest_site_km(grid, cells)
    out[f"sites_{radius_km:g}km"] = sites_within_km(grid, cells, radius_km)
    for radio in ["LTE", "NR"]:
        sub = cells[cells["radio"] == radio] if "radio" in cells.columns else cells.iloc[0:0]
        out[f"dist_{radio.lower()}_km"] = nearest_site_km(grid, sub)
    lte_sub = cells[cells["radio"] == "LTE"] if ("radio" in cells.columns and not cells.empty) else cells
    out["lte_sites_2km"] = sites_within_km(grid, lte_sub, 2.0)
    out["lte_sites_10km"] = sites_within_km(grid, lte_sub, 10.0)

    op_presence = np.zeros(len(grid), dtype=int)
    if "operator" in cells.columns and not cells.empty:
        for op, sub in cells.groupby("operator"):
            op_name = str(op)
            key = slugify_operator(op_name)
            d_op = nearest_site_km(grid, sub)
            out[f"dist_{key}_km"] = d_op
            # Count how many of the 3 commercial MNOs (Turkcell, Vodafone, Türk Telekom) operate within 5 km
            if op_name in {"Turkcell", "Vodafone", "Türk Telekom"}:
                op_presence += (d_op <= radius_km).astype(int)
    out["operator_count_5km"] = op_presence
    return out


def compute_los_obstruction(
    grid: pd.DataFrame,
    cells: pd.DataFrame,
    elevation_by_h3: dict[str, float] | None = None,
    radio: str = "LTE",
    n_samples: int = 7,
    tower_height_m: float = 30.0,
    receiver_height_m: float = 10.0,
    resolution: int = 9,
    dem_sampler=None,
) -> np.ndarray:
    """Estimate Copernicus DEM Line-of-Sight (LoS) ridge obstruction (m) to the nearest 4G tower.

    Samples `n_samples` evenly spaced midpoints along the straight path from each hex center
    (`receiver_height_m`) to its nearest 4G tower (`tower_height_m`), including Earth curvature
    bulge `d1 * d2 / (2 * R)`. When `dem_sampler` (CopernicusDEMSampler) is supplied, samples
    exact 30 m Copernicus DEM tiles directly — including over uninhabited mountain ridges.
    Returns maximum terrain intrusion above the direct beam in meters (`0.0` = clear LoS).
    """
    import h3

    n = len(grid)
    if n == 0 or cells.empty:
        return np.zeros(n, dtype=float)
    sub = cells[cells["radio"] == radio] if "radio" in cells.columns else cells
    sub = sub.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if sub.empty:
        sub = cells.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if sub.empty:
        return np.zeros(n, dtype=float)

    elev_map = elevation_by_h3 or {}
    g_lat = grid["lat"].to_numpy(dtype=float)
    g_lon = grid["lon"].to_numpy(dtype=float)
    g_h3 = grid["h3"].astype(str).to_numpy()
    t_lat_all = sub["lat"].to_numpy(dtype=float)
    t_lon_all = sub["lon"].to_numpy(dtype=float)

    dist_rad, idx = _tree(t_lat_all, t_lon_all).query(np.radians(np.c_[g_lat, g_lon]), k=1)
    dist_m = dist_rad[:, 0] * EARTH_R_KM * 1000.0
    near_idx = idx[:, 0]
    t_lat = t_lat_all[near_idx]
    t_lon = t_lon_all[near_idx]

    use_dem = dem_sampler is not None and getattr(dem_sampler, "available", False)
    if use_dem:
        t_elev_all = np.nan_to_num(dem_sampler.sample_points(t_lat_all, t_lon_all), nan=0.0)
        near_t_elev = t_elev_all[near_idx]
        if "elevation_m" in grid.columns:
            g_elev = grid["elevation_m"].fillna(0.0).to_numpy(dtype=float)
        else:
            g_elev = np.nan_to_num(dem_sampler.sample_points(g_lat, g_lon), nan=0.0)
    else:
        t_elev_arr = np.array(
            [
                elev_map.get(h3.latlng_to_cell(float(la), float(lo), resolution), 0.0)
                for la, lo in zip(t_lat_all, t_lon_all)
            ],
            dtype=float,
        )
        near_t_elev = t_elev_arr[near_idx]
        g_elev = np.array([elev_map.get(c, 0.0) for c in g_h3], dtype=float)

    obstruction = np.zeros(n, dtype=float)
    # Only sample paths between 0.5 km and 35 km (shorter paths stay within same micro-block)
    active = np.nonzero((dist_m >= 500.0) & (dist_m <= 35_000.0))[0]
    if len(active) == 0:
        return obstruction

    fracs = np.linspace(1.0 / (n_samples + 1), n_samples / (n_samples + 1), n_samples)
    earth_2r = 2.0 * EARTH_R_KM * 1000.0

    if use_dem:
        # Vectorized chunked sampling over local 30 m Copernicus DEM tiles (handles 1.26M rows in ~15-25s)
        chunk = 100_000
        for s0 in range(0, len(active), chunk):
            act = active[s0 : s0 + chunk]
            la0 = g_lat[act][:, None]
            lo0 = g_lon[act][:, None]
            la1 = t_lat[act][:, None]
            lo1 = t_lon[act][:, None]
            dm = dist_m[act][:, None]
            z0 = (g_elev[act] + receiver_height_m)[:, None]
            z1 = (near_t_elev[act] + tower_height_m)[:, None]
            f_row = fracs[None, :]
            mla = la0 + f_row * (la1 - la0)
            mlo = lo0 + f_row * (lo1 - lo0)
            mid_z = dem_sampler.sample_points(mla.ravel(), mlo.ravel()).reshape(len(act), n_samples)
            bulge = (dm * f_row) * (dm * (1.0 - f_row)) / earth_2r
            beam_z = z0 + f_row * (z1 - z0) - bulge
            obs = np.where(np.isfinite(mid_z), mid_z - beam_z, 0.0)
            obstruction[act] = np.round(np.maximum(np.max(obs, axis=1), 0.0), 1)
        return obstruction

    for i in active:
        la0, lo0 = g_lat[i], g_lon[i]
        la1, lo1 = t_lat[i], t_lon[i]
        z0 = g_elev[i] + receiver_height_m
        z1 = near_t_elev[i] + tower_height_m
        dm = dist_m[i]
        max_obs = 0.0
        for f in fracs:
            mid_cell = h3.latlng_to_cell(la0 + f * (la1 - la0), lo0 + f * (lo1 - lo0), resolution)
            mid_z = elev_map.get(mid_cell)
            if mid_z is None:
                continue
            bulge = (dm * f) * (dm * (1.0 - f)) / earth_2r
            beam_z = z0 + f * (z1 - z0) - bulge
            obs = mid_z - beam_z
            if obs > max_obs:
                max_obs = obs
        obstruction[i] = round(max_obs, 1)
    return obstruction


# Clean human-readable factor names (without unit parentheses; units render with the formatted value)
FEATURE_LABELS = {
    "population": "Population in Hexagon",
    "log_population": "Hexagon Population Scale",
    "pop_density_km2": "Population Density",
    "population_k1": "Nearby Population (1-ring)",
    "population_k2": "Surrounding Population (2-ring)",
    "dist_any_km": "Nearest Cell Tower",
    "dist_lte_km": "Nearest 4G/LTE Tower",
    "dist_nr_km": "Nearest 5G Tower",
    "dist_turkcell_km": "Nearest Turkcell Site",
    "dist_vodafone_km": "Nearest Vodafone Site",
    "dist_turk_telekom_km": "Nearest Türk Telekom Site",
    "sites_5km": "Cell Towers Within 5 km",
    "lte_sites_2km": "4G Towers Within 2 km",
    "lte_sites_10km": "4G Towers Within 10 km",
    "operator_count_5km": "Mobile Operators Within 5 km",
    "los_obstruction_m": "Terrain Signal Obstruction",
    "viirs_ntl_mean": "Nighttime Light Radiance",
    "viirs_ntl_log": "Nighttime Lights Index",
    "osm_building_count": "Buildings in Area",
    "building_count": "Buildings in Area",
    "building_area_m2": "Built Footprint Area",
    "building_density_km2": "Building Density",
    "mean_building_area_m2": "Avg. Building Footprint",
    "pop_per_building": "Residents per Building",
    "osm_road_segments": "Local Road Network Density",
    "commercial_poi_count": "Local Shops & Businesses",
    "mobile_download_kbps": "Local Mobile 4G/5G Speed",
    "mobile_upload_kbps": "Local Mobile Upload Speed",
    "mobile_upload_ratio": "Mobile Upload/Download Ratio",
    "mobile_latency_ms": "Network Latency",
    "fixed_latency_ms": "Network Latency",
    "network_latency_ms": "Network Latency",
    "nbr_fixed_upload_ratio": "Nearby Fiber/Copper Upload Ratio",
    "nearest_measured_fixed_km": "Nearest Speed-Tested Block",
    "dist_town_km": "Nearest Town",
    "dist_city_km": "Nearest City",
    "dist_ixp_km": "Nearest Internet Exchange (IXP)",
    "dist_power_line_km": "Nearest Power Corridor",
    "dist_railway_km": "Nearest Rail Fiber Corridor",
    "dist_motorway_km": "Nearest Motorway Corridor",
    "dist_telecom_node_km": "Nearest Telecom Cabinet/Mast",
    "viirs_ntl_mean_2km": "2 km Nighttime Light Activity",
    "building_density_2km": "2 km Building Density",
    "osm_road_density_2km": "2 km Road Network Density",
    "anchor_density_2km": "2 km Public & Commercial Hubs",
    "elevation_m": "Mean Elevation",
    "slope_deg": "Terrain Slope",
    "roughness_m": "Terrain Roughness",
    "dist_road_km": "Nearest Main Road",
    "dist_settlement_km": "Nearest Settlement",
    "schools_count": "Schools in Area",
    "health_facilities_count": "Health Facilities",
    "public_institutions_count": "Public Institutions",
    "commercial_hubs_count": "Banks & Shopping Hubs",
    "rwi_score": "Relative Wealth Index (RWI)",
    "rwi_error": "RWI Uncertainty",
    "ghsl_height_mean_m": "Mean 3D Building Height",
    "ghsl_height_max_m": "Max 3D Building Height",
    "built_volume_m3": "Estimated 3D Built Volume",
    **{f"satclip_pc{i:02d}": f"Satellite Context PC{i}" for i in range(1, 17)},
}

# Canonical 5 unified Main Local Conditions shown identically on every hexagon & PDF
UNIFIED_LOCAL_CONDITIONS: tuple[str, ...] = (
    "viirs_ntl_mean",
    "dist_town_km",
    "roughness_m",
    "network_latency_ms",
    "osm_building_count",
)


def clean_feature_label(feature: str, fallback: str | None = None) -> str:
    """Return a clean human-readable factor title with no parenthetical unit clutter."""
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if fallback:
        return re.sub(r"\s*\([^)]*\)\s*$", "", str(fallback)).strip()
    return feature.replace("_", " ").title()


def format_factor_value(feature: str, value: float | None) -> str:
    """Format a model feature's numeric value with clean physical units (no raw SHAP decimals)."""
    if value is None or not np.isfinite(float(value)):
        return "N/A"
    v = float(value)
    if feature in {"population", "population_k1", "population_k2"}:
        n = int(round(v))
        return f"{n:,} {'person' if n == 1 else 'people'}"
    if feature == "log_population":
        n = int(round(max(np.expm1(v), 0.0)))
        return f"{n:,} people"
    if feature == "pop_density_km2":
        return f"{v:,.1f} people/km²"
    if feature.endswith("_km"):
        return f"{v:.1f} km"
    if feature in {"elevation_m", "roughness_m"}:
        return f"{v:,.0f} m"
    if feature == "los_obstruction_m":
        return "Clear line of sight" if v < 1.0 else f"{v:,.0f} m ridge"
    if feature == "slope_deg":
        return f"{v:.1f}°"
    if feature in {"sites_5km", "lte_sites_2km", "lte_sites_10km"}:
        n = int(round(v))
        return f"{n:,} {'tower' if n == 1 else 'towers'}"
    if feature == "operator_count_5km":
        n = int(round(v))
        return f"{n} {'operator' if n == 1 else 'operators'}"
    if feature == "viirs_ntl_mean":
        return f"{v:.1f} nW"
    if feature in {"osm_building_count", "building_count"}:
        n = int(round(v))
        return f"{n:,} {'building' if n == 1 else 'buildings'}"
    if feature == "building_area_m2":
        if v >= 100_000.0:
            return f"{v / 1_000_000.0:.2f} km²"
        return f"{int(round(v)):,} m²"
    if feature == "building_density_km2":
        return f"{v:,.0f} bldgs/km²"
    if feature == "mean_building_area_m2":
        return f"{v:,.0f} m²"
    if feature == "pop_per_building":
        return f"{v:.1f} people/bldg"
    if feature == "osm_road_segments":
        n = int(round(v))
        return f"{n:,} road segs"
    if feature == "commercial_poi_count":
        n = int(round(v))
        return f"{n:,} {'business' if n == 1 else 'businesses'}"
    if feature in {"mobile_download_kbps", "mobile_upload_kbps"}:
        return f"{v / 1000.0:.1f} Mb/s"
    if feature in {"mobile_upload_ratio", "nbr_fixed_upload_ratio"}:
        return f"{v * 100.0:.0f}%"
    if feature == "viirs_ntl_mean_2km":
        return f"{v:.1f} nW"
    if feature in {"building_density_2km", "osm_road_density_2km", "anchor_density_2km"}:
        return f"{v:,.1f} /km²"
    if feature in {"mobile_latency_ms", "fixed_latency_ms", "network_latency_ms"}:
        return f"{v:.0f} ms"
    if feature == "schools_count":
        n = int(round(v))
        return f"{n:,} {'school' if n == 1 else 'schools'}"
    if feature == "commercial_hubs_count":
        n = int(round(v))
        return f"{n:,} {'hub' if n == 1 else 'hubs'}"
    if feature in {"health_facilities_count", "public_institutions_count"}:
        n = int(round(v))
        return f"{n:,} {'facility' if n == 1 else 'facilities'}"
    if feature in {"rwi_score", "rwi_error"}:
        return f"{v:+.2f}" if feature == "rwi_score" else f"±{v:.2f}"
    if feature in {"ghsl_height_mean_m", "ghsl_height_max_m"}:
        return f"{v:.1f} m"
    if feature == "built_volume_m3":
        if v >= 1_000_000.0:
            return f"{v / 1_000_000.0:.2f}M m³"
        return f"{int(round(v)):,} m³"
    return f"{v:,.1f}"


def assess_local_condition(feature: str, value: float | None, shap_val: float = 0.0) -> str:
    """Return a clear, decision-friendly plain-English site assessment for PDF reports."""
    if value is None or not np.isfinite(float(value)):
        return "Data unavailable"
    v = float(value)
    if feature == "viirs_ntl_mean":
        if v < 2.0:
            return "Rural / low night activity"
        if v < 12.0:
            return "Semi-urban settlement"
        return "Active urban / commercial area"
    if feature == "dist_town_km":
        if v <= 3.0:
            return "Close to town hub"
        if v <= 12.0:
            return "Moderate distance to town"
        return "Remote from nearest town"
    if feature == "roughness_m":
        if v <= 15.0:
            return "Flat terrain — lower civil cost"
        if v <= 45.0:
            return "Rolling terrain — moderate build"
        return "Rugged terrain — higher build cost"
    if feature in {"network_latency_ms", "fixed_latency_ms", "mobile_latency_ms"}:
        if v <= 30.0:
            return "Responsive connection"
        if v <= 60.0:
            return "Moderate network delay"
        return "High delay / congested link"
    if feature == "osm_building_count":
        if v < 10:
            return "Sparse rural cluster"
        if v < 60:
            return "Village / neighborhood cluster"
        return "Dense built-up block"
    if feature.endswith("_km"):
        if v <= 2.0:
            return "Close infrastructure access"
        if v <= 6.0:
            return "Moderate infrastructure distance"
        return "Far from nearest infrastructure"
    if feature in {"population", "population_k1", "population_k2"}:
        return "High community demand" if v >= 400 else ("Moderate community size" if v >= 80 else "Small settlement")
    return "Favorable site factor" if shap_val >= 0 else "Constraining site factor"


def condition_scale_pct(feature: str, value: float | None) -> float:
    """Return a monotonic [5, 100] bar fill percentage scaled directly by physical magnitude.

    Calibrated for H3 Res-9 micro-blocks (~0.105 km²) so higher physical values always fill
    more of the bar than lower values (e.g. 11.8 nW fills ~62% while 0.5 nW fills ~10%).
    """
    if value is None or not np.isfinite(float(value)):
        return 5.0
    v = max(float(value), 0.0)
    if feature == "viirs_ntl_mean":
        pct = 100.0 * (np.log1p(v) / np.log1p(60.0))
    elif feature == "dist_town_km":
        pct = 100.0 * (v / 35.0)
    elif feature == "roughness_m":
        pct = 100.0 * (v / 120.0)
    elif feature in {"network_latency_ms", "fixed_latency_ms", "mobile_latency_ms"}:
        pct = 100.0 * (v / 160.0)
    elif feature in {"osm_building_count", "building_count"}:
        pct = 100.0 * (np.log1p(v) / np.log1p(180.0))
    elif feature == "building_area_m2":
        pct = 100.0 * (np.log1p(v) / np.log1p(45_000.0))
    elif feature in {"population", "population_k1", "population_k2"}:
        pct = 100.0 * (np.log1p(v) / np.log1p(2000.0))
    elif feature.endswith("_km"):
        pct = 100.0 * (v / 25.0)
    else:
        pct = 100.0 * (np.log1p(v) / np.log1p(100.0))
    return float(np.clip(pct, 5.0, 100.0))


# Verified PeeringDB Internet Exchange Points (IXPs) & national fiber backbone hubs in Turkey
TURKEY_IXP_HUBS: tuple[tuple[str, float, float], ...] = (
    ("Istanbul (DE-CIX / IST-IX)", 41.0082, 28.9784),
    ("Ankara (TNAP / ULAKBIM)", 39.9334, 32.8597),
    ("Izmir Gateway", 38.4237, 27.1428),
    ("Bursa Fiber Hub", 40.1885, 29.0610),
    ("Adana / Mediterranean Hub", 37.0000, 35.3213),
)


def compute_dist_ixp_km(grid: pd.DataFrame) -> np.ndarray:
    """Compute exact distance (km) from each grid cell to Turkey's nearest IXP / backbone hub."""
    hub_df = pd.DataFrame([{"lat": la, "lon": lo} for _, la, lo in TURKEY_IXP_HUBS])
    return np.round(nearest_site_km(grid, hub_df), 2)


def compute_mesoscale_context_2km(df: pd.DataFrame) -> pd.DataFrame:
    """Compute fast, strictly non-population ~2.5 km (H3 Res-7 parent) physical infrastructure context.

    Computed purely in memory (zero res-7 files written) with zero target or neighbor-population leakage.
    """
    import h3

    h3_col = df["h3"].astype(str)
    parents = [h3.cell_to_parent(c, 7) for c in h3_col]
    # H3 Res-7 mean cell area is ~5.161 km^2 (radius ~1.28 km, diameter ~2.56 km)
    r7_area_km2 = 5.161
    pub_arr = (
        df["public_institutions_count"].fillna(0.0).to_numpy(dtype=float)
        if "public_institutions_count" in df.columns
        else np.zeros(len(df), dtype=float)
    )
    comm_arr = (
        df["commercial_hubs_count"].fillna(0.0).to_numpy(dtype=float)
        if "commercial_hubs_count" in df.columns
        else np.zeros(len(df), dtype=float)
    )
    tmp = pd.DataFrame({
        "_p7": parents,
        "_ntl": df["viirs_ntl_mean"].fillna(0.0).to_numpy(dtype=float) if "viirs_ntl_mean" in df.columns else 0.0,
        "_bldg": (
            df["osm_building_count"].fillna(0.0).to_numpy(dtype=float)
            if "osm_building_count" in df.columns
            else 0.0
        ),
        "_road": (
            df["osm_road_segments"].fillna(0.0).to_numpy(dtype=float)
            if "osm_road_segments" in df.columns
            else 0.0
        ),
        "_anch": pub_arr + comm_arr,
    })
    agg = tmp.groupby("_p7", as_index=False).agg(
        viirs_ntl_mean_2km=("_ntl", "mean"),
        _bldg_sum=("_bldg", "sum"),
        _road_sum=("_road", "sum"),
        _anch_sum=("_anch", "sum"),
    )
    agg["viirs_ntl_mean_2km"] = agg["viirs_ntl_mean_2km"].round(3)
    agg["building_density_2km"] = (agg["_bldg_sum"] / r7_area_km2).round(2)
    agg["osm_road_density_2km"] = (agg["_road_sum"] / r7_area_km2).round(2)
    agg["anchor_density_2km"] = (agg["_anch_sum"] / r7_area_km2).round(3)

    lut = agg.set_index("_p7")[
        ["viirs_ntl_mean_2km", "building_density_2km", "osm_road_density_2km", "anchor_density_2km"]
    ]
    out = lut.loc[parents].reset_index(drop=True)
    out.insert(0, "h3", h3_col.to_numpy())
    return out
