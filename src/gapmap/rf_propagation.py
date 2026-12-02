"""Physics-based ITU-R / COST-231 Hata RF Propagation, Fresnel LoS & Terrain-Warped Signal Waves.

Computes realistic RSRP (dBm), Strong -> Weak signal tiers, 1st Fresnel zone clearance,
ITU-R P.526 single knife-edge diffraction loss over exact 30 m Copernicus DEM profiles,
and 72-azimuth terrain-warped RF coverage wave contour polygons in ~10-20 ms.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .features import EARTH_R_KM

SPEED_OF_LIGHT_M_S = 299_792_458.0
K_FACTOR_EARTH_RADIUS_M = (4.0 / 3.0) * EARTH_R_KM * 1000.0  # Standard radio k=4/3 Earth refraction

# RSRP thresholds (dBm) defining Strong -> Weak signal wave indicator tiers
RSRP_STRONG_DBM = -85.0
RSRP_GOOD_DBM = -95.0
RSRP_MODERATE_DBM = -105.0
RSRP_WEAK_DBM = -115.0

STATION_PROFILES: dict[str, dict[str, Any]] = {
    "macro_45g_low": {
        "key": "macro_45g_low",
        "label": "4.5G LTE-A Rural Macro (800/1800 MHz)",
        "short_label": "4.5G Rural Macro",
        "radio": "LTE-A 800/1800",
        "freq_mhz": 800.0,
        "eirp_dbm": 61.0,
        "mast_height_m": 35.0,
        "rx_height_m": 8.0,
        "max_radius_km": 10.5,
        "peak_mbps": 48.0,
        "capacity_boost_mbps": 14.0,
        "is_upgrade": False,
        "description": "Wide-area 800 MHz low-band coverage + 1800 MHz capacity for villages & rural valleys",
    },
    "macro_45g_mid": {
        "key": "macro_45g_mid",
        "label": "4.5G LTE-A Suburban/Town Macro (1800/2100 MHz)",
        "short_label": "4.5G Town Macro",
        "radio": "LTE-A 1800/2100",
        "freq_mhz": 1800.0,
        "eirp_dbm": 61.0,
        "mast_height_m": 30.0,
        "rx_height_m": 8.0,
        "max_radius_km": 6.8,
        "peak_mbps": 82.0,
        "capacity_boost_mbps": 24.0,
        "is_upgrade": False,
        "description": "High-capacity multi-sector 4.5G macro for district towns & improvement zones",
    },
    "macro_5g_nr": {
        "key": "macro_5g_nr",
        "label": "5G NR C-Band + 700 MHz Macro",
        "short_label": "5G NR Macro",
        "radio": "5G NR 3500/700",
        "freq_mhz": 2600.0,  # Effective blended C-band + 700 MHz anchor propagation
        "eirp_dbm": 63.5,
        "mast_height_m": 30.0,
        "rx_height_m": 8.0,
        "max_radius_km": 5.5,
        "peak_mbps": 165.0,
        "capacity_boost_mbps": 45.0,
        "is_upgrade": False,
        "description": "Ultra-fast 5G NR macro for dense towns, universities, malls, banks & fast-broadband upgrades",
    },
    "micro_rooftop": {
        "key": "micro_rooftop",
        "label": "Urban Rooftop / Microcell (2100 MHz)",
        "short_label": "Urban Microcell",
        "radio": "4.5G/5G Micro",
        "freq_mhz": 2100.0,
        "eirp_dbm": 52.5,
        "mast_height_m": 18.0,
        "rx_height_m": 6.0,
        "max_radius_km": 3.0,
        "peak_mbps": 72.0,
        "capacity_boost_mbps": 22.0,
        "is_upgrade": False,
        "description": "Compact lower-CAPEX rooftop microcell for localized urban/suburban capacity infill",
    },
    "fwa_microwave": {
        "key": "fwa_microwave",
        "label": "Remote Rural FWA + Microwave Mast (900 MHz)",
        "short_label": "Rural FWA + MW",
        "radio": "4.5G FWA 900",
        "freq_mhz": 900.0,
        "eirp_dbm": 60.5,
        "mast_height_m": 40.0,
        "rx_height_m": 10.0,
        "max_radius_km": 11.5,
        "peak_mbps": 32.0,
        "capacity_boost_mbps": 10.0,
        "is_upgrade": False,
        "description": "Tall mountain-grade FWA mast with microwave relay backhaul for remote off-fiber villages",
    },
    "upgrade_3g_to_45g": {
        "key": "upgrade_3g_to_45g",
        "label": "Existing 3G/2G Mast -> 4.5G/5G Modernization",
        "short_label": "3G/2G -> 4.5G Upgrade",
        "radio": "4.5G Low-Band RAN",
        "freq_mhz": 800.0,
        "eirp_dbm": 60.5,
        "mast_height_m": 34.0,
        "rx_height_m": 8.0,
        "max_radius_km": 9.5,
        "peak_mbps": 44.0,
        "capacity_boost_mbps": 15.0,
        "is_upgrade": True,
        "description": "Reuses existing legacy mast, power & lease — installs modern 800/1800 MHz 4.5G/5G RAN",
    },
    "upgrade_4g_ca_5g": {
        "key": "upgrade_4g_ca_5g",
        "label": "Existing 4G Mast -> 5G / Carrier Aggregation Upgrade",
        "short_label": "4G -> 5G/CA Upgrade",
        "radio": "4.5G CA / 5G NR",
        "freq_mhz": 1800.0,
        "eirp_dbm": 61.5,
        "mast_height_m": 32.0,
        "rx_height_m": 8.0,
        "max_radius_km": 7.2,
        "peak_mbps": 95.0,
        "capacity_boost_mbps": 28.0,
        "is_upgrade": True,
        "description": "Adds 5G NR / Carrier Aggregation & fiber backhaul capacity on an existing commercial tower",
    },
}


def get_station_profile(
    profile_key: str | None, mode: str = "new_site", existing_radio: str | None = None
) -> dict[str, Any]:
    """Resolve a canonical RF station profile dict from key, mode, and existing tower radio."""
    k = str(profile_key or "").strip().lower()
    if k in STATION_PROFILES:
        return dict(STATION_PROFILES[k])
    if mode == "upgrade_tower":
        rad = str(existing_radio or "").strip().upper()
        if rad in {"UMTS", "GSM"}:
            return dict(STATION_PROFILES["upgrade_3g_to_45g"])
        return dict(STATION_PROFILES["upgrade_4g_ca_5g"])
    return dict(STATION_PROFILES["macro_45g_low"])


def existing_tower_rf_profile(
    radio: str,
    station_class: str = "",
    est_height_m: float | None = None,
) -> dict[str, Any]:
    """Return the *current* (pre-upgrade) RF propagation parameters of an existing real station."""
    rad = str(radio or "LTE").strip().upper()
    sc = str(station_class or "").strip().lower()
    if rad == "NR" or sc == "macro_5g":
        base = dict(STATION_PROFILES["macro_5g_nr"])
    elif sc in {"macro_ulak", "macro_high"}:
        base = dict(STATION_PROFILES["macro_45g_low"])
    elif sc in {"micro_urban", "small_cell"}:
        base = dict(STATION_PROFILES["micro_rooftop"])
        if sc == "small_cell":
            base["eirp_dbm"] = 42.0
            base["mast_height_m"] = 12.0
            base["max_radius_km"] = 1.4
    elif rad == "UMTS":
        base = {
            "key": "existing_3g",
            "label": "Existing 3G UMTS Mast",
            "short_label": "3G UMTS",
            "radio": "UMTS",
            "freq_mhz": 2100.0,
            "eirp_dbm": 56.0,
            "mast_height_m": 32.0,
            "rx_height_m": 8.0,
            "max_radius_km": 6.0,
            "peak_mbps": 14.0,
            "capacity_boost_mbps": 4.0,
            "is_upgrade": False,
        }
    elif rad == "GSM":
        base = {
            "key": "existing_2g",
            "label": "Existing 2G GSM Mast",
            "short_label": "2G GSM",
            "radio": "GSM",
            "freq_mhz": 900.0,
            "eirp_dbm": 57.0,
            "mast_height_m": 35.0,
            "rx_height_m": 8.0,
            "max_radius_km": 9.0,
            "peak_mbps": 0.4,
            "capacity_boost_mbps": 0.0,
            "is_upgrade": False,
        }
    else:
        base = dict(STATION_PROFILES["macro_45g_mid"])

    if est_height_m is not None and math.isfinite(float(est_height_m)) and float(est_height_m) >= 8.0:
        base["mast_height_m"] = float(est_height_m)
    return base


def knife_edge_diffraction_db(nu: np.ndarray | float) -> np.ndarray:
    """ITU-R P.526 single knife-edge diffraction attenuation L_diff(nu) in dB."""
    v = np.asarray(nu, dtype=np.float64)
    inner = np.sqrt(np.maximum((v - 0.1) ** 2 + 1.0, 1e-9)) + (v - 0.1)
    loss = 6.9 + 20.0 * np.log10(np.maximum(inner, 1e-6))
    return np.where(v <= -0.78, 0.0, np.clip(loss, 0.0, 42.0))


def classify_signal_tier(rsrp_dbm: float, nu: float = -1.0) -> str:
    """Map RSRP (dBm) and Fresnel diffraction parameter to Strong -> Weak -> Blocked tier."""
    if rsrp_dbm < RSRP_WEAK_DBM or (nu > 2.4 and rsrp_dbm < -108.0):
        return "blocked"
    if rsrp_dbm >= RSRP_STRONG_DBM:
        return "strong"
    if rsrp_dbm >= RSRP_GOOD_DBM:
        return "good"
    if rsrp_dbm >= RSRP_MODERATE_DBM:
        return "moderate"
    return "weak"


def rsrp_to_rf_factor(rsrp_dbm: np.ndarray | float, nu: np.ndarray | float = -1.0) -> np.ndarray:
    """Convert RSRP (dBm) into a smooth [0, 1] spectral-efficiency throughput multiplier."""
    r = np.asarray(rsrp_dbm, dtype=np.float64)
    v = np.asarray(nu, dtype=np.float64)
    # Smooth S-curve anchored to real LTE/5G SINR: -75 dBm -> 1.0, -95 dBm -> ~0.62, -108 dBm -> ~0.24, <-116 -> 0.0
    norm = np.clip((r - (-116.0)) / ((-72.0) - (-116.0)), 0.0, 1.0)
    fac = norm ** 1.35
    fac = np.where((r < RSRP_WEAK_DBM) | ((v > 2.4) & (r < -108.0)), 0.0, fac)
    return np.clip(fac, 0.0, 1.0)


def _cost231_hata_loss_db(
    dist_km: np.ndarray,
    freq_mhz: float,
    hb_eff_m: np.ndarray,
    hm_m: float,
    clutter_bldg_h_m: np.ndarray,
    slope_deg: np.ndarray,
) -> np.ndarray:
    """Adapted COST-231 Hata / ITU-R P.1546 path loss (dB) with hilltop advantage & clutter."""
    d = np.maximum(dist_km, 0.08)
    f = max(float(freq_mhz), 400.0)
    hb = np.clip(hb_eff_m, 12.0, 220.0)
    hm = max(float(hm_m), 1.5)

    # Standard Hata / COST-231 base equation (urban macro) with rural/suburban open-terrain adjustment
    a_hm = (1.1 * math.log10(f) - 0.7) * hm - (1.56 * math.log10(f) - 0.8)
    if f <= 1500.0:
        l_urban = (
            69.55
            + 26.16 * math.log10(f)
            - 13.82 * np.log10(hb)
            - a_hm
            + (44.9 - 6.55 * np.log10(hb)) * np.log10(d)
        )
    else:
        l_urban = (
            46.3
            + 33.9 * math.log10(f)
            - 13.82 * np.log10(hb)
            - a_hm
            + (44.9 - 6.55 * np.log10(hb)) * np.log10(d)
        )

    # Blend between open rural and dense urban clutter using GHSL 3D building height (0 m -> rural, 18 m+ -> urban)
    urban_frac = np.clip(clutter_bldg_h_m / 18.0, 0.0, 1.0)
    rural_credit = (4.78 * (math.log10(f) ** 2) - 18.33 * math.log10(f) + 28.5)
    rural_credit = float(np.clip(rural_credit, 8.0, 26.0))
    l_path = l_urban - (1.0 - urban_frac) * rural_credit

    # Local receiver-side terrain steepness shadow penalty (steep slopes create local gully shadowing)
    slope_pen = np.clip((slope_deg - 6.0) * 0.35, 0.0, 7.5)
    return np.maximum(l_path + slope_pen, 68.0)


def evaluate_rf_links_batch(
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    target_elevs_m: np.ndarray,
    profile: dict[str, Any],
    target_slopes_deg: np.ndarray | None = None,
    target_bldg_h_m: np.ndarray | None = None,
    dem_sampler: Any | None = None,
    elev_by_h3: dict[str, float] | None = None,
    resolution: int = 9,
    n_samples: int = 15,
) -> dict[str, np.ndarray]:
    """Vectorized 30 m Copernicus DEM Fresnel LoS + COST-231 Hata RSRP engine for N targets."""
    lats = np.asarray(target_lats, dtype=np.float64)
    lons = np.asarray(target_lons, dtype=np.float64)
    elevs = np.asarray(target_elevs_m, dtype=np.float64)
    n = len(lats)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "dist_km": empty,
            "elev_diff_m": empty,
            "los_obstruction_m": empty,
            "fresnel_nu": empty,
            "fresnel_clearance_pct": empty,
            "diffraction_loss_db": empty,
            "path_loss_db": empty,
            "rsrp_dbm": empty,
            "rf_factor": empty,
            "signal_pct": empty,
            "los_clear": np.empty(0, dtype=bool),
            "signal_tier": np.empty(0, dtype=object),
        }

    slopes = (
        np.asarray(target_slopes_deg, dtype=np.float64)
        if target_slopes_deg is not None
        else np.full(n, 3.0, dtype=np.float64)
    )
    slopes = np.nan_to_num(slopes, nan=3.0)
    bldg_h = (
        np.asarray(target_bldg_h_m, dtype=np.float64)
        if target_bldg_h_m is not None
        else np.zeros(n, dtype=np.float64)
    )
    bldg_h = np.nan_to_num(bldg_h, nan=0.0)

    # Vectorized haversine distance
    p1 = math.radians(float(station_lat))
    p2 = np.radians(lats)
    dp = p2 - p1
    dl = np.radians(lons - float(station_lon))
    a = np.sin(dp * 0.5) ** 2 + math.cos(p1) * np.cos(p2) * (np.sin(dl * 0.5) ** 2)
    dist_km = 2.0 * EARTH_R_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(a, 0.0))))
    dist_m = dist_km * 1000.0

    mast_h = float(profile.get("mast_height_m", 32.0))
    rx_h = float(profile.get("rx_height_m", 8.0))
    freq_mhz = float(profile.get("freq_mhz", 800.0))
    eirp_dbm = float(profile.get("eirp_dbm", 61.0))
    wavelength_m = SPEED_OF_LIGHT_M_S / (freq_mhz * 1e6)

    z0 = float(station_elev_m) + mast_h
    z1 = elevs + rx_h
    elev_diff_m = z0 - z1  # Positive when station sits higher than receiver

    los_obs_m = np.zeros(n, dtype=np.float64)
    fresnel_nu = np.full(n, -2.0, dtype=np.float64)

    use_dem = dem_sampler is not None and getattr(dem_sampler, "available", False)
    elev_map = elev_by_h3 or {}
    active_idx = np.nonzero(dist_m >= 300.0)[0]
    if (use_dem or elev_map) and len(active_idx) > 0:
        fracs = np.linspace(1.0 / (n_samples + 1), n_samples / (n_samples + 1), n_samples)
        f_row = fracs[None, :]
        mla = float(station_lat) + f_row * (lats[active_idx, None] - float(station_lat))
        mlo = float(station_lon) + f_row * (lons[active_idx, None] - float(station_lon))
        if use_dem:
            mid_z = dem_sampler.sample_points(mla.ravel(), mlo.ravel()).reshape(len(active_idx), n_samples)
        else:
            import h3

            flat_la = mla.ravel()
            flat_lo = mlo.ravel()
            mid_z = np.array(
                [
                    elev_map.get(h3.latlng_to_cell(float(la), float(lo), resolution), np.nan)
                    for la, lo in zip(flat_la, flat_lo)
                ],
                dtype=np.float64,
            ).reshape(len(active_idx), n_samples)

        dm = dist_m[active_idx, None]
        d1 = dm * f_row
        d2 = dm * (1.0 - f_row)
        bulge = (d1 * d2) / K_FACTOR_EARTH_RADIUS_M
        beam_z = z0 + f_row * (z1[active_idx, None] - z0) - bulge

        # Intrusion h > 0 means ridge rises above direct LoS line; h < 0 means clearance below LoS
        h_int = np.where(np.isfinite(mid_z), mid_z - beam_z, -999.0)
        r1 = np.sqrt(np.maximum(wavelength_m * d1 * d2 / np.maximum(dm, 1.0), 1e-4))
        nu_mat = np.sqrt(2.0) * h_int / r1

        max_obs = np.maximum(np.max(h_int, axis=1), 0.0)
        max_nu = np.max(nu_mat, axis=1)
        los_obs_m[active_idx] = np.round(max_obs, 1)
        fresnel_nu[active_idx] = np.round(max_nu, 3)

    # First Fresnel clearance %: 100% when nu <= -sqrt(2) (full 1st Fresnel clear), 0% when ridge hits beam
    fresnel_clear_pct = np.clip(100.0 * (-fresnel_nu / math.sqrt(2.0)), 0.0, 100.0)
    # Short local distances (< 300 m) have 100% clearance
    fresnel_clear_pct = np.where(dist_m < 300.0, 100.0, fresnel_clear_pct)

    diff_loss = knife_edge_diffraction_db(fresnel_nu)
    # Effective antenna height above terrain (hilltop stations gain real reach; valley stations capped down)
    hb_eff = np.clip(mast_h + 0.45 * np.clip(elev_diff_m, -20.0, 320.0), 12.0, 220.0)
    path_loss = _cost231_hata_loss_db(dist_km, freq_mhz, hb_eff, rx_h, bldg_h, slopes)

    # LTE/5G Resource-Element RSRP offset (~27 dB) + standard 3GPP indoor/shadow fade margin (10 dB)
    # plus smooth interference/cell-edge roll-off beyond station's practical max radius
    max_r = float(profile.get("max_radius_km", 10.5))
    edge_pen_db = np.where(dist_km > max_r, 4.5 * (dist_km - max_r), 0.0)
    re_and_margin_db = 37.0
    rsrp_dbm = np.clip(eirp_dbm - re_and_margin_db - path_loss - diff_loss - edge_pen_db, -140.0, -52.0)
    rf_fac = rsrp_to_rf_factor(rsrp_dbm, fresnel_nu)
    signal_pct = np.clip(np.round((rsrp_dbm - (-120.0)) / ((-70.0) - (-120.0)) * 100.0), 0.0, 100.0)
    los_clear = (los_obs_m < 15.0) & (fresnel_nu < 0.75)

    tiers = np.array([classify_signal_tier(float(r), float(v)) for r, v in zip(rsrp_dbm, fresnel_nu)], dtype=object)

    return {
        "dist_km": np.round(dist_km, 2),
        "elev_diff_m": np.round(elev_diff_m, 1),
        "los_obstruction_m": np.round(los_obs_m, 1),
        "fresnel_nu": np.round(fresnel_nu, 3),
        "fresnel_clearance_pct": np.round(fresnel_clear_pct, 1),
        "diffraction_loss_db": np.round(diff_loss, 1),
        "path_loss_db": np.round(path_loss, 1),
        "rsrp_dbm": np.round(rsrp_dbm, 1),
        "rf_factor": np.round(rf_fac, 4),
        "signal_pct": np.round(signal_pct, 0),
        "los_clear": los_clear,
        "signal_tier": tiers,
    }


def compute_terrain_rf_waves(
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    profile: dict[str, Any],
    dem_sampler: Any | None = None,
    n_rays: int = 72,
    n_steps: int = 18,
    local_bldg_h_m: float = 2.0,
) -> dict[str, Any]:
    """Cast 72 azimuth rays over 30 m Copernicus DEM to build terrain-warped Strong->Weak wave polygons.

    Uses cumulative angular horizon tracking along each ray so mountain ridges cast true
    physical shadows behind them while open valleys extend signal waves realistically.
    """
    max_r = float(profile.get("max_radius_km", 9.0))
    mast_h = float(profile.get("mast_height_m", 32.0))
    rx_h = float(profile.get("rx_height_m", 8.0))
    freq_mhz = float(profile.get("freq_mhz", 800.0))
    eirp_dbm = float(profile.get("eirp_dbm", 61.0))
    wavelength_m = SPEED_OF_LIGHT_M_S / (freq_mhz * 1e6)

    angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    radii_km = np.linspace(0.25, max_r, n_steps)
    cos_lat = max(math.cos(math.radians(float(station_lat))), 0.25)

    # Grid of (n_rays, n_steps) sample points
    dlat_deg = (np.cos(angles)[:, None] * radii_km[None, :]) / 111.32
    dlon_deg = (np.sin(angles)[:, None] * radii_km[None, :]) / (111.32 * cos_lat)
    pts_lat = float(station_lat) + dlat_deg
    pts_lon = float(station_lon) + dlon_deg

    use_dem = dem_sampler is not None and getattr(dem_sampler, "available", False)
    if use_dem:
        elev_grid = dem_sampler.sample_points(pts_lat.ravel(), pts_lon.ravel()).reshape(n_rays, n_steps)
        elev_grid = np.where(np.isfinite(elev_grid), elev_grid, float(station_elev_m))
    else:
        elev_grid = np.full((n_rays, n_steps), float(station_elev_m), dtype=np.float64)

    z0 = float(station_elev_m) + mast_h

    # Cumulative Fresnel obstruction along each ray (exact O(n_steps^2) over 18 steps -> < 1 ms!)
    rsrp_grid = np.empty((n_rays, n_steps), dtype=np.float64)
    blocked_rays = np.zeros(n_rays, dtype=bool)

    for j in range(n_steps):
        dj_m = radii_km[j] * 1000.0
        z1_j = elev_grid[:, j] + rx_h
        max_nu_j = np.full(n_rays, -2.0, dtype=np.float64)
        if j > 0 and use_dem:
            for k in range(j):
                dk_m = radii_km[k] * 1000.0
                f = dk_m / dj_m
                bulge = (dk_m * (dj_m - dk_m)) / K_FACTOR_EARTH_RADIUS_M
                beam_z = z0 + f * (z1_j - z0) - bulge
                h_int = elev_grid[:, k] - beam_z
                r1 = math.sqrt(max(wavelength_m * dk_m * (dj_m - dk_m) / max(dj_m, 1.0), 1e-4))
                nu_k = math.sqrt(2.0) * h_int / r1
                max_nu_j = np.maximum(max_nu_j, nu_k)

        diff_j = knife_edge_diffraction_db(max_nu_j)
        elev_diff_j = z0 - z1_j
        # Estimate local radial slope from adjacent step
        prev_z = elev_grid[:, j - 1] if j > 0 else np.full(n_rays, float(station_elev_m))
        step_m = (radii_km[j] - (radii_km[j - 1] if j > 0 else 0.0)) * 1000.0
        slope_j = np.degrees(np.arctan(np.abs(elev_grid[:, j] - prev_z) / max(step_m, 50.0)))

        hb_eff = np.clip(mast_h + 0.45 * np.clip(elev_diff_j, -20.0, 320.0), 12.0, 220.0)
        pl_j = _cost231_hata_loss_db(
            np.full(n_rays, radii_km[j]),
            freq_mhz,
            hb_eff,
            rx_h,
            np.full(n_rays, float(local_bldg_h_m)),
            slope_j,
        )
        edge_pen_j = 4.5 * max(radii_km[j] - max_r, 0.0)
        rsrp_grid[:, j] = np.clip(eirp_dbm - 37.0 - pl_j - diff_j - edge_pen_j, -140.0, -52.0)
        if j <= n_steps // 2:
            blocked_rays |= max_nu_j > 1.5

    # Extract smooth closed terrain-warped polygons for each signal threshold (Weak -> Strong)
    wave_specs = (
        ("weak", "Weak / Fringe (-115 to -105 dBm)", RSRP_WEAK_DBM),
        ("moderate", "Moderate (-105 to -95 dBm)", RSRP_MODERATE_DBM),
        ("good", "Good (-95 to -85 dBm)", RSRP_GOOD_DBM),
        ("strong", "Strong (≥ -85 dBm)", RSRP_STRONG_DBM),
    )

    contours: list[dict[str, Any]] = []
    reach_stats: dict[str, float] = {}

    for tier_key, tier_label, thresh_dbm in wave_specs:
        ray_r = np.zeros(n_rays, dtype=np.float64)
        for i in range(n_rays):
            r_best = 0.0
            for j in range(n_steps):
                if rsrp_grid[i, j] >= thresh_dbm:
                    r_best = radii_km[j]
                    # Linear sub-step interpolation to next step if it drops below threshold
                    if j + 1 < n_steps and rsrp_grid[i, j + 1] < thresh_dbm:
                        denom = rsrp_grid[i, j] - rsrp_grid[i, j + 1]
                        if denom > 0.1:
                            frac = (rsrp_grid[i, j] - thresh_dbm) / denom
                            r_best = radii_km[j] + np.clip(frac, 0.0, 1.0) * (radii_km[j + 1] - radii_km[j])
                elif r_best > 0.0 and j >= 2 and rsrp_grid[i, j] < thresh_dbm - 6.0:
                    # Stop wave sharply behind hard ridge shadow (don't leap over mountains)
                    break
            ray_r[i] = max(r_best, 0.12 if tier_key == "weak" else 0.0)

        # Gentle 3-point circular angular smoothing (preserves sharp ridge cutouts while removing jagged steps)
        smooth_r = 0.2 * np.roll(ray_r, -1) + 0.6 * ray_r + 0.2 * np.roll(ray_r, 1)
        mean_r = float(np.mean(smooth_r))
        max_r_tier = float(np.max(smooth_r))
        reach_stats[f"{tier_key}_mean_km"] = round(mean_r, 2)
        reach_stats[f"{tier_key}_max_km"] = round(max_r_tier, 2)

        if max_r_tier < 0.15:
            continue

        ring: list[list[float]] = []
        for i in range(n_rays):
            rr = max(float(smooth_r[i]), 0.05)
            la = float(station_lat) + (math.cos(angles[i]) * rr) / 111.32
            lo = float(station_lon) + (math.sin(angles[i]) * rr) / (111.32 * cos_lat)
            ring.append([round(lo, 5), round(la, 5)])
        ring.append(ring[0])

        contours.append({
            "tier": tier_key,
            "label": tier_label,
            "threshold_dbm": thresh_dbm,
            "mean_reach_km": round(mean_r, 2),
            "max_reach_km": round(max_r_tier, 2),
            "polygon": ring,
        })

    return {
        "contours": contours,
        "mean_reach_km": reach_stats.get("moderate_mean_km", 0.0),
        "max_reach_km": reach_stats.get("weak_max_km", 0.0),
        "strong_reach_km": reach_stats.get("strong_mean_km", 0.0),
        "good_reach_km": reach_stats.get("good_mean_km", 0.0),
        "moderate_reach_km": reach_stats.get("moderate_mean_km", 0.0),
        "weak_reach_km": reach_stats.get("weak_mean_km", 0.0),
        "ridge_shadow_pct": round(100.0 * float(np.mean(blocked_rays)), 1),
    }


def extract_los_elevation_profile(
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    target_lat: float,
    target_lon: float,
    target_elev_m: float,
    profile: dict[str, Any],
    dem_sampler: Any | None = None,
    n_points: int = 17,
) -> list[dict[str, float]]:
    """Return 17-point station -> target elevation, radio beam, and 1st Fresnel lower boundary (m)."""
    p1, p2 = math.radians(station_lat), math.radians(target_lat)
    dp = math.radians(target_lat - station_lat)
    dl = math.radians(target_lon - station_lon)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    dist_km = 2.0 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(max(a, 0.0))))
    dist_m = dist_km * 1000.0

    mast_h = float(profile.get("mast_height_m", 32.0))
    rx_h = float(profile.get("rx_height_m", 8.0))
    freq_mhz = float(profile.get("freq_mhz", 800.0))
    wavelength_m = SPEED_OF_LIGHT_M_S / (freq_mhz * 1e6)

    fracs = np.linspace(0.0, 1.0, max(3, int(n_points)))
    lats = float(station_lat) + fracs * (float(target_lat) - float(station_lat))
    lons = float(station_lon) + fracs * (float(target_lon) - float(station_lon))

    use_dem = dem_sampler is not None and getattr(dem_sampler, "available", False)
    if use_dem:
        zs = dem_sampler.sample_points(lats, lons)
        lin_z = float(station_elev_m) + fracs * (float(target_elev_m) - float(station_elev_m))
        zs = np.where(np.isfinite(zs), zs, lin_z)
    else:
        zs = float(station_elev_m) + fracs * (float(target_elev_m) - float(station_elev_m))
    zs[0] = float(station_elev_m)
    zs[-1] = float(target_elev_m)

    z0 = float(station_elev_m) + mast_h
    z1 = float(target_elev_m) + rx_h
    out: list[dict[str, float]] = []
    for f, tz in zip(fracs, zs):
        d1 = dist_m * float(f)
        d2 = dist_m * (1.0 - float(f))
        bulge = (d1 * d2) / K_FACTOR_EARTH_RADIUS_M
        beam = z0 + float(f) * (z1 - z0) - bulge
        r1 = math.sqrt(max(wavelength_m * d1 * d2 / max(dist_m, 1.0), 0.0))
        out.append({
            "dist_km": round(dist_km * float(f), 2),
            "terrain_m": round(float(tz), 1),
            "beam_m": round(float(beam), 1),
            "fresnel_low_m": round(float(beam - 0.6 * r1), 1),
        })
    return out
