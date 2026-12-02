"""Multi-hexagon RF path-loss, Fresnel LoS & Copernicus DEM deployment simulator.

Models building a new station (4.5G Rural Macro, 4.5G Town Macro, 5G NR Macro, Urban Microcell,
or Rural FWA + Microwave) at any coordinate OR upgrading an existing nearby 4G/3G/2G operator
tower, computing per-hexagon RSRP signal strength (dBm), Strong -> Weak tiers, speed uplift,
multi-tier zone transitions (Underserved, Improvement, Priority, Served), and terrain-warped
72-ray RF coverage waves across the station's reach.
"""
from __future__ import annotations

import math
from typing import Any

import h3
import numpy as np
import pandas as pd

from .features import EARTH_R_KM
from .rf_propagation import (
    compute_terrain_rf_waves,
    evaluate_rf_links_batch,
    extract_los_elevation_profile,
    get_station_profile,
)
from .whatif import _engineered_fwa_mbps


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


def path_los_obstruction_m(
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    target_lat: float,
    target_lon: float,
    target_elev_m: float,
    elev_by_h3: dict[str, float] | None = None,
    resolution: int = 9,
    n_samples: int = 7,
    tower_height_m: float = 30.0,
    receiver_height_m: float = 10.0,
    dem_sampler=None,
) -> float:
    """Compute maximum terrain ridge intrusion (m) above straight radio beam with Earth curvature.

    When `dem_sampler` (CopernicusDEMSampler) is supplied, samples exact 30 m Copernicus DEM tiles
    directly along the path — including uninhabited mountain ridges — falling back to `elev_by_h3`.
    """
    dist_m = haversine_km(station_lat, station_lon, target_lat, target_lon) * 1000.0
    use_dem = dem_sampler is not None and getattr(dem_sampler, "available", False)
    elev_map = elev_by_h3 or {}
    if dist_m < 450.0 or (not use_dem and not elev_map):
        return 0.0
    z0 = float(station_elev_m) + float(tower_height_m)
    z1 = float(target_elev_m) + float(receiver_height_m)
    earth_2r = 2.0 * EARTH_R_KM * 1000.0
    max_obs = 0.0
    for k in range(1, n_samples + 1):
        f = k / (n_samples + 1)
        mla = station_lat + f * (target_lat - station_lat)
        mlo = station_lon + f * (target_lon - station_lon)
        mid_z = dem_sampler.sample_point(mla, mlo) if use_dem else None
        if mid_z is None and elev_map:
            cell = h3.latlng_to_cell(mla, mlo, resolution)
            mid_z = elev_map.get(cell)
        if mid_z is None:
            continue
        bulge = (dist_m * f) * (dist_m * (1.0 - f)) / earth_2r
        beam_z = z0 + f * (z1 - z0) - bulge
        obs = float(mid_z) - beam_z
        if obs > max_obs:
            max_obs = obs
    return round(float(max_obs), 1)


def radio_path_factor(
    dist_km: float,
    los_obstruction_m: float = 0.0,
    mode: str = "new_site",
) -> float:
    """Combined rural distance path-loss & knife-edge terrain diffraction factor in [0, 1]."""
    d = max(float(dist_km), 0.0)
    los = max(float(los_obstruction_m), 0.0)
    is_upg = mode == "upgrade_tower"

    if not is_upg:
        if d <= 0.8:
            d_fac = 1.0
        elif d <= 5.5:
            d_fac = 1.0 / (1.0 + ((d - 0.8) / 2.3) ** 1.6)
        else:
            d_fac = 0.24 * math.exp(-(d - 5.5) / 1.8)
    else:
        if d <= 0.8:
            d_fac = 0.90
        elif d <= 5.0:
            d_fac = 0.90 / (1.0 + ((d - 0.8) / 2.1) ** 1.65)
        else:
            d_fac = 0.18 * math.exp(-(d - 5.0) / 1.5)

    if d_fac < 0.04:
        return 0.0

    # Knife-edge diffraction attenuation when intervening mountain ridge intrudes above radio beam
    if los <= 5.0:
        los_fac = 1.0
    elif los < 60.0:
        los_fac = max(0.22, 1.0 - 0.78 * (los - 5.0) / 55.0)
    else:
        los_fac = 0.20

    return float(max(0.0, min(1.0, d_fac * los_fac)))


def simulate_footprint_hexes(
    hex_df: pd.DataFrame,
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    target_h3: str,
    elev_by_h3: dict[str, float] | None = None,
    mode: str = "new_site",
    station_backhaul_km: float = 4.0,
    station_slope_deg: float = 3.0,
    threshold_mbps: float = 10.0,
    fast_threshold_mbps: float = 25.0,
    resolution: int = 9,
    dem_sampler=None,
    station_profile: str | None = None,
    existing_radio: str | None = None,
    priority_h3_set: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Simulate per-hexagon RF RSRP, LoS, before/after speeds & transitions across a station's reach.

    Covers Underserved (<10 Mb/s), Potential Improvement (10-25 Mb/s), Priority Sites, and
    already-served neighbors around the proposed new station or upgraded existing tower.
    """
    prof = get_station_profile(station_profile, mode=mode, existing_radio=existing_radio)

    if hex_df.empty:
        return [], {
            "resolution": int(resolution),
            "station_profile": prof["key"],
            "station_profile_label": prof["label"],
            "affected_hexes": 0,
            "total_footprint_hexes": 0,
            "underserved_before": 0,
            "improvement_before": 0,
            "newly_served_hexes": 0,
            "improvement_upgraded_hexes": 0,
            "priority_sites_covered": 0,
            "improved_underserved_hexes": 0,
            "served_boosted_hexes": 0,
            "ridge_blocked_hexes": 0,
            "signal_strong_hexes": 0,
            "signal_good_hexes": 0,
            "signal_moderate_hexes": 0,
            "signal_weak_hexes": 0,
            "total_population_impacted": 0.0,
            "residents_newly_above_10mbps": 0.0,
            "improvement_upgraded_pop": 0.0,
            "improved_underserved_pop": 0.0,
            "served_boosted_pop": 0.0,
            "total_buildings_impacted": 0,
            "buildings_newly_above_10mbps": 0,
            "public_sites_impacted": 0,
            "schools_impacted": 0,
            "health_facilities_impacted": 0,
            "civic_institutions_impacted": 0,
            "commercial_hubs_impacted": 0,
            "mean_before_mbps": 0.0,
            "mean_after_mbps": 0.0,
            "itu_compliance_before_pct": 0.0,
            "itu_compliance_after_pct": 0.0,
            "target_before_mbps": 0.0,
            "target_after_mbps": 0.0,
            "target_uplift_mbps": 0.0,
            "target_dist_km": 0.0,
            "target_los_obstruction_m": 0.0,
            "target_los_clear": True,
            "target_rsrp_dbm": -75.0,
            "target_signal_tier": "strong",
            "target_elev_diff_m": 0.0,
            "target_fresnel_clearance_pct": 100.0,
        }

    # Estimate shared sector load moderated by chosen station technology & backhaul
    foot_pop = float(hex_df["population"].fillna(0.0).sum())
    base_fwa = _engineered_fwa_mbps(
        population=max(foot_pop * 0.45, 300.0),
        nearest_lte_km=0.5 if mode == "upgrade_tower" else station_backhaul_km,
        slope_deg=station_slope_deg,
    )
    prof_scale = float(prof.get("peak_mbps", 48.0)) / 48.0
    peak_center_mbps = float(np.clip(base_fwa * prof_scale, 16.0, float(prof.get("peak_mbps", 165.0))))
    if mode == "upgrade_tower" and prof["key"] == "upgrade_3g_to_45g":
        peak_center_mbps = max(22.0, min(peak_center_mbps, 48.0))
    cap_boost_base = float(prof.get("capacity_boost_mbps", 14.0))

    # Vectorized ITU-R / COST-231 + Fresnel knife-edge evaluation across all footprint hexes in one pass
    lats = hex_df["lat"].to_numpy(dtype=np.float64)
    lons = hex_df["lon"].to_numpy(dtype=np.float64)
    elevs = (
        hex_df["elevation_m"].fillna(station_elev_m).to_numpy(dtype=np.float64)
        if "elevation_m" in hex_df.columns
        else np.full(len(hex_df), float(station_elev_m), dtype=np.float64)
    )
    slopes = (
        hex_df["slope_deg"].fillna(3.0).to_numpy(dtype=np.float64)
        if "slope_deg" in hex_df.columns
        else np.full(len(hex_df), 3.0, dtype=np.float64)
    )
    bldg_h = (
        hex_df["ghsl_height_mean_m"].fillna(0.0).to_numpy(dtype=np.float64)
        if "ghsl_height_mean_m" in hex_df.columns
        else np.zeros(len(hex_df), dtype=np.float64)
    )

    rf_batch = evaluate_rf_links_batch(
        station_lat=station_lat,
        station_lon=station_lon,
        station_elev_m=station_elev_m,
        target_lats=lats,
        target_lons=lons,
        target_elevs_m=elevs,
        profile=prof,
        target_slopes_deg=slopes,
        target_bldg_h_m=bldg_h,
        dem_sampler=dem_sampler,
        elev_by_h3=elev_by_h3,
        resolution=resolution,
        n_samples=15,
    )

    prio_set = priority_h3_set or set()
    results: list[dict[str, Any]] = []
    underserved_before = 0
    improvement_before = 0
    newly_served = 0
    imp_upgraded = 0
    priority_covered = 0
    improved_under = 0
    served_boosted = 0
    ridge_blocked = 0
    sig_counts = {"strong": 0, "good": 0, "moderate": 0, "weak": 0}
    pop_impacted = 0.0
    pop_newly_served = 0.0
    pop_imp_upgraded = 0.0
    pop_improved_under = 0.0
    pop_served_boosted = 0.0
    bldg_impacted = 0
    bldg_newly_served = 0
    pub_impacted = 0
    sch_impacted = 0
    hlt_impacted = 0
    civic_impacted = 0
    comm_impacted = 0
    w_speed_before = 0.0
    w_speed_after = 0.0
    w_pop_total = 0.0
    pop_compliant_before = 0.0
    pop_compliant_after = 0.0

    target_before = 0.0
    target_after = 0.0
    target_dist = 0.0
    target_los = 0.0
    target_los_clear = True
    target_rsrp = -75.0
    target_sig_tier = "strong"
    target_elev_diff = 0.0
    target_fresnel_pct = 100.0

    records = hex_df.to_dict(orient="records")
    for idx_r, row in enumerate(records):
        h3_id = str(row["h3"])
        lat = float(lats[idx_r])
        lon = float(lons[idx_r])
        pop = float(row.get("population") or 0.0)
        meas = bool(row.get("measured", False))
        obs_kbps = row.get("fixed_download_kbps")
        pred_kbps = float(row.get("pred_download_kbps") or 0.0)
        before_mbps = (
            float(obs_kbps) / 1000.0
            if (meas and obs_kbps is not None and np.isfinite(float(obs_kbps)))
            else pred_kbps / 1000.0
        )
        before_status = str(row.get("status") or ("underserved" if before_mbps < threshold_mbps else "served"))
        pub_cnt = int(row.get("public_institutions_count") or 0)
        sch_cnt = int(row.get("schools_count") or 0)
        hlt_cnt = int(row.get("health_facilities_count") or 0)
        civic_cnt = max(pub_cnt - sch_cnt - hlt_cnt, 0)
        comm_cnt = int(row.get("commercial_hubs_count") or 0)
        bldg_cnt = int(row.get("building_count") or row.get("osm_building_count") or 0)
        bldg_area = float(row.get("building_area_m2") or 0.0)
        is_prio = h3_id in prio_set

        dist_km = float(rf_batch["dist_km"][idx_r])
        los_m = float(rf_batch["los_obstruction_m"][idx_r])
        los_clear = bool(rf_batch["los_clear"][idx_r])
        rf_fac = float(rf_batch["rf_factor"][idx_r])
        rsrp_dbm = float(rf_batch["rsrp_dbm"][idx_r])
        sig_tier = str(rf_batch["signal_tier"][idx_r])
        sig_pct = int(rf_batch["signal_pct"][idx_r])
        elev_diff_m = float(rf_batch["elev_diff_m"][idx_r])
        fresnel_pct = float(rf_batch["fresnel_clearance_pct"][idx_r])
        pl_db = float(rf_batch["path_loss_db"][idx_r])
        diff_db = float(rf_batch["diffraction_loss_db"][idx_r])

        if sig_tier in sig_counts:
            sig_counts[sig_tier] += 1

        # Strictly enforce speed-consistent ITU threshold
        is_below_goal = (before_status != "uninhabited") and (before_mbps < threshold_mbps)
        is_imp_zone = (before_status == "improvement") or (
            (not is_below_goal) and (before_status != "uninhabited") and (before_mbps < fast_threshold_mbps)
        )
        if is_imp_zone:
            improvement_before += 1

        if is_below_goal:
            underserved_before += 1
            delivered = peak_center_mbps * rf_fac
            if rf_fac >= 0.06:
                gain = max(delivered - before_mbps, 0.0) if delivered > before_mbps else (delivered * 0.35)
                after_mbps = before_mbps + gain
            else:
                after_mbps = before_mbps
        else:
            # Already >=10 Mb/s neighbor: realistic capacity & fast-broadband boost scaled by station profile
            cap_boost = cap_boost_base * rf_fac / (1.0 + before_mbps / max(peak_center_mbps * 1.15, 55.0))
            after_mbps = before_mbps + (cap_boost if rf_fac >= 0.08 else 0.0)

        uplift_mbps = max(after_mbps - before_mbps, 0.0)
        if before_status == "uninhabited":
            after_status = "uninhabited"
        else:
            after_status = "served" if after_mbps >= threshold_mbps else "underserved"

        if is_below_goal and after_mbps >= threshold_mbps and uplift_mbps >= 0.5:
            impact_cls = "newly_served"
            newly_served += 1
            pop_newly_served += pop
            bldg_newly_served += bldg_cnt
        elif is_below_goal and not los_clear and uplift_mbps < 2.0:
            impact_cls = "ridge_blocked"
            ridge_blocked += 1
        elif is_below_goal and uplift_mbps >= 0.5:
            impact_cls = "improved_underserved"
            improved_under += 1
            pop_improved_under += pop
            bldg_newly_served += bldg_cnt
        elif (not is_below_goal) and before_status != "uninhabited" and uplift_mbps >= 0.5:
            impact_cls = "served_boosted"
            served_boosted += 1
            pop_served_boosted += pop
            if is_imp_zone and after_mbps >= fast_threshold_mbps:
                imp_upgraded += 1
                pop_imp_upgraded += pop
        else:
            near_blk = not los_clear and dist_km <= max(4.5, prof["max_radius_km"] * 0.6)
            impact_cls = "ridge_blocked" if near_blk else "unchanged"
            if impact_cls == "ridge_blocked":
                ridge_blocked += 1

        if impact_cls in {"newly_served", "improved_underserved", "served_boosted"}:
            if is_prio:
                priority_covered += 1
            if pop >= 1.0 or bldg_cnt >= 1 or pub_cnt >= 1 or comm_cnt >= 1:
                pop_impacted += pop
                bldg_impacted += bldg_cnt
                pub_impacted += pub_cnt
                sch_impacted += sch_cnt
                hlt_impacted += hlt_cnt
                civic_impacted += civic_cnt
                comm_impacted += comm_cnt

        w_i = max(pop, 1.0)
        w_speed_before += w_i * before_mbps
        w_speed_after += w_i * after_mbps
        w_pop_total += w_i
        if before_mbps >= threshold_mbps:
            pop_compliant_before += w_i
        if after_mbps >= threshold_mbps:
            pop_compliant_after += w_i

        if h3_id == target_h3:
            target_before = before_mbps
            target_after = after_mbps
            target_dist = dist_km
            target_los = los_m
            target_los_clear = los_clear
            target_rsrp = rsrp_dbm
            target_sig_tier = sig_tier
            target_elev_diff = elev_diff_m
            target_fresnel_pct = fresnel_pct

        results.append({
            "h3": h3_id,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "place_name": str(row.get("place_name") or "").strip() or None,
            "province": str(row.get("province") or "").strip() or None,
            "population": round(pop, 1),
            "building_count": bldg_cnt,
            "building_area_m2": round(bldg_area, 1),
            "schools_count": sch_cnt,
            "health_facilities_count": hlt_cnt,
            "public_institutions_count": pub_cnt,
            "commercial_hubs_count": comm_cnt,
            "is_target": h3_id == target_h3,
            "is_priority_site": is_prio,
            "dist_km": round(dist_km, 2),
            "elev_diff_m": round(elev_diff_m, 1),
            "slope_deg": round(float(slopes[idx_r]), 1),
            "los_obstruction_m": round(los_m, 1),
            "los_clear": los_clear,
            "fresnel_clearance_pct": round(fresnel_pct, 1),
            "rf_path_loss_db": round(pl_db, 1),
            "diffraction_loss_db": round(diff_db, 1),
            "rsrp_dbm": round(rsrp_dbm, 1),
            "signal_tier": sig_tier,
            "signal_pct": sig_pct,
            "before_mbps": round(before_mbps, 1),
            "after_mbps": round(after_mbps, 1),
            "uplift_mbps": round(uplift_mbps, 1),
            "before_status": before_status,
            "after_status": after_status,
            "impact_class": impact_cls,
        })

    # Keep target first, then highest uplift first
    results.sort(key=lambda r: (0 if r["is_target"] else 1, -r["uplift_mbps"], r["dist_km"]))
    affected_cnt = sum(
        1 for r in results if r["impact_class"] in {"newly_served", "improved_underserved", "served_boosted"}
    )
    summary = {
        "resolution": int(resolution),
        "station_profile": prof["key"],
        "station_profile_label": prof["label"],
        "affected_hexes": int(affected_cnt),
        "total_footprint_hexes": int(len(results)),
        "underserved_before": int(underserved_before),
        "improvement_before": int(improvement_before),
        "newly_served_hexes": int(newly_served),
        "improvement_upgraded_hexes": int(imp_upgraded),
        "priority_sites_covered": int(priority_covered),
        "improved_underserved_hexes": int(improved_under),
        "served_boosted_hexes": int(served_boosted),
        "ridge_blocked_hexes": int(ridge_blocked),
        "signal_strong_hexes": int(sig_counts["strong"]),
        "signal_good_hexes": int(sig_counts["good"]),
        "signal_moderate_hexes": int(sig_counts["moderate"]),
        "signal_weak_hexes": int(sig_counts["weak"]),
        "total_population_impacted": round(pop_impacted, 1),
        "residents_newly_above_10mbps": round(pop_newly_served, 1),
        "improvement_upgraded_pop": round(pop_imp_upgraded, 1),
        "improved_underserved_pop": round(pop_improved_under, 1),
        "served_boosted_pop": round(pop_served_boosted, 1),
        "total_buildings_impacted": int(bldg_impacted),
        "buildings_newly_above_10mbps": int(bldg_newly_served),
        "public_sites_impacted": int(pub_impacted),
        "schools_impacted": int(sch_impacted),
        "health_facilities_impacted": int(hlt_impacted),
        "civic_institutions_impacted": int(civic_impacted),
        "commercial_hubs_impacted": int(comm_impacted),
        "mean_before_mbps": round(w_speed_before / max(w_pop_total, 1.0), 1),
        "mean_after_mbps": round(w_speed_after / max(w_pop_total, 1.0), 1),
        "itu_compliance_before_pct": round(100.0 * pop_compliant_before / max(w_pop_total, 1.0), 1),
        "itu_compliance_after_pct": round(100.0 * pop_compliant_after / max(w_pop_total, 1.0), 1),
        "target_before_mbps": round(target_before, 1),
        "target_after_mbps": round(target_after, 1),
        "target_uplift_mbps": round(max(target_after - target_before, 0.0), 1),
        "target_dist_km": round(target_dist, 2),
        "target_los_obstruction_m": round(target_los, 1),
        "target_los_clear": bool(target_los_clear),
        "target_rsrp_dbm": round(target_rsrp, 1),
        "target_signal_tier": target_sig_tier,
        "target_elev_diff_m": round(target_elev_diff, 1),
        "target_fresnel_clearance_pct": round(target_fresnel_pct, 1),
    }
    return results, summary


__all__ = [
    "compute_terrain_rf_waves",
    "evaluate_rf_links_batch",
    "extract_los_elevation_profile",
    "get_station_profile",
    "haversine_km",
    "path_los_obstruction_m",
    "radio_path_factor",
    "simulate_footprint_hexes",
]
