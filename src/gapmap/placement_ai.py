"""Isolated AI Station-Placement & Existing-Tower Upgrade Recommendation Engine.

Completely separate from GapMap's `v2.0` broadband speed/risk/PE-GNN models:
  1. `placement_advisor_lgbm.txt` — LightGBM site-suitability regressor predicting regional
     multi-zone utility (Underserved + Improvement + Priority sites + Anchor institutions
     per $100k CAPEX) for any candidate coordinate or existing tower in a chosen zone's cluster.
  2. `placement_action_clf.txt` — LightGBM multi-class action & station-profile classifier
     recommending whether to modernize a nearby legacy 3G/2G mast, upgrade an existing 4G tower,
     or build a new 4.5G Rural Macro / 5G Town Macro / Remote FWA Microwave station.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd

from .economics import estimate_footprint_economics, format_usd
from .rf_propagation import evaluate_rf_links_batch, get_station_profile
from .simulator import haversine_km, simulate_footprint_hexes

PLACEMENT_FEATURES: tuple[str, ...] = (
    "cand_elev_m",
    "elev_above_cluster_mean_m",
    "elev_above_target_m",
    "elev_pct_in_cluster",
    "slope_deg",
    "roughness_m",
    "terrain_cost_weight",
    "dist_to_target_km",
    "dist_to_demand_centroid_km",
    "under_pop_1km",
    "under_pop_3km",
    "imp_pop_3km",
    "served_pop_3km",
    "under_hexes_3km",
    "imp_hexes_3km",
    "nearby_priority_sites_3km",
    "anchors_3km",
    "buildings_3km",
    "target_los_obstruction_m",
    "sample_viewshed_clear_ratio",
    "dist_road_km",
    "dist_lte_km",
    "dist_exchange_km",
    "is_existing_tower",
)

ACTION_FEATURES: tuple[str, ...] = (
    "has_nearby_tower",
    "best_upg_dist_km",
    "best_upg_is_legacy",
    "best_upg_los_obs_m",
    "best_upg_target_rsrp_dbm",
    "best_upg_utility",
    "best_new_utility",
    "utility_ratio_upg_vs_new",
    "capex_savings_usd",
    "best_upg_target_after_mbps",
    "best_new_target_after_mbps",
    "cluster_under_pop",
    "cluster_imp_pop",
    "cluster_priority_cnt",
    "cluster_mean_bldg_h_m",
    "cluster_mean_slope_deg",
    "cluster_backhaul_km",
    "target_is_improvement",
)

ACTION_CLASSES: tuple[str, ...] = (
    "upgrade_existing_4g",
    "upgrade_legacy_3g",
    "new_macro_45g_low",
    "new_macro_5g_or_town",
    "new_fwa_microwave",
)

ACTION_METADATA: dict[str, dict[str, str]] = {
    "upgrade_existing_4g": {
        "mode": "upgrade_tower",
        "station_profile": "upgrade_4g_ca_5g",
        "title": "Upgrade Existing 4G Tower -> 5G / Carrier Aggregation",
        "short_badge": "AI: Upgrade 4G Tower",
    },
    "upgrade_legacy_3g": {
        "mode": "upgrade_tower",
        "station_profile": "upgrade_3g_to_45g",
        "title": "Modernize Nearby Legacy 3G/2G Mast -> 4.5G/5G",
        "short_badge": "AI: Modernize 3G/2G Mast",
    },
    "new_macro_45g_low": {
        "mode": "new_site",
        "station_profile": "macro_45g_low",
        "title": "Build New 4.5G Rural Macro (800/1800 MHz)",
        "short_badge": "AI: New 4.5G Rural Macro",
    },
    "new_macro_5g_or_town": {
        "mode": "new_site",
        "station_profile": "macro_5g_nr",
        "title": "Build New 5G NR / High-Capacity Town Macro",
        "short_badge": "AI: New 5G Town Macro",
    },
    "new_fwa_microwave": {
        "mode": "new_site",
        "station_profile": "fwa_microwave",
        "title": "Build Remote Rural FWA + Microwave Relay Mast",
        "short_badge": "AI: New Rural FWA + MW",
    },
}


def compute_regional_utility(summary: dict[str, Any], economics: dict[str, Any]) -> float:
    """Compute planner-grounded multi-zone ROI utility (weighted impact per $100k CAPEX)."""
    new_pop = float(summary.get("residents_newly_above_10mbps") or 0.0)
    imp_u_pop = float(summary.get("improved_underserved_pop") or 0.0)
    imp_25_pop = float(summary.get("improvement_upgraded_pop") or 0.0)
    srv_pop = float(summary.get("served_boosted_pop") or 0.0)
    prio_cnt = float(summary.get("priority_sites_covered") or 0.0)
    anchors = float(summary.get("public_sites_impacted") or 0.0) + float(summary.get("commercial_hubs_impacted") or 0.0)
    target_ok = 1.0 if float(summary.get("target_after_mbps") or 0.0) >= 10.0 else 0.35
    target_bonus = 1.15 if bool(summary.get("target_los_clear", True)) else 0.72

    impact_score = (
        1.00 * new_pop
        + 0.45 * imp_u_pop
        + 0.65 * imp_25_pop
        + 0.18 * srv_pop
        + 140.0 * prio_cnt
        + 65.0 * anchors
    ) * target_ok * target_bonus

    capex = max(float(economics.get("total_capex_usd") or 85_000.0), 25_000.0)
    return round(float(impact_score / (capex / 100_000.0)), 2)


def evaluate_backhaul_los(
    station_lat: float,
    station_lon: float,
    station_elev_m: float,
    existing_stations: list[dict[str, Any]],
    mast_height_m: float = 35.0,
    dem_sampler: Any | None = None,
    elev_by_h3: dict[str, float] | None = None,
    max_backhaul_km: float = 25.0,
) -> dict[str, Any]:
    """Check mast-to-mast 30 m Copernicus DEM Fresnel LoS to existing network stations for backhaul.

    A new greenfield station requires either:
      - Direct fiber tie-in (telecom exchange / fiber cabinet / IXP / DC within <= 1.2 km), OR
      - Clear microwave/relay Line-of-Sight (mast-to-mast Fresnel clearance) to >= 1 existing
        operator tower, telecom exchange, or backbone relay tower within `max_backhaul_km`.
    """
    if not existing_stations:
        return {
            "backhaul_los_clear": False,
            "backhaul_connected_count": 0,
            "backhaul_link_type": "No Existing Stations Nearby",
            "best_backhaul_label": None,
            "best_backhaul_dist_km": None,
            "best_backhaul_lat": None,
            "best_backhaul_lon": None,
            "best_backhaul_obstruction_m": 0.0,
        }

    filtered: list[dict[str, Any]] = []
    for st in existing_stations:
        la = float(st["lat"])
        lo = float(st["lon"])
        dk = haversine_km(station_lat, station_lon, la, lo)
        if dk > max_backhaul_km:
            continue
        if bool(st.get("is_simulated", False)) and dk < 0.04:
            continue
        item = dict(st)
        item["_dk"] = dk
        filtered.append(item)

    if not filtered:
        return {
            "backhaul_los_clear": False,
            "backhaul_connected_count": 0,
            "backhaul_link_type": "No Existing Stations Within 25 km",
            "best_backhaul_label": None,
            "best_backhaul_dist_km": None,
            "best_backhaul_lat": None,
            "best_backhaul_lon": None,
            "best_backhaul_obstruction_m": 0.0,
        }

    fiber_cats = {"exchange", "fiber_node", "ixp", "data_center", "submarine"}
    fiber_hits = [
        s for s in filtered if str(s.get("infra_category", "")).lower() in fiber_cats and float(s["_dk"]) <= 1.2
    ]
    if fiber_hits:
        best_f = min(fiber_hits, key=lambda s: float(s["_dk"]))
        return {
            "backhaul_los_clear": True,
            "backhaul_connected_count": len(fiber_hits),
            "backhaul_link_type": "Direct Fiber Tie-In",
            "best_backhaul_label": str(best_f.get("label") or best_f.get("operator") or "Telecom Exchange"),
            "best_backhaul_dist_km": round(float(best_f["_dk"]), 2),
            "best_backhaul_lat": round(float(best_f["lat"]), 5),
            "best_backhaul_lon": round(float(best_f["lon"]), 5),
            "best_backhaul_obstruction_m": 0.0,
        }

    mw_prof = {
        "freq_mhz": 7000.0,
        "eirp_dbm": 64.0,
        "mast_height_m": float(max(mast_height_m, 30.0)),
        "rx_height_m": 32.0,
        "max_radius_km": float(max_backhaul_km),
    }
    t_lats = np.array([float(s["lat"]) for s in filtered], dtype=np.float64)
    t_lons = np.array([float(s["lon"]) for s in filtered], dtype=np.float64)
    t_elevs = np.array([float(s.get("elevation_m") or station_elev_m) for s in filtered], dtype=np.float64)

    res = evaluate_rf_links_batch(
        station_lat=float(station_lat),
        station_lon=float(station_lon),
        station_elev_m=float(station_elev_m),
        target_lats=t_lats,
        target_lons=t_lons,
        target_elevs_m=t_elevs,
        profile=mw_prof,
        dem_sampler=dem_sampler,
        elev_by_h3=elev_by_h3,
        n_samples=21,
    )

    obs_arr = res["los_obstruction_m"]
    clear_arr = res["los_clear"] | (obs_arr <= 2.0)
    clear_idxs = [i for i in range(len(filtered)) if bool(clear_arr[i])]

    if clear_idxs:
        def _rank_clear(idx: int) -> float:
            s = filtered[idx]
            is_sim = 0.6 if bool(s.get("is_simulated", False)) else 0.0
            is_leg = 0.3 if bool(s.get("is_legacy", False)) else 0.0
            return float(s["_dk"]) + is_sim + is_leg

        best_i = min(clear_idxs, key=_rank_clear)
        best_s = filtered[best_i]
        is_sim_donor = bool(best_s.get("is_simulated", False))
        return {
            "backhaul_los_clear": True,
            "backhaul_connected_count": len(clear_idxs),
            "backhaul_link_type": "Simulated Relay Chain LoS" if is_sim_donor else "Microwave Backhaul LoS",
            "best_backhaul_label": str(best_s.get("label") or best_s.get("operator") or "Existing Station"),
            "best_backhaul_dist_km": round(float(best_s["_dk"]), 2),
            "best_backhaul_lat": round(float(best_s["lat"]), 5),
            "best_backhaul_lon": round(float(best_s["lon"]), 5),
            "best_backhaul_obstruction_m": 0.0,
            "best_backhaul_is_simulated": is_sim_donor,
        }

    best_blk_i = min(range(len(filtered)), key=lambda i: (float(obs_arr[i]), float(filtered[i]["_dk"])))
    best_s = filtered[best_blk_i]
    return {
        "backhaul_los_clear": False,
        "backhaul_connected_count": 0,
        "backhaul_link_type": "No Backhaul LoS (Blocked)",
        "best_backhaul_label": str(best_s.get("label") or best_s.get("operator") or "Nearest Station"),
        "best_backhaul_dist_km": round(float(best_s["_dk"]), 2),
        "best_backhaul_lat": round(float(best_s["lat"]), 5),
        "best_backhaul_lon": round(float(best_s["lon"]), 5),
        "best_backhaul_obstruction_m": round(float(obs_arr[best_blk_i]), 1),
        "best_backhaul_is_simulated": bool(best_s.get("is_simulated", False)),
    }


def _select_candidate_rows(
    cluster_df: pd.DataFrame,
    target_h3: str,
    candidate_towers: list[dict[str, Any]],
    priority_h3_set: set[str],
    max_new_candidates: int = 24,
    elev_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Build a diverse set of smart greenfield + existing-tower candidates around `target_h3`."""
    cands: list[dict[str, Any]] = []
    seen_coords: list[tuple[float, float, int]] = []

    def _add(item: dict[str, Any], min_sep_km: float = 0.32) -> None:
        la = float(item["lat"])
        lo = float(item["lon"])
        is_ex = int(item.get("is_existing_tower", 0))
        for s_la, s_lo, s_ex in seen_coords:
            if s_ex == is_ex and haversine_km(la, lo, s_la, s_lo) < min_sep_km:
                return
        seen_coords.append((la, lo, is_ex))
        cands.append(item)

    t_rows = cluster_df[cluster_df["h3"] == target_h3]
    if not t_rows.empty:
        tr = t_rows.iloc[0]
        _add({
            "h3": str(tr["h3"]),
            "lat": float(tr["lat"]),
            "lon": float(tr["lon"]),
            "elevation_m": float(tr.get("elevation_m") or 0.0),
            "slope_deg": float(tr.get("slope_deg") or 3.0),
            "roughness_m": float(tr.get("roughness_m") or 10.0),
            "terrain_cost_weight": float(tr.get("terrain_cost_weight") or 1.0),
            "dist_road_km": float(tr.get("dist_road_km") or 2.0),
            "dist_lte_km": float(tr.get("dist_lte_km") or 5.0),
            "place_name": str(tr.get("place_name") or ""),
            "is_existing_tower": 0,
            "label_hint": "Target Center",
        }, min_sep_km=0.05)

    t_lat = float(t_rows.iloc[0]["lat"]) if not t_rows.empty else float(cluster_df["lat"].mean())
    t_lon = float(t_rows.iloc[0]["lon"]) if not t_rows.empty else float(cluster_df["lon"].mean())

    work = cluster_df.copy()
    work["_d_t"] = [haversine_km(t_lat, t_lon, float(la), float(lo)) for la, lo in zip(work["lat"], work["lon"])]
    near = work[work["_d_t"] <= 5.5].copy()
    if near.empty:
        near = work.copy()

    # 1) Road-accessible topographic hilltops / prominences (great dual LoS vantage points for village + backhaul!)
    if "elevation_m" in near.columns:
        buildable = near[
            (near.get("slope_deg", pd.Series(3.0, index=near.index)).fillna(3.0) <= 24.0)
            & (near.get("dist_road_km", pd.Series(1.0, index=near.index)).fillna(1.0) <= 5.5)
        ]
        if buildable.empty:
            buildable = near
        hilltops = buildable.sort_values("elevation_m", ascending=False).head(14)
        for r in hilltops.to_dict(orient="records"):
            _add({
                "h3": str(r["h3"]),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "elevation_m": float(r.get("elevation_m") or 0.0),
                "slope_deg": float(r.get("slope_deg") or 3.0),
                "roughness_m": float(r.get("roughness_m") or 10.0),
                "terrain_cost_weight": float(r.get("terrain_cost_weight") or 1.0),
                "dist_road_km": float(r.get("dist_road_km") or 2.0),
                "dist_lte_km": float(r.get("dist_lte_km") or 5.0),
                "place_name": str(r.get("place_name") or ""),
                "is_existing_tower": 0,
                "label_hint": "Elevated Ridge Vantage",
            }, min_sep_km=0.50)

    # 1b) Uninhabited high-elevation ridges from elev_map around the target (crucial in deep mountain canyons!)
    if elev_map and len(cands) < max_new_candidates:
        t_elev_base = float(t_rows.iloc[0].get("elevation_m") or 0.0) if not t_rows.empty else 0.0
        ridge_pts: list[tuple[float, str, float, float]] = []
        for h_id, z_val in elev_map.items():
            if not math.isfinite(float(z_val)) or float(z_val) <= t_elev_base + 25.0:
                continue
            rla, rlo = h3.cell_to_latlng(h_id)
            dk = haversine_km(t_lat, t_lon, rla, rlo)
            if 0.45 <= dk <= 4.8:
                ridge_pts.append((float(z_val), h_id, rla, rlo))
        ridge_pts.sort(key=lambda x: -x[0])
        for z_val, h_id, rla, rlo in ridge_pts[:10]:
            if len(cands) >= max_new_candidates - 4:
                break
            _add({
                "h3": h_id,
                "lat": rla,
                "lon": rlo,
                "elevation_m": z_val,
                "slope_deg": 10.0,
                "roughness_m": 25.0,
                "terrain_cost_weight": 1.35,
                "dist_road_km": 2.0,
                "dist_lte_km": 5.0,
                "place_name": "",
                "is_existing_tower": 0,
                "label_hint": "Hilltop Relay Ridge",
            }, min_sep_km=0.55)

    # 2) Nearby underserved / improvement / priority demand centers
    demand_df = near.copy()
    is_u = (demand_df["status"] == "underserved").astype(float)
    is_i = (demand_df["status"] == "improvement").astype(float)
    is_p = demand_df["h3"].isin(priority_h3_set).astype(float)
    demand_df["_dw"] = demand_df["population"].fillna(0.0) * (1.0 + 1.5 * is_u + 0.9 * is_i + 1.2 * is_p)
    for r in demand_df.sort_values("_dw", ascending=False).head(12).to_dict(orient="records"):
        if len(cands) >= max_new_candidates:
            break
        _add({
            "h3": str(r["h3"]),
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "elevation_m": float(r.get("elevation_m") or 0.0),
            "slope_deg": float(r.get("slope_deg") or 3.0),
            "roughness_m": float(r.get("roughness_m") or 10.0),
            "terrain_cost_weight": float(r.get("terrain_cost_weight") or 1.0),
            "dist_road_km": float(r.get("dist_road_km") or 2.0),
            "dist_lte_km": float(r.get("dist_lte_km") or 5.0),
            "place_name": str(r.get("place_name") or ""),
            "is_existing_tower": 0,
            "label_hint": "Demand Cluster Hub",
        }, min_sep_km=0.45)

    # 3) Existing nearby towers (4G/5G/ULAK + legacy 3G/2G upgrade candidates)
    for t in candidate_towers[:8]:
        t_la, t_lo = float(t["lat"]), float(t["lon"])
        th3 = h3.latlng_to_cell(t_la, t_lo, 9)
        _add({
            "h3": th3,
            "lat": t_la,
            "lon": t_lo,
            "elevation_m": float(t.get("elevation_m") or 0.0),
            "slope_deg": float(t.get("slope_deg") or 3.0),
            "roughness_m": float(t.get("roughness_m") or 10.0),
            "terrain_cost_weight": float(t.get("terrain_cost_weight") or 1.0),
            "dist_road_km": float(t.get("dist_road_km") or 0.8),
            "dist_lte_km": 0.5,
            "place_name": str(t.get("operator") or "Existing Tower"),
            "is_existing_tower": 1,
            "operator": str(t.get("operator") or "Existing Operator"),
            "radio": str(t.get("radio") or "LTE"),
            "station_type": str(t.get("station_type") or "Base Station"),
            "is_legacy": bool(t.get("is_legacy", str(t.get("radio", "")).upper() in {"UMTS", "GSM"})),
            "label_hint": f"Existing {t.get('operator', '')} ({t.get('radio', 'LTE')})",
        }, min_sep_km=0.10)

    return cands


def extract_candidate_features(
    candidates: list[dict[str, Any]],
    cluster_df: pd.DataFrame,
    target_h3: str,
    priority_h3_set: set[str],
    dem_sampler: Any | None = None,
    dist_exchange_km_fn: Callable[[float, float], float] | None = None,
) -> pd.DataFrame:
    """Compute all 24 candidate spatial/topographic/viewshed features in ~15-30 ms."""
    if not candidates or cluster_df.empty:
        return pd.DataFrame(columns=list(PLACEMENT_FEATURES))

    t_rows = cluster_df[cluster_df["h3"] == target_h3]
    if not t_rows.empty:
        t_lat = float(t_rows.iloc[0]["lat"])
        t_lon = float(t_rows.iloc[0]["lon"])
        t_elev = float(t_rows.iloc[0].get("elevation_m") or 0.0)
    else:
        t_lat = float(cluster_df["lat"].mean())
        t_lon = float(cluster_df["lon"].mean())
        t_elev = float(cluster_df["elevation_m"].mean()) if "elevation_m" in cluster_df else 0.0

    cl_lats = cluster_df["lat"].to_numpy(dtype=np.float64)
    cl_lons = cluster_df["lon"].to_numpy(dtype=np.float64)
    cl_elevs = (
        cluster_df["elevation_m"].fillna(t_elev).to_numpy(dtype=np.float64)
        if "elevation_m" in cluster_df.columns
        else np.full(len(cluster_df), t_elev)
    )
    cl_pop = cluster_df["population"].fillna(0.0).to_numpy(dtype=np.float64)
    cl_st = cluster_df["status"].astype(str).to_numpy()
    is_under = cl_st == "underserved"
    is_imp = cl_st == "improvement"
    is_srv = cl_st == "served"
    is_prio = cluster_df["h3"].astype(str).isin(priority_h3_set).to_numpy()
    cl_bldg = (
        cluster_df["osm_building_count"].fillna(0.0).to_numpy(dtype=np.float64)
        if "osm_building_count" in cluster_df.columns
        else np.zeros(len(cluster_df))
    )
    cl_anch = (
        cluster_df["public_institutions_count"].fillna(0.0).to_numpy(dtype=np.float64)
        if "public_institutions_count" in cluster_df.columns
        else np.zeros(len(cluster_df))
    ) + (
        cluster_df["commercial_hubs_count"].fillna(0.0).to_numpy(dtype=np.float64)
        if "commercial_hubs_count" in cluster_df.columns
        else np.zeros(len(cluster_df))
    )

    cl_mean_elev = float(np.mean(cl_elevs)) if len(cl_elevs) else t_elev
    # Demand-weighted centroid of underserved + improvement blocks
    dw = cl_pop * (np.where(is_under, 2.0, np.where(is_imp, 1.2, 0.15)))
    if float(dw.sum()) > 0.0:
        dc_lat = float(np.sum(cl_lats * dw) / np.sum(dw))
        dc_lon = float(np.sum(cl_lons * dw) / np.sum(dw))
    else:
        dc_lat, dc_lon = t_lat, t_lon

    # Select top 8 key demand sample points in cluster for fast viewshed clarity estimate
    top_k_idx = np.argsort(-dw)[: min(8, len(cluster_df))]
    sample_lats = cl_lats[top_k_idx]
    sample_lons = cl_lons[top_k_idx]
    sample_elevs = cl_elevs[top_k_idx]
    default_prof = get_station_profile("macro_45g_low", mode="new_site")

    cos_lat = max(math.cos(math.radians(t_lat)), 0.25)
    rows: list[dict[str, float]] = []
    for c in candidates:
        cla = float(c["lat"])
        clo = float(c["lon"])
        ce = float(c.get("elevation_m") or t_elev)
        if dem_sampler is not None and getattr(dem_sampler, "available", False):
            se = dem_sampler.sample_point(cla, clo)
            if se is not None and math.isfinite(float(se)):
                ce = float(se)

        # Fast equirectangular distance to all cluster hexes (~100x faster than Python haversine loop)
        dy_km = (cl_lats - cla) * 111.32
        dx_km = (cl_lons - clo) * 111.32 * cos_lat
        d_km = np.sqrt(dx_km * dx_km + dy_km * dy_km)
        m1 = d_km <= 1.2
        m3 = d_km <= 3.5

        d_target = haversine_km(cla, clo, t_lat, t_lon)
        d_cent = haversine_km(cla, clo, dc_lat, dc_lon)
        exch_km = (
            float(dist_exchange_km_fn(cla, clo))
            if dist_exchange_km_fn is not None
            else float(c.get("dist_lte_km") or 6.0)
        )

        # Fast 9-point LoS viewshed check (target + top 8 cluster demand blocks)
        v_lats = np.concatenate(([t_lat], sample_lats))
        v_lons = np.concatenate(([t_lon], sample_lons))
        v_elevs = np.concatenate(([t_elev], sample_elevs))
        rf_v = evaluate_rf_links_batch(
            station_lat=cla,
            station_lon=clo,
            station_elev_m=ce,
            target_lats=v_lats,
            target_lons=v_lons,
            target_elevs_m=v_elevs,
            profile=default_prof,
            dem_sampler=dem_sampler,
            n_samples=7,
        )
        target_los_obs = float(rf_v["los_obstruction_m"][0])
        clear_ratio = float(np.mean(rf_v["los_clear"][1:])) if len(rf_v["los_clear"]) > 1 else 1.0
        elev_pct = float(np.mean(cl_elevs <= ce)) if len(cl_elevs) else 0.5

        rows.append({
            "cand_elev_m": round(ce, 1),
            "elev_above_cluster_mean_m": round(ce - cl_mean_elev, 1),
            "elev_above_target_m": round(ce - t_elev, 1),
            "elev_pct_in_cluster": round(elev_pct, 3),
            "slope_deg": round(float(c.get("slope_deg") or 3.0), 2),
            "roughness_m": round(float(c.get("roughness_m") or 10.0), 1),
            "terrain_cost_weight": round(float(c.get("terrain_cost_weight") or 1.0), 3),
            "dist_to_target_km": round(d_target, 2),
            "dist_to_demand_centroid_km": round(d_cent, 2),
            "under_pop_1km": round(float(np.sum(cl_pop[m1 & is_under])), 1),
            "under_pop_3km": round(float(np.sum(cl_pop[m3 & is_under])), 1),
            "imp_pop_3km": round(float(np.sum(cl_pop[m3 & is_imp])), 1),
            "served_pop_3km": round(float(np.sum(cl_pop[m3 & is_srv])), 1),
            "under_hexes_3km": float(np.sum(m3 & is_under)),
            "imp_hexes_3km": float(np.sum(m3 & is_imp)),
            "nearby_priority_sites_3km": float(np.sum(m3 & is_prio)),
            "anchors_3km": round(float(np.sum(cl_anch[m3])), 1),
            "buildings_3km": round(float(np.sum(cl_bldg[m3])), 1),
            "target_los_obstruction_m": round(target_los_obs, 1),
            "sample_viewshed_clear_ratio": round(clear_ratio, 3),
            "dist_road_km": round(float(c.get("dist_road_km") or 2.0), 2),
            "dist_lte_km": round(float(c.get("dist_lte_km") or 5.0), 2),
            "dist_exchange_km": round(min(exch_km, 50.0), 2),
            "is_existing_tower": float(c.get("is_existing_tower") or 0.0),
        })

    return pd.DataFrame(rows, columns=list(PLACEMENT_FEATURES))


def derive_ground_truth_action(
    best_new_eval: dict[str, Any],
    best_upg_eval: dict[str, Any] | None,
    cluster_meta: dict[str, float],
) -> str:
    """Physics & economics oracle label for training `placement_action_clf.txt`."""
    target_is_imp = bool(cluster_meta.get("target_is_improvement", 0.0) >= 0.5)
    min_req_speed = 22.0 if target_is_imp else 10.0

    if best_upg_eval is not None:
        u_sum = best_upg_eval["summary"]
        u_util = float(best_upg_eval["utility"])
        n_util = float(best_new_eval["utility"])
        u_ok = (
            bool(u_sum.get("target_los_clear", False))
            and float(u_sum.get("target_after_mbps", 0.0)) >= min_req_speed
            and float(u_sum.get("target_dist_km", 99.0)) <= 6.0
        )
        # Prefer upgrading existing infrastructure when LoS is clear and ROI is competitive (>=88% of greenfield)
        if u_ok and u_util >= 0.88 * max(n_util, 1.0):
            return "upgrade_legacy_3g" if bool(best_upg_eval.get("is_legacy", False)) else "upgrade_existing_4g"

    # Greenfield new build: select optimal station technology for local morphology & backhaul
    bh_km = float(cluster_meta.get("cluster_backhaul_km", 4.0))
    bldg_h = float(cluster_meta.get("cluster_mean_bldg_h_m", 2.0))
    cl_pop = float(cluster_meta.get("cluster_under_pop", 0.0)) + float(cluster_meta.get("cluster_imp_pop", 0.0))

    if bh_km > 8.0 and bldg_h < 4.0:
        return "new_fwa_microwave"
    if target_is_imp or bldg_h >= 6.5 or cl_pop >= 3500.0:
        return "new_macro_5g_or_town"
    return "new_macro_45g_low"


def build_action_feature_row(
    best_new_eval: dict[str, Any],
    best_upg_eval: dict[str, Any] | None,
    cluster_meta: dict[str, float],
) -> dict[str, float]:
    """Assemble the 18-feature decision vector comparing Best Upgrade vs. Best New Build."""
    n_sum = best_new_eval["summary"]
    n_econ = best_new_eval["economics"]
    n_util = float(best_new_eval["utility"])
    n_capex = float(n_econ.get("total_capex_usd") or 100_000.0)

    if best_upg_eval is not None:
        u_sum = best_upg_eval["summary"]
        u_econ = best_upg_eval["economics"]
        u_util = float(best_upg_eval["utility"])
        u_capex = float(u_econ.get("total_capex_usd") or 55_000.0)
        return {
            "has_nearby_tower": 1.0,
            "best_upg_dist_km": float(u_sum.get("target_dist_km") or 15.0),
            "best_upg_is_legacy": 1.0 if bool(best_upg_eval.get("is_legacy", False)) else 0.0,
            "best_upg_los_obs_m": float(u_sum.get("target_los_obstruction_m") or 0.0),
            "best_upg_target_rsrp_dbm": float(u_sum.get("target_rsrp_dbm") or -120.0),
            "best_upg_utility": u_util,
            "best_new_utility": n_util,
            "utility_ratio_upg_vs_new": round(u_util / max(n_util, 1.0), 3),
            "capex_savings_usd": round(n_capex - u_capex, 1),
            "best_upg_target_after_mbps": float(u_sum.get("target_after_mbps") or 0.0),
            "best_new_target_after_mbps": float(n_sum.get("target_after_mbps") or 0.0),
            "cluster_under_pop": float(cluster_meta.get("cluster_under_pop", 0.0)),
            "cluster_imp_pop": float(cluster_meta.get("cluster_imp_pop", 0.0)),
            "cluster_priority_cnt": float(cluster_meta.get("cluster_priority_cnt", 0.0)),
            "cluster_mean_bldg_h_m": float(cluster_meta.get("cluster_mean_bldg_h_m", 0.0)),
            "cluster_mean_slope_deg": float(cluster_meta.get("cluster_mean_slope_deg", 3.0)),
            "cluster_backhaul_km": float(cluster_meta.get("cluster_backhaul_km", 4.0)),
            "target_is_improvement": float(cluster_meta.get("target_is_improvement", 0.0)),
        }

    return {
        "has_nearby_tower": 0.0,
        "best_upg_dist_km": 20.0,
        "best_upg_is_legacy": 0.0,
        "best_upg_los_obs_m": 200.0,
        "best_upg_target_rsrp_dbm": -135.0,
        "best_upg_utility": 0.0,
        "best_new_utility": n_util,
        "utility_ratio_upg_vs_new": 0.0,
        "capex_savings_usd": 0.0,
        "best_upg_target_after_mbps": 0.0,
        "best_new_target_after_mbps": float(n_sum.get("target_after_mbps") or 0.0),
        "cluster_under_pop": float(cluster_meta.get("cluster_under_pop", 0.0)),
        "cluster_imp_pop": float(cluster_meta.get("cluster_imp_pop", 0.0)),
        "cluster_priority_cnt": float(cluster_meta.get("cluster_priority_cnt", 0.0)),
        "cluster_mean_bldg_h_m": float(cluster_meta.get("cluster_mean_bldg_h_m", 0.0)),
        "cluster_mean_slope_deg": float(cluster_meta.get("cluster_mean_slope_deg", 3.0)),
        "cluster_backhaul_km": float(cluster_meta.get("cluster_backhaul_km", 4.0)),
        "target_is_improvement": float(cluster_meta.get("target_is_improvement", 0.0)),
    }


def evaluate_candidate_full(
    cand: dict[str, Any],
    cluster_df: pd.DataFrame,
    target_h3: str,
    priority_h3_set: set[str],
    elev_map: dict[str, float],
    dem_sampler: Any | None = None,
    dist_exchange_km_fn: Callable[[float, float], float] | None = None,
    station_profile: str | None = None,
) -> dict[str, Any]:
    """Run exact RF footprint simulation + area-wide economics on one candidate station."""
    is_ex = bool(cand.get("is_existing_tower", 0))
    mode = "upgrade_tower" if is_ex else "new_site"
    ex_rad = str(cand.get("radio") or "LTE") if is_ex else None
    prof = get_station_profile(station_profile, mode=mode, existing_radio=ex_rad)

    st_lat, st_lon = float(cand["lat"]), float(cand["lon"])
    st_elev = float(cand.get("elevation_m") or 0.0)
    if dem_sampler is not None and getattr(dem_sampler, "available", False):
        se = dem_sampler.sample_point(st_lat, st_lon)
        if se is not None and math.isfinite(float(se)):
            st_elev = float(se)

    exch_km = float(dist_exchange_km_fn(st_lat, st_lon)) if dist_exchange_km_fn is not None else None
    st_lte = 0.6 if is_ex else float(cand.get("dist_lte_km") or 5.0)
    st_road = float(cand.get("dist_road_km") or 2.0)
    st_slope = float(cand.get("slope_deg") or 3.0)
    st_tw = float(cand.get("terrain_cost_weight") or 1.0)

    _, summary = simulate_footprint_hexes(
        cluster_df,
        station_lat=st_lat,
        station_lon=st_lon,
        station_elev_m=st_elev,
        target_h3=target_h3,
        elev_by_h3=elev_map,
        mode=mode,
        station_backhaul_km=st_lte,
        station_slope_deg=st_slope,
        resolution=9,
        dem_sampler=dem_sampler,
        station_profile=prof["key"],
        existing_radio=ex_rad,
        priority_h3_set=priority_h3_set,
    )
    area_km2 = max(int(summary["affected_hexes"]) * 0.105, 0.105)
    dens = float(summary["total_population_impacted"]) / area_km2
    econ = estimate_footprint_economics(
        newly_served_pop=float(summary["residents_newly_above_10mbps"]),
        improved_underserved_pop=float(summary["improved_underserved_pop"]),
        served_boosted_pop=float(summary["served_boosted_pop"]),
        total_buildings=int(summary["total_buildings_impacted"]),
        newly_served_buildings=int(summary["buildings_newly_above_10mbps"]),
        schools_count=int(summary["schools_impacted"]),
        health_facilities_count=int(summary["health_facilities_impacted"]),
        civic_institutions_count=int(summary["civic_institutions_impacted"]),
        commercial_hubs_count=int(summary.get("commercial_hubs_impacted", 0)),
        nearest_lte_km=st_lte,
        dist_road_km=st_road,
        terrain_cost_weight=st_tw,
        pop_density_km2=dens,
        force_upgrade=is_ex,
        station_profile=prof["key"],
        dist_exchange_km=exch_km,
    )
    util = compute_regional_utility(summary, econ)
    return {
        "cand": cand,
        "mode": mode,
        "station_profile": prof["key"],
        "station_profile_label": prof["label"],
        "is_legacy": bool(cand.get("is_legacy", False)),
        "summary": summary,
        "economics": econ,
        "utility": util,
    }


class PlacementAdvisor:
    """Runtime inference wrapper for GapMap's isolated AI Placement & Upgrade models."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.rank_model_path = self.models_dir / "placement_advisor_lgbm.txt"
        self.action_model_path = self.models_dir / "placement_action_clf.txt"
        self.meta_path = self.models_dir / "placement_advisor_meta.json"
        self._rank_booster: lgb.Booster | None = None
        self._action_booster: lgb.Booster | None = None
        self._meta: dict[str, Any] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.rank_model_path.exists():
            self._rank_booster = lgb.Booster(model_file=str(self.rank_model_path))
        if self.action_model_path.exists():
            self._action_booster = lgb.Booster(model_file=str(self.action_model_path))
        if self.meta_path.exists():
            try:
                self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self._meta = {}
        self._loaded = True

    @property
    def models_available(self) -> bool:
        self._ensure_loaded()
        return self._rank_booster is not None and self._action_booster is not None

    def recommend(
        self,
        target_h3: str,
        cluster_df: pd.DataFrame,
        candidate_towers: list[dict[str, Any]],
        priority_h3_set: set[str],
        elev_map: dict[str, float],
        dem_sampler: Any | None = None,
        dist_exchange_km_fn: Callable[[float, float], float] | None = None,
        backhaul_stations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Score regional candidates, compare Build vs. Upgrade, and return Top-3 sites + AI Verdict."""
        self._ensure_loaded()
        if cluster_df.empty:
            return {
                "model_backed": self.models_available,
                "recommended_action": "new_macro_45g_low",
                "recommended_mode": "new_site",
                "recommended_station_profile": "macro_45g_low",
                "headline": "Build New 4.5G Rural Macro",
                "rationale": "Insufficient cluster rows around target.",
                "confidence_pct": 50.0,
                "capex_savings_vs_alt_usd": 0,
                "cluster_context": {},
                "recommended_new_sites": [],
                "best_upgrade_option": None,
            }

        t_rows = cluster_df[cluster_df["h3"] == target_h3]
        t_row = t_rows.iloc[0] if not t_rows.empty else cluster_df.iloc[0]
        target_is_imp = 1.0 if str(t_row.get("status", "")) == "improvement" else 0.0

        cluster_under_cnt = int((cluster_df["status"] == "underserved").sum())
        cluster_imp_cnt = int((cluster_df["status"] == "improvement").sum())
        cluster_prio_cnt = int(cluster_df["h3"].astype(str).isin(priority_h3_set).sum())
        cluster_under_pop = float(cluster_df.loc[cluster_df["status"] == "underserved", "population"].sum())
        cluster_imp_pop = float(cluster_df.loc[cluster_df["status"] == "improvement", "population"].sum())
        cluster_bldg_h = (
            float(cluster_df["ghsl_height_mean_m"].fillna(0.0).mean())
            if "ghsl_height_mean_m" in cluster_df.columns
            else 2.0
        )
        cluster_slope = (
            float(cluster_df["slope_deg"].fillna(3.0).mean())
            if "slope_deg" in cluster_df.columns
            else 3.0
        )
        t_lte_km = float(t_row.get("dist_lte_km") or 5.0)
        t_exch_km = (
            float(dist_exchange_km_fn(float(t_row["lat"]), float(t_row["lon"])))
            if dist_exchange_km_fn is not None
            else t_lte_km
        )
        cluster_bh_km = min(t_lte_km, t_exch_km, float(t_row.get("dist_road_km") or 4.0) + 1.5)
        cluster_meta = {
            "cluster_under_pop": cluster_under_pop,
            "cluster_imp_pop": cluster_imp_pop,
            "cluster_priority_cnt": float(cluster_prio_cnt),
            "cluster_mean_bldg_h_m": cluster_bldg_h,
            "cluster_mean_slope_deg": cluster_slope,
            "cluster_backhaul_km": cluster_bh_km,
            "target_is_improvement": target_is_imp,
        }

        cands = _select_candidate_rows(
            cluster_df=cluster_df,
            target_h3=target_h3,
            candidate_towers=candidate_towers,
            priority_h3_set=priority_h3_set,
            max_new_candidates=24,
            elev_map=elev_map,
        )
        feat_df = extract_candidate_features(
            candidates=cands,
            cluster_df=cluster_df,
            target_h3=target_h3,
            priority_h3_set=priority_h3_set,
            dem_sampler=dem_sampler,
            dist_exchange_km_fn=dist_exchange_km_fn,
        )

        # Stage 1: Fast AI screening via placement_advisor_lgbm.txt
        if self._rank_booster is not None and not feat_df.empty:
            pred_scores = np.asarray(self._rank_booster.predict(feat_df[list(PLACEMENT_FEATURES)]), dtype=float)
        else:
            # Clean heuristic fallback only when model artifact is absent (e.g. unit tests)
            pred_scores = (
                feat_df["under_pop_3km"].to_numpy() * 0.6
                + feat_df["imp_pop_3km"].to_numpy() * 0.35
                + feat_df["sample_viewshed_clear_ratio"].to_numpy() * 350.0
                - feat_df["target_los_obstruction_m"].to_numpy() * 4.0
                + feat_df["is_existing_tower"].to_numpy() * 160.0
            )

        # Choose greenfield technology matched to morphology for verification
        if cluster_bh_km > 8.0 and cluster_bldg_h < 4.0:
            new_prof_key = "fwa_microwave"
        elif target_is_imp >= 0.5 or cluster_bldg_h >= 6.5 or (cluster_under_pop + cluster_imp_pop) >= 3500.0:
            new_prof_key = "macro_5g_nr"
        else:
            new_prof_key = "macro_45g_low"
        new_mast_h = float(get_station_profile(new_prof_key, mode="new_site").get("mast_height_m", 35.0))

        # STRICT BACKHAUL NETWORK CONNECTIVITY CHECK:
        # Every greenfield candidate MUST be checked for Clear LoS to >=1 existing station (or <=1.2 km fiber).
        bh_pool = backhaul_stations if backhaul_stations is not None else candidate_towers
        bh_by_idx: dict[int, dict[str, Any]] = {}
        target_obs_arr = (
            feat_df["target_los_obstruction_m"].to_numpy(dtype=float)
            if not feat_df.empty
            else np.zeros(len(cands))
        )

        new_idxs = [i for i, c in enumerate(cands) if int(c.get("is_existing_tower", 0)) == 0]
        upg_idxs = [i for i, c in enumerate(cands) if int(c.get("is_existing_tower", 0)) == 1]

        for i in new_idxs:
            c = cands[i]
            bh_by_idx[i] = evaluate_backhaul_los(
                station_lat=float(c["lat"]),
                station_lon=float(c["lon"]),
                station_elev_m=float(c.get("elevation_m") or 0.0),
                existing_stations=bh_pool,
                mast_height_m=new_mast_h,
                dem_sampler=dem_sampler,
                elev_by_h3=elev_map,
                max_backhaul_km=25.0,
            )

        # Tiered feasibility ordering:
        #   Tier 0 (Gold): Clear Backhaul LoS to >=1 existing station AND Clear LoS to target village
        #   Tier 1 (Connected): Clear Backhaul LoS to >=1 existing station (even if target has partial ridge)
        #   Tier 2 (Last resort): Only used if literally ZERO sites in the entire search area have Backhaul LoS
        def _new_cand_sort_key(idx: int) -> tuple[int, float]:
            bh_ok = bool(bh_by_idx.get(idx, {}).get("backhaul_los_clear", False))
            tgt_ok = float(target_obs_arr[idx]) <= 1.5
            tier = 0 if (bh_ok and tgt_ok) else (1 if bh_ok else 2)
            return (tier, -float(pred_scores[idx]))

        new_idxs.sort(key=_new_cand_sort_key)
        upg_idxs.sort(key=lambda i: -float(pred_scores[i]))

        # Only consider backhaul-connected candidates when at least one connected candidate exists!
        connected_new_idxs = [i for i in new_idxs if bool(bh_by_idx.get(i, {}).get("backhaul_los_clear", False))]
        eligible_new_idxs = connected_new_idxs if connected_new_idxs else new_idxs

        # Pick diverse Top-3 feasible greenfield sites (>= 0.65 km separation) for full physics verification
        chosen_new: list[int] = []
        for idx in eligible_new_idxs:
            if not chosen_new:
                chosen_new.append(idx)
            else:
                la, lo = float(cands[idx]["lat"]), float(cands[idx]["lon"])
                if all(
                    haversine_km(la, lo, float(cands[j]["lat"]), float(cands[j]["lon"])) >= 0.65
                    for j in chosen_new
                ):
                    chosen_new.append(idx)
            if len(chosen_new) >= 3:
                break
        if len(chosen_new) < min(3, len(eligible_new_idxs)):
            for idx in eligible_new_idxs:
                if idx not in chosen_new:
                    chosen_new.append(idx)
                if len(chosen_new) >= 3:
                    break

        new_evals: list[dict[str, Any]] = []
        for i in chosen_new:
            ev = evaluate_candidate_full(
                cands[i], cluster_df, target_h3, priority_h3_set, elev_map,
                dem_sampler=dem_sampler, dist_exchange_km_fn=dist_exchange_km_fn,
                station_profile=new_prof_key,
            )
            ev["backhaul"] = bh_by_idx[i]
            new_evals.append(ev)

        # Strictly prioritize Clear Backhaul LoS -> Clear Target LoS -> highest regional AI utility
        new_evals.sort(
            key=lambda ev: (
                0 if bool(ev["backhaul"].get("backhaul_los_clear", False)) else 1,
                0 if bool(ev["summary"].get("target_los_clear", False)) else 1,
                -float(ev["utility"]),
            )
        )

        upg_evals: list[dict[str, Any]] = []
        for i in upg_idxs[:2]:
            ev = evaluate_candidate_full(
                cands[i], cluster_df, target_h3, priority_h3_set, elev_map,
                dem_sampler=dem_sampler, dist_exchange_km_fn=dist_exchange_km_fn,
            )
            # Existing towers are already connected to the carrier's backhaul network!
            ev["backhaul"] = {
                "backhaul_los_clear": True,
                "backhaul_connected_count": 1,
                "backhaul_link_type": "Existing Connected Backhaul",
                "best_backhaul_label": str(cands[i].get("operator") or "Existing Network"),
                "best_backhaul_dist_km": 0.0,
                "best_backhaul_lat": float(cands[i]["lat"]),
                "best_backhaul_lon": float(cands[i]["lon"]),
                "best_backhaul_obstruction_m": 0.0,
            }
            upg_evals.append(ev)
        upg_evals.sort(key=lambda ev: -float(ev["utility"]))

        best_new = new_evals[0]
        best_upg = upg_evals[0] if upg_evals else None
        best_new_bh_clear = bool(best_new["backhaul"].get("backhaul_los_clear", False))

        # Stage 2: Action & Station-Type Decision via isolated placement_action_clf.txt
        act_row = build_action_feature_row(best_new, best_upg, cluster_meta)
        oracle_act = derive_ground_truth_action(best_new, best_upg, cluster_meta)

        if self._action_booster is not None:
            probs = np.asarray(
                self._action_booster.predict(pd.DataFrame([act_row])[list(ACTION_FEATURES)]),
                dtype=float,
            ).ravel()
            if len(probs) == len(ACTION_CLASSES):
                # Enforce physical feasibility: never recommend upgrade if no nearby tower or hard ridge blockage
                if best_upg is None or not bool(best_upg["summary"].get("target_los_clear", False)):
                    probs[0] = 0.0
                    probs[1] = 0.0
                elif not best_new_bh_clear:
                    # If no greenfield site has backhaul LoS, strongly prefer upgrading the connected existing tower
                    probs[2] *= 0.10
                    probs[3] *= 0.10
                    probs[4] *= 0.10
                elif bool(best_upg.get("is_legacy", False)):
                    probs[0] *= 0.25
                else:
                    probs[1] *= 0.25
                p_sum = float(probs.sum())
                if p_sum > 0.0:
                    probs = probs / p_sum
                    best_cls = int(np.argmax(probs))
                    rec_action = ACTION_CLASSES[best_cls]
                    conf_pct = round(float(probs[best_cls]) * 100.0, 1)
                else:
                    rec_action = oracle_act
                    conf_pct = 78.0
            else:
                rec_action = oracle_act
                conf_pct = 78.0
        else:
            rec_action = oracle_act
            conf_pct = 82.0

        meta = ACTION_METADATA[rec_action]
        is_rec_upg = meta["mode"] == "upgrade_tower" and best_upg is not None
        primary_eval = best_upg if is_rec_upg else best_new
        alt_eval = best_new if is_rec_upg else best_upg
        capex_diff = (
            int(alt_eval["economics"]["total_capex_usd"]) - int(primary_eval["economics"]["total_capex_usd"])
            if alt_eval is not None
            else 0
        )

        # Build concise planner rationale (explicitly reporting Backhaul Network LoS status!)
        p_sum = primary_eval["summary"]
        p_econ = primary_eval["economics"]
        p_bh = primary_eval.get("backhaul", {})
        if is_rec_upg and best_upg is not None:
            op = best_upg["cand"].get("operator") or "Existing Operator"
            rad = best_upg["cand"].get("radio") or "LTE"
            sav_txt = f", saving {format_usd(capex_diff)} CAPEX vs. building new" if capex_diff > 0 else ""
            rationale = (
                f"Existing {op} ({rad}) tower {p_sum['target_dist_km']:.1f} km away already has network backhaul & "
                f"clear LoS ({p_sum['target_rsrp_dbm']:.0f} dBm · {p_sum['target_signal_tier'].title()})"
                f"{sav_txt}. Covers {p_sum['newly_served_hexes']} underserved & "
                f"{p_sum['improvement_upgraded_hexes']} improvement blocks "
                f"({p_sum['total_population_impacted']:,.0f} residents) at {p_econ['cost_per_household_display']}/hh."
            )
        else:
            upg_note = ""
            if best_upg is not None:
                u_s = best_upg["summary"]
                if not u_s.get("target_los_clear", True):
                    upg_note = f" Nearest existing tower is blocked by a {u_s['target_los_obstruction_m']:.0f} m ridge."
                elif u_s.get("target_dist_km", 0.0) > 5.0:
                    upg_note = f" Nearest existing tower is {u_s['target_dist_km']:.1f} km away (weak fringe signal)."
                else:
                    upg_note = (
                        " New site achieves higher multi-zone ROI across surrounding underserved/improvement blocks."
                    )
            if p_bh.get("backhaul_los_clear"):
                bh_lbl = p_bh.get("best_backhaul_label", "Existing Station")
                bh_dk = float(p_bh.get("best_backhaul_dist_km") or 0.0)
                bh_txt = f"{p_bh.get('backhaul_link_type', 'Backhaul Clear LoS')} -> {bh_lbl} ({bh_dk:.1f} km)"
            else:
                bh_txt = (
                    f"⚠ No single-hop Backhaul LoS ({p_bh.get('best_backhaul_obstruction_m', 0.0):.0f} m ridge to "
                    f"{p_bh.get('best_backhaul_label', 'nearest station')}) — relay hop or fiber trench needed"
                )
            rationale = (
                f"AI #1 site ({primary_eval['cand'].get('label_hint', 'Optimal Site')}, "
                f"{p_sum['target_dist_km']:.1f} km from target · {bh_txt}) "
                f"lifts {p_sum['newly_served_hexes']} underserved & upgrades {p_sum['improvement_upgraded_hexes']} "
                f"improvement blocks ({p_sum['priority_sites_covered']} priority sites · "
                f"{p_sum['total_population_impacted']:,.0f} residents) for {p_econ['total_capex_display']}."
                f"{upg_note}"
            )

        def _serialize_opt(ev: dict[str, Any], rank: int) -> dict[str, Any]:
            c = ev["cand"]
            s = ev["summary"]
            e = ev["economics"]
            bh = ev.get("backhaul", {})
            return {
                "rank": rank,
                "mode": ev["mode"],
                "station_profile": ev["station_profile"],
                "station_profile_label": ev["station_profile_label"],
                "label": c.get("label_hint") or (f"AI Site #{rank}" if ev["mode"] == "new_site" else "Existing Tower"),
                "operator": c.get("operator"),
                "radio": c.get("radio"),
                "station_type": c.get("station_type"),
                "is_legacy": bool(ev.get("is_legacy", False)),
                "lat": round(float(c["lat"]), 5),
                "lon": round(float(c["lon"]), 5),
                "h3": str(c["h3"]),
                "elevation_m": round(float(c.get("elevation_m") or 0.0), 1),
                "dist_to_target_km": float(s["target_dist_km"]),
                "target_los_clear": bool(s["target_los_clear"]),
                "target_los_obstruction_m": float(s["target_los_obstruction_m"]),
                "target_rsrp_dbm": float(s["target_rsrp_dbm"]),
                "target_signal_tier": str(s["target_signal_tier"]),
                "target_after_mbps": float(s["target_after_mbps"]),
                "backhaul_los_clear": bool(bh.get("backhaul_los_clear", False)),
                "backhaul_connected_count": int(bh.get("backhaul_connected_count", 0)),
                "backhaul_link_type": str(bh.get("backhaul_link_type", "")),
                "best_backhaul_label": bh.get("best_backhaul_label"),
                "best_backhaul_dist_km": bh.get("best_backhaul_dist_km"),
                "best_backhaul_obstruction_m": float(bh.get("best_backhaul_obstruction_m") or 0.0),
                "best_backhaul_is_simulated": bool(bh.get("best_backhaul_is_simulated", False)),
                "newly_served_hexes": int(s["newly_served_hexes"]),
                "improvement_upgraded_hexes": int(s["improvement_upgraded_hexes"]),
                "priority_sites_covered": int(s["priority_sites_covered"]),
                "affected_hexes": int(s["affected_hexes"]),
                "total_population_impacted": float(s["total_population_impacted"]),
                "residents_newly_above_10mbps": float(s["residents_newly_above_10mbps"]),
                "total_capex_usd": int(e["total_capex_usd"]),
                "total_capex_display": str(e["total_capex_display"]),
                "cost_per_household_display": str(e["cost_per_household_display"]),
                "payback_display": str(e.get("payback_display") or ""),
                "utility_score": float(ev["utility"]),
            }

        return {
            "model_backed": self.models_available,
            "recommended_action": rec_action,
            "recommended_mode": meta["mode"] if (meta["mode"] == "new_site" or best_upg is not None) else "new_site",
            "recommended_station_profile": (
                best_upg["station_profile"] if is_rec_upg and best_upg is not None else meta["station_profile"]
            ),
            "headline": meta["title"],
            "short_badge": meta["short_badge"],
            "rationale": rationale,
            "confidence_pct": conf_pct,
            "capex_savings_vs_alt_usd": max(capex_diff, 0),
            "capex_savings_display": format_usd(max(capex_diff, 0)) if capex_diff > 0 else "$0",
            "cluster_context": {
                "underserved_hexes": cluster_under_cnt,
                "improvement_hexes": cluster_imp_cnt,
                "priority_sites": cluster_prio_cnt,
                "underserved_pop": round(cluster_under_pop, 0),
                "improvement_pop": round(cluster_imp_pop, 0),
                "nearest_exchange_km": round(t_exch_km, 1),
            },
            "recommended_new_sites": [_serialize_opt(ev, r) for r, ev in enumerate(new_evals[:3], start=1)],
            "best_upgrade_option": _serialize_opt(best_upg, 1) if best_upg is not None else None,
        }
