"""Potential Improvement Zone scoring: ML fast-broadband gap + community/institution scale + USD ROI.

Identifies inhabited residential H3 Res-9 micro-blocks that already meet the ITU 10 Mb/s floor
yet sit below the 25 Mb/s fast-broadband benchmark where dense population, Overture satellite
buildings, public institutions, non-saturated radio infrastructure, and commercial economics
prove that network upgrades deliver strong real-world impact without flooding empty rural land.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gapmap.economics import estimate_deployment_economics
from gapmap.siting import infrastructure_deficit_multiplier

DEFAULT_IMPROVEMENT_CFG: dict[str, Any] = {
    "fast_broadband_kbps": 25_000.0,
    "min_speed_kbps": 10_000.0,
    "min_population": 150.0,
    "min_buildings": 25,
    "min_inst_population": 25.0,
    "max_sites_5km": 35.0,
    "min_score": 0.40,
}


def improvement_tier_label(
    score: float | None,
    cost_per_resident_usd: float | None = None,
    public_institutions_count: int = 0,
) -> str | None:
    """Classify a qualifying Potential Improvement Zone into an actionable planning tier."""
    if score is None or not np.isfinite(float(score)) or float(score) <= 0.0:
        return None
    sc = float(score)
    cpr = (
        float(cost_per_resident_usd)
        if (cost_per_resident_usd is not None and np.isfinite(float(cost_per_resident_usd)))
        else 9999.0
    )
    pub = int(public_institutions_count or 0)
    if cpr <= 280.0 and sc >= 0.50:
        return "Prime Commercial ROI"
    if pub >= 1 and sc >= 0.45:
        return "Institutional & Community Anchor"
    return "High-Impact Upgrade Zone"


def score_improvement_zones(
    df: pd.DataFrame,
    effective_speed_kbps: np.ndarray | pd.Series,
    *,
    fast_gap_prob: np.ndarray | pd.Series | None = None,
    measured: np.ndarray | pd.Series | None = None,
    non_residential_mask: np.ndarray | pd.Series | None = None,
    improvement_cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate every micro-block for Potential Improvement Zone eligibility and ROI score.

    Returns a dict of aligned numpy arrays:
      - `is_improvement` (bool): True iff the block passes all anti-empty-land / non-saturated
        gates AND `improvement_score >= min_score`.
      - `improvement_score` (float64, 0.0–1.0): 4-pillar investment attractiveness score (0.0 for
        blocks outside the `[10, 25)` Mb/s eligible candidate pool).
      - `improvement_demand` (float64): Priority siting demand for `siting_improvement_r9.parquet`.
      - `improvement_cpr_usd` (float64): Single-block CAPEX per resident (USD) for candidates (NaN else).
    """
    cfg = {**DEFAULT_IMPROVEMENT_CFG, **(improvement_cfg or {})}
    n = len(df)
    is_imp = np.zeros(n, dtype=bool)
    scores = np.zeros(n, dtype=float)
    demand = np.zeros(n, dtype=float)
    cpr_arr = np.full(n, np.nan, dtype=float)
    if n == 0:
        return {
            "is_improvement": is_imp,
            "improvement_score": scores,
            "improvement_demand": demand,
            "improvement_cpr_usd": cpr_arr,
        }

    min_spd_mbps = float(cfg["min_speed_kbps"]) / 1000.0
    fast_mbps = float(cfg["fast_broadband_kbps"]) / 1000.0
    span_mbps = max(fast_mbps - min_spd_mbps, 1.0)
    min_pop = float(cfg["min_population"])
    min_bldg = int(cfg["min_buildings"])
    min_inst_pop = float(cfg["min_inst_population"])
    max_sites5 = float(cfg["max_sites_5km"])
    min_score = float(cfg["min_score"])

    eff_mbps = np.asarray(effective_speed_kbps, dtype=float) / 1000.0
    pop = df["population"].fillna(0.0).to_numpy(dtype=float) if "population" in df.columns else np.zeros(n)
    bldg = (
        df["osm_building_count"].fillna(0.0).to_numpy(dtype=float)
        if "osm_building_count" in df.columns
        else (df["building_count"].fillna(0.0).to_numpy(dtype=float) if "building_count" in df.columns else np.zeros(n))
    )
    schools = df["schools_count"].fillna(0.0).to_numpy(dtype=float) if "schools_count" in df.columns else np.zeros(n)
    health = (
        df["health_facilities_count"].fillna(0.0).to_numpy(dtype=float)
        if "health_facilities_count" in df.columns
        else np.zeros(n)
    )
    pub = (
        df["public_institutions_count"].fillna(0.0).to_numpy(dtype=float)
        if "public_institutions_count" in df.columns
        else (schools + health)
    )
    civic = np.maximum(pub - schools - health, 0.0)
    comm = (
        df["commercial_hubs_count"].fillna(0.0).to_numpy(dtype=float)
        if "commercial_hubs_count" in df.columns
        else np.zeros(n)
    )
    sites5 = df["sites_5km"].fillna(0.0).to_numpy(dtype=float) if "sites_5km" in df.columns else np.zeros(n)
    lte2 = df["lte_sites_2km"].fillna(0.0).to_numpy(dtype=float) if "lte_sites_2km" in df.columns else np.zeros(n)
    dist_lte = df["dist_lte_km"].fillna(5.0).to_numpy(dtype=float) if "dist_lte_km" in df.columns else np.full(n, 5.0)
    dist_road = (
        df["dist_road_km"].fillna(1.5).to_numpy(dtype=float) if "dist_road_km" in df.columns else np.full(n, 1.5)
    )
    tw = (
        df["terrain_cost_weight"].fillna(1.0).to_numpy(dtype=float)
        if "terrain_cost_weight" in df.columns
        else np.ones(n)
    )
    los_m = df["los_obstruction_m"].fillna(0.0).to_numpy(dtype=float) if "los_obstruction_m" in df.columns else None
    lat_ms = (
        df["network_latency_ms"].fillna(25.0).to_numpy(dtype=float)
        if "network_latency_ms" in df.columns
        else np.full(n, 25.0)
    )

    if non_residential_mask is not None:
        non_res = np.asarray(non_residential_mask, dtype=bool)
    elif "is_non_residential" in df.columns:
        non_res = df["is_non_residential"].fillna(False).to_numpy(dtype=bool)
    else:
        non_res = np.zeros(n, dtype=bool)

    if measured is not None:
        meas = np.asarray(measured, dtype=bool)
    elif "measured" in df.columns:
        meas = df["measured"].fillna(False).to_numpy(dtype=bool)
    else:
        meas = np.zeros(n, dtype=bool)
    fgp = (
        np.clip(np.asarray(fast_gap_prob, dtype=float), 0.0, 1.0)
        if fast_gap_prob is not None
        else np.ones(n, dtype=float)
    )

    # Hard gates:
    # 1) Speed strictly inside [10, 25) Mb/s (already meets ITU 10 Mb/s; below 25 Mb/s fast-broadband goal)
    # 2) Inhabited residential block (zero OSB / industrial / uninhabited land)
    # 3) Non-saturated wireless corridor (sites_5km < 35)
    # 4) Community OR Public/Commercial Anchor (eliminates empty rural fields & isolated farms)
    in_band = (eff_mbps >= min_spd_mbps) & (eff_mbps < fast_mbps)
    community_anchor = (pop >= min_pop) & (bldg >= min_bldg)
    institution_anchor = ((pub >= 1.0) | (comm >= 1.0)) & (pop >= min_inst_pop)
    cand_mask = in_band & (~non_res) & (pop >= 1.0) & (sites5 < max_sites5) & (community_anchor | institution_anchor)

    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        return {
            "is_improvement": is_imp,
            "improvement_score": scores,
            "improvement_demand": demand,
            "improvement_cpr_usd": cpr_arr,
        }

    # Pillar 4 economics computed strictly on candidates (~0.5% of Turkey -> <0.2 s)
    cpr_sub = np.empty(len(cand_idx), dtype=float)
    for k, i in enumerate(cand_idx):
        econ = estimate_deployment_economics(
            population=float(pop[i]),
            nearest_lte_km=float(dist_lte[i]),
            dist_road_km=float(dist_road[i]),
            terrain_cost_weight=float(tw[i]),
            schools_count=int(schools[i]),
            health_facilities_count=int(health[i]),
            commercial_hubs_count=int(comm[i]),
        )
        cpr_sub[k] = float(econ["cost_per_resident_usd"])
    cpr_arr[cand_idx] = cpr_sub

    # 4-Pillar Composite Improvement Score [0, 1]
    gap25 = np.clip((fast_mbps - eff_mbps[cand_idx]) / span_mbps, 0.0, 1.0)
    # Modulate unmeasured headroom gently by calibrated ML P(speed < 25 Mb/s)
    ml_conf = np.where(meas[cand_idx], 1.0, np.clip(0.55 + 0.45 * fgp[cand_idx], 0.55, 1.0))
    lat_pen = np.clip((lat_ms[cand_idx] - 25.0) / 40.0, 0.0, 0.35)
    need_f = np.clip(0.75 * gap25 * ml_conf + 0.25 * lat_pen, 0.05, 1.0)

    pop_f = np.clip(np.log1p(pop[cand_idx]) / np.log1p(1200.0), 0.0, 1.0)
    bldg_f = np.clip(np.log1p(bldg[cand_idx]) / np.log1p(200.0), 0.0, 1.0)
    scale_f = 0.60 * pop_f + 0.40 * bldg_f

    inst_f = np.clip(
        0.55 * np.minimum(schools[cand_idx], 2.0)
        + 0.35 * np.minimum(health[cand_idx], 2.0)
        + 0.30 * np.minimum(comm[cand_idx], 2.0)
        + 0.20 * np.minimum(civic[cand_idx], 2.0),
        0.0,
        1.0,
    )
    econ_f = np.clip(1.0 - (cpr_sub - 100.0) / 900.0, 0.0, 1.0)

    sc_sub = np.round(0.30 * need_f + 0.25 * scale_f + 0.20 * inst_f + 0.25 * econ_f, 4)
    scores[cand_idx] = sc_sub

    qual_sub = sc_sub >= min_score
    qual_idx = cand_idx[qual_sub]
    is_imp[qual_idx] = True

    if len(qual_idx) > 0:
        los_q = los_m[qual_idx] if los_m is not None else None
        infra_mult = infrastructure_deficit_multiplier(dist_lte[qual_idx], lte2[qual_idx], sites5[qual_idx], los_q)
        eq_ben = (
            pop[qual_idx]
            + 120.0 * np.minimum(schools[qual_idx], 3.0)
            + 36.0 * np.minimum(health[qual_idx], 3.0)
            + 25.0 * np.minimum(comm[qual_idx], 3.0)
            + 15.0 * np.minimum(civic[qual_idx], 3.0)
        )
        social_mult = np.clip(
            1.0
            + 0.25 * np.minimum(schools[qual_idx], 3.0)
            + 0.10 * np.minimum(health[qual_idx], 3.0)
            + 0.08 * np.minimum(comm[qual_idx], 3.0)
            + 0.05 * np.minimum(civic[qual_idx], 3.0),
            1.0,
            2.2,
        )
        # Weight siting demand by economic efficiency so commercial/community ROI leads
        econ_boost = np.clip(350.0 / np.maximum(cpr_arr[qual_idx], 100.0), 0.45, 2.2)
        demand[qual_idx] = np.round(eq_ben * (scores[qual_idx] ** 1.25) * social_mult * infra_mult * econ_boost, 2)

    return {
        "is_improvement": is_imp,
        "improvement_score": scores,
        "improvement_demand": demand,
        "improvement_cpr_usd": cpr_arr,
    }
