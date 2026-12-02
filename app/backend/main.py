r"""GapMap Türkiye API (FastAPI).

Run:  .\.venv\Scripts\uvicorn.exe app.backend.main:app --reload
Then open http://127.0.0.1:8000/ (interactive map) or /docs (OpenAPI).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Literal

import duckdb
import h3
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gapmap.artifacts import ArtifactManifest, load_manifest, load_model_artifact
from gapmap.calibration import load_calibrator
from gapmap.charts import (
    svg_population_impact_bar,
    svg_shap_drivers_chart,
    svg_simulation_speed_compliance_chart,
    svg_speed_uplift_chart,
)
from gapmap.config import REPO_ROOT, load_config
from gapmap.economics import (
    allocate_station_cost_to_hexes,
    estimate_deployment_economics,
    estimate_footprint_economics,
    estimate_portfolio_economics,
    format_usd,
)
from gapmap.explain import shap_values, top_reasons
from gapmap.features import (
    EARTH_R_KM,
    assess_local_condition,
    clean_feature_label,
    format_factor_value,
)
from gapmap.geocoder import LocalTurkeyPlaceIndex, geocode_turkiye
from gapmap.grid import is_valid_h3
from gapmap.improvement import improvement_tier_label
from gapmap.mapcut import render_hex_map_cutout_html, render_simulation_footprint_map_html
from gapmap.osm import format_place_label
from gapmap.placement_ai import PlacementAdvisor, evaluate_backhaul_los
from gapmap.report import PdfBackendUnavailableError, is_pdf_backend_available, render_pdf
from gapmap.rf_propagation import (
    STATION_PROFILES,
    compute_terrain_rf_waves,
    evaluate_rf_links_batch,
    existing_tower_rf_profile,
    extract_los_elevation_profile,
    get_station_profile,
)
from gapmap.simulator import haversine_km, simulate_footprint_hexes
from gapmap.siting import aggregate_demand_to_siting_grid, greedy_max_coverage
from gapmap.telecom_infra import curated_backbone_points
from gapmap.terrain import CopernicusDEMSampler, terrain_cost_tier
from gapmap.tiles import PureRes9TileRenderer, ViirsNightlightsTileRenderer
from gapmap.whatif import simulate_new_site_uplift

FRONTEND = REPO_ROOT / "app" / "frontend"


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _clean_int(val: Any, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    return int(val)


def _clean_opt_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(val)


def _clean_str(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


class HealthResponse(BaseModel):
    status: str = "ok"
    predictions_available: bool
    manifest_available: bool
    shap_available: bool
    siting_available: bool
    facilities_available: bool = False
    pdf_backend_available: bool
    analysis_resolution: int = 9
    siting_resolution: int = 9
    n_hexes: int = 0


class FacilityPOI(BaseModel):
    id: str
    name: str
    category: Literal["school", "health", "civic", "commercial"]
    amenity: str
    amenity_label: str
    address: str = ""
    phone: str = ""
    website: str = ""
    lat: float
    lon: float
    h3_r9: str


class ShapReason(BaseModel):
    feature: str
    label: str
    value: float
    display_value: str = ""
    assessment: str = ""
    shap: float
    direction: Literal["negative", "positive"]


class WhatIfImpact(BaseModel):
    before_mbps: float | None = None
    after_mbps: float | None = None
    uplift_mbps: float | None = None
    uplift_pct: float | None = None
    before_risk_pct: float | None = None
    after_risk_pct: float | None = None
    risk_drop_pp: float | None = None


class CostEstimate(BaseModel):
    currency: str = "USD"
    deployment_type: str = "New 4.5G/5G Macro Site"
    backhaul_mode: str = "Fiber Optic Connection"
    backhaul_km: float = 1.0
    radio_equipment_usd: int = 0
    civil_terrain_usd: int = 0
    backhaul_usd: int = 0
    total_capex_usd: int = 0
    capex_low_usd: int = 0
    capex_high_usd: int = 0
    annual_opex_usd: int = 0
    three_year_tco_usd: int = 0
    estimated_households: int = 1
    estimated_subscribers: int = 1
    cost_per_resident_usd: int = 0
    cost_per_household_usd: int = 0
    cost_per_subscriber_usd: int = 0
    effectiveness_tier: str = ""
    funding_model: str = ""
    viability_note: str = ""
    total_capex_display: str = ""
    capex_range_display: str = ""
    radio_equipment_display: str = ""
    civil_terrain_display: str = ""
    backhaul_display: str = ""
    annual_opex_display: str = ""
    three_year_tco_display: str = ""
    cost_per_resident_display: str = ""
    cost_per_household_display: str = ""
    cost_per_subscriber_display: str = ""
    sources_note: str = ""
    # Extended area-wide dual-pool catchment economics (populated by footprint simulator)
    newly_served_population: float | None = None
    total_impacted_population: float | None = None
    newly_served_households: int | None = None
    served_boosted_households: int | None = None
    total_impacted_households: int | None = None
    newly_served_subscribers: int | None = None
    total_impacted_subscribers: int | None = None
    total_buildings: int | None = None
    newly_served_buildings: int | None = None
    schools_count: int | None = None
    health_facilities_count: int | None = None
    civic_institutions_count: int | None = None
    public_institutions_count: int | None = None
    commercial_hubs_count: int | None = None
    cost_per_newly_served_resident_usd: int | None = None
    cost_per_newly_served_household_usd: int | None = None
    cost_per_newly_served_subscriber_usd: int | None = None
    cost_per_newly_served_resident_display: str | None = None
    cost_per_newly_served_household_display: str | None = None
    cost_per_newly_served_subscriber_display: str | None = None
    monthly_arpu_usd: float | None = None
    est_annual_revenue_usd: int | None = None
    est_annual_revenue_display: str | None = None
    statutory_levies_annual_usd: int | None = None
    statutory_levies_display: str | None = None
    est_annual_ebitda_usd: int | None = None
    est_annual_ebitda_display: str | None = None
    est_annual_corp_tax_usd: int | None = None
    est_net_annual_cashflow_usd: int | None = None
    est_payback_years: float | None = None
    payback_display: str | None = None


class CellTower(BaseModel):
    lon: float
    lat: float
    operator: str
    radio: str = "LTE"
    range_m: int = 0
    samples: int = 1
    sectors: int = 1
    source: str = "Crowdsourced (MLS + OpenCelliD)"
    station_type: str = "4.5G LTE Multi-Sector Macro"
    station_class: str = "macro_45g"
    est_height_m: float = 30.0
    band_hint: str = "800 / 1800 / 2100 MHz"
    typical_reach_km: float = 5.5
    is_legacy: bool = False
    upgrade_candidate: bool = True
    upgrade_hint: str = ""
    dist_km: float | None = None


class GeocodeResult(BaseModel):
    display_name: str
    kind: str = "Location"
    province: str = ""
    source: str = "GapMap Local Index"
    lat: float
    lon: float
    h3: str
    hex_lat: float
    hex_lon: float
    snap_dist_km: float = 0.0


class TelecomInfraPoint(BaseModel):
    id: str
    name: str
    category: str
    category_label: str
    operator: str = ""
    role: str = ""
    province: str = ""
    lat: float
    lon: float
    h3_r9: str = ""
    source: str = "OpenStreetMap"
    dist_km: float | None = None


class HexSummary(BaseModel):
    h3: str
    pred_download_kbps: float | None = None
    fixed_download_kbps: float | None = None
    population: float = 0.0
    measured: bool = False
    status: str = "unmeasured"
    priority: float | None = None
    underserved_prob: float | None = None
    improvement_score: float | None = None
    province: str | None = None
    place_name: str | None = None
    building_count: int | None = None


class ZoneDetail(HexSummary):
    resolution: int = 8
    fixed_tests: int = 0
    population_k1: float | None = None
    building_area_m2: float | None = None
    pred_p10_kbps: float | None = None
    pred_p90_kbps: float | None = None
    fast_broadband_gap_prob: float | None = None
    improvement_tier: str | None = None
    place_type: str | None = None
    place_dist_km: float | None = None
    place_label: str | None = None
    dist_any_km: float | None = None
    dist_lte_km: float | None = None
    dist_turkcell_km: float | None = None
    dist_vodafone_km: float | None = None
    dist_turk_telekom_km: float | None = None
    dist_ulak_km: float | None = None
    sites_5km: int | None = None
    dist_road_km: float | None = None
    schools_count: int | None = None
    health_facilities_count: int | None = None
    public_institutions_count: int | None = None
    commercial_hubs_count: int | None = None
    elevation_m: float | None = None
    slope_deg: float | None = None
    terrain_cost_weight: float | None = None
    terrain_cost_tier: str | None = None
    whatif: WhatIfImpact | None = None
    economics: CostEstimate | None = None
    executive_summary: str = ""
    reasons: list[ShapReason] = Field(default_factory=list)
    nearby_facilities: list[FacilityPOI] = Field(default_factory=list)
    nearest_operator_towers: list[CellTower] = Field(default_factory=list)


class SiteRecommendation(BaseModel):
    h3: str
    rank: int
    lat: float
    lon: float
    gain: float
    cumulative: float
    cost: float
    covered_cells: int
    population: float = 0.0
    underserved_pop: float = 0.0
    province: str | None = None
    place_name: str | None = None
    place_type: str | None = None
    place_dist_km: float | None = None
    place_label: str | None = None
    schools_count: int = 0
    public_institutions_count: int = 0
    commercial_hubs_count: int = 0
    terrain_cost_tier: str = "Low (Flat)"
    est_capex_usd: int | None = None
    est_capex_display: str | None = None
    cost_per_resident_usd: int | None = None
    effectiveness_tier: str | None = None
    tier: str = "underserved"
    improvement_score: float | None = None


class SitingResponse(BaseModel):
    tier: str = "underserved"
    budget: int
    coverage_k: int
    use_cost_weights: bool
    total_demand: float
    covered_share: float
    sites: list[SiteRecommendation]


class SiteDetail(BaseModel):
    h3: str
    resolution: int = 8
    tier: str = "underserved"
    improvement_score: float | None = None
    improvement_tier: str | None = None
    lat: float
    lon: float
    rank: int | None = None
    budget: int = 50
    coverage_k: int = 1
    use_cost_weights: bool = False
    suggested_action: str = "New 4.5G/5G Site"
    province: str | None = None
    place_name: str | None = None
    place_type: str | None = None
    place_dist_km: float | None = None
    place_label: str | None = None
    gain: float = 0.0
    cumulative: float = 0.0
    covered_cells: int = 1
    catchment_r7_hexes: int = 0
    catchment_population: float = 0.0
    catchment_underserved_pop: float = 0.0
    measured_download_kbps: float | None = None
    fixed_tests: int = 0
    mean_pred_download_kbps: float = 0.0
    mean_p10_kbps: float | None = None
    mean_p90_kbps: float | None = None
    nearest_lte_km: float | None = None
    mean_lte_km: float | None = None
    sites_5km: int = 0
    dist_turkcell_km: float | None = None
    dist_vodafone_km: float | None = None
    dist_turk_telekom_km: float | None = None
    dist_ulak_km: float | None = None
    dist_road_km: float | None = None
    schools_count: int = 0
    health_facilities_count: int = 0
    public_institutions_count: int = 0
    commercial_hubs_count: int = 0
    elevation_m: float = 0.0
    slope_deg: float = 0.0
    terrain_cost_weight: float = 1.0
    terrain_cost_tier: str = "Low (Flat)"
    whatif: WhatIfImpact | None = None
    economics: CostEstimate | None = None
    executive_summary: str = ""
    reasons: list[ShapReason] = Field(default_factory=list)
    nearby_facilities: list[FacilityPOI] = Field(default_factory=list)
    nearest_operator_towers: list[CellTower] = Field(default_factory=list)


class ModelMetricsResponse(BaseModel):
    manifest: dict[str, Any] | None = None
    cv_report: list[dict[str, Any]] = Field(default_factory=list)
    external_validation: dict[str, Any] = Field(default_factory=dict)


class ClientConfigResponse(BaseModel):
    analysis_resolution: int = 9
    siting_resolution: int = 9
    siting_coverage_k: int = 0
    default_sim_radius_k: int = 10
    google_maps_embed_key: str = ""


class NationalCountsResponse(BaseModel):
    underserved: int = 0
    improvement: int = 0
    served: int = 0
    total: int = 0


class NearestHexResponse(BaseModel):
    found: bool = False
    h3: str | None = None
    lat: float | None = None
    lon: float | None = None
    dist_km: float | None = None


class SignalWaveContour(BaseModel):
    tier: str
    label: str
    threshold_dbm: float
    mean_reach_km: float = 0.0
    max_reach_km: float = 0.0
    polygon: list[list[float]] = Field(default_factory=list)


class RfWavePayload(BaseModel):
    contours: list[SignalWaveContour] = Field(default_factory=list)
    mean_reach_km: float = 0.0
    max_reach_km: float = 0.0
    strong_reach_km: float = 0.0
    good_reach_km: float = 0.0
    moderate_reach_km: float = 0.0
    weak_reach_km: float = 0.0
    ridge_shadow_pct: float = 0.0


class LosProfilePoint(BaseModel):
    dist_km: float
    terrain_m: float
    beam_m: float
    fresnel_low_m: float


class StationProfileOption(BaseModel):
    key: str
    label: str
    short_label: str
    radio: str
    freq_mhz: float
    eirp_dbm: float
    mast_height_m: float
    max_radius_km: float
    peak_mbps: float
    is_upgrade: bool = False
    description: str = ""


class CandidateTower(BaseModel):
    lon: float
    lat: float
    operator: str
    radio: str = "LTE"
    range_m: int = 0
    samples: int = 1
    sectors: int = 1
    source: str = "Crowdsourced (MLS + OpenCelliD)"
    station_type: str = "4.5G LTE Multi-Sector Macro"
    station_class: str = "macro_45g"
    est_height_m: float = 30.0
    band_hint: str = "800 / 1800 / 2100 MHz"
    is_legacy: bool = False
    upgrade_hint: str = ""
    elevation_m: float = 0.0
    elev_diff_m: float = 0.0
    dist_km: float
    los_obstruction_m: float = 0.0
    los_clear: bool = True
    fresnel_clearance_pct: float = 100.0
    rsrp_dbm: float = -95.0
    signal_tier: str = "good"
    max_reach_km: float = 5.5
    signal_waves: RfWavePayload | None = None
    backhaul_dist_km: float | None = None
    backhaul_los_clear: bool | None = None
    backhaul_los_obstruction_m: float = 0.0
    is_simulated_relay: bool = False


class SimulatedHex(BaseModel):
    h3: str
    lat: float
    lon: float
    place_name: str | None = None
    province: str | None = None
    population: float = 0.0
    building_count: int = 0
    building_area_m2: float = 0.0
    schools_count: int = 0
    health_facilities_count: int = 0
    public_institutions_count: int = 0
    commercial_hubs_count: int = 0
    is_target: bool = False
    is_priority_site: bool = False
    dist_km: float = 0.0
    elev_diff_m: float = 0.0
    slope_deg: float = 0.0
    los_obstruction_m: float = 0.0
    los_clear: bool = True
    fresnel_clearance_pct: float = 100.0
    rf_path_loss_db: float = 0.0
    diffraction_loss_db: float = 0.0
    rsrp_dbm: float = -85.0
    signal_tier: str = "good"
    signal_pct: int = 50
    before_mbps: float = 0.0
    after_mbps: float = 0.0
    uplift_mbps: float = 0.0
    before_status: str = "underserved"
    after_status: str = "served"
    impact_class: str = "newly_served"
    allocated_capex_usd: int = 0
    allocated_capex_display: str = "$0"
    allocated_annual_opex_usd: int = 0
    allocated_cost_share_pct: float = 0.0


class SimulationSummary(BaseModel):
    resolution: int = 9
    station_profile: str = "macro_45g_low"
    station_profile_label: str = "4.5G LTE-A Rural Macro (800/1800 MHz)"
    affected_hexes: int = 0
    total_footprint_hexes: int = 0
    underserved_before: int = 0
    improvement_before: int = 0
    newly_served_hexes: int = 0
    improvement_upgraded_hexes: int = 0
    priority_sites_covered: int = 0
    improved_underserved_hexes: int = 0
    served_boosted_hexes: int = 0
    ridge_blocked_hexes: int = 0
    signal_strong_hexes: int = 0
    signal_good_hexes: int = 0
    signal_moderate_hexes: int = 0
    signal_weak_hexes: int = 0
    total_population_impacted: float = 0.0
    residents_newly_above_10mbps: float = 0.0
    improvement_upgraded_pop: float = 0.0
    improved_underserved_pop: float = 0.0
    served_boosted_pop: float = 0.0
    total_buildings_impacted: int = 0
    buildings_newly_above_10mbps: int = 0
    public_sites_impacted: int = 0
    schools_impacted: int = 0
    health_facilities_impacted: int = 0
    civic_institutions_impacted: int = 0
    commercial_hubs_impacted: int = 0
    mean_before_mbps: float = 0.0
    mean_after_mbps: float = 0.0
    itu_compliance_before_pct: float = 0.0
    itu_compliance_after_pct: float = 0.0
    target_before_mbps: float = 0.0
    target_after_mbps: float = 0.0
    target_uplift_mbps: float = 0.0
    target_dist_km: float = 0.0
    target_los_obstruction_m: float = 0.0
    target_los_clear: bool = True
    target_rsrp_dbm: float = -80.0
    target_signal_tier: str = "strong"
    target_elev_diff_m: float = 0.0
    target_fresnel_clearance_pct: float = 100.0


class SimulationStation(BaseModel):
    mode: Literal["new_site", "upgrade_tower"]
    station_profile: str = "macro_45g_low"
    station_profile_label: str = "4.5G LTE-A Rural Macro (800/1800 MHz)"
    station_type: str = "4.5G LTE-A Rural Macro"
    lat: float
    lon: float
    h3: str
    elevation_m: float = 0.0
    mast_height_m: float = 35.0
    freq_mhz: float = 800.0
    eirp_dbm: float = 61.0
    max_reach_km: float = 10.5
    mean_reach_km: float = 6.0
    ridge_shadow_pct: float = 0.0
    nearest_exchange_km: float | None = None
    backhaul_los_clear: bool = True
    backhaul_connected_count: int = 0
    backhaul_link_type: str = ""
    best_backhaul_label: str | None = None
    best_backhaul_dist_km: float | None = None
    best_backhaul_lat: float | None = None
    best_backhaul_lon: float | None = None
    best_backhaul_obstruction_m: float = 0.0
    best_backhaul_is_simulated: bool = False
    operator: str | None = None
    radio: str = "4.5G/5G"
    source: str = ""
    label: str = ""


class SimulationResponse(BaseModel):
    target_h3: str
    target_lat: float
    target_lon: float
    target_label: str
    mode: Literal["new_site", "upgrade_tower"]
    station: SimulationStation
    station_profiles: list[StationProfileOption] = Field(default_factory=list)
    signal_waves: RfWavePayload | None = None
    los_profile: list[LosProfilePoint] = Field(default_factory=list)
    nearby_infra: list[TelecomInfraPoint] = Field(default_factory=list)
    candidate_towers: list[CandidateTower] = Field(default_factory=list)
    summary: SimulationSummary
    economics: CostEstimate
    hexes: list[SimulatedHex] = Field(default_factory=list)


class PlacementOption(BaseModel):
    rank: int
    mode: Literal["new_site", "upgrade_tower"]
    station_profile: str
    station_profile_label: str
    label: str
    operator: str | None = None
    radio: str | None = None
    station_type: str | None = None
    is_legacy: bool = False
    lat: float
    lon: float
    h3: str
    elevation_m: float = 0.0
    dist_to_target_km: float = 0.0
    target_los_clear: bool = True
    target_los_obstruction_m: float = 0.0
    target_rsrp_dbm: float = -85.0
    target_signal_tier: str = "good"
    target_after_mbps: float = 0.0
    backhaul_los_clear: bool = True
    backhaul_connected_count: int = 0
    backhaul_link_type: str = ""
    best_backhaul_label: str | None = None
    best_backhaul_dist_km: float | None = None
    best_backhaul_obstruction_m: float = 0.0
    best_backhaul_is_simulated: bool = False
    newly_served_hexes: int = 0
    improvement_upgraded_hexes: int = 0
    priority_sites_covered: int = 0
    affected_hexes: int = 0
    total_population_impacted: float = 0.0
    residents_newly_above_10mbps: float = 0.0
    total_capex_usd: int = 0
    total_capex_display: str = "$0"
    cost_per_household_display: str = "$0"
    payback_display: str = ""
    utility_score: float = 0.0


class PlacementRecommendationResponse(BaseModel):
    target_h3: str
    model_backed: bool = True
    recommended_action: str
    recommended_mode: Literal["new_site", "upgrade_tower"]
    recommended_station_profile: str
    headline: str
    short_badge: str = ""
    rationale: str
    confidence_pct: float = 80.0
    capex_savings_vs_alt_usd: int = 0
    capex_savings_display: str = "$0"
    cluster_context: dict[str, Any] = Field(default_factory=dict)
    recommended_new_sites: list[PlacementOption] = Field(default_factory=list)
    best_upgrade_option: PlacementOption | None = None


class PortfolioStationItem(BaseModel):
    target_h3: str
    mode: Literal["new_site", "upgrade_tower"] = "new_site"
    station_lat: float | None = None
    station_lon: float | None = None
    operator: str | None = None
    station_profile: str | None = None
    radius_k: int = 10


class PortfolioReportRequest(BaseModel):
    stations: list[PortfolioStationItem] = Field(..., min_length=1, max_length=30)


def _operator_distances(
    near_towers: list[CellTower],
    fallback_tc: float | None = None,
    fallback_vf: float | None = None,
    fallback_tt: float | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Derive per-operator distances directly from the exact 4G/5G/ULAK map towers.

    Prevents mismatch between `features_r9.parquet` (which includes legacy 2G/3G cells)
    and the clickable modern 4G/5G/ULAK towers rendered on the map.
    """
    by_op = {t.operator: t.dist_km for t in near_towers if t.dist_km is not None}
    tc = by_op.get("Turkcell", fallback_tc)
    vf = by_op.get("Vodafone", fallback_vf)
    tt = by_op.get("Türk Telekom", fallback_tt)
    ulak = by_op.get("Shared / ULAK")
    return tc, vf, tt, ulak


def _zone_summary_text(z: ZoneDetail) -> str:
    loc_parts = []
    if z.place_label:
        loc_parts.append(f"near {z.place_label}")
    if z.province:
        loc_parts.append(f"in {z.province}")
    loc = " ".join(loc_parts) if loc_parts else f"Area {z.h3}"
    pred_m = (z.pred_download_kbps or 0.0) / 1000.0
    speed_note = (
        f"measured at {z.fixed_download_kbps / 1000.0:.1f} Mb/s across {z.fixed_tests} local speed tests"
        if z.measured and z.fixed_download_kbps is not None
        else f"estimated at {pred_m:.1f} Mb/s based on local tower coverage, settlement density, and geography"
    )
    lte_str = f" The nearest 4G/LTE tower is {z.dist_lte_km:.1f} km away" if z.dist_lte_km is not None else ""
    if lte_str and z.sites_5km is not None:
        lte_str += f" ({z.sites_5km:,} towers within 5 km)."
    elif lte_str:
        lte_str += "."
    fac_str = (
        f" including {z.schools_count or 0} education site(s) and {z.health_facilities_count or 0} health site(s),"
        if (z.public_institutions_count or 0) > 0
        else ""
    )

    # Served area: clear adequacy confirmation — no expansion pitch
    if z.status == "served":
        return (
            f"This neighborhood {loc} ({z.population:,.0f} residents{fac_str}) already meets the ITU 10 Mb/s "
            f"universal broadband benchmark, with current internet {speed_note}.{lte_str} "
            "No internet expansion is needed at this time; routine capacity monitoring and commercial "
            "fiber or 5G upgrades are sufficient as local demand grows."
        )

    if z.status == "improvement":
        score_txt = f" (Investment Score {round((z.improvement_score or 0.0) * 100)}/100" + (
            f" · {z.improvement_tier})" if z.improvement_tier else ")"
        )
        return (
            f"This neighborhood {loc} ({z.population:,.0f} residents{fac_str}) already meets the 10 Mb/s ITU "
            f"minimum floor with internet {speed_note}, yet qualifies as a Potential Improvement Zone{score_txt} "
            f"below the 25 Mb/s fast-broadband benchmark.{lte_str} High local density, public institutions, and "
            "available radio headroom indicate strong upside from a simulated 4.5G/5G capacity upgrade or new station."
        )

    if z.status == "uninhabited":
        return (
            f"This area {loc} has minimal or no permanent residential population ({z.population:,.0f} residents) "
            f"and is not classified as a residential broadband expansion priority.{lte_str}"
        )

    uplift_str = (
        f" Deploying a local 4.5G/5G site is projected to lift typical speeds toward {z.whatif.after_mbps:.1f} Mb/s."
        if z.whatif and z.whatif.after_mbps is not None
        else ""
    )
    return (
        f"This community {loc} is home to {z.population:,.0f} residents,{fac_str} "
        f"currently below the ITU 10 Mb/s target with internet {speed_note}.{lte_str}{uplift_str}"
    )


def _chart_reasons_with_population(
    reasons_dicts: list[dict[str, Any]],
    population: float | None,
) -> list[dict[str, Any]]:
    """Replace Nighttime Light Radiance with Population inside the PDF profile chart only."""
    pop_val = float(population or 0.0)
    out: list[dict[str, Any]] = []
    for r in reasons_dicts:
        if r.get("feature") == "viirs_ntl_mean":
            out.append({
                "feature": "population",
                "label": "Population",
                "value": pop_val,
                "display_value": format_factor_value("population", pop_val),
                "assessment": assess_local_condition("population", pop_val),
                "shap": r.get("shap", 0.0),
                "direction": r.get("direction", "positive"),
            })
        else:
            out.append(r)
    return out


def _site_summary_text(s: SiteDetail) -> str:
    rank_str = f"Priority #{s.rank} of {s.budget} nationwide" if s.rank else "Recommended expansion area"
    loc_parts = []
    if s.place_label:
        loc_parts.append(f"near {s.place_label}")
    if s.province:
        loc_parts.append(f"in {s.province}")
    loc = f" {' '.join(loc_parts)}" if loc_parts else ""
    lte_str = f"The nearest 4G tower is {s.nearest_lte_km:.1f} km away" if s.nearest_lte_km is not None else ""
    inst_str = (
        f" Local schools ({s.schools_count}) and health facilities ({s.health_facilities_count}) "
        "sit directly inside this area."
        if s.public_institutions_count > 0
        else " This area currently has limited nearby mobile tower coverage."
    )
    meas_str = (
        f" Verified local speed tests average {s.measured_download_kbps / 1000.0:.1f} Mb/s"
        f" ({s.fixed_tests} tests)."
        if s.measured_download_kbps is not None
        else ""
    )
    if s.whatif and s.whatif.after_mbps is not None:
        if s.measured_download_kbps is not None:
            uplift_str = (
                f" Adding local 4.5G/5G capacity is expected to raise speeds toward"
                f" {s.whatif.after_mbps:.1f} Mb/s."
            )
        else:
            uplift_str = (
                f" Upgrading coverage is expected to lift typical speed from"
                f" {s.whatif.before_mbps:.1f} to {s.whatif.after_mbps:.1f} Mb/s."
            )
    else:
        uplift_str = ""
    if s.tier == "improvement":
        score_str = (
            f" (Investment Score {round((s.improvement_score or 0.0) * 100)}/100)"
            if s.improvement_score
            else ""
        )
        return (
            f"{rank_str}{loc} [Potential Improvement Tier{score_str}], serving {s.catchment_population:,.0f} "
            f"residents currently above the 10 Mb/s ITU floor yet below the 25 Mb/s fast-broadband benchmark."
            f"{meas_str} {lte_str} on {s.terrain_cost_tier.lower()} terrain.{inst_str}{uplift_str}"
        )
    return (
        f"{rank_str}{loc}, serving {s.catchment_population:,.0f} residents currently below the 10 Mb/s "
        f"international minimum speed.{meas_str} {lte_str} on {s.terrain_cost_tier.lower()} terrain."
        f"{inst_str}{uplift_str}"
    )


class GapMapStore:
    """Mtime-cached read-only serving store backed by Parquet, DuckDB & LightGBM artifacts."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        self._pred_df: pd.DataFrame | None = None
        self._pred_mtime: float | None = None
        self._pred_index: dict[str, int] = {}
        self._pred_inh_df: pd.DataFrame | None = None
        self._hex_json_cache: dict[tuple[int, bool], bytes] = {}
        self._tile_renderer: PureRes9TileRenderer | None = None
        self._inh_tree: Any = None
        self._dem_sampler: CopernicusDEMSampler | None = None

        self._siting_df: pd.DataFrame | None = None
        self._siting_mtime: float | None = None
        self._imp_siting_df: pd.DataFrame | None = None
        self._imp_siting_mtime: float | None = None
        self._siting_plan_cache: dict[tuple[str, int, int, bool], SitingResponse] = {}

        self._manifest: ArtifactManifest | None = None
        self._manifest_mtime: float | None = None
        self._reg_booster: Any = None
        self._clf_booster: Any = None
        self._calibrator: Any = None
        self._calibrator_loaded: bool = False
        self._r6_province_map: dict[str, str] | None = None

        self._towers_df: pd.DataFrame | None = None
        self._towers_all_df: pd.DataFrame | None = None
        self._towers_mtime: float | None = None
        self._towers_json_cache: bytes | None = None
        self._tower_trees: dict[str, tuple[Any, pd.DataFrame]] = {}
        self._all_tower_tree: Any = None

        self._nightlights_renderer: ViirsNightlightsTileRenderer | None = None
        self._infra_df: pd.DataFrame | None = None
        self._infra_mtime: float | None = None
        self._infra_json_cache: bytes | None = None
        self._infra_tree: Any = None
        self._exchange_tree: Any = None
        self._exchange_df: pd.DataFrame | None = None
        self._place_index: LocalTurkeyPlaceIndex | None = None
        self._placement_advisor: PlacementAdvisor | None = None
        self._priority_h3_cache: set[str] | None = None

    @property
    def analysis_resolution(self) -> int:
        return int(self.cfg["grid"]["analysis_resolution"])

    @property
    def siting_resolution(self) -> int:
        return int(self.cfg["grid"]["siting_resolution"])

    @property
    def min_separation_k(self) -> int:
        return int(self.cfg.get("siting", {}).get("min_separation_k", 0))

    @property
    def pred_path(self) -> Path:
        return self.cfg["paths"]["processed"] / "predictions.parquet"

    @property
    def facilities_path(self) -> Path:
        return self.cfg["paths"]["interim"] / "osm_facilities_points.parquet"

    @property
    def towers_path(self) -> Path:
        return self.cfg["paths"]["interim"] / "opencellid_tur.parquet"

    @property
    def telecom_infra_path(self) -> Path:
        return self.cfg["paths"]["interim"] / "telecom_infra_points.parquet"

    @property
    def viirs_tif_path(self) -> Path:
        return self.cfg["paths"]["raw"] / "viirs" / "tur_viirs_100m_2016.tif"

    @property
    def shap_path(self) -> Path:
        return self.cfg["paths"]["processed"] / "shap_reasons.parquet"

    @property
    def siting_path(self) -> Path:
        return self.cfg["paths"]["processed"] / f"siting_r{self.siting_resolution}.parquet"

    @property
    def improvement_siting_path(self) -> Path:
        return self.cfg["paths"]["processed"] / f"siting_improvement_r{self.siting_resolution}.parquet"

    @property
    def features_path(self) -> Path:
        return self.cfg["paths"]["processed"] / f"features_r{self.analysis_resolution}.parquet"

    @property
    def cv_report_path(self) -> Path:
        return self.cfg["paths"]["processed"] / "cv_report.csv"

    @property
    def external_validation_path(self) -> Path:
        return self.cfg["paths"]["processed"] / "external_validation.json"

    @property
    def manifest_path(self) -> Path:
        return self.cfg["paths"]["models"] / "manifest.json"

    @property
    def workspace_state_path(self) -> Path:
        return self.cfg["paths"]["processed"] / "planner_workspace_state.json"

    def load_workspace_state(self) -> dict[str, Any]:
        """Load persisted planner settings & applied simulations from disk."""
        path = self.workspace_state_path
        if not path.exists():
            return {
                "exists": False,
                "version": 1,
                "updated_at": 0,
                "settings": {},
                "active_simulations": [],
            }
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {
                "exists": False,
                "version": 1,
                "updated_at": 0,
                "settings": {},
                "active_simulations": [],
            }
        if not isinstance(raw, dict):
            return {
                "exists": False,
                "version": 1,
                "updated_at": 0,
                "settings": {},
                "active_simulations": [],
            }
        settings = raw.get("settings")
        sims = raw.get("active_simulations")
        return {
            "exists": True,
            "version": int(raw.get("version") or 1),
            "updated_at": int(raw.get("updated_at") or 0),
            "settings": settings if isinstance(settings, dict) else {},
            "active_simulations": sims[:64] if isinstance(sims, list) else [],
        }

    def save_workspace_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Atomically persist planner settings & active simulations to disk."""
        if not isinstance(payload, dict):
            raise HTTPException(400, "Workspace state payload must be a JSON object")
        settings = payload.get("settings")
        sims = payload.get("active_simulations")
        clean_settings = settings if isinstance(settings, dict) else {}
        clean_sims = [s for s in (sims if isinstance(sims, list) else []) if isinstance(s, dict)][:64]
        now_ms = int(time.time() * 1000)
        ts = int(payload.get("updated_at") or now_ms)
        doc = {
            "version": 1,
            "updated_at": ts if ts > 0 else now_ms,
            "settings": clean_settings,
            "active_simulations": clean_sims,
        }
        path = self.workspace_state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
        return {
            "ok": True,
            "updated_at": doc["updated_at"],
            "simulation_count": len(clean_sims),
        }

    def clear_workspace_state(self) -> dict[str, Any]:
        path = self.workspace_state_path
        if path.exists():
            path.unlink()
        return {"ok": True, "cleared": True}

    def predictions(self) -> pd.DataFrame:
        if not self.pred_path.exists():
            try:
                rel = self.pred_path.relative_to(REPO_ROOT)
            except ValueError:
                rel = self.pred_path
            raise HTTPException(503, f"No predictions yet: {rel} is missing")
        mtime = self.pred_path.stat().st_mtime
        if self._pred_df is None or self._pred_mtime != mtime:
            df = pd.read_parquet(self.pred_path).reset_index(drop=True)
            if "lat" not in df.columns or "lon" not in df.columns:
                coords = [h3.cell_to_latlng(c) for c in df["h3"]]
                df["lat"] = [pt[0] for pt in coords]
                df["lon"] = [pt[1] for pt in coords]
            self._pred_df = df
            self._pred_mtime = mtime
            self._pred_index = {str(h): idx for idx, h in enumerate(df["h3"])}
            self._pred_inh_df = (
                df[df["status"] != "uninhabited"].reset_index(drop=True)
                if "status" in df.columns
                else df
            )
            self._hex_json_cache.clear()
            self._siting_plan_cache.clear()
            self._tile_renderer = None
            self._inh_tree = None
            self._r6_province_map = None
            if not self.siting_path.exists():
                self._siting_df = None
        return self._pred_df

    def tile_renderer(self) -> PureRes9TileRenderer:
        df = self.predictions()
        if self._tile_renderer is None:
            self._tile_renderer = PureRes9TileRenderer(df)
        return self._tile_renderer

    def nightlights_renderer(self) -> ViirsNightlightsTileRenderer:
        if self._nightlights_renderer is None:
            self._nightlights_renderer = ViirsNightlightsTileRenderer(self.viirs_tif_path, stride=2)
        return self._nightlights_renderer

    def telecom_infra(self) -> pd.DataFrame:
        if not self.telecom_infra_path.exists():
            if self._infra_df is None:
                self._infra_df = curated_backbone_points()
                self._infra_json_cache = None
                self._infra_tree = None
                self._exchange_tree = None
            return self._infra_df
        mtime = self.telecom_infra_path.stat().st_mtime
        if self._infra_df is None or self._infra_mtime != mtime:
            df = pd.read_parquet(self.telecom_infra_path).reset_index(drop=True)
            for col in ("id", "name", "category", "category_label", "operator", "role", "province", "h3_r9", "source"):
                if col in df.columns:
                    df[col] = df[col].fillna("").astype(str)
            self._infra_df = df
            self._infra_mtime = mtime
            self._infra_json_cache = None
            self._infra_tree = None
            self._exchange_tree = None
            self._exchange_df = None
        return self._infra_df

    def telecom_infra_cached_json(self) -> bytes:
        df = self.telecom_infra()
        if self._infra_json_cache is None:
            payload = json.dumps(df.to_dict(orient="records"), separators=(",", ":"), allow_nan=False)
            self._infra_json_cache = payload.encode("utf-8")
        return self._infra_json_cache

    def nearest_exchange_km(self, lat: float, lon: float) -> float | None:
        from sklearn.neighbors import BallTree

        df = self.telecom_infra()
        if df.empty:
            return None
        if self._exchange_tree is None:
            ex = df[df["category"].isin(["exchange", "data_center", "ixp"])].reset_index(drop=True)
            if ex.empty:
                ex = df.reset_index(drop=True)
            self._exchange_df = ex
            self._exchange_tree = BallTree(np.radians(ex[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
        d_rad, _ = self._exchange_tree.query(np.radians([[float(lat), float(lon)]]), k=1)
        return round(float(d_rad[0, 0]) * EARTH_R_KM, 2)

    def nearby_telecom_infra(
        self, lat: float, lon: float, max_km: float = 20.0, limit: int = 6
    ) -> list[TelecomInfraPoint]:
        from sklearn.neighbors import BallTree

        df = self.telecom_infra()
        if df.empty:
            return []
        if self._infra_tree is None:
            self._infra_tree = BallTree(np.radians(df[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
        k = min(limit * 3, len(df))
        d_rad, idxs = self._infra_tree.query(np.radians([[float(lat), float(lon)]]), k=k)
        out: list[TelecomInfraPoint] = []
        for dr, ii in zip(d_rad[0], idxs[0]):
            dk = float(dr) * EARTH_R_KM
            if dk > max_km and len(out) >= 2:
                break
            r = df.iloc[int(ii)]
            out.append(
                TelecomInfraPoint(
                    id=str(r["id"]),
                    name=str(r["name"]),
                    category=str(r["category"]),
                    category_label=str(r["category_label"]),
                    operator=str(r.get("operator", "")),
                    role=str(r.get("role", "")),
                    province=str(r.get("province", "")),
                    lat=float(r["lat"]),
                    lon=float(r["lon"]),
                    h3_r9=str(r.get("h3_r9", "")),
                    source=str(r.get("source", "OpenStreetMap")),
                    dist_km=round(dk, 2),
                )
            )
            if len(out) >= limit:
                break
        return out

    def place_index(self) -> LocalTurkeyPlaceIndex:
        preds = self.predictions()
        if self._place_index is None:
            fac_df = pd.read_parquet(self.facilities_path) if self.facilities_path.exists() else None
            self._place_index = LocalTurkeyPlaceIndex(
                pred_df=preds,
                facilities_df=fac_df,
                infra_df=self.telecom_infra(),
            )
        return self._place_index

    def geocode(self, q: str, province: str = "", limit: int = 6, allow_remote: bool = True) -> list[GeocodeResult]:
        hits = geocode_turkiye(
            query=q,
            local_index=self.place_index(),
            nearest_hex_fn=lambda la, lo: self.nearest_hex(la, lo, max_km=18.0),
            province=province,
            limit=limit,
            allow_remote=allow_remote,
        )
        return [GeocodeResult(**h) for h in hits]

    def placement_advisor(self) -> PlacementAdvisor:
        if self._placement_advisor is None:
            self._placement_advisor = PlacementAdvisor(self.cfg["paths"]["models"])
        return self._placement_advisor

    def priority_h3_set(self) -> set[str]:
        if self._priority_h3_cache is None:
            s: set[str] = set()
            for tier_k in ("underserved", "improvement"):
                sg = self.siting_grid(tier=tier_k)
                if not sg.empty and "h3" in sg.columns:
                    s.update(sg["h3"].astype(str).head(500).tolist())
            self._priority_h3_cache = s
        return self._priority_h3_cache

    def dem_sampler(self) -> CopernicusDEMSampler:
        if self._dem_sampler is None:
            self._dem_sampler = CopernicusDEMSampler(self.cfg["paths"]["raw"] / "dem", max_cached_tiles=24)
        return self._dem_sampler

    def nearest_hex(self, lat: float, lon: float, max_km: float = 12.0) -> NearestHexResponse:
        """Snap a clicked coordinate (e.g. from national zoom) to its exact or nearest inhabited Res-9 block."""
        preds = self.predictions()
        res = self.analysis_resolution
        exact = h3.latlng_to_cell(float(lat), float(lon), res)
        if exact in self._pred_index:
            row = preds.iloc[self._pred_index[exact]]
            if str(row.get("status", "")) != "uninhabited":
                return NearestHexResponse(
                    found=True, h3=exact, lat=float(row["lat"]), lon=float(row["lon"]), dist_km=0.0
                )
        for k in (1, 2, 3):
            best_c = None
            best_d = 1e9
            best_pt = (0.0, 0.0)
            for nb in h3.grid_disk(exact, k):
                idx = self._pred_index.get(nb)
                if idx is None:
                    continue
                row = preds.iloc[idx]
                if str(row.get("status", "")) == "uninhabited":
                    continue
                d = haversine_km(lat, lon, float(row["lat"]), float(row["lon"]))
                if d < best_d:
                    best_d = d
                    best_c = nb
                    best_pt = (float(row["lat"]), float(row["lon"]))
            if best_c is not None:
                return NearestHexResponse(
                    found=True, h3=best_c, lat=best_pt[0], lon=best_pt[1], dist_km=round(best_d, 2)
                )

        inh = self._pred_inh_df if self._pred_inh_df is not None else preds
        if inh.empty:
            return NearestHexResponse(found=False)
        if self._inh_tree is None:
            from sklearn.neighbors import BallTree

            self._inh_tree = BallTree(
                np.radians(inh[["lat", "lon"]].to_numpy(dtype=np.float64)), metric="haversine"
            )
        dist_rad, idx_a = self._inh_tree.query(np.radians([[float(lat), float(lon)]]), k=1)
        d_km = float(dist_rad[0, 0]) * EARTH_R_KM
        if d_km > max_km:
            return NearestHexResponse(found=False)
        row = inh.iloc[int(idx_a[0, 0])]
        return NearestHexResponse(
            found=True,
            h3=str(row["h3"]),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            dist_km=round(d_km, 2),
        )

    def hexes_cached_json(self, include_uninhabited: bool) -> bytes:
        key = (int(self.analysis_resolution), bool(include_uninhabited))
        if key not in self._hex_json_cache:
            df = self.predictions()
            sub = df if include_uninhabited or "status" not in df.columns else self._pred_inh_df
            assert sub is not None
            cols = [
                c for c in [
                    "h3", "pred_download_kbps", "fixed_download_kbps", "population",
                    "measured", "status", "priority", "underserved_prob", "improvement_score",
                    "province", "place_name",
                ]
                if c in sub.columns
            ]
            clean = sub[cols].astype(object).where(pd.notna(sub[cols]), None)
            payload = json.dumps(clean.to_dict(orient="records"), separators=(",", ":"), allow_nan=False)
            self._hex_json_cache[key] = payload.encode("utf-8")
        return self._hex_json_cache[key]

    def manifest(self) -> ArtifactManifest | None:
        if not self.manifest_path.exists():
            return None
        mtime = self.manifest_path.stat().st_mtime
        if self._manifest is None or self._manifest_mtime != mtime:
            self._manifest = load_manifest(self.manifest_path)
            self._manifest_mtime = mtime
            self._reg_booster = None
            self._clf_booster = None
            self._calibrator = None
            self._calibrator_loaded = False
        return self._manifest

    def _calibrator_obj(self) -> Any:
        mf = self.manifest()
        if mf is None or not mf.calibrator_file:
            return None
        if not self._calibrator_loaded:
            p = self.cfg["paths"]["models"] / mf.calibrator_file
            self._calibrator = load_calibrator(p) if p.exists() else None
            self._calibrator_loaded = True
        return self._calibrator

    def _boosters(self) -> tuple[Any, Any]:
        mf = self.manifest()
        if mf is None:
            return None, None
        models_dir = self.cfg["paths"]["models"]
        if self._reg_booster is None and mf.model_files.get("reg_mean"):
            p = models_dir / mf.model_files["reg_mean"]
            if p.exists():
                self._reg_booster = load_model_artifact(p)
        if self._clf_booster is None and mf.model_files.get("clf_underserved"):
            p = models_dir / mf.model_files["clf_underserved"]
            if p.exists():
                aux_models: dict[str, Any] = {}
                if self._reg_booster is not None:
                    aux_models["pred_log_speed"] = self._reg_booster
                    aux_models["oof_pred_log_speed"] = self._reg_booster
                lat_fname = mf.model_files.get("reg_latency")
                if lat_fname and (models_dir / lat_fname).exists():
                    lat_m = load_model_artifact(models_dir / lat_fname)
                    aux_models["pred_log_latency"] = lat_m
                    aux_models["oof_pred_log_latency"] = lat_m
                self._clf_booster = load_model_artifact(p, aux_models=aux_models)
        return self._reg_booster, self._clf_booster

    def _query_features(self, h3_ids: list[str]) -> pd.DataFrame:
        if not self.features_path.exists() or not h3_ids:
            return pd.DataFrame()
        placeholders = ", ".join(["?"] * len(h3_ids))
        con = duckdb.connect()
        try:
            return con.execute(
                f"SELECT * FROM read_parquet(?) WHERE h3 IN ({placeholders})",
                [str(self.features_path), *h3_ids],
            ).df()
        finally:
            con.close()

    @staticmethod
    def _fmt_condition_display(feat: str, val: float, source_tag: str | None = None) -> str:
        base = format_factor_value(feat, val)
        tag = str(source_tag or "").strip()
        if feat == "network_latency_ms" and tag and base != "N/A":
            prefix = "~" if tag == "Est." else ""
            return f"{prefix}{base} ({tag})"
        return base

    def _query_shap_parquet(self, h3_id: str, top_k: int) -> list[dict[str, Any]]:
        if not self.shap_path.exists():
            return []
        con = duckdb.connect()
        try:
            desc = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(self.shap_path)]).fetchall()
            has_tag = "source_tag" in {r[0] for r in desc}
            sel = (
                "feature, label, value, shap, direction, source_tag"
                if has_tag
                else "feature, label, value, shap, direction, '' AS source_tag"
            )
            rows = con.execute(
                f"""
                SELECT {sel}
                FROM read_parquet(?)
                WHERE h3 = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                [str(self.shap_path), h3_id, int(top_k)],
            ).fetchall()
        finally:
            con.close()
        return [
            {
                "feature": str(feat),
                "label": clean_feature_label(str(feat), str(lbl)),
                "value": float(val),
                "display_value": self._fmt_condition_display(str(feat), float(val), str(stag)),
                "assessment": assess_local_condition(str(feat), float(val), float(sv)),
                "shap": float(sv),
                "direction": str(direction),
            }
            for feat, lbl, val, sv, direction, stag in rows
        ]

    def _query_catchment_shap(self, h3_ids: list[str], top_k: int = 5) -> list[ShapReason]:
        if not self.shap_path.exists() or not h3_ids:
            return []
        placeholders = ", ".join(["?"] * len(h3_ids))
        con = duckdb.connect()
        try:
            desc = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(self.shap_path)]).fetchall()
            has_tag = "source_tag" in {r[0] for r in desc}
            tag_expr = "ANY_VALUE(source_tag) AS source_tag" if has_tag else "'' AS source_tag"
            rows = con.execute(
                f"""
                SELECT feature, ANY_VALUE(label) AS label, AVG(value) AS avg_val,
                       AVG(shap) AS avg_shap, {tag_expr}, MIN(rank) AS min_rank
                FROM read_parquet(?)
                WHERE h3 IN ({placeholders})
                GROUP BY feature
                ORDER BY min_rank ASC
                LIMIT ?
                """,
                [str(self.shap_path), *h3_ids, int(top_k)],
            ).fetchall()
        finally:
            con.close()
        return [
            ShapReason(
                feature=str(feat),
                label=clean_feature_label(str(feat), str(lbl) if lbl else None),
                value=float(val),
                display_value=self._fmt_condition_display(str(feat), float(val), str(stag)),
                assessment=assess_local_condition(str(feat), float(val), float(sv)),
                shap=float(sv),
                direction="negative" if float(sv) < 0 else "positive",
            )
            for feat, lbl, val, sv, stag, _ in rows
        ]

    def reasons_for_hex(self, h3_id: str, top_k: int = 5) -> list[ShapReason]:
        if self.shap_path.exists():
            return [ShapReason(**item) for item in self._query_shap_parquet(h3_id, top_k)]

        mf = self.manifest()
        reg_b, _ = self._boosters()
        if mf is None or reg_b is None or not self.features_path.exists():
            return []
        fdf = self._query_features([h3_id])
        if fdf.empty or not set(mf.features).issubset(fdf.columns):
            return []
        X_one = fdf[mf.features]
        sv = shap_values(reg_b, X_one)[0]
        raw_reasons = top_reasons(X_one.iloc[0], sv, k=top_k, mode="abs")
        return [
            ShapReason(
                feature=r["feature"],
                label=clean_feature_label(r["feature"], r.get("label")),
                value=float(r["value"]),
                display_value=format_factor_value(r["feature"], float(r["value"])),
                assessment=assess_local_condition(r["feature"], float(r["value"]), float(r["shap"])),
                shap=float(r["shap"]),
                direction=r["direction"],
            )
            for r in raw_reasons
        ]

    def query_facilities(
        self,
        h3_id: str,
        k_ring: int = 0,
        limit: int = 60,
        fallback_location: str = "",
    ) -> list[FacilityPOI]:
        """On-demand DuckDB lookup of public-institution logo pins inside a Res-9 block or k-ring."""
        if not is_valid_h3(h3_id):
            raise HTTPException(400, f"Invalid H3 cell id: {h3_id}")
        if not self.facilities_path.exists():
            return []
        res = h3.get_resolution(h3_id)
        disk = list(h3.grid_disk(h3_id, k_ring))
        if res == 9:
            target_cells = disk
        elif res < 9:
            target_cells = [c for p in disk for c in h3.cell_to_children(p, 9)]
        else:
            target_cells = sorted({h3.cell_to_parent(c, 9) for c in disk})
        if not target_cells:
            return []
        placeholders = ", ".join(["?"] * len(target_cells))
        con = duckdb.connect()
        try:
            rows = con.execute(
                f"""
                SELECT id, name, category, amenity, amenity_label, address, phone, website, lat, lon, h3_r9
                FROM read_parquet(?)
                WHERE h3_r9 IN ({placeholders})
                LIMIT ?
                """,
                [str(self.facilities_path), *target_cells, int(limit)],
            ).fetchall()
        finally:
            con.close()

        # Resolve strictly clean "Town, City" locality (no raw street numbers or phone clutter)
        if self.pred_path.exists():
            self.predictions()
        pois: list[FacilityPOI] = []
        for fid, name, cat, am, am_lbl, addr, _phone, _web, lat, lon, h9 in rows:
            town_city = ""
            if str(h9) in self._pred_index and self._pred_df is not None:
                prow = self._pred_df.iloc[self._pred_index[str(h9)]]
                pn = _clean_str(prow.get("place_name"))
                pv = _clean_str(prow.get("province"))
                parts_tc = [p for p in (pn, pv) if p]
                town_city = ", ".join(dict.fromkeys(parts_tc))
            if not town_city and fallback_location:
                town_city = fallback_location
            if not town_city:
                raw_a = _clean_str(addr) or ""
                toks = [t.strip() for t in raw_a.split(",") if t.strip()]
                town_city = ", ".join(toks[-2:]) if len(toks) >= 2 else raw_a
            pois.append(
                FacilityPOI(
                    id=str(fid),
                    name=str(name),
                    category=str(cat) if str(cat) in {"school", "health", "civic", "commercial"} else "civic",
                    amenity=str(am),
                    amenity_label=str(am_lbl),
                    address=town_city,
                    phone="",
                    website="",
                    lat=float(lat),
                    lon=float(lon),
                    h3_r9=str(h9),
                )
            )
            if len(pois) >= limit:
                break
        return pois

    def query_facilities_for_cells(self, h3_ids: list[str], limit: int = 30) -> list[FacilityPOI]:
        """Query named public institutions across an arbitrary list of Res-9 footprint cells."""
        if not self.facilities_path.exists() or not h3_ids:
            return []
        uniq = sorted({str(c) for c in h3_ids})
        placeholders = ", ".join(["?"] * len(uniq))
        con = duckdb.connect()
        try:
            rows = con.execute(
                f"""
                SELECT id, name, category, amenity, amenity_label, address, lat, lon, h3_r9
                FROM read_parquet(?)
                WHERE h3_r9 IN ({placeholders})
                LIMIT ?
                """,
                [str(self.facilities_path), *uniq, int(limit * 3)],
            ).fetchall()
        finally:
            con.close()

        if self.pred_path.exists():
            self.predictions()
        pois: list[FacilityPOI] = []
        seen_names: set[str] = set()
        for fid, name, cat, am, am_lbl, addr, lat, lon, h9 in rows:
            n_key = f"{str(name).strip().lower()}|{str(am).lower()}"
            if n_key in seen_names:
                continue
            seen_names.add(n_key)
            town_city = ""
            if str(h9) in self._pred_index and self._pred_df is not None:
                prow = self._pred_df.iloc[self._pred_index[str(h9)]]
                pn = _clean_str(prow.get("place_name"))
                pv = _clean_str(prow.get("province"))
                town_city = ", ".join(dict.fromkeys(p for p in (pn, pv) if p))
            pois.append(
                FacilityPOI(
                    id=str(fid),
                    name=str(name),
                    category=str(cat) if str(cat) in {"school", "health", "civic", "commercial"} else "civic",
                    amenity=str(am),
                    amenity_label=str(am_lbl),
                    address=town_city,
                    phone="",
                    website="",
                    lat=float(lat),
                    lon=float(lon),
                    h3_r9=str(h9),
                )
            )
            if len(pois) >= limit:
                break
        # Sort schools, hospitals & commercial anchors first for executive readability
        cat_ord = {"school": 0, "health": 1, "commercial": 2, "civic": 3}
        pois.sort(key=lambda p: (cat_ord.get(p.category, 4), p.name))
        return pois

    @staticmethod
    def _enrich_tower_frame(sub: pd.DataFrame) -> pd.DataFrame:
        """Vectorized factual station-type & RF metadata enrichment for tower rows."""
        out = pd.DataFrame({
            "lon": np.round(sub["lon"].astype(float), 5),
            "lat": np.round(sub["lat"].astype(float), 5),
            "operator": sub["operator"].astype(str).str.strip(),
            "radio": (
                sub["radio"].fillna("LTE").astype(str).str.upper()
                if "radio" in sub.columns
                else "LTE"
            ),
            "range_m": (
                sub["range"].fillna(0).astype(int)
                if "range" in sub.columns
                else 0
            ),
            "samples": (
                sub["samples"].fillna(1).astype(int)
                if "samples" in sub.columns
                else 1
            ),
            "sectors": (
                sub["sectors"].fillna(1).astype(int)
                if "sectors" in sub.columns
                else 1
            ),
            "source": (
                sub["source"].fillna("Crowdsourced (MLS + OpenCelliD)").astype(str)
                if "source" in sub.columns
                else "Crowdsourced (MLS + OpenCelliD)"
            ),
        })
        rad = out["radio"].to_numpy()
        rng = out["range_m"].to_numpy()
        sec = out["sectors"].to_numpy()
        src_low = out["source"].str.lower().to_numpy()

        is_nr = rad == "NR"
        is_ulak = np.array(["ulak" in s for s in src_low], dtype=bool)
        is_umts = rad == "UMTS"
        is_gsm = rad == "GSM"
        is_osm = np.array(["osm" in s for s in src_low], dtype=bool) & (~is_ulak)
        is_high = (rad == "LTE") & (rng >= 4000) & (~is_ulak)
        is_macro = (rad == "LTE") & ((sec >= 3) | (rng >= 1500)) & (~is_high) & (~is_ulak) & (~is_osm)
        is_micro = (rad == "LTE") & ((rng >= 400) | (sec == 2)) & (~is_macro) & (~is_high) & (~is_ulak) & (~is_osm)

        conds = [is_nr, is_ulak, is_umts, is_gsm, is_high, is_osm, is_macro, is_micro]
        out["station_type"] = np.select(
            conds,
            [
                "5G NR Macro (gNodeB)",
                "ULAK Rural 4.5G Macro Mast",
                "Legacy 3G UMTS Mast",
                "Legacy 2G GSM Rural Mast",
                "High-Tower Rural 4.5G Macro",
                "Surveyed Telecom Mast",
                "4.5G LTE Multi-Sector Macro",
                "4G LTE Rooftop / Urban Micro",
            ],
            default="4G Small Cell / Street Pico",
        )
        out["station_class"] = np.select(
            conds,
            [
                "macro_5g",
                "macro_ulak",
                "legacy_3g",
                "legacy_2g",
                "macro_high",
                "surveyed_mast",
                "macro_45g",
                "micro_urban",
            ],
            default="small_cell",
        )
        out["est_height_m"] = np.select(
            conds,
            [30.0, 38.0, 32.0, 35.0, 42.0, 32.0, 30.0, 20.0],
            default=12.0,
        )
        out["band_hint"] = np.select(
            conds,
            [
                "3500 MHz C-Band / 700 MHz",
                "800 / 900 / 1800 MHz Shared",
                "900 / 2100 MHz (3G Legacy)",
                "900 / 1800 MHz (2G Voice)",
                "800 / 900 / 1800 MHz Low-Band",
                "Multi-Band Cellular (800–2100 MHz)",
                "800 / 1800 / 2100 MHz",
                "1800 / 2100 / 2600 MHz",
            ],
            default="2600 MHz Urban Infill",
        )
        out["typical_reach_km"] = np.select(
            conds,
            [3.5, 8.0, 5.5, 8.5, 8.5, 6.0, 5.5, 2.4],
            default=1.0,
        )
        out["is_legacy"] = is_umts | is_gsm
        out["upgrade_candidate"] = is_ulak | is_umts | is_gsm | is_high | is_osm | is_macro | is_micro
        out["upgrade_hint"] = np.select(
            conds,
            [
                "Modern 5G NR site — fiber backhaul expansion optional",
                "Shared rural mast — candidate for 5G / fiber boost",
                "High-value 3G -> 4.5G/5G RAN modernization candidate",
                "High-value 2G -> 4.5G Low-Band upgrade candidate",
                "Wide-area macro — candidate for 5G / Carrier Aggregation",
                "Physically mapped mast — candidate for 4.5G/5G upgrade",
                "Commercial macro — candidate for 5G / 800 MHz sector add",
                "Urban rooftop/micro — candidate for 5G C-band capacity",
            ],
            default="Short-range street infill — limited macro coverage reach",
        )
        return out

    def _load_towers_cache(self) -> None:
        empty_cols = [
            "lon", "lat", "operator", "radio", "range_m", "samples", "sectors", "source",
            "station_type", "station_class", "est_height_m", "band_hint", "typical_reach_km",
            "is_legacy", "upgrade_candidate", "upgrade_hint",
        ]
        if not self.towers_path.exists():
            self._towers_df = pd.DataFrame(columns=empty_cols)
            self._towers_all_df = pd.DataFrame(columns=empty_cols)
            return
        mtime = self.towers_path.stat().st_mtime
        if self._towers_df is not None and self._towers_mtime == mtime:
            return
        df = pd.read_parquet(self.towers_path)
        cols_need = {"lon", "lat", "operator"}
        if not cols_need.issubset(df.columns):
            self._towers_df = pd.DataFrame(columns=empty_cols)
            self._towers_all_df = pd.DataFrame(columns=empty_cols)
        else:
            sub = df.dropna(subset=["lon", "lat", "operator"]).copy()
            sub = sub[sub["lat"].between(35.8, 42.2) & sub["lon"].between(25.6, 44.9)]
            all_enriched = self._enrich_tower_frame(sub)

            modern = all_enriched[all_enriched["radio"].isin({"LTE", "NR"})]
            modern_out = modern if len(modern) >= 1000 else all_enriched
            if len(modern_out) > 1:
                modern_out = modern_out.sample(frac=1.0, random_state=42)
            self._towers_df = modern_out.reset_index(drop=True)

            # Deduplicate dense legacy 3G/2G clusters to 1 representative mast per ~400 m (Res-9) per operator+radio
            legacy = all_enriched[all_enriched["is_legacy"]].copy()
            if not legacy.empty:
                legacy["_k"] = [
                    f"{op}|{rad}|{int(round(la * 220))}|{int(round(lo * 220))}"
                    for op, rad, la, lo in zip(legacy["operator"], legacy["radio"], legacy["lat"], legacy["lon"])
                ]
                legacy = (
                    legacy.sort_values("samples", ascending=False)
                    .drop_duplicates(subset=["_k"], keep="first")
                    .drop(columns=["_k"])
                )
            self._towers_all_df = pd.concat([self._towers_df, legacy], ignore_index=True)

        self._towers_mtime = mtime
        self._towers_json_cache = None
        self._tower_trees.clear()
        self._all_tower_tree = None

    def towers(self, include_legacy: bool = False) -> pd.DataFrame:
        self._load_towers_cache()
        if include_legacy and self._towers_all_df is not None:
            return self._towers_all_df
        assert self._towers_df is not None
        return self._towers_df

    def towers_cached_json(self) -> bytes:
        df = self.towers(include_legacy=False)
        if self._towers_json_cache is None:
            payload = json.dumps(df.to_dict(orient="records"), separators=(",", ":"), allow_nan=False)
            self._towers_json_cache = payload.encode("utf-8")
        return self._towers_json_cache

    def nearest_operator_towers(self, lat: float, lon: float) -> list[CellTower]:
        """Return nearest tower for Turkcell, Vodafone, Türk Telekom & Shared / ULAK."""
        from sklearn.neighbors import BallTree

        df = self.towers(include_legacy=False)
        if df.empty:
            return []
        ops = ("Turkcell", "Vodafone", "Türk Telekom", "Shared / ULAK")
        if not self._tower_trees:
            for op in ops:
                sub = df[df["operator"] == op].reset_index(drop=True)
                if not sub.empty:
                    tree = BallTree(np.radians(sub[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")
                    self._tower_trees[op] = (tree, sub)

        q = np.radians([[float(lat), float(lon)]])
        out: list[CellTower] = []
        for op in ops:
            entry = self._tower_trees.get(op)
            if entry is None:
                continue
            tree, sub = entry
            dist_rad, idx = tree.query(q, k=1)
            row = sub.iloc[int(idx[0, 0])]
            out.append(
                CellTower(
                    lon=float(row["lon"]),
                    lat=float(row["lat"]),
                    operator=op,
                    radio=str(row["radio"]),
                    range_m=int(row["range_m"]),
                    samples=int(row["samples"]),
                    sectors=int(row.get("sectors", 1)),
                    source=str(row.get("source", "Crowdsourced (MLS + OpenCelliD)")),
                    station_type=str(row.get("station_type", "4.5G LTE Multi-Sector Macro")),
                    station_class=str(row.get("station_class", "macro_45g")),
                    est_height_m=float(row.get("est_height_m", 30.0)),
                    band_hint=str(row.get("band_hint", "800 / 1800 / 2100 MHz")),
                    typical_reach_km=float(row.get("typical_reach_km", 5.5)),
                    is_legacy=bool(row.get("is_legacy", False)),
                    upgrade_candidate=bool(row.get("upgrade_candidate", True)),
                    upgrade_hint=str(row.get("upgrade_hint", "")),
                    dist_km=round(float(dist_rad[0, 0]) * EARTH_R_KM, 2),
                )
            )
        return out

    def nearby_candidate_towers_raw(
        self, lat: float, lon: float, max_km: float = 14.0, limit: int = 8
    ) -> list[CellTower]:
        """Gather nearest modern 4G/5G/ULAK + closest legacy 3G/2G upgradeable masts around `(lat, lon)`."""
        from sklearn.neighbors import BallTree

        cand_raw: list[CellTower] = list(self.nearest_operator_towers(lat, lon))
        df_all = self.towers(include_legacy=True)
        if not df_all.empty:
            if self._all_tower_tree is None:
                self._all_tower_tree = BallTree(
                    np.radians(df_all[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine"
                )
            k = min(24, len(df_all))
            d_rad, idxs = self._all_tower_tree.query(np.radians([[float(lat), float(lon)]]), k=k)
            seen = {(round(c.lat, 4), round(c.lon, 4), c.operator, c.radio) for c in cand_raw}
            legacy_added = 0
            for dr, ii in zip(d_rad[0], idxs[0]):
                dk = float(dr) * EARTH_R_KM
                if dk > max_km:
                    continue
                r = df_all.iloc[int(ii)]
                is_leg = bool(r.get("is_legacy", False))
                if is_leg and legacy_added >= 3:
                    continue
                key = (round(float(r["lat"]), 4), round(float(r["lon"]), 4), str(r["operator"]), str(r["radio"]))
                if key in seen:
                    continue
                seen.add(key)
                if is_leg:
                    legacy_added += 1
                cand_raw.append(
                    CellTower(
                        lon=float(r["lon"]),
                        lat=float(r["lat"]),
                        operator=str(r["operator"]),
                        radio=str(r["radio"]),
                        range_m=int(r["range_m"]),
                        samples=int(r["samples"]),
                        sectors=int(r.get("sectors", 1)),
                        source=str(r.get("source", "Crowdsourced (MLS + OpenCelliD)")),
                        station_type=str(r.get("station_type", "Base Station")),
                        station_class=str(r.get("station_class", "macro_45g")),
                        est_height_m=float(r.get("est_height_m", 30.0)),
                        band_hint=str(r.get("band_hint", "")),
                        typical_reach_km=float(r.get("typical_reach_km", 5.5)),
                        is_legacy=is_leg,
                        upgrade_candidate=bool(r.get("upgrade_candidate", True)),
                        upgrade_hint=str(r.get("upgrade_hint", "")),
                        dist_km=round(dk, 2),
                    )
                )
        cand_raw = [c for c in cand_raw if (c.dist_km is None or c.dist_km <= max_km + 6.0)]
        cand_raw.sort(key=lambda c: c.dist_km if c.dist_km is not None else 999.0)
        return cand_raw[:limit]

    def siting_grid(self, tier: str = "underserved") -> pd.DataFrame:
        if tier == "improvement":
            if self.improvement_siting_path.exists():
                mtime = self.improvement_siting_path.stat().st_mtime
                if self._imp_siting_df is None or self._imp_siting_mtime != mtime:
                    self._imp_siting_df = pd.read_parquet(self.improvement_siting_path)
                    self._imp_siting_mtime = mtime
                    self._siting_plan_cache.clear()
                return self._imp_siting_df
            return pd.DataFrame()
        if self.siting_path.exists():
            mtime = self.siting_path.stat().st_mtime
            if self._siting_df is None or self._siting_mtime != mtime:
                self._siting_df = pd.read_parquet(self.siting_path)
                self._siting_mtime = mtime
                self._siting_plan_cache.clear()
            return self._siting_df
        if self._siting_df is None:
            siting_res = int(self.cfg["grid"]["siting_resolution"])
            self._siting_df = aggregate_demand_to_siting_grid(self.predictions(), siting_resolution=siting_res)
            self._siting_plan_cache.clear()
        return self._siting_df

    def _r6_provinces(self) -> dict[str, str]:
        if self._r6_province_map is not None:
            return self._r6_province_map
        sgrid = self.siting_grid()
        if not sgrid.empty and "province" in sgrid.columns and sgrid["province"].notna().any():
            valid = sgrid[["h3", "province"]].dropna()
            self._r6_province_map = {str(h): str(p) for h, p in zip(valid["h3"], valid["province"])}
            return self._r6_province_map
        df = self.predictions()
        if "province" not in df.columns:
            self._r6_province_map = {}
            return self._r6_province_map
        siting_res = self.siting_resolution
        first_res = h3.get_resolution(str(df["h3"].iloc[0])) if not df.empty else siting_res
        if first_res == siting_res:
            valid = df[["h3", "province"]].dropna()
            self._r6_province_map = {str(h): str(p) for h, p in zip(valid["h3"], valid["province"])}
            return self._r6_province_map
        tmp = pd.DataFrame({
            "r6": [h3.cell_to_parent(c, siting_res) for c in df["h3"]],
            "province": df["province"],
        }).dropna()
        if tmp.empty:
            self._r6_province_map = {}
        else:
            mode_df = tmp.groupby("r6")["province"].agg(lambda s: s.mode().iloc[0])
            self._r6_province_map = {str(k): str(v) for k, v in mode_df.items()}
        return self._r6_province_map

    def provinces(self) -> list[str]:
        df = self.predictions()
        if "province" not in df.columns:
            return []
        return sorted({str(p).strip() for p in df["province"].dropna().unique() if str(p).strip()})

    def get_zone_detail(self, h3_id: str) -> ZoneDetail:
        if not is_valid_h3(h3_id):
            raise HTTPException(400, f"Invalid H3 cell id: {h3_id}")
        df = self.predictions()
        idx = self._pred_index.get(h3_id)
        if idx is None:
            raise HTTPException(404, "Unknown hex")
        row = df.iloc[idx]

        feat_df = self._query_features([h3_id])
        frow = feat_df.iloc[0] if not feat_df.empty else {}

        whatif_obj: WhatIfImpact | None = None
        mf = self.manifest()
        reg_b, clf_b = self._boosters()
        if mf is not None and reg_b is not None and not feat_df.empty and set(mf.features).issubset(feat_df.columns):
            obs_dl = _clean_float(row.get("fixed_download_kbps"))
            base_m = (obs_dl / 1000.0) if (bool(row.get("measured", False)) and obs_dl is not None) else None
            k_delta = _clean_float(row.get("kriging_delta_log")) or 0.0
            wi = simulate_new_site_uplift(
                feat_df[mf.features],
                reg_b,
                clf_b,
                baseline_mbps=base_m,
                kriging_delta_log=k_delta,
                calibrator=self._calibrator_obj(),
            )
            whatif_obj = WhatIfImpact(**wi)

        t_weight = _clean_float(frow.get("terrain_cost_weight"))
        t_tier = _clean_str(frow.get("terrain_cost_tier")) or (
            terrain_cost_tier(t_weight) if t_weight is not None else None
        )
        p_name = _clean_str(row.get("place_name")) or _clean_str(frow.get("place_name"))
        p_type = _clean_str(row.get("place_type")) or _clean_str(frow.get("place_type"))
        p_dist = _clean_float(row.get("place_dist_km"))
        if p_dist is None:
            p_dist = _clean_float(frow.get("place_dist_km"))
        prov = _clean_str(row.get("province")) or _clean_str(frow.get("province"))
        loc_fallback = ", ".join(p for p in (p_name, prov) if p)

        pop_val = _clean_float(row.get("population")) or 0.0
        lte_val = _clean_float(frow.get("dist_lte_km"))
        road_val = _clean_float(frow.get("dist_road_km"))
        sch_val = _clean_opt_int(frow.get("schools_count"))
        hlt_val = _clean_opt_int(frow.get("health_facilities_count"))
        comm_val = _clean_opt_int(frow.get("commercial_hubs_count"))
        econ_obj = CostEstimate(
            **estimate_deployment_economics(
                population=pop_val,
                nearest_lte_km=lte_val,
                dist_road_km=road_val,
                terrain_cost_weight=t_weight,
                pop_density_km2=_clean_float(frow.get("pop_density_km2")),
                schools_count=sch_val or 0,
                health_facilities_count=hlt_val or 0,
                commercial_hubs_count=comm_val or 0,
            )
        )
        near_towers = self.nearest_operator_towers(*h3.cell_to_latlng(h3_id))
        z_tc, z_vf, z_tt, z_ulak = _operator_distances(
            near_towers,
            _clean_float(frow.get("dist_turkcell_km")),
            _clean_float(frow.get("dist_vodafone_km")),
            _clean_float(frow.get("dist_turk_telekom_km")),
        )
        imp_score_val = _clean_float(row.get("improvement_score"))
        fgp_val = _clean_float(row.get("fast_broadband_gap_prob"))
        pub_val = _clean_opt_int(frow.get("public_institutions_count"))
        status_str = str(row.get("status", "unmeasured"))
        imp_tier_str = (
            improvement_tier_label(imp_score_val, econ_obj.cost_per_resident_usd, (pub_val or 0) + (comm_val or 0))
            if status_str == "improvement"
            else None
        )
        detail = ZoneDetail(
            h3=str(row["h3"]),
            resolution=h3.get_resolution(str(row["h3"])),
            pred_download_kbps=_clean_float(row.get("pred_download_kbps")),
            fixed_download_kbps=_clean_float(row.get("fixed_download_kbps")),
            population=pop_val,
            building_count=_clean_opt_int(frow.get("osm_building_count")),
            building_area_m2=_clean_float(frow.get("building_area_m2")),
            population_k1=_clean_float(row.get("population_k1")),
            measured=bool(row.get("measured", False)),
            fixed_tests=_clean_int(row.get("fixed_tests"), 0),
            pred_p10_kbps=_clean_float(row.get("pred_p10_kbps")),
            pred_p90_kbps=_clean_float(row.get("pred_p90_kbps")),
            underserved_prob=_clean_float(row.get("underserved_prob")),
            fast_broadband_gap_prob=fgp_val,
            improvement_score=imp_score_val,
            improvement_tier=imp_tier_str,
            status=status_str,
            priority=_clean_float(row.get("priority")),
            province=prov,
            place_name=p_name,
            place_type=p_type,
            place_dist_km=p_dist,
            place_label=format_place_label(p_name, p_type, p_dist),
            dist_any_km=_clean_float(frow.get("dist_any_km")),
            dist_lte_km=lte_val,
            dist_turkcell_km=z_tc,
            dist_vodafone_km=z_vf,
            dist_turk_telekom_km=z_tt,
            dist_ulak_km=z_ulak,
            sites_5km=_clean_opt_int(frow.get("sites_5km")),
            dist_road_km=road_val,
            schools_count=sch_val,
            health_facilities_count=hlt_val,
            public_institutions_count=pub_val,
            commercial_hubs_count=comm_val,
            elevation_m=_clean_float(frow.get("elevation_m")),
            slope_deg=_clean_float(frow.get("slope_deg")),
            terrain_cost_weight=t_weight,
            terrain_cost_tier=t_tier,
            whatif=whatif_obj,
            economics=econ_obj,
            reasons=self.reasons_for_hex(h3_id),
            nearby_facilities=self.query_facilities(h3_id, k_ring=0, limit=12, fallback_location=loc_fallback),
            nearest_operator_towers=near_towers,
        )
        detail.executive_summary = _zone_summary_text(detail)
        return detail

    def run_siting(
        self, budget: int, k_ring: int, use_cost: bool, tier: str = "underserved"
    ) -> SitingResponse:
        tier_key = "improvement" if tier == "improvement" else "underserved"
        sgrid = self.siting_grid(tier=tier_key)
        cache_key = (tier_key, int(budget), int(k_ring), bool(use_cost))
        if cache_key in self._siting_plan_cache:
            return self._siting_plan_cache[cache_key]
        if sgrid.empty:
            return SitingResponse(
                tier=tier_key, budget=budget, coverage_k=k_ring, use_cost_weights=use_cost,
                total_demand=0.0, covered_share=0.0, sites=[],
            )
        indexed = sgrid.set_index("h3")
        demand = indexed["demand"].astype(float)
        if use_cost and "economic_cost_weight" in indexed.columns:
            costs = indexed["economic_cost_weight"].astype(float)
        elif use_cost and "cost_weight" in indexed.columns:
            costs = indexed["cost_weight"].astype(float)
        else:
            costs = None
        chosen = greedy_max_coverage(
            demand,
            n_sites=budget,
            k=k_ring,
            costs=costs,
            min_separation_k=self.min_separation_k,
        )
        total_demand = float(demand[demand > 0].sum())
        covered_total = float(chosen["cumulative"].iloc[-1]) if not chosen.empty else 0.0
        prov_map = self._r6_provinces()
        preds = self.predictions()
        pred_pop_arr = preds["population"].to_numpy(dtype=float) if "population" in preds.columns else None
        recs: list[SiteRecommendation] = []
        for row in chosen.to_dict(orient="records"):
            h3_site = str(row["h3"])
            meta = indexed.loc[h3_site]
            cw = float(meta.get("cost_weight", 1.0))
            raw_disk = list(h3.grid_disk(h3_site, k_ring))
            disk = [c for c in raw_disk if c in indexed.index]
            disk_df = indexed.loc[disk] if disk else indexed.loc[[h3_site]]
            p_name = _clean_str(meta.get("place_name"))
            p_type = _clean_str(meta.get("place_type"))
            p_dist = _clean_float(meta.get("place_dist_km"))
            if self.siting_resolution == self.analysis_resolution and pred_pop_arr is not None:
                foot_pop = float(sum(pred_pop_arr[self._pred_index[c]] for c in raw_disk if c in self._pred_index))
            else:
                foot_pop = float(disk_df["population"].sum()) if "population" in disk_df else 0.0
            recs.append(
                SiteRecommendation(
                    h3=h3_site,
                    rank=int(row["rank"]),
                    lat=float(meta["lat"]),
                    lon=float(meta["lon"]),
                    gain=float(row["gain"]),
                    cumulative=float(row["cumulative"]),
                    cost=float(row["cost"]),
                    covered_cells=int(row["covered_cells"]),
                    population=foot_pop,
                    underserved_pop=float(disk_df["underserved_pop"].sum()) if "underserved_pop" in disk_df else 0.0,
                    province=_clean_str(meta.get("province")) or prov_map.get(h3_site),
                    place_name=p_name,
                    place_type=p_type,
                    place_dist_km=p_dist,
                    place_label=format_place_label(p_name, p_type, p_dist),
                    schools_count=_clean_int(disk_df["schools_count"].sum(), 0)
                    if "schools_count" in disk_df
                    else 0,
                    public_institutions_count=_clean_int(disk_df["public_institutions_count"].sum(), 0)
                    if "public_institutions_count" in disk_df
                    else 0,
                    commercial_hubs_count=_clean_int(disk_df["commercial_hubs_count"].sum(), 0)
                    if "commercial_hubs_count" in disk_df
                    else 0,
                    terrain_cost_tier=terrain_cost_tier(cw),
                    est_capex_usd=_clean_opt_int(meta.get("est_capex_usd")),
                    est_capex_display=(
                        format_usd(meta.get("est_capex_usd")) if pd.notna(meta.get("est_capex_usd")) else None
                    ),
                    cost_per_resident_usd=_clean_opt_int(meta.get("cost_per_resident_usd")),
                    effectiveness_tier=_clean_str(meta.get("effectiveness_tier")),
                    tier=tier_key,
                    improvement_score=_clean_float(meta.get("improvement_score")),
                )
            )
        resp = SitingResponse(
            tier=tier_key,
            budget=budget,
            coverage_k=k_ring,
            use_cost_weights=use_cost,
            total_demand=total_demand,
            covered_share=(covered_total / total_demand) if total_demand > 0 else 0.0,
            sites=recs,
        )
        self._siting_plan_cache[cache_key] = resp
        return resp

    def get_site_detail(
        self, h3_site: str, budget: int = 50, k_ring: int = 0, use_cost: bool = False, tier: str = "underserved"
    ) -> SiteDetail:
        siting_res = self.siting_resolution
        analysis_res = self.analysis_resolution
        tier_key = "improvement" if tier == "improvement" else "underserved"
        if not is_valid_h3(h3_site) or h3.get_resolution(h3_site) != siting_res:
            raise HTTPException(400, f"Invalid H3 res-{siting_res} site cell id: {h3_site}")

        sgrid = self.siting_grid(tier=tier_key)
        if sgrid.empty or h3_site not in set(sgrid["h3"]):
            raise HTTPException(404, "Unknown expansion site cell")

        plan = self.run_siting(budget=budget, k_ring=k_ring, use_cost=use_cost, tier=tier_key)
        matched = next((s for s in plan.sites if s.h3 == h3_site), None)
        srow = sgrid[sgrid["h3"] == h3_site].iloc[0]

        site_disk = list(h3.grid_disk(h3_site, k_ring))
        if siting_res == analysis_res:
            sub_candidates = site_disk
        else:
            sub_candidates = [c for p in site_disk for c in h3.cell_to_children(p, analysis_res)]

        preds = self.predictions()
        sub_indices = [self._pred_index[c] for c in sub_candidates if c in self._pred_index]
        sub_pred = preds.iloc[sub_indices] if sub_indices else preds.iloc[0:0]
        valid_sub = sub_pred["h3"].tolist()

        feat_df = self._query_features(valid_sub)
        pop_arr = sub_pred["population"].fillna(0.0).to_numpy(dtype=float) if not sub_pred.empty else np.array([])
        w = pop_arr if (len(pop_arr) and pop_arr.sum() > 0) else np.ones(len(sub_pred), dtype=float)
        w_norm = (w / w.sum()) if len(w) else np.array([])

        catch_pop = float(pop_arr.sum()) if len(pop_arr) else float(srow.get("population", 0.0))
        catch_under = (
            float(sub_pred.loc[sub_pred["status"] == "underserved", "population"].sum())
            if not sub_pred.empty
            else float(srow.get("underserved_pop", 0.0))
        )
        mean_pred = (
            float(np.sum(sub_pred["pred_download_kbps"].to_numpy(dtype=float) * w_norm))
            if len(w_norm)
            else 0.0
        )
        mean_p10 = (
            float(np.sum(sub_pred["pred_p10_kbps"].to_numpy(dtype=float) * w_norm))
            if len(w_norm) and "pred_p10_kbps" in sub_pred.columns
            else None
        )
        mean_p90 = (
            float(np.sum(sub_pred["pred_p90_kbps"].to_numpy(dtype=float) * w_norm))
            if len(w_norm) and "pred_p90_kbps" in sub_pred.columns
            else None
        )
        site_fixed_tests = int(sub_pred["fixed_tests"].fillna(0).sum()) if (
            not sub_pred.empty and "fixed_tests" in sub_pred.columns
        ) else 0
        meas_sub = (
            sub_pred[sub_pred["measured"].astype(bool)]
            if (not sub_pred.empty and "measured" in sub_pred.columns)
            else sub_pred.iloc[0:0]
        )
        site_meas_dl: float | None = None
        if not meas_sub.empty and "fixed_download_kbps" in meas_sub.columns:
            m_valid = meas_sub.dropna(subset=["fixed_download_kbps"])
            if not m_valid.empty:
                m_w = m_valid["fixed_tests"].fillna(1.0).to_numpy(dtype=float) if "fixed_tests" in m_valid else None
                if m_w is not None and m_w.sum() <= 0:
                    m_w = None
                site_meas_dl = float(np.average(m_valid["fixed_download_kbps"].to_numpy(dtype=float), weights=m_w))

        aligned = (
            sub_pred[["h3"]].merge(feat_df, on="h3", how="inner")
            if not feat_df.empty
            else pd.DataFrame()
        )
        aw = aligned["population"].fillna(0.0).to_numpy(dtype=float) if not aligned.empty else np.array([])

        def _col_mean(col: str) -> float | None:
            return _clean_float(aligned[col].mean()) if (not aligned.empty and col in aligned) else None

        def _col_sum_int(col: str) -> int:
            return int(aligned[col].fillna(0).sum()) if (not aligned.empty and col in aligned) else 0

        nearest_lte = float(aligned["dist_lte_km"].min()) if (not aligned.empty and "dist_lte_km" in aligned) else None
        mean_lte = (
            float(np.average(aligned["dist_lte_km"], weights=aw if aw.sum() > 0 else None))
            if (not aligned.empty and "dist_lte_km" in aligned)
            else None
        )
        sites_5km = int(aligned["sites_5km"].max()) if (not aligned.empty and "sites_5km" in aligned) else 0
        dist_tc = _col_mean("dist_turkcell_km")
        dist_vf = _col_mean("dist_vodafone_km")
        dist_tt = _col_mean("dist_turk_telekom_km")
        dist_road = _col_mean("dist_road_km")

        schools = _col_sum_int("schools_count")
        health = _col_sum_int("health_facilities_count")
        public_inst = (
            _col_sum_int("public_institutions_count")
            if (not aligned.empty and "public_institutions_count" in aligned)
            else (schools + health)
        )
        comm_hubs = _col_sum_int("commercial_hubs_count")
        elev = _col_mean("elevation_m") or 0.0
        slope = _col_mean("slope_deg") or 0.0
        cost_w = _col_mean("terrain_cost_weight") or float(srow.get("cost_weight", 1.0))

        whatif_obj: WhatIfImpact | None = None
        mf = self.manifest()
        reg_b, clf_b = self._boosters()
        if mf is not None and reg_b is not None and not aligned.empty and set(mf.features).issubset(aligned.columns):
            k_delta = (
                float(np.sum(sub_pred["kriging_delta_log"].fillna(0.0).to_numpy(dtype=float) * w_norm))
                if (len(w_norm) and "kriging_delta_log" in sub_pred.columns)
                else 0.0
            )
            wi = simulate_new_site_uplift(
                aligned[mf.features],
                reg_b,
                clf_b,
                weights=aw,
                baseline_mbps=(site_meas_dl / 1000.0) if site_meas_dl is not None else None,
                kriging_delta_log=k_delta,
                calibrator=self._calibrator_obj(),
            )
            whatif_obj = WhatIfImpact(**wi)

        reasons = self._query_catchment_shap(valid_sub, top_k=5)
        if not reasons and valid_sub:
            reasons = self.reasons_for_hex(valid_sub[0], top_k=5)

        prov = _clean_str(srow.get("province")) or self._r6_provinces().get(h3_site)
        if not prov and "province" in sub_pred.columns and sub_pred["province"].notna().any():
            prov = str(sub_pred["province"].dropna().mode().iloc[0])

        p_name = _clean_str(srow.get("place_name"))
        p_type = _clean_str(srow.get("place_type"))
        p_dist = _clean_float(srow.get("place_dist_km"))
        if not p_name and not aligned.empty and "place_name" in aligned.columns and aligned["place_name"].notna().any():
            best_row = (
                aligned.loc[aligned["population"].idxmax()]
                if aligned["population"].sum() > 0
                else aligned.iloc[0]
            )
            p_name = _clean_str(best_row.get("place_name"))
            p_type = _clean_str(best_row.get("place_type"))
            p_dist = _clean_float(best_row.get("place_dist_km"))

        econ_obj = CostEstimate(
            **estimate_deployment_economics(
                population=catch_pop,
                nearest_lte_km=nearest_lte,
                dist_road_km=dist_road,
                terrain_cost_weight=cost_w,
                pop_density_km2=_col_mean("pop_density_km2"),
                schools_count=schools,
                health_facilities_count=health,
                commercial_hubs_count=comm_hubs,
            )
        )
        loc_fallback = ", ".join(p for p in (p_name, prov) if p)
        near_towers = self.nearest_operator_towers(float(srow["lat"]), float(srow["lon"]))
        s_tc, s_vf, s_tt, s_ulak = _operator_distances(near_towers, dist_tc, dist_vf, dist_tt)
        site_imp_score = _clean_float(srow.get("improvement_score"))
        site_imp_tier = (
            improvement_tier_label(site_imp_score, econ_obj.cost_per_resident_usd, public_inst + comm_hubs)
            if tier_key == "improvement"
            else None
        )
        detail = SiteDetail(
            h3=h3_site,
            resolution=siting_res,
            tier=tier_key,
            improvement_score=site_imp_score,
            improvement_tier=site_imp_tier,
            lat=float(srow["lat"]),
            lon=float(srow["lon"]),
            rank=matched.rank if matched else None,
            budget=budget,
            coverage_k=k_ring,
            use_cost_weights=use_cost,
            suggested_action=(
                "New 4.5G/5G Site" if (nearest_lte is None or nearest_lte > 2.5) else "Capacity / 5G Upgrade"
            ),
            province=prov,
            place_name=p_name,
            place_type=p_type,
            place_dist_km=p_dist,
            place_label=format_place_label(p_name, p_type, p_dist),
            gain=matched.gain if matched else float(srow.get("demand", 0.0)),
            cumulative=matched.cumulative if matched else 0.0,
            covered_cells=matched.covered_cells if matched else len(site_disk),
            catchment_r7_hexes=len(sub_pred),
            catchment_population=catch_pop,
            catchment_underserved_pop=catch_under,
            measured_download_kbps=site_meas_dl,
            fixed_tests=site_fixed_tests,
            mean_pred_download_kbps=mean_pred,
            mean_p10_kbps=mean_p10,
            mean_p90_kbps=mean_p90,
            nearest_lte_km=nearest_lte,
            mean_lte_km=mean_lte,
            sites_5km=sites_5km,
            dist_turkcell_km=s_tc,
            dist_vodafone_km=s_vf,
            dist_turk_telekom_km=s_tt,
            dist_ulak_km=s_ulak,
            dist_road_km=dist_road,
            schools_count=schools,
            health_facilities_count=health,
            public_institutions_count=public_inst,
            commercial_hubs_count=comm_hubs,
            elevation_m=round(elev, 1),
            slope_deg=round(slope, 2),
            terrain_cost_weight=round(cost_w, 3),
            terrain_cost_tier=terrain_cost_tier(cost_w),
            whatif=whatif_obj,
            economics=econ_obj,
            reasons=reasons,
            nearby_facilities=self.query_facilities(h3_site, k_ring=k_ring, limit=12, fallback_location=loc_fallback),
            nearest_operator_towers=near_towers,
        )
        detail.executive_summary = _site_summary_text(detail)
        return detail

    def _query_elevations(self, h3_ids: list[str]) -> dict[str, float]:
        if not self.features_path.exists() or not h3_ids:
            return {}
        uniq = sorted(set(h3_ids))
        placeholders = ", ".join(["?"] * len(uniq))
        con = duckdb.connect()
        try:
            rows = con.execute(
                f"SELECT h3, elevation_m FROM read_parquet(?) WHERE h3 IN ({placeholders})",
                [str(self.features_path), *uniq],
            ).fetchall()
        finally:
            con.close()
        return {str(c): float(e) for c, e in rows if e is not None and math.isfinite(float(e))}

    def simulate_deployment(
        self,
        target_h3: str,
        mode: Literal["new_site", "upgrade_tower"] = "new_site",
        station_lat: float | None = None,
        station_lon: float | None = None,
        operator: str | None = None,
        station_profile: str | None = None,
        radius_k: int = 10,
        extra_h3: str | None = None,
        include_candidate_waves: bool = True,
        active_stations: list[dict[str, Any]] | None = None,
    ) -> SimulationResponse:
        """Simulate building a new station or upgrading an existing nearby 4G/5G/3G/2G tower.

        Uses exact 30 m Copernicus DEM Fresnel LoS + COST-231 Hata RSRP propagation, 72-ray
        terrain-warped Strong->Weak RF wave contours, nearby station reach/LoS analysis, and
        exact $1-reconciled proportional per-hexagon CAPEX distribution.
        """
        if not is_valid_h3(target_h3):
            raise HTTPException(400, f"Invalid target H3 cell id: {target_h3}")
        preds = self.predictions()
        res = self.analysis_resolution
        if target_h3 not in self._pred_index:
            raise HTTPException(404, "Unknown target hex")
        t_row = preds.iloc[self._pred_index[target_h3]]

        t_lat, t_lon = h3.cell_to_latlng(target_h3)
        t_pname = _clean_str(t_row.get("place_name"))
        t_prov = _clean_str(t_row.get("province"))
        target_label = ", ".join(p for p in (t_pname, t_prov) if p) or target_h3

        # Gather nearby real existing towers (4G/5G/ULAK + legacy 3G/2G upgrade candidates)
        cand_raw = self.nearby_candidate_towers_raw(t_lat, t_lon, max_km=14.0, limit=8)

        # Resolve station coordinates, operator, radio, and station profile
        st_op = operator
        st_radio = "4.5G/5G"
        st_source = "Proposed New Station"
        st_type_lbl = "4.5G LTE-A Rural Macro"
        existing_rad: str | None = None

        if mode == "upgrade_tower":
            matched_c: CellTower | None = None
            if station_lat is not None and station_lon is not None:
                st_lat, st_lon = float(station_lat), float(station_lon)
                matched_c = min(
                    cand_raw,
                    key=lambda c: haversine_km(st_lat, st_lon, c.lat, c.lon),
                    default=None,
                )
                if matched_c is not None and haversine_km(st_lat, st_lon, matched_c.lat, matched_c.lon) < 0.35:
                    st_op = st_op or matched_c.operator
                    st_radio = matched_c.radio
                    existing_rad = matched_c.radio
                    st_source = matched_c.source
                    st_type_lbl = matched_c.station_type
                else:
                    st_op = st_op or "Existing Operator"
                    st_source = "Existing Tower Upgrade"
                    st_type_lbl = "Existing Tower Upgrade"
            elif cand_raw:
                best_c = cand_raw[0]
                st_lat, st_lon = best_c.lat, best_c.lon
                st_op = best_c.operator
                st_radio = best_c.radio
                existing_rad = best_c.radio
                st_source = best_c.source
                st_type_lbl = best_c.station_type
            else:
                st_lat, st_lon = t_lat, t_lon
                st_op = st_op or "Existing Operator"
                st_source = "Existing Tower Upgrade"
                st_type_lbl = "Existing Tower Upgrade"
        else:
            st_lat = float(station_lat) if station_lat is not None else t_lat
            st_lon = float(station_lon) if station_lon is not None else t_lon
            st_op = None
            st_source = "Proposed Station"

        prof = get_station_profile(station_profile, mode=mode, existing_radio=existing_rad)
        if mode == "new_site":
            st_radio = str(prof["radio"])
            st_type_lbl = str(prof["short_label"])

        st_h3 = h3.latlng_to_cell(st_lat, st_lon, res)
        eff_k = max(1, min(int(radius_k), 14))
        foot_cells = set(h3.grid_disk(st_h3, eff_k))
        foot_cells.add(target_h3)
        if extra_h3 and is_valid_h3(extra_h3) and h3.get_resolution(extra_h3) == res:
            foot_cells.add(extra_h3)

        valid_foot = [c for c in foot_cells if c in self._pred_index]
        sub_pred = preds.iloc[[self._pred_index[c] for c in valid_foot]].copy()
        keep_mask = (sub_pred["population"].fillna(0.0) >= 1.0) | (sub_pred["h3"] == target_h3)
        if extra_h3:
            keep_mask = keep_mask | (sub_pred["h3"] == extra_h3)
        sub_pred = sub_pred.loc[keep_mask].reset_index(drop=True)

        feat_cells = list(set(sub_pred["h3"].tolist()) | {st_h3, target_h3})
        feat_df = self._query_features(feat_cells)
        elev_map = self._query_elevations(feat_cells)
        dem = self.dem_sampler()

        if not feat_df.empty:
            feat_cols = [
                c for c in (
                    "h3", "elevation_m", "slope_deg", "roughness_m", "terrain_cost_weight",
                    "dist_lte_km", "dist_road_km", "schools_count",
                    "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
                    "osm_building_count", "building_area_m2", "ghsl_height_mean_m",
                )
                if c in feat_df.columns
            ]
            sub_merged = sub_pred.merge(feat_df[feat_cols], on="h3", how="left")
            st_f = feat_df[feat_df["h3"] == st_h3]
            st_frow = st_f.iloc[0] if not st_f.empty else {}
            t_f = feat_df[feat_df["h3"] == target_h3]
            t_frow = t_f.iloc[0] if not t_f.empty else {}
        else:
            sub_merged = sub_pred
            st_frow = {}
            t_frow = {}

        st_elev = dem.sample_point(st_lat, st_lon) if dem.available else None
        if st_elev is None:
            st_elev = _clean_float(st_frow.get("elevation_m"))
        if st_elev is None:
            st_elev = elev_map.get(st_h3, 0.0)
        t_elev = dem.sample_point(t_lat, t_lon) if dem.available else None
        if t_elev is None:
            t_elev = elev_map.get(target_h3, st_elev)
        t_slope = _clean_float(t_frow.get("slope_deg")) or 3.0
        t_bldg_h = _clean_float(t_frow.get("ghsl_height_mean_m")) or 2.0

        # Evaluate EVERY nearby related station's exact LoS, Fresnel clearance, RSRP at target & RF reach wave!
        cand_models: list[CandidateTower] = []
        for idx_c, c in enumerate(cand_raw):
            c_h3 = h3.latlng_to_cell(c.lat, c.lon, res)
            c_elev = dem.sample_point(c.lat, c.lon) if dem.available else None
            if c_elev is None:
                c_elev = elev_map.get(c_h3, t_elev)
            c_rf_prof = existing_tower_rf_profile(c.radio, c.station_class, c.est_height_m)
            c_link = evaluate_rf_links_batch(
                station_lat=c.lat,
                station_lon=c.lon,
                station_elev_m=float(c_elev),
                target_lats=np.array([t_lat]),
                target_lons=np.array([t_lon]),
                target_elevs_m=np.array([float(t_elev)]),
                profile=c_rf_prof,
                target_slopes_deg=np.array([t_slope]),
                target_bldg_h_m=np.array([t_bldg_h]),
                dem_sampler=dem,
                elev_by_h3=elev_map,
                resolution=res,
                n_samples=15,
            )
            c_waves_obj: RfWavePayload | None = None
            c_max_reach = float(c.typical_reach_km)
            if include_candidate_waves and idx_c < 6:
                cw = compute_terrain_rf_waves(
                    station_lat=c.lat,
                    station_lon=c.lon,
                    station_elev_m=float(c_elev),
                    profile=c_rf_prof,
                    dem_sampler=dem,
                    n_rays=48,
                    n_steps=14,
                    local_bldg_h_m=t_bldg_h,
                )
                c_max_reach = float(cw["max_reach_km"])
                c_waves_obj = RfWavePayload(**cw)

            cand_models.append(
                CandidateTower(
                    lon=c.lon,
                    lat=c.lat,
                    operator=c.operator,
                    radio=c.radio,
                    range_m=c.range_m,
                    samples=c.samples,
                    sectors=c.sectors,
                    source=c.source,
                    station_type=c.station_type,
                    station_class=c.station_class,
                    est_height_m=c.est_height_m,
                    band_hint=c.band_hint,
                    is_legacy=c.is_legacy,
                    upgrade_hint=c.upgrade_hint,
                    elevation_m=round(float(c_elev), 1),
                    elev_diff_m=float(c_link["elev_diff_m"][0]),
                    dist_km=float(c_link["dist_km"][0]),
                    los_obstruction_m=float(c_link["los_obstruction_m"][0]),
                    los_clear=bool(c_link["los_clear"][0]),
                    fresnel_clearance_pct=float(c_link["fresnel_clearance_pct"][0]),
                    rsrp_dbm=float(c_link["rsrp_dbm"][0]),
                    signal_tier=str(c_link["signal_tier"][0]),
                    max_reach_km=round(c_max_reach, 2),
                    signal_waves=c_waves_obj,
                )
            )

        st_lte_km = _clean_float(st_frow.get("dist_lte_km")) or 5.0
        st_road_km = _clean_float(st_frow.get("dist_road_km")) or 2.0
        st_slope = _clean_float(st_frow.get("slope_deg")) or 3.0
        st_tw = _clean_float(st_frow.get("terrain_cost_weight")) or 1.0
        st_bldg_h = _clean_float(st_frow.get("ghsl_height_mean_m")) or 2.0
        st_exch_km = self.nearest_exchange_km(st_lat, st_lon)

        hex_results, summary_dict = simulate_footprint_hexes(
            sub_merged,
            station_lat=st_lat,
            station_lon=st_lon,
            station_elev_m=float(st_elev),
            target_h3=target_h3,
            elev_by_h3=elev_map,
            mode=mode,
            station_backhaul_km=st_lte_km,
            station_slope_deg=st_slope,
            resolution=res,
            dem_sampler=dem,
            station_profile=prof["key"],
            existing_radio=existing_rad,
            priority_h3_set=self.priority_h3_set(),
        )

        # Terrain-warped 72-ray RF Signal Wave Contours (Strong -> Good -> Moderate -> Weak)
        waves_dict = compute_terrain_rf_waves(
            station_lat=st_lat,
            station_lon=st_lon,
            station_elev_m=float(st_elev),
            profile=prof,
            dem_sampler=dem,
            n_rays=72,
            n_steps=18,
            local_bldg_h_m=st_bldg_h,
        )
        los_prof = extract_los_elevation_profile(
            station_lat=st_lat,
            station_lon=st_lon,
            station_elev_m=float(st_elev),
            target_lat=t_lat,
            target_lon=t_lon,
            target_elev_m=float(t_elev),
            profile=prof,
            dem_sampler=dem,
            n_points=17,
        )

        # Station-type-aware Area-Wide Dual-Pool Economics across ALL affected hexagons
        footprint_area_km2 = max(int(summary_dict["affected_hexes"]) * 0.105, 0.105)
        footprint_density = float(summary_dict["total_population_impacted"]) / footprint_area_km2
        econ_dict = estimate_footprint_economics(
            newly_served_pop=float(summary_dict["residents_newly_above_10mbps"]),
            improved_underserved_pop=float(summary_dict["improved_underserved_pop"]),
            served_boosted_pop=float(summary_dict["served_boosted_pop"]),
            total_buildings=int(summary_dict["total_buildings_impacted"]),
            newly_served_buildings=int(summary_dict["buildings_newly_above_10mbps"]),
            schools_count=int(summary_dict["schools_impacted"]),
            health_facilities_count=int(summary_dict["health_facilities_impacted"]),
            civic_institutions_count=int(summary_dict["civic_institutions_impacted"]),
            commercial_hubs_count=int(summary_dict.get("commercial_hubs_impacted", 0)),
            nearest_lte_km=0.8 if mode == "upgrade_tower" else st_lte_km,
            dist_road_km=st_road_km,
            terrain_cost_weight=st_tw,
            pop_density_km2=footprint_density,
            force_upgrade=(mode == "upgrade_tower"),
            station_profile=prof["key"],
            dist_exchange_km=st_exch_km,
        )
        econ_obj = CostEstimate(**econ_dict)

        # Exact $1-reconciled proportional cost distribution across all affected hexagons!
        allocate_station_cost_to_hexes(
            hex_results,
            total_capex_usd=int(econ_obj.total_capex_usd),
            annual_opex_usd=int(econ_obj.annual_opex_usd),
        )

        st_label = (
            f"Upgraded {st_op} Tower ({st_radio} -> {prof['short_label']})"
            if mode == "upgrade_tower"
            else f"{prof['short_label']} near {target_label}"
        )
        profile_opts = [
            StationProfileOption(
                key=p["key"],
                label=p["label"],
                short_label=p["short_label"],
                radio=p["radio"],
                freq_mhz=float(p["freq_mhz"]),
                eirp_dbm=float(p["eirp_dbm"]),
                mast_height_m=float(p["mast_height_m"]),
                max_radius_km=float(p["max_radius_km"]),
                peak_mbps=float(p["peak_mbps"]),
                is_upgrade=bool(p.get("is_upgrade", False)),
                description=str(p.get("description", "")),
            )
            for p in STATION_PROFILES.values()
        ]
        nearby_inf = self.nearby_telecom_infra(t_lat, t_lon, max_km=20.0, limit=5)

        if mode == "upgrade_tower":
            bh_info: dict[str, Any] = {
                "backhaul_los_clear": True,
                "backhaul_connected_count": 1,
                "backhaul_link_type": "Existing Connected Backhaul",
                "best_backhaul_label": f"{st_op or 'Existing'} Network",
                "best_backhaul_dist_km": 0.0,
                "best_backhaul_lat": round(st_lat, 5),
                "best_backhaul_lon": round(st_lon, 5),
                "best_backhaul_obstruction_m": 0.0,
                "best_backhaul_is_simulated": False,
            }
        else:
            bh_pool = self.nearby_network_backhaul_stations(
                st_lat, st_lon, dem, elev_map, max_km=25.0, limit=18, active_stations=active_stations
            )
            bh_info = evaluate_backhaul_los(
                station_lat=st_lat,
                station_lon=st_lon,
                station_elev_m=float(st_elev),
                existing_stations=bh_pool,
                mast_height_m=float(prof["mast_height_m"]),
                dem_sampler=dem,
                elev_by_h3=elev_map,
                max_backhaul_km=25.0,
            )

            # Append any nearby connected active simulated stations as relay candidates (within 25 km)
            for idx_r, act_s in enumerate(active_stations or [], start=1):
                if act_s.get("mode") != "upgrade_tower" and act_s.get("backhaul_los_clear") is False:
                    continue
                r_lat = float(act_s["lat"])
                r_lon = float(act_s["lon"])
                r_dk = haversine_km(st_lat, st_lon, r_lat, r_lon)
                if r_dk < 0.05 or r_dk > 25.0:
                    continue
                r_elev = dem.sample_point(r_lat, r_lon) if dem.available else None
                if r_elev is None:
                    r_elev = elev_map.get(h3.latlng_to_cell(r_lat, r_lon, res), float(st_elev))
                r_lbl = str(act_s.get("label") or f"Active Sim Station #{idx_r}")
                cand_models.append(
                    CandidateTower(
                        lon=round(r_lon, 5),
                        lat=round(r_lat, 5),
                        operator="Simulated Relay",
                        radio="4.5G/5G Relay",
                        source="Active Simulation",
                        station_type=f"Relay: {r_lbl}",
                        station_class="simulated_relay",
                        est_height_m=35.0,
                        band_hint="7 GHz Microwave Relay",
                        is_legacy=False,
                        elevation_m=round(float(r_elev), 1),
                        elev_diff_m=round(float(r_elev) - float(st_elev), 1),
                        dist_km=round(haversine_km(r_lat, r_lon, t_lat, t_lon), 2),
                        los_obstruction_m=0.0,
                        los_clear=True,
                        fresnel_clearance_pct=100.0,
                        rsrp_dbm=-75.0,
                        signal_tier="strong",
                        max_reach_km=10.5,
                        is_simulated_relay=True,
                    )
                )

            # Vectorized mast-to-mast Backhaul LoS from the proposed new station to EVERY candidate/relay station!
            if cand_models:
                mw_prof = {
                    "freq_mhz": 7000.0,
                    "eirp_dbm": 64.0,
                    "mast_height_m": float(max(float(prof["mast_height_m"]), 30.0)),
                    "rx_height_m": 32.0,
                    "max_radius_km": 25.0,
                }
                bh_links = evaluate_rf_links_batch(
                    station_lat=st_lat,
                    station_lon=st_lon,
                    station_elev_m=float(st_elev),
                    target_lats=np.array([cm.lat for cm in cand_models], dtype=np.float64),
                    target_lons=np.array([cm.lon for cm in cand_models], dtype=np.float64),
                    target_elevs_m=np.array([cm.elevation_m for cm in cand_models], dtype=np.float64),
                    profile=mw_prof,
                    dem_sampler=dem,
                    elev_by_h3=elev_map,
                    resolution=res,
                    n_samples=21,
                )
                for j, cm in enumerate(cand_models):
                    obs_m = float(bh_links["los_obstruction_m"][j])
                    bh_dk = float(bh_links["dist_km"][j])
                    cm.backhaul_dist_km = round(bh_dk, 2)
                    cm.backhaul_los_obstruction_m = round(obs_m, 1)
                    cm.backhaul_los_clear = (bh_dk <= 25.0) and (
                        bool(bh_links["los_clear"][j]) or (obs_m <= 2.0)
                    )

        return SimulationResponse(
            target_h3=target_h3,
            target_lat=round(t_lat, 5),
            target_lon=round(t_lon, 5),
            target_label=target_label,
            mode=mode,
            station=SimulationStation(
                mode=mode,
                station_profile=prof["key"],
                station_profile_label=prof["label"],
                station_type=st_type_lbl,
                lat=round(st_lat, 5),
                lon=round(st_lon, 5),
                h3=st_h3,
                elevation_m=round(float(st_elev), 1),
                mast_height_m=float(prof["mast_height_m"]),
                freq_mhz=float(prof["freq_mhz"]),
                eirp_dbm=float(prof["eirp_dbm"]),
                max_reach_km=float(waves_dict["max_reach_km"]),
                mean_reach_km=float(waves_dict["mean_reach_km"]),
                ridge_shadow_pct=float(waves_dict["ridge_shadow_pct"]),
                nearest_exchange_km=st_exch_km,
                backhaul_los_clear=bool(bh_info["backhaul_los_clear"]),
                backhaul_connected_count=int(bh_info["backhaul_connected_count"]),
                backhaul_link_type=str(bh_info["backhaul_link_type"]),
                best_backhaul_label=bh_info["best_backhaul_label"],
                best_backhaul_dist_km=bh_info["best_backhaul_dist_km"],
                best_backhaul_lat=bh_info["best_backhaul_lat"],
                best_backhaul_lon=bh_info["best_backhaul_lon"],
                best_backhaul_obstruction_m=float(bh_info["best_backhaul_obstruction_m"]),
                best_backhaul_is_simulated=bool(bh_info.get("best_backhaul_is_simulated", False)),
                operator=st_op,
                radio=st_radio,
                source=st_source,
                label=st_label,
            ),
            station_profiles=profile_opts,
            signal_waves=RfWavePayload(**waves_dict),
            los_profile=[LosProfilePoint(**pt) for pt in los_prof],
            nearby_infra=nearby_inf,
            candidate_towers=cand_models,
            summary=SimulationSummary(**summary_dict),
            economics=econ_obj,
            hexes=[SimulatedHex(**h) for h in hex_results],
        )

    def nearby_network_backhaul_stations(
        self,
        lat: float,
        lon: float,
        dem: CopernicusDEMSampler,
        elev_map: dict[str, float],
        max_km: float = 25.0,
        limit: int = 18,
        active_stations: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Gather existing operator towers, telecom backbone hubs, and connected active simulated relays."""
        res = self.analysis_resolution
        stations: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()

        # 1) Existing operator towers (4G/5G/ULAK + legacy masts within max_km)
        cand_raw = self.nearby_candidate_towers_raw(lat, lon, max_km=max_km, limit=limit)
        for c in cand_raw:
            gk = (int(round(c.lat * 200)), int(round(c.lon * 200)))
            if gk in seen:
                continue
            seen.add(gk)
            ce = dem.sample_point(c.lat, c.lon) if dem.available else None
            if ce is None:
                ce = elev_map.get(h3.latlng_to_cell(c.lat, c.lon, res), 0.0)
            stations.append({
                "lat": float(c.lat),
                "lon": float(c.lon),
                "elevation_m": float(ce),
                "operator": c.operator,
                "label": f"{c.operator} ({c.radio})",
                "is_legacy": bool(c.is_legacy),
                "is_simulated": False,
                "infra_category": "cell_tower",
            })

        # 2) Existing telecom backbone hubs (exchanges/santrals, relay towers, fiber nodes, IXPs, data centers)
        infra_pts = self.nearby_telecom_infra(lat, lon, max_km=max_km, limit=8)
        for p in infra_pts:
            gk = (int(round(p.lat * 200)), int(round(p.lon * 200)))
            if gk in seen:
                continue
            seen.add(gk)
            ce = dem.sample_point(p.lat, p.lon) if dem.available else None
            if ce is None:
                ce = elev_map.get(h3.latlng_to_cell(p.lat, p.lon, res), 0.0)
            stations.append({
                "lat": float(p.lat),
                "lon": float(p.lon),
                "elevation_m": float(ce),
                "operator": p.operator or p.category_label,
                "label": f"{p.name} ({p.category_label})",
                "is_legacy": False,
                "is_simulated": False,
                "infra_category": p.category,
            })

        # 3) Already-placed network-connected active simulated stations (multi-hop regional relay chaining!)
        for idx_a, act_s in enumerate(active_stations or [], start=1):
            if act_s.get("mode") != "upgrade_tower" and act_s.get("backhaul_los_clear") is False:
                continue
            a_lat = float(act_s["lat"])
            a_lon = float(act_s["lon"])
            if haversine_km(lat, lon, a_lat, a_lon) > max_km:
                continue
            gk = (int(round(a_lat * 200)), int(round(a_lon * 200)))
            if gk in seen:
                continue
            seen.add(gk)
            ce = dem.sample_point(a_lat, a_lon) if dem.available else None
            if ce is None:
                ce = elev_map.get(h3.latlng_to_cell(a_lat, a_lon, res), 0.0)
            a_lbl = str(act_s.get("label") or f"Simulated Station #{idx_a}")
            stations.append({
                "lat": a_lat,
                "lon": a_lon,
                "elevation_m": float(ce),
                "operator": "Simulated Relay",
                "label": f"Relay: {a_lbl}",
                "is_legacy": False,
                "is_simulated": True,
                "infra_category": "simulated_relay",
            })
        return stations

    def recommend_placement(
        self,
        target_h3: str,
        active_stations: list[dict[str, Any]] | None = None,
    ) -> PlacementRecommendationResponse:
        """Run isolated AI Placement & Upgrade Advisor for `target_h3` and its surrounding cluster."""
        if not is_valid_h3(target_h3):
            raise HTTPException(400, f"Invalid target H3 cell id: {target_h3}")
        preds = self.predictions()
        res = self.analysis_resolution
        if target_h3 not in self._pred_index:
            raise HTTPException(404, "Unknown target hex")
        t_lat, t_lon = h3.cell_to_latlng(target_h3)

        disk = set(h3.grid_disk(target_h3, 10))
        valid_foot = [c for c in disk if c in self._pred_index]
        sub_pred = preds.iloc[[self._pred_index[c] for c in valid_foot]].copy()
        sub_pred = sub_pred[(sub_pred["population"].fillna(0.0) >= 1.0) | (sub_pred["h3"] == target_h3)].reset_index(
            drop=True
        )

        feat_cells = sub_pred["h3"].tolist()
        feat_df = self._query_features(feat_cells)
        # Include uninhabited ridge cells from `valid_foot` in `elev_map` so AI can find hilltop relay vantages!
        elev_map = self._query_elevations(valid_foot)
        dem = self.dem_sampler()

        if not feat_df.empty:
            feat_cols = [
                c for c in (
                    "h3", "elevation_m", "slope_deg", "roughness_m", "terrain_cost_weight",
                    "dist_lte_km", "dist_road_km", "schools_count",
                    "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
                    "osm_building_count", "building_area_m2", "ghsl_height_mean_m",
                )
                if c in feat_df.columns
            ]
            cl_df = sub_pred.merge(feat_df[feat_cols], on="h3", how="left")
        else:
            cl_df = sub_pred

        cand_raw = self.nearby_candidate_towers_raw(t_lat, t_lon, max_km=12.0, limit=8)
        cand_dicts: list[dict[str, Any]] = []
        for c in cand_raw:
            ce = dem.sample_point(c.lat, c.lon) if dem.available else None
            if ce is None:
                ce = elev_map.get(h3.latlng_to_cell(c.lat, c.lon, res), 0.0)
            cand_dicts.append({
                "lat": c.lat,
                "lon": c.lon,
                "operator": c.operator,
                "radio": c.radio,
                "station_type": c.station_type,
                "is_legacy": c.is_legacy,
                "dist_km": c.dist_km or 0.0,
                "elevation_m": float(ce),
            })

        bh_stations = self.nearby_network_backhaul_stations(
            t_lat, t_lon, dem, elev_map, max_km=25.0, limit=18, active_stations=active_stations
        )

        rec = self.placement_advisor().recommend(
            target_h3=target_h3,
            cluster_df=cl_df,
            candidate_towers=cand_dicts,
            priority_h3_set=self.priority_h3_set(),
            elev_map=elev_map,
            dem_sampler=dem,
            dist_exchange_km_fn=lambda la, lo: float(self.nearest_exchange_km(la, lo) or 8.0),
            backhaul_stations=bh_stations,
        )
        return PlacementRecommendationResponse(target_h3=target_h3, **rec)


def _simulation_summary_text(sim: SimulationResponse) -> str:
    s = sim.summary
    e = sim.economics
    action = (
        f"Upgrading the existing {sim.station.operator or 'operator'} tower ({sim.station.radio})"
        if sim.mode == "upgrade_tower"
        else f"Deploying a new 4.5G/5G macro base station near {sim.target_label}"
    )
    unit_lbl = "micro-blocks (~0.105 km²)" if s.resolution == 9 else "neighborhood hexagons (~0.74 km²)"
    new_hh_disp = e.cost_per_newly_served_household_display or e.cost_per_household_display
    return (
        f"{action} lifts {s.newly_served_hexes} previously underserved {unit_lbl} above the 10 Mb/s ITU benchmark, "
        f"newly connecting {s.residents_newly_above_10mbps:,.0f} residents across "
        f"{s.buildings_newly_above_10mbps:,} buildings (and boosting {s.total_population_impacted:,.0f} total "
        f"residents across {s.total_buildings_impacted:,} satellite-verified buildings, "
        f"including {s.public_sites_impacted} public institutions). "
        f"Footprint average speed increases from {s.mean_before_mbps:.1f} to {s.mean_after_mbps:.1f} Mb/s "
        f"(ITU compliance {s.itu_compliance_before_pct:.0f}% → {s.itu_compliance_after_pct:.0f}%). "
        f"Estimated total build cost is {e.total_capex_display} ({e.cost_per_household_display}/impacted household; "
        f"{new_hh_disp}/newly served household; payback: {e.payback_display}) — "
        f"recommended via {e.funding_model}."
    )


def create_app(cfg: dict[str, Any] | None = None) -> FastAPI:
    store = GapMapStore(cfg=cfg)
    api = FastAPI(title="GapMap Türkiye API", version="0.5.0")
    api.state.store = store
    api.add_middleware(GZipMiddleware, minimum_size=1000)
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
    if FRONTEND.exists():
        api.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

    @api.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    @api.get("/api/health", response_model=HealthResponse)
    def health():
        st: GapMapStore = api.state.store
        pred_ok = st.pred_path.exists()
        n_hexes = len(st.predictions()) if pred_ok else 0
        return HealthResponse(
            status="ok",
            predictions_available=pred_ok,
            manifest_available=st.manifest_path.exists(),
            shap_available=st.shap_path.exists() or st.manifest_path.exists(),
            siting_available=st.siting_path.exists() or pred_ok,
            facilities_available=st.facilities_path.exists(),
            pdf_backend_available=is_pdf_backend_available(),
            analysis_resolution=st.analysis_resolution,
            siting_resolution=st.siting_resolution,
            n_hexes=n_hexes,
        )

    @api.get("/api/config", response_model=ClientConfigResponse)
    def client_config():
        st: GapMapStore = api.state.store
        return ClientConfigResponse(
            analysis_resolution=st.analysis_resolution,
            siting_resolution=st.siting_resolution,
            siting_coverage_k=int(st.cfg.get("siting", {}).get("coverage_k", 0)),
            default_sim_radius_k=10 if st.analysis_resolution >= 9 else 4,
            google_maps_embed_key=os.getenv("GOOGLE_MAPS_EMBED_KEY", "").strip(),
        )

    @api.get("/api/counts", response_model=NationalCountsResponse)
    def counts(province: str = Query(default="")):
        """Exact national or province-filtered inhabited Res-9 block counts."""
        c = api.state.store.tile_renderer().national_counts(province=province)
        return NationalCountsResponse(**c)

    @api.get("/api/tiles/{z}/{x}/{y}.png")
    def res9_tile(
        z: int,
        x: int,
        y: int,
        status: str = Query(default="all"),
        theme: str = Query(default="dark"),
        terrain: int = Query(default=0, ge=0, le=1),
        province: str = Query(default=""),
    ):
        """Server-side 256×256 pure H3 Res-9 PNG tile for smooth 60 FPS national views."""
        png = api.state.store.tile_renderer().render_tile_png(
            z=z,
            x=x,
            y=y,
            status_filter=status,
            theme=theme,
            terrain_mode=bool(terrain),
            province=province,
        )
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=300"},
        )

    @api.get("/api/tiles/nightlights/{z}/{x}/{y}.png")
    def nightlights_tile(z: int, x: int, y: int):
        """Offline 60 FPS NASA VIIRS Black-Marble 256×256 PNG tiles from local 100 m Turkey GeoTIFF."""
        png = api.state.store.nightlights_renderer().render_tile_png(z=z, x=x, y=y)
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @api.get("/api/geocode", response_model=list[GeocodeResult])
    def geocode(
        q: str = Query(..., min_length=2, max_length=160),
        province: str = Query(default=""),
        limit: int = Query(default=6, ge=1, le=10),
        remote: bool = Query(default=True),
    ):
        """Hybrid Turkish address/place/POI/H3/coordinate search snapped to closest inhabited Res-9 hexagon."""
        return api.state.store.geocode(q=q, province=province, limit=limit, allow_remote=remote)

    @api.get("/api/telecom-infra", response_model=list[TelecomInfraPoint])
    def telecom_infra(
        category: str | None = Query(
            default=None,
            description="ixp | submarine | data_center | exchange | fiber_node | relay_tower",
        ),
        bbox: str | None = Query(default=None, description="min_lon,min_lat,max_lon,max_lat"),
        limit: int = Query(default=5000, ge=1, le=10000),
    ):
        """Verified Turkish IXPs, Submarine Cable Landings, Data Centers, Telecom Exchanges & Fiber Nodes."""
        st: GapMapStore = api.state.store
        if category is None and bbox is None and limit >= 5000:
            return Response(content=st.telecom_infra_cached_json(), media_type="application/json")
        df = st.telecom_infra()
        if df.empty:
            return []
        mask = np.ones(len(df), dtype=bool)
        if category:
            cats = {c.strip().lower() for c in category.split(",") if c.strip()}
            if cats and "all" not in cats:
                mask &= df["category"].str.lower().isin(cats).to_numpy()
        if bbox:
            parts = [p.strip() for p in bbox.split(",")]
            if len(parts) != 4:
                raise HTTPException(400, "bbox must be 'min_lon,min_lat,max_lon,max_lat'")
            try:
                min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
            except ValueError as exc:
                raise HTTPException(400, "bbox coordinates must be numeric") from exc
            lon_a = df["lon"].to_numpy(dtype=float)
            lat_a = df["lat"].to_numpy(dtype=float)
            mask &= (lon_a >= min_lon) & (lon_a <= max_lon) & (lat_a >= min_lat) & (lat_a <= max_lat)
        return df.loc[mask].head(limit).to_dict(orient="records")

    @api.get("/api/hex/nearest", response_model=NearestHexResponse)
    def nearest_hex(
        lat: float = Query(..., ge=34.0, le=44.0),
        lon: float = Query(..., ge=24.0, le=46.0),
        max_km: float = Query(default=12.0, ge=0.5, le=50.0),
    ):
        """Snap a clicked coordinate (e.g. from national zoom) to its nearest inhabited Res-9 block."""
        return api.state.store.nearest_hex(lat=lat, lon=lon, max_km=max_km)

    @api.get("/api/provinces", response_model=list[str])
    def provinces():
        return api.state.store.provinces()

    @api.get("/api/hexes", response_model=list[HexSummary])
    def hexes(
        bbox: str | None = Query(default=None, description="min_lon,min_lat,max_lon,max_lat"),
        status: str | None = None,
        measured: bool | None = None,
        province: str | None = None,
        include_uninhabited: bool = True,
        min_population: float = Query(default=0.0, ge=0.0),
        limit: int = Query(default=65_000, ge=1, le=200_000),
    ):
        """Pure H3 Res-9 micro-blocks filtered by viewport bbox, province, status, or measurement."""
        st: GapMapStore = api.state.store
        if (
            bbox is None
            and status is None
            and measured is None
            and province is None
            and min_population == 0.0
            and len(st.predictions()) <= limit
        ):
            return Response(
                content=st.hexes_cached_json(include_uninhabited),
                media_type="application/json",
            )

        st.predictions()
        df = st._pred_inh_df if (not include_uninhabited and st._pred_inh_df is not None) else st.predictions()

        mask = np.ones(len(df), dtype=bool)
        if not include_uninhabited and "status" in df.columns:
            mask &= (df["status"] != "uninhabited").to_numpy()
        if bbox:
            parts = [p.strip() for p in bbox.split(",")]
            if len(parts) != 4:
                raise HTTPException(400, "bbox must be 'min_lon,min_lat,max_lon,max_lat'")
            try:
                min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
            except ValueError as exc:
                raise HTTPException(400, "bbox coordinates must be numeric") from exc
            if "lon" in df.columns and "lat" in df.columns:
                lon_arr = df["lon"].to_numpy(dtype=float)
                lat_arr = df["lat"].to_numpy(dtype=float)
                mask &= (lon_arr >= min_lon) & (lon_arr <= max_lon) & (lat_arr >= min_lat) & (lat_arr <= max_lat)
        if status and "status" in df.columns:
            st_tokens = [tok.strip().lower() for tok in status.split(",") if tok.strip()]
            if st_tokens and "all" not in st_tokens:
                mask &= df["status"].astype(str).str.lower().isin(st_tokens).to_numpy()
        if measured is not None and "measured" in df.columns:
            mask &= (df["measured"].astype(bool) == measured).to_numpy()
        if province and "province" in df.columns:
            mask &= (df["province"].astype(str).str.lower() == province.strip().lower()).to_numpy()
        if min_population > 0 and "population" in df.columns:
            mask &= (df["population"].fillna(0.0).to_numpy(dtype=float) >= min_population)

        sub = df.loc[mask].head(limit)
        cols = [
            c for c in [
                "h3", "pred_download_kbps", "fixed_download_kbps", "population",
                "measured", "status", "priority", "underserved_prob", "improvement_score",
                "province", "place_name",
            ]
            if c in sub.columns
        ]
        clean = sub[cols].astype(object).where(pd.notna(sub[cols]), None)
        return clean.to_dict(orient="records")

    @api.get("/api/facilities", response_model=list[FacilityPOI])
    def facilities(
        h3: str = Query(..., description="Selected H3 hex cell id"),
        k_ring: int = Query(default=0, ge=0, le=2),
        limit: int = Query(default=60, ge=1, le=200),
    ):
        """On-demand public institutions (schools, health, civic) inside the selected hex or footprint."""
        return api.state.store.query_facilities(h3_id=h3, k_ring=k_ring, limit=limit)

    @api.get("/api/towers", response_model=list[CellTower])
    def towers(
        operator: str | None = Query(default=None, description="Turkcell | Vodafone | Türk Telekom | Shared / ULAK"),
        radio: str | None = Query(default=None, description="LTE | NR | UMTS | GSM"),
        include_legacy: bool = Query(default=False, description="Include legacy 3G UMTS & 2G GSM upgradeable masts"),
        bbox: str | None = Query(default=None, description="min_lon,min_lat,max_lon,max_lat"),
        limit: int = Query(default=200_000, ge=1, le=300_000),
    ):
        """Turkey-clipped physical cell tower locations with factual station types & specs."""
        st: GapMapStore = api.state.store
        if not include_legacy and operator is None and radio is None and bbox is None and limit >= 200_000:
            return Response(content=st.towers_cached_json(), media_type="application/json")
        df = st.towers(include_legacy=include_legacy or (str(radio or "").upper() in {"UMTS", "GSM"}))
        if df.empty:
            return []
        mask = np.ones(len(df), dtype=bool)
        if operator:
            mask &= (df["operator"].str.lower() == operator.strip().lower()).to_numpy()
        if radio:
            mask &= (df["radio"].str.upper() == radio.strip().upper()).to_numpy()
        if bbox:
            parts = [p.strip() for p in bbox.split(",")]
            if len(parts) != 4:
                raise HTTPException(400, "bbox must be 'min_lon,min_lat,max_lon,max_lat'")
            try:
                min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
            except ValueError as exc:
                raise HTTPException(400, "bbox coordinates must be numeric") from exc
            lon_a = df["lon"].to_numpy(dtype=float)
            lat_a = df["lat"].to_numpy(dtype=float)
            mask &= (lon_a >= min_lon) & (lon_a <= max_lon) & (lat_a >= min_lat) & (lat_a <= max_lat)
        return df.loc[mask].head(limit).to_dict(orient="records")

    def _parse_active_stations(raw_json: str | None) -> list[dict[str, Any]]:
        if not raw_json or not raw_json.strip():
            return []
        try:
            parsed = json.loads(raw_json)
        except Exception:
            return []
        if not isinstance(parsed, list):
            return []
        out: list[dict[str, Any]] = []
        for item in parsed[:25]:
            if not isinstance(item, dict):
                continue
            try:
                la = float(item["lat"])
                lo = float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (35.0 <= la <= 43.0 and 25.0 <= lo <= 46.0):
                continue
            out.append({
                "lat": la,
                "lon": lo,
                "label": str(item.get("label") or "Active Sim Station")[:80],
                "mode": str(item.get("mode") or "new_site"),
                "backhaul_los_clear": bool(item.get("backhaul_los_clear", True)),
            })
        return out

    @api.get("/api/simulate", response_model=SimulationResponse)
    def simulate(
        target_h3: str = Query(..., description="Target underserved/improvement H3 Res-9 hex cell id"),
        mode: Literal["new_site", "upgrade_tower"] = Query(default="new_site"),
        station_lat: float | None = Query(default=None),
        station_lon: float | None = Query(default=None),
        operator: str | None = Query(default=None),
        station_profile: str | None = Query(default=None),
        radius_k: int = Query(default=10, ge=1, le=14),
        active_stations: str | None = Query(default=None, description="JSON list of active simulated stations"),
    ):
        """Interactive pure Res-9 RF wave + 30 m Copernicus DEM LoS deployment/upgrade simulator."""
        return api.state.store.simulate_deployment(
            target_h3=target_h3,
            mode=mode,
            station_lat=station_lat,
            station_lon=station_lon,
            operator=operator,
            station_profile=station_profile,
            radius_k=radius_k,
            active_stations=_parse_active_stations(active_stations),
        )

    @api.get("/api/simulate/recommend", response_model=PlacementRecommendationResponse)
    def simulate_recommend(
        target_h3: str = Query(..., description="Chosen priority/underserved/improvement H3 Res-9 hex cell id"),
        active_stations: str | None = Query(default=None, description="JSON list of active simulated stations"),
    ):
        """Isolated AI Station-Placement & Existing-Tower Upgrade Advisor for target zone + surroundings."""
        return api.state.store.recommend_placement(
            target_h3=target_h3,
            active_stations=_parse_active_stations(active_stations),
        )

    @api.get("/api/simulate/report.pdf")
    def simulation_impact_report(
        target_h3: str = Query(..., description="Target H3 Res-9 hex cell id"),
        mode: Literal["new_site", "upgrade_tower"] = Query(default="new_site"),
        station_lat: float | None = Query(default=None),
        station_lon: float | None = Query(default=None),
        operator: str | None = Query(default=None),
        station_profile: str | None = Query(default=None),
        radius_k: int = Query(default=10, ge=1, le=14),
    ):
        """General Simulation Report PDF: cumulative area-wide station impact, RF waves & full financials."""
        st: GapMapStore = api.state.store
        sim = st.simulate_deployment(
            target_h3=target_h3,
            mode=mode,
            station_lat=station_lat,
            station_lon=station_lon,
            operator=operator,
            station_profile=station_profile,
            radius_k=radius_k,
            include_candidate_waves=False,
        )
        hex_dicts = [h.model_dump() for h in sim.hexes]
        boosted_ids = [
            h["h3"]
            for h in hex_dicts
            if h["impact_class"] in {"newly_served", "improved_underserved", "served_boosted"} or h["is_target"]
        ]
        facs = [f.model_dump() for f in st.query_facilities_for_cells(boosted_ids, limit=24)]

        # Sort affected table descending by distributed cost share (highest cost share on top)
        ranked = sorted(
            [h for h in hex_dicts if h["impact_class"] != "unchanged" or h["is_target"]],
            key=lambda h: (
                -float(h.get("allocated_cost_share_pct", 0.0)),
                -int(h.get("allocated_capex_usd", 0)),
                -float(h.get("uplift_mbps", 0.0)),
                float(h.get("dist_km", 0.0)),
            ),
        )
        offline_map = os.getenv("GAPMAP_OFFLINE_PDF", "").lower() in {"1", "true", "yes"}
        waves_list = [c.model_dump() for c in sim.signal_waves.contours] if sim.signal_waves else []
        map_html = render_simulation_footprint_map_html(
            hexes=hex_dicts,
            stations=[{
                "lat": sim.station.lat,
                "lon": sim.station.lon,
                "target_lat": sim.target_lat,
                "target_lon": sim.target_lon,
                "los_clear": sim.summary.target_los_clear,
            }],
            width=674,
            height=188,
            title=f"{sim.station.label} · {sim.target_label}",
            offline=offline_map,
            signal_waves=waves_list,
        )
        speed_svg = svg_simulation_speed_compliance_chart(
            mean_before_mbps=sim.summary.mean_before_mbps,
            mean_after_mbps=sim.summary.mean_after_mbps,
            target_before_mbps=sim.summary.target_before_mbps,
            target_after_mbps=sim.summary.target_after_mbps,
            compliance_before_pct=sim.summary.itu_compliance_before_pct,
            compliance_after_pct=sim.summary.itu_compliance_after_pct,
        )
        ctx = {
            "project": st.cfg["project"]["name"],
            "is_portfolio": False,
            "mode": sim.mode,
            "target_label": sim.target_label,
            "station": sim.station.model_dump(),
            "stations": [],
            "summary": sim.summary.model_dump(),
            "economics": sim.economics.model_dump(),
            "executive_summary": _simulation_summary_text(sim),
            "map_cutout_html": map_html,
            "speed_compliance_svg": speed_svg,
            "benefiting_facilities": facs,
            "affected_rows": ranked,
        }
        try:
            pdf_bytes = render_pdf(ctx, template="simulation_report.html")
        except PdfBackendUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="gapmap_general_simulation_{sim.target_h3}.pdf"'},
        )

    @api.post("/api/simulate/portfolio-report.pdf")
    def portfolio_simulation_report(req: PortfolioReportRequest):
        """Multi-station Portfolio Simulation Impact Report PDF deduplicating overlapping hexes."""
        st: GapMapStore = api.state.store
        sims: list[SimulationResponse] = []
        prior_relays: list[dict[str, Any]] = []
        for item in req.stations:
            sim_res = st.simulate_deployment(
                target_h3=item.target_h3,
                mode=item.mode,
                station_lat=item.station_lat,
                station_lon=item.station_lon,
                operator=item.operator,
                station_profile=item.station_profile,
                radius_k=max(1, min(int(item.radius_k), 14)),
                include_candidate_waves=False,
                active_stations=prior_relays if prior_relays else None,
            )
            sims.append(sim_res)
            prior_relays.append({
                "lat": sim_res.station.lat,
                "lon": sim_res.station.lon,
                "label": sim_res.target_label or sim_res.station.label,
                "mode": sim_res.mode,
                "backhaul_los_clear": (
                    True if sim_res.mode == "upgrade_tower" else bool(sim_res.station.backhaul_los_clear)
                ),
            })

        # Merge overlapping footprints cleanly (best post-deployment speed per unique hexagon -> zero double counting!)
        offline_map = os.getenv("GAPMAP_OFFLINE_PDF", "").lower() in {"1", "true", "yes"}
        merged_by_h3: dict[str, dict[str, Any]] = {}
        station_rows: list[dict[str, Any]] = []
        expansion_details: list[dict[str, Any]] = []
        per_station_facs: list[list[dict[str, Any]]] = []
        station_econs: list[dict[str, Any]] = []
        station_coords: list[tuple[float, float]] = []
        station_boosted_sets: list[set[str]] = []
        impacted_classes = {"newly_served", "improved_underserved", "served_boosted"}

        for idx_s, sim in enumerate(sims, start=1):
            e = sim.economics
            e_dict = e.model_dump()
            station_econs.append(e_dict)
            station_coords.append((sim.station.lat, sim.station.lon))
            station_rows.append({
                "index": idx_s,
                "label": sim.station.label,
                "target_label": sim.target_label,
                "mode": sim.mode,
                "affected_hexes": sim.summary.affected_hexes,
                "newly_served_hexes": sim.summary.newly_served_hexes,
                "residents_newly_above_10mbps": sim.summary.residents_newly_above_10mbps,
                "total_buildings_impacted": sim.summary.total_buildings_impacted,
                "mean_before_mbps": sim.summary.mean_before_mbps,
                "mean_after_mbps": sim.summary.mean_after_mbps,
                "capex_display": e.total_capex_display,
            })
            st_marker = {
                "index": idx_s,
                "lat": sim.station.lat,
                "lon": sim.station.lon,
                "target_lat": sim.target_lat,
                "target_lon": sim.target_lon,
                "los_clear": sim.summary.target_los_clear,
            }

            sim_hex_dicts: list[dict[str, Any]] = []
            st_boosted_set: set[str] = set()
            for h_obj in sim.hexes:
                hd = h_obj.model_dump()
                hd["station_index"] = idx_s
                sim_hex_dicts.append(hd)
                if hd["impact_class"] in impacted_classes:
                    st_boosted_set.add(hd["h3"])
                prev = merged_by_h3.get(hd["h3"])
                if prev is None or hd["after_mbps"] > prev["after_mbps"]:
                    hd_copy = dict(hd)
                    hd_copy["is_target"] = bool(hd["is_target"] or (prev["is_target"] if prev else False))
                    merged_by_h3[hd["h3"]] = hd_copy
                elif hd["is_target"]:
                    prev["is_target"] = True
            station_boosted_sets.append(st_boosted_set)

            sim_ranked = sorted(
                [h for h in sim_hex_dicts if h["impact_class"] != "unchanged" or h["is_target"]],
                key=lambda h: (
                    -float(h.get("uplift_mbps", 0.0)),
                    -float(h.get("after_mbps", 0.0)),
                    -float(h.get("population", 0.0)),
                    float(h.get("dist_km", 0.0)),
                ),
            )

            sim_boosted_ids = [
                h["h3"] for h in sim_hex_dicts if h["impact_class"] in impacted_classes or h["is_target"]
            ]
            sim_facs = [f.model_dump() for f in st.query_facilities_for_cells(sim_boosted_ids, limit=12)]
            per_station_facs.append(sim_facs)

            exp_waves = [c.model_dump() for c in sim.signal_waves.contours] if sim.signal_waves else []
            exp_map_html = render_simulation_footprint_map_html(
                hexes=sim_hex_dicts,
                stations=[st_marker],
                width=674,
                height=156,
                title=f"Expansion #{idx_s}: {sim.station.label} · {sim.target_label}",
                offline=offline_map,
                signal_waves=exp_waves,
            )
            expansion_details.append({
                "index": idx_s,
                "mode": sim.mode,
                "target_label": sim.target_label,
                "station": sim.station.model_dump(),
                "summary": sim.summary.model_dump(),
                "economics": e_dict,
                "map_cutout_html": exp_map_html,
                "benefiting_facilities": sim_facs[:10],
                "affected_rows": sim_ranked,
            })

        all_hexes = list(merged_by_h3.values())
        res_mode = sims[0].summary.resolution
        under_before = sum(1 for h in all_hexes if h["before_status"] != "uninhabited" and h["before_mbps"] < 10.0)
        newly_cnt = sum(1 for h in all_hexes if h["impact_class"] == "newly_served")
        imp_cnt = sum(1 for h in all_hexes if h["impact_class"] == "improved_underserved")
        srv_cnt = sum(1 for h in all_hexes if h["impact_class"] == "served_boosted")
        blk_cnt = sum(1 for h in all_hexes if h["impact_class"] == "ridge_blocked")

        pop_new = sum(h["population"] for h in all_hexes if h["impact_class"] == "newly_served")
        pop_imp_u = sum(h["population"] for h in all_hexes if h["impact_class"] == "improved_underserved")
        pop_srv = sum(h["population"] for h in all_hexes if h["impact_class"] == "served_boosted")
        boosted_hexes = [h for h in all_hexes if h["impact_class"] in impacted_classes]
        pop_tot_imp = sum(h["population"] for h in boosted_hexes)
        bldg_tot = sum(h["building_count"] for h in boosted_hexes)
        bldg_new = sum(
            h["building_count"] for h in all_hexes if h["impact_class"] in {"newly_served", "improved_underserved"}
        )
        sch_tot = sum(h["schools_count"] for h in boosted_hexes)
        hlt_tot = sum(h["health_facilities_count"] for h in boosted_hexes)
        pub_tot = sum(h["public_institutions_count"] for h in boosted_hexes)
        civ_tot = max(pub_tot - sch_tot - hlt_tot, 0)
        comm_tot = sum(int(h.get("commercial_hubs_count") or 0) for h in boosted_hexes)

        w_tot = sum(max(h["population"], 1.0) for h in all_hexes) or 1.0
        mean_b = sum(max(h["population"], 1.0) * h["before_mbps"] for h in all_hexes) / w_tot
        mean_a = sum(max(h["population"], 1.0) * h["after_mbps"] for h in all_hexes) / w_tot
        comp_b = 100.0 * sum(
            max(h["population"], 1.0) for h in all_hexes if h["before_mbps"] >= 10.0
        ) / w_tot
        comp_a = 100.0 * sum(
            max(h["population"], 1.0) for h in all_hexes if h["after_mbps"] >= 10.0
        ) / w_tot
        t_hexes = [h for h in all_hexes if h["is_target"]]
        t_mean_b = sum(h["before_mbps"] for h in t_hexes) / max(len(t_hexes), 1)
        t_mean_a = sum(h["after_mbps"] for h in t_hexes) / max(len(t_hexes), 1)

        # Financially exact portfolio economics: deduplicated union demand + overlap backhaul/mobilization synergies
        port_econ = estimate_portfolio_economics(
            station_economics=station_econs,
            station_coords=station_coords,
            station_boosted_h3_sets=station_boosted_sets,
            newly_served_pop=pop_new,
            improved_underserved_pop=pop_imp_u,
            served_boosted_pop=pop_srv,
            total_buildings=bldg_tot,
            newly_served_buildings=bldg_new,
            schools_count=sch_tot,
            health_facilities_count=hlt_tot,
            civic_institutions_count=civ_tot,
            commercial_hubs_count=comm_tot,
        )
        pb_disp = str(port_econ["payback_display"])

        summary_port = {
            "resolution": res_mode,
            "affected_hexes": len(boosted_hexes),
            "total_footprint_hexes": len(all_hexes),
            "underserved_before": under_before,
            "newly_served_hexes": newly_cnt,
            "improved_underserved_hexes": imp_cnt,
            "served_boosted_hexes": srv_cnt,
            "ridge_blocked_hexes": blk_cnt,
            "total_population_impacted": round(pop_tot_imp, 1),
            "residents_newly_above_10mbps": round(pop_new, 1),
            "total_buildings_impacted": bldg_tot,
            "buildings_newly_above_10mbps": bldg_new,
            "public_sites_impacted": pub_tot,
            "schools_impacted": sch_tot,
            "health_facilities_impacted": hlt_tot,
            "civic_institutions_impacted": civ_tot,
            "commercial_hubs_impacted": comm_tot,
            "mean_before_mbps": round(mean_b, 1),
            "mean_after_mbps": round(mean_a, 1),
            "itu_compliance_before_pct": round(comp_b, 1),
            "itu_compliance_after_pct": round(comp_a, 1),
        }

        # Round-robin interleave facilities across ALL stations so no single station dominates
        facs: list[dict[str, Any]] = []
        seen_fac_keys: set[str] = set()
        max_fl = max((len(fl) for fl in per_station_facs), default=0)
        for pos in range(max_fl):
            for fl in per_station_facs:
                if pos < len(fl):
                    f_item = fl[pos]
                    fkey = f"{str(f_item.get('name', '')).strip().lower()}|{str(f_item.get('amenity', '')).lower()}"
                    if fkey not in seen_fac_keys:
                        seen_fac_keys.add(fkey)
                        facs.append(f_item)
                        if len(facs) >= 24:
                            break
            if len(facs) >= 24:
                break

        speed_svg = svg_simulation_speed_compliance_chart(
            mean_before_mbps=mean_b,
            mean_after_mbps=mean_a,
            target_before_mbps=t_mean_b,
            target_after_mbps=t_mean_a,
            compliance_before_pct=comp_b,
            compliance_after_pct=comp_a,
        )
        synergy_txt = (
            f" (gross {port_econ['gross_capex_display']} minus {port_econ['capex_synergy_display']} overlap "
            f"backhaul/mobilization synergy across {port_econ['overlap_hexes']} shared blocks)"
            if port_econ.get("capex_synergy_usd", 0) > 0
            else ""
        )
        if newly_cnt > 0:
            impact_lead = (
                f"Deploying this {len(sims)}-expansion portfolio lifts {newly_cnt} unique underserved micro-blocks "
                f"above 10 Mb/s (zero double-counting across overlapping footprints), newly connecting {pop_new:,.0f} "
                f"residents across {bldg_new:,} buildings and boosting {pop_tot_imp:,.0f} total residents, "
                f"{bldg_tot:,} buildings, and {pub_tot} public institutions."
            )
        else:
            impact_lead = (
                f"Deploying this {len(sims)}-expansion portfolio boosts {len(boosted_hexes)} unique micro-blocks "
                f"(zero double-counting across overlapping footprints), upgrading throughput for {pop_tot_imp:,.0f} "
                f"total residents across {bldg_tot:,} buildings and {pub_tot} public institutions."
            )
        exec_txt = (
            f"{impact_lead} Net Portfolio CAPEX is {port_econ['total_capex_display']}{synergy_txt} "
            f"({port_econ['cost_per_household_display']}/impacted household; payback: {pb_disp}). "
            f"Individual breakdowns for all {len(sims)} expansions follow below."
        )
        ctx = {
            "project": st.cfg["project"]["name"],
            "is_portfolio": True,
            "mode": "portfolio",
            "target_label": f"{len(sims)} Expansions",
            "station": sims[0].station.model_dump(),
            "stations": station_rows,
            "expansion_details": expansion_details,
            "summary": summary_port,
            "economics": port_econ,
            "executive_summary": exec_txt,
            "map_cutout_html": "",
            "speed_compliance_svg": speed_svg,
            "benefiting_facilities": facs,
            "affected_rows": [],
        }
        try:
            pdf_bytes = render_pdf(ctx, template="simulation_report.html")
        except PdfBackendUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'inline; filename="gapmap_portfolio_simulation.pdf"'},
        )

    @api.get("/api/zones/{h3_id}", response_model=ZoneDetail)
    def zone(h3_id: str):
        return api.state.store.get_zone_detail(h3_id)

    @api.get("/api/zones/{h3_id}/report.pdf")
    def zone_report(
        h3_id: str,
        sim_mode: Literal["new_site", "upgrade_tower"] | None = Query(default=None),
        sim_lat: float | None = Query(default=None),
        sim_lon: float | None = Query(default=None),
        sim_operator: str | None = Query(default=None),
        sim_target_h3: str | None = Query(default=None),
        sim_profile: str | None = Query(default=None),
    ):
        st: GapMapStore = api.state.store
        detail = st.get_zone_detail(h3_id)
        reasons_dicts = [r.model_dump() for r in detail.reasons]

        sim_ctx: dict[str, Any] | None = None
        whatif_dict = detail.whatif.model_dump() if detail.whatif else None
        # Default Region Statistics Report omits single-block CAPEX; cost analysis appears ONLY when simulated!
        econ_dict: dict[str, Any] | None = None
        zone_dict = detail.model_dump()
        sim_after_mbps: float | None = None
        if sim_mode is not None and sim_lat is not None and sim_lon is not None:
            anchor = sim_target_h3 if (sim_target_h3 and is_valid_h3(sim_target_h3)) else h3_id
            sim_res = st.simulate_deployment(
                target_h3=anchor,
                mode=sim_mode,
                station_lat=sim_lat,
                station_lon=sim_lon,
                operator=sim_operator,
                station_profile=sim_profile,
                radius_k=10 if st.analysis_resolution >= 9 else 4,
                extra_h3=h3_id,
                include_candidate_waves=False,
            )
            matched_h = next((h for h in sim_res.hexes if h.h3 == h3_id), None)
            if matched_h is not None:
                sim_after_mbps = matched_h.after_mbps
                econ_dict = sim_res.economics.model_dump()
                sim_ctx = {
                    "mode": sim_mode,
                    "station_label": sim_res.station.label,
                    "station_profile_label": sim_res.station.station_profile_label,
                    "dist_km": matched_h.dist_km,
                    "elev_diff_m": matched_h.elev_diff_m,
                    "los_clear": matched_h.los_clear,
                    "los_obstruction_m": matched_h.los_obstruction_m,
                    "fresnel_clearance_pct": matched_h.fresnel_clearance_pct,
                    "rsrp_dbm": matched_h.rsrp_dbm,
                    "signal_tier": matched_h.signal_tier,
                    "before_mbps": matched_h.before_mbps,
                    "after_mbps": matched_h.after_mbps,
                    "uplift_mbps": matched_h.uplift_mbps,
                    "impact_class": matched_h.impact_class,
                    "after_status": matched_h.after_status,
                    "affected_hexes": sim_res.summary.affected_hexes,
                    "total_population_impacted": sim_res.summary.total_population_impacted,
                    "newly_served_hexes": sim_res.summary.newly_served_hexes,
                    "improvement_upgraded_hexes": sim_res.summary.improvement_upgraded_hexes,
                    "residents_newly_above_10mbps": sim_res.summary.residents_newly_above_10mbps,
                    "allocated_capex_usd": matched_h.allocated_capex_usd,
                    "allocated_capex_display": matched_h.allocated_capex_display,
                    "allocated_annual_opex_usd": matched_h.allocated_annual_opex_usd,
                    "allocated_annual_opex_display": format_usd(matched_h.allocated_annual_opex_usd),
                    "allocated_cost_share_pct": matched_h.allocated_cost_share_pct,
                }
                whatif_dict = {
                    "before_mbps": matched_h.before_mbps,
                    "after_mbps": matched_h.after_mbps,
                    "uplift_mbps": matched_h.uplift_mbps,
                    "uplift_pct": round(100.0 * matched_h.uplift_mbps / max(matched_h.before_mbps, 0.1), 1),
                    "before_risk_pct": whatif_dict.get("before_risk_pct") if whatif_dict else None,
                    "after_risk_pct": 2.0 if matched_h.after_mbps >= 15.0 else None,
                    "risk_drop_pp": None,
                }

        is_served = detail.status == "served"
        speed_svg = svg_speed_uplift_chart(
            pred_mbps=(detail.pred_download_kbps or 0.0) / 1000.0,
            p10_mbps=(detail.pred_p10_kbps / 1000.0) if detail.pred_p10_kbps is not None else None,
            p90_mbps=(detail.pred_p90_kbps / 1000.0) if detail.pred_p90_kbps is not None else None,
            obs_mbps=(detail.fixed_download_kbps / 1000.0) if detail.fixed_download_kbps is not None else None,
            after_mbps=(
                sim_after_mbps
                if sim_after_mbps is not None
                else (None if is_served else (detail.whatif.after_mbps if detail.whatif else None))
            ),
        )
        chart_reasons = _chart_reasons_with_population(reasons_dicts, detail.population)
        shap_svg = svg_shap_drivers_chart(chart_reasons, served=is_served)
        offline_map = os.getenv("GAPMAP_OFFLINE_PDF", "").lower() in {"1", "true", "yes"}
        map_cutout = render_hex_map_cutout_html(
            detail.h3,
            k_ring=0,
            width=674,
            height=112 if sim_ctx is not None else 142,
            place_label=detail.place_label,
            offline=offline_map,
        )
        ctx = {
            "zone": zone_dict,
            "whatif": whatif_dict,
            "simulation": sim_ctx,
            "economics": econ_dict,
            "reasons": reasons_dicts,
            "executive_summary": detail.executive_summary,
            "map_cutout_html": map_cutout,
            "speed_chart_svg": speed_svg,
            "shap_chart_svg": shap_svg,
            "project": st.cfg["project"]["name"],
        }
        try:
            pdf_bytes = render_pdf(ctx, template="zone_report.html")
        except PdfBackendUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        fname = (
            f"gapmap_hex_sim_effect_{detail.h3}.pdf"
            if sim_ctx is not None
            else f"gapmap_region_stats_{detail.h3}.pdf"
        )
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{fname}"'},
        )

    @api.get("/api/sites", response_model=SitingResponse)
    def sites(
        budget: int = Query(default=100, ge=1, le=1000),
        k_ring: int = Query(default=0, ge=0, le=3),
        use_cost: bool = False,
        tier: Literal["underserved", "improvement"] = Query(default="underserved"),
    ):
        """Strict self-hexagon (default k=0) or k-ring site recommendations (Underserved or Improvement tier)."""
        return api.state.store.run_siting(budget=budget, k_ring=k_ring, use_cost=use_cost, tier=tier)

    @api.get("/api/sites/{h3_r6}", response_model=SiteDetail)
    def site_detail(
        h3_r6: str,
        budget: int = Query(default=100, ge=1, le=1000),
        k_ring: int = Query(default=0, ge=0, le=3),
        use_cost: bool = False,
        tier: Literal["underserved", "improvement"] = Query(default="underserved"),
    ):
        """Detailed executive & technical justification for a priority expansion or improvement hexagon."""
        return api.state.store.get_site_detail(h3_r6, budget=budget, k_ring=k_ring, use_cost=use_cost, tier=tier)

    @api.get("/api/sites/{h3_r6}/report.pdf")
    def site_report(
        h3_r6: str,
        budget: int = Query(default=100, ge=1, le=1000),
        k_ring: int = Query(default=0, ge=0, le=3),
        use_cost: bool = False,
        tier: Literal["underserved", "improvement"] = Query(default="underserved"),
        sim_mode: Literal["new_site", "upgrade_tower"] | None = Query(default=None),
        sim_lat: float | None = Query(default=None),
        sim_lon: float | None = Query(default=None),
        sim_operator: str | None = Query(default=None),
        sim_target_h3: str | None = Query(default=None),
        sim_profile: str | None = Query(default=None),
    ):
        st: GapMapStore = api.state.store
        detail = st.get_site_detail(h3_r6, budget=budget, k_ring=k_ring, use_cost=use_cost, tier=tier)
        reasons_dicts = [r.model_dump() for r in detail.reasons]
        served_pop = max(detail.catchment_population - detail.catchment_underserved_pop, 0.0)

        sim_ctx: dict[str, Any] | None = None
        whatif_dict = detail.whatif.model_dump() if detail.whatif else None
        # Default Priority Site PDF contains NO cost estimates; cost allocation appears ONLY after running a simulation!
        econ_dict: dict[str, Any] | None = None
        sim_after_mbps: float | None = None
        if sim_mode is not None and sim_lat is not None and sim_lon is not None:
            anchor = sim_target_h3 if (sim_target_h3 and is_valid_h3(sim_target_h3)) else h3_r6
            sim_res = st.simulate_deployment(
                target_h3=anchor,
                mode=sim_mode,
                station_lat=sim_lat,
                station_lon=sim_lon,
                operator=sim_operator,
                station_profile=sim_profile,
                radius_k=10 if st.analysis_resolution >= 9 else 4,
                extra_h3=h3_r6,
                include_candidate_waves=False,
            )
            matched_h = next((h for h in sim_res.hexes if h.h3 == h3_r6), None)
            if matched_h is not None:
                sim_after_mbps = matched_h.after_mbps
                econ_dict = sim_res.economics.model_dump()
                sim_ctx = {
                    "mode": sim_mode,
                    "station_label": sim_res.station.label,
                    "station_profile_label": sim_res.station.station_profile_label,
                    "dist_km": matched_h.dist_km,
                    "elev_diff_m": matched_h.elev_diff_m,
                    "los_clear": matched_h.los_clear,
                    "los_obstruction_m": matched_h.los_obstruction_m,
                    "fresnel_clearance_pct": matched_h.fresnel_clearance_pct,
                    "rsrp_dbm": matched_h.rsrp_dbm,
                    "signal_tier": matched_h.signal_tier,
                    "before_mbps": matched_h.before_mbps,
                    "after_mbps": matched_h.after_mbps,
                    "uplift_mbps": matched_h.uplift_mbps,
                    "impact_class": matched_h.impact_class,
                    "after_status": matched_h.after_status,
                    "affected_hexes": sim_res.summary.affected_hexes,
                    "total_population_impacted": sim_res.summary.total_population_impacted,
                    "newly_served_hexes": sim_res.summary.newly_served_hexes,
                    "improvement_upgraded_hexes": sim_res.summary.improvement_upgraded_hexes,
                    "residents_newly_above_10mbps": sim_res.summary.residents_newly_above_10mbps,
                    "allocated_capex_usd": matched_h.allocated_capex_usd,
                    "allocated_capex_display": matched_h.allocated_capex_display,
                    "allocated_annual_opex_usd": matched_h.allocated_annual_opex_usd,
                    "allocated_annual_opex_display": format_usd(matched_h.allocated_annual_opex_usd),
                    "allocated_cost_share_pct": matched_h.allocated_cost_share_pct,
                }
                whatif_dict = {
                    "before_mbps": matched_h.before_mbps,
                    "after_mbps": matched_h.after_mbps,
                    "uplift_mbps": matched_h.uplift_mbps,
                    "uplift_pct": round(100.0 * matched_h.uplift_mbps / max(matched_h.before_mbps, 0.1), 1),
                    "before_risk_pct": whatif_dict.get("before_risk_pct") if whatif_dict else None,
                    "after_risk_pct": 2.0 if matched_h.after_mbps >= 15.0 else None,
                    "risk_drop_pp": None,
                }

        speed_svg = svg_speed_uplift_chart(
            pred_mbps=detail.mean_pred_download_kbps / 1000.0,
            p10_mbps=(detail.mean_p10_kbps / 1000.0) if detail.mean_p10_kbps is not None else None,
            p90_mbps=(detail.mean_p90_kbps / 1000.0) if detail.mean_p90_kbps is not None else None,
            obs_mbps=(detail.measured_download_kbps / 1000.0) if detail.measured_download_kbps is not None else None,
            after_mbps=(
                sim_after_mbps
                if sim_after_mbps is not None
                else (detail.whatif.after_mbps if detail.whatif else None)
            ),
        )
        chart_reasons = _chart_reasons_with_population(reasons_dicts, detail.catchment_population)
        shap_svg = svg_shap_drivers_chart(chart_reasons)
        pop_svg = svg_population_impact_bar(served_pop, detail.catchment_underserved_pop)
        offline_map = os.getenv("GAPMAP_OFFLINE_PDF", "").lower() in {"1", "true", "yes"}
        map_cutout = render_hex_map_cutout_html(
            detail.h3,
            k_ring=detail.coverage_k,
            width=674,
            height=106 if sim_ctx is not None else 138,
            place_label=detail.place_label,
            offline=offline_map,
        )
        ctx = {
            "site": detail.model_dump(),
            "whatif": whatif_dict,
            "simulation": sim_ctx,
            "economics": econ_dict,
            "reasons": reasons_dicts,
            "executive_summary": detail.executive_summary,
            "map_cutout_html": map_cutout,
            "speed_chart_svg": speed_svg,
            "shap_chart_svg": shap_svg,
            "population_bar_svg": pop_svg,
            "project": st.cfg["project"]["name"],
        }
        try:
            pdf_bytes = render_pdf(ctx, template="site_report.html")
        except PdfBackendUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        fname = (
            f"gapmap_hex_sim_effect_{detail.h3}.pdf"
            if sim_ctx is not None
            else f"gapmap_priority_region_stats_{detail.h3}.pdf"
        )
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{fname}"'},
        )

    @api.get("/api/model/metrics", response_model=ModelMetricsResponse)
    def model_metrics():
        st: GapMapStore = api.state.store
        mf = st.manifest()
        cv_rows: list[dict[str, Any]] = []
        if st.cv_report_path.exists():
            cv_df = pd.read_csv(st.cv_report_path, index_col=0).reset_index()
            cv_df = cv_df.rename(columns={cv_df.columns[0]: "evaluation"})
            cv_clean = cv_df.astype(object).where(pd.notna(cv_df), None)
            cv_rows = cv_clean.to_dict(orient="records")
        ext_val: dict[str, Any] = {}
        if st.external_validation_path.exists():
            try:
                ext_val = json.loads(st.external_validation_path.read_text(encoding="utf-8"))
            except Exception:
                ext_val = {}
        return ModelMetricsResponse(
            manifest=mf.model_dump() if mf is not None else None,
            cv_report=cv_rows,
            external_validation=ext_val,
        )

    @api.get("/api/workspace-state")
    def get_workspace_state():
        """Return persisted planner UI settings & applied simulations."""
        return api.state.store.load_workspace_state()

    @api.put("/api/workspace-state")
    @api.post("/api/workspace-state")
    async def save_workspace_state(request: Request):
        """Persist planner UI settings & applied simulations atomically to disk."""
        raw_bytes = await request.body()
        if not raw_bytes:
            raise HTTPException(400, "Empty workspace state body")
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(400, "Invalid JSON workspace state payload") from exc
        return api.state.store.save_workspace_state(payload)

    @api.delete("/api/workspace-state")
    def delete_workspace_state():
        """Reset persisted planner state on disk."""
        return api.state.store.clear_workspace_state()

    return api


app = create_app()
