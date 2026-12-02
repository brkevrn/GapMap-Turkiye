"""Unit tests for the USD deployment cost & subscriber economics model."""
from __future__ import annotations

from gapmap.economics import (
    TURKEY_AVG_HOUSEHOLD_SIZE,
    estimate_deployment_economics,
    estimate_footprint_economics,
    estimate_portfolio_economics,
    format_usd,
)


def test_format_usd_scales_cleanly():
    assert format_usd(1_420_000) == "$1.42M"
    assert format_usd(85_000) == "$85,000"
    assert format_usd(12_345.6) == "$12,346"
    assert format_usd(None) == "N/A"


def test_terrain_difficulty_increases_civil_and_total_capex():
    flat = estimate_deployment_economics(
        population=1_000, nearest_lte_km=6.0, dist_road_km=2.0, terrain_cost_weight=1.0
    )
    rugged = estimate_deployment_economics(
        population=1_000, nearest_lte_km=6.0, dist_road_km=2.0, terrain_cost_weight=2.1
    )
    assert flat["currency"] == "USD"
    assert "usd_to_try" not in flat
    assert rugged["civil_terrain_usd"] > flat["civil_terrain_usd"] * 1.9
    assert rugged["total_capex_usd"] > flat["total_capex_usd"]
    assert rugged["three_year_tco_usd"] > flat["three_year_tco_usd"]
    assert rugged["capex_low_usd"] < rugged["total_capex_usd"] < rugged["capex_high_usd"]


def test_subscriber_economies_of_scale_lower_unit_cost_and_shift_funding_model():
    small_village = estimate_deployment_economics(
        population=220, nearest_lte_km=9.0, dist_road_km=3.5, terrain_cost_weight=1.5
    )
    dense_town = estimate_deployment_economics(
        population=4_500, nearest_lte_km=9.0, dist_road_km=3.5, terrain_cost_weight=1.5
    )
    assert dense_town["estimated_households"] == round(4_500 / TURKEY_AVG_HOUSEHOLD_SIZE)
    assert dense_town["cost_per_resident_usd"] < small_village["cost_per_resident_usd"] / 10
    assert dense_town["cost_per_household_usd"] < small_village["cost_per_household_usd"] / 10
    assert dense_town["funding_model"] == "Commercial Operator Investment"
    assert "Universal Service" in small_village["funding_model"]


def test_backhaul_switches_from_fiber_to_microwave_beyond_8km():
    near_road = estimate_deployment_economics(
        population=800, nearest_lte_km=12.0, dist_road_km=3.0, terrain_cost_weight=1.2
    )
    remote = estimate_deployment_economics(
        population=800, nearest_lte_km=24.0, dist_road_km=18.0, terrain_cost_weight=1.2
    )
    assert "Fiber" in near_road["backhaul_mode"]
    assert "Microwave" in remote["backhaul_mode"]


def test_existing_tower_upgrade_costs_less_than_greenfield_macro():
    upgrade = estimate_deployment_economics(
        population=1_200, nearest_lte_km=1.2, dist_road_km=0.8, terrain_cost_weight=1.1
    )
    greenfield = estimate_deployment_economics(
        population=1_200, nearest_lte_km=6.5, dist_road_km=0.8, terrain_cost_weight=1.1
    )
    assert "Upgrade" in upgrade["deployment_type"]
    assert "New" in greenfield["deployment_type"]
    assert upgrade["total_capex_usd"] < greenfield["total_capex_usd"]
    assert upgrade["total_capex_display"].startswith("$")
    assert "TÜİK" in upgrade["sources_note"] and "ITU" in upgrade["sources_note"]


def test_footprint_economics_improvement_zone_zero_underserved_clean_display():
    econ = estimate_footprint_economics(
        newly_served_pop=0.0,
        improved_underserved_pop=0.0,
        served_boosted_pop=3_600.0,
        total_buildings=950,
        newly_served_buildings=0,
        schools_count=2,
        health_facilities_count=1,
        civic_institutions_count=1,
        nearest_lte_km=5.0,
        dist_road_km=1.2,
        terrain_cost_weight=1.1,
        pop_density_km2=600.0,
        force_upgrade=False,
    )
    assert econ["newly_served_households"] == 0
    assert econ["cost_per_newly_served_household_usd"] is None
    assert econ["cost_per_newly_served_household_display"] == "—"
    assert econ["total_impacted_households"] > 800
    assert econ["cost_per_household_usd"] < 200
    assert econ["total_impacted_subscribers"] > 300


def test_portfolio_economics_disjoint_vs_overlapping_and_colocated_exact_accounting():
    e1 = estimate_footprint_economics(
        newly_served_pop=1_500.0, served_boosted_pop=900.0, total_buildings=700,
        newly_served_buildings=420, schools_count=2, nearest_lte_km=6.0, dist_road_km=2.5,
        terrain_cost_weight=1.2, pop_density_km2=450.0, force_upgrade=False,
    )
    e2 = estimate_footprint_economics(
        newly_served_pop=1_200.0, served_boosted_pop=800.0, total_buildings=600,
        newly_served_buildings=360, schools_count=1, nearest_lte_km=5.5, dist_road_km=2.2,
        terrain_cost_weight=1.15, pop_density_km2=400.0, force_upgrade=False,
    )

    # 1) Disjoint stations (350 km apart, 0 overlapping hexes) -> exact sum, $0 synergy
    disj = estimate_portfolio_economics(
        station_economics=[e1, e2],
        station_coords=[(39.92, 32.85), (41.01, 28.97)],
        station_boosted_h3_sets=[{"a1", "a2", "a3"}, {"b1", "b2", "b3"}],
        newly_served_pop=2_700.0,
        served_boosted_pop=1_700.0,
        total_buildings=1_300,
        newly_served_buildings=780,
        schools_count=3,
    )
    assert disj["overlap_hexes"] == 0
    assert disj["capex_synergy_usd"] == 0
    assert disj["opex_synergy_usd"] == 0
    assert disj["total_capex_usd"] == e1["total_capex_usd"] + e2["total_capex_usd"]
    assert disj["annual_opex_usd"] == e1["annual_opex_usd"] + e2["annual_opex_usd"]
    assert disj["three_year_tco_usd"] == disj["total_capex_usd"] + 3 * disj["annual_opex_usd"]
    assert disj["total_capex_usd"] == (
        disj["radio_equipment_usd"] + disj["civil_terrain_usd"] + disj["backhaul_usd"]
    )

    # 2) Partially overlapping stations (2.2 km apart, 2 shared hexes) -> backhaul/civil/O&M synergy, radio untouched
    ov = estimate_portfolio_economics(
        station_economics=[e1, e2],
        station_coords=[(39.92, 32.85), (39.94, 32.85)],
        station_boosted_h3_sets=[{"a1", "a2", "s1", "s2"}, {"s1", "s2", "b1", "b2"}],
        newly_served_pop=2_100.0,
        served_boosted_pop=1_300.0,
        total_buildings=1_000,
        newly_served_buildings=600,
        schools_count=2,
    )
    assert ov["overlap_hexes"] == 2
    assert ov["radio_equipment_usd"] == e1["radio_equipment_usd"] + e2["radio_equipment_usd"]
    assert ov["capex_synergy_usd"] > 0
    assert ov["opex_synergy_usd"] > 0
    assert ov["total_capex_usd"] == ov["gross_capex_usd"] - ov["capex_synergy_usd"]
    assert ov["total_capex_usd"] == (
        ov["radio_equipment_usd"] + ov["civil_terrain_usd"] + ov["backhaul_usd"]
    )
    assert ov["three_year_tco_usd"] == ov["total_capex_usd"] + 3 * ov["annual_opex_usd"]
    assert ov["total_capex_usd"] < disj["total_capex_usd"]

    # 3) Co-located stations (< 0.5 km apart) -> stronger passive tower/backhaul/O&M sharing than partial overlap
    coloc = estimate_portfolio_economics(
        station_economics=[e1, e2],
        station_coords=[(39.92, 32.85), (39.9205, 32.8505)],
        station_boosted_h3_sets=[{"a1", "a2", "a3"}, {"a1", "a2", "a3"}],
        newly_served_pop=1_500.0,
        served_boosted_pop=900.0,
        total_buildings=700,
        newly_served_buildings=420,
        schools_count=2,
    )
    assert coloc["colocated_stations"] == 1
    assert coloc["capex_synergy_usd"] > ov["capex_synergy_usd"]
    assert coloc["total_capex_usd"] == coloc["gross_capex_usd"] - coloc["capex_synergy_usd"]
    assert coloc["three_year_tco_usd"] == coloc["total_capex_usd"] + 3 * coloc["annual_opex_usd"]


def test_footprint_economics_urban_radio_capacity_cap_prevents_zero_year_payback():
    """Hyper-dense metro catchments must respect physical per-station radio capacity & never print '0.0 yrs'."""
    dense = estimate_footprint_economics(
        newly_served_pop=15_000.0,
        served_boosted_pop=160_000.0,
        total_buildings=35_000,
        newly_served_buildings=3_500,
        schools_count=12,
        nearest_lte_km=1.2,
        dist_road_km=0.4,
        terrain_cost_weight=1.05,
        pop_density_km2=5_500.0,
        force_upgrade=False,
    )
    assert dense["total_impacted_subscribers"] == 1_500
    assert dense["newly_served_subscribers"] <= dense["total_impacted_subscribers"]
    assert dense["est_payback_years"] is not None and dense["est_payback_years"] >= 0.5
    assert dense["payback_display"] != "0.0 yrs"


def test_turkish_statutory_levies_after_tax_cashflow_and_negative_cf_forces_usf():
    """Verify 16.35% TR statutory levies, 25% corp tax accounting, $10 ARPU, $30k MW hop, and negative-CF USF rule."""
    # 1) Low-density site where cost/HH <= $450 (e.g. Kemiklialan archetype) BUT net cashflow is negative
    neg_cf = estimate_footprint_economics(
        newly_served_pop=82.0,
        served_boosted_pop=620.0,
        total_buildings=280,
        newly_served_buildings=30,
        nearest_lte_km=3.0,
        dist_road_km=0.5,
        terrain_cost_weight=1.05,
        pop_density_km2=120.0,
        force_upgrade=False,
    )
    assert neg_cf["monthly_arpu_usd"] == 10.0
    assert neg_cf["cost_per_household_usd"] <= 450
    assert neg_cf["est_net_annual_cashflow_usd"] < 0
    assert neg_cf["payback_display"] == "Subsidy Required"
    # Regression guard: negative cashflow MUST NEVER be labeled Shared Tower / Co-Investment
    assert neg_cf["funding_model"] == "Universal Service Fund (Evrensel Hizmet)"

    # 2) Commercial-scale catchment: exact statutory levy + EBITDA + corporate tax accounting identities
    mid = estimate_footprint_economics(
        newly_served_pop=2_400.0,
        served_boosted_pop=1_500.0,
        total_buildings=1_100,
        newly_served_buildings=650,
        schools_count=2,
        nearest_lte_km=4.5,
        dist_road_km=1.2,
        terrain_cost_weight=1.1,
        pop_density_km2=500.0,
        force_upgrade=False,
    )
    rev = mid["est_annual_revenue_usd"]
    assert mid["statutory_levies_annual_usd"] == round(rev * 0.1635)
    assert mid["est_annual_ebitda_usd"] == (
        rev - mid["statutory_levies_annual_usd"] - round(rev * 0.25) - mid["annual_opex_usd"]
    )
    assert mid["est_net_annual_cashflow_usd"] == mid["est_annual_ebitda_usd"] - mid["est_annual_corp_tax_usd"]
    assert mid["est_annual_corp_tax_usd"] > 0

    # 3) Remote >8 km microwave hop uses updated $30k World Bank 2-end benchmark
    mw = estimate_deployment_economics(
        population=600.0, nearest_lte_km=14.0, dist_road_km=12.0, terrain_cost_weight=1.0, force_upgrade=False
    )
    assert "Microwave" in mw["backhaul_mode"]
    assert mw["backhaul_usd"] == 30_000


