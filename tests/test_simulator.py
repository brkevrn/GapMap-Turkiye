"""Unit tests for the multi-hexagon RF path-loss & Copernicus DEM LoS simulator."""
from __future__ import annotations

import h3
import pandas as pd
import pytest

from gapmap.economics import estimate_deployment_economics, estimate_footprint_economics
from gapmap.simulator import (
    haversine_km,
    path_los_obstruction_m,
    radio_path_factor,
    simulate_footprint_hexes,
)


def test_haversine_km_accuracy():
    assert haversine_km(39.92, 32.85, 39.92, 32.85) == pytest.approx(0.0, abs=1e-6)
    # Ankara -> Istanbul is ~350 km great-circle
    d = haversine_km(39.9334, 32.8597, 41.0082, 28.9784)
    assert 340.0 < d < 360.0


def test_path_los_obstruction_clear_vs_ridge():
    lat0, lon0 = 39.5000, 33.5000
    lat1, lon1 = 39.5300, 33.5000  # ~3.3 km north
    mid_lat, mid_lon = 39.5150, 33.5000
    mid_cell = h3.latlng_to_cell(mid_lat, mid_lon, 9)

    # Flat valley -> zero ridge obstruction
    flat_elev = {mid_cell: 800.0}
    assert path_los_obstruction_m(lat0, lon0, 800.0, lat1, lon1, 800.0, flat_elev, resolution=9) == 0.0

    # Steep +250 m mountain ridge blocking midpoint -> clear obstruction > 150 m
    ridge_elev = {mid_cell: 1050.0}
    obs = path_los_obstruction_m(lat0, lon0, 800.0, lat1, lon1, 800.0, ridge_elev, resolution=9)
    assert obs > 180.0


def test_radio_path_factor_decay_and_diffraction():
    f_near = radio_path_factor(0.3, 0.0, mode="new_site")
    f_mid = radio_path_factor(2.0, 0.0, mode="new_site")
    f_far = radio_path_factor(4.5, 0.0, mode="new_site")
    f_edge = radio_path_factor(8.0, 0.0, mode="new_site")
    assert f_near == pytest.approx(1.0)
    assert f_near > f_mid > f_far > f_edge >= 0.0

    # Intervening ridge attenuates signal via knife-edge diffraction
    f_clear = radio_path_factor(2.5, 0.0, mode="new_site")
    f_part = radio_path_factor(2.5, 35.0, mode="new_site")
    f_block = radio_path_factor(2.5, 90.0, mode="new_site")
    assert f_clear > f_part > f_block > 0.0

    # Upgrade mode stays bounded and monotonically decaying
    u_near = radio_path_factor(0.4, 0.0, mode="upgrade_tower")
    u_far = radio_path_factor(4.0, 0.0, mode="upgrade_tower")
    assert 0.0 < u_far < u_near <= 1.0


def test_simulate_footprint_hexes_lifts_underserved_and_boosts_served_neighbors():
    st_lat, st_lon = 39.5000, 33.5000
    target_h3 = h3.latlng_to_cell(st_lat, st_lon, 9)
    ring1 = [c for c in h3.grid_disk(target_h3, 1) if c != target_h3]
    under_neighbor = ring1[0]
    served_neighbor = ring1[1]

    # Farther neighbor (~3.3 km north) behind an artificial 450 m mountain ridge
    blocked_lat, blocked_lon = 39.5300, 33.5000
    blocked_h3 = h3.latlng_to_cell(blocked_lat, blocked_lon, 9)
    mid_ridge_h3 = h3.latlng_to_cell(39.5150, 33.5000, 9)

    u_lat, u_lon = h3.cell_to_latlng(under_neighbor)
    s_lat, s_lon = h3.cell_to_latlng(served_neighbor)

    df = pd.DataFrame([
        {
            "h3": target_h3,
            "lat": st_lat,
            "lon": st_lon,
            "place_name": "Test Village",
            "province": "Ankara",
            "population": 450.0,
            "measured": False,
            "fixed_download_kbps": None,
            "pred_download_kbps": 3500.0,
            "status": "underserved",
            "elevation_m": 900.0,
            "schools_count": 1,
            "public_institutions_count": 2,
        },
        {
            "h3": under_neighbor,
            "lat": u_lat,
            "lon": u_lon,
            "place_name": "Neighbor Hamlet",
            "province": "Ankara",
            "population": 220.0,
            "measured": False,
            "fixed_download_kbps": None,
            "pred_download_kbps": 5000.0,
            "status": "underserved",
            "elevation_m": 905.0,
            "schools_count": 0,
            "public_institutions_count": 1,
        },
        {
            "h3": served_neighbor,
            "lat": s_lat,
            "lon": s_lon,
            "place_name": "Nearby Town Edge",
            "province": "Ankara",
            "population": 800.0,
            "measured": True,
            "fixed_download_kbps": 22000.0,
            "pred_download_kbps": 21000.0,
            "status": "served",
            "elevation_m": 900.0,
            "schools_count": 1,
            "public_institutions_count": 1,
        },
        {
            "h3": blocked_h3,
            "lat": blocked_lat,
            "lon": blocked_lon,
            "place_name": "Behind Mountain",
            "province": "Ankara",
            "population": 150.0,
            "measured": False,
            "fixed_download_kbps": None,
            "pred_download_kbps": 3000.0,
            "status": "underserved",
            "elevation_m": 900.0,
            "schools_count": 0,
            "public_institutions_count": 0,
        },
    ])

    elev_map = {
        target_h3: 900.0,
        under_neighbor: 905.0,
        served_neighbor: 900.0,
        blocked_h3: 900.0,
        mid_ridge_h3: 1350.0,  # Tall mountain ridge directly blocking north path
    }

    hexes, summary = simulate_footprint_hexes(
        df,
        station_lat=st_lat,
        station_lon=st_lon,
        station_elev_m=900.0,
        target_h3=target_h3,
        elev_by_h3=elev_map,
        mode="new_site",
    )
    by_id = {h["h3"]: h for h in hexes}

    # Target and clear underserved neighbor flip to newly_served (>= 10 Mb/s)
    assert by_id[target_h3]["impact_class"] == "newly_served"
    assert by_id[target_h3]["after_mbps"] >= 15.0
    assert by_id[under_neighbor]["impact_class"] == "newly_served"
    assert by_id[under_neighbor]["after_mbps"] >= 10.0

    # Already-served neighbor gets boosted without breaking its served status
    assert by_id[served_neighbor]["impact_class"] == "served_boosted"
    assert by_id[served_neighbor]["after_mbps"] > by_id[served_neighbor]["before_mbps"]
    assert by_id[served_neighbor]["after_status"] == "served"

    # Mountain ridge heavily attenuates the blocked valley hex
    assert by_id[blocked_h3]["los_clear"] is False
    assert by_id[blocked_h3]["los_obstruction_m"] > 200.0
    assert by_id[blocked_h3]["uplift_mbps"] < by_id[under_neighbor]["uplift_mbps"]

    # Summary totals match (3 boosted hexes + 1 ridge-blocked hex = 4 footprint hexes total)
    assert len(hexes) == 4
    assert summary["affected_hexes"] == 3
    assert summary["newly_served_hexes"] == 2
    assert summary["served_boosted_hexes"] == 1
    assert summary["ridge_blocked_hexes"] == 1
    assert summary["residents_newly_above_10mbps"] == pytest.approx(670.0)
    assert summary["target_los_clear"] is True


def test_simulate_already_above_10mbps_never_labeled_newly_served():
    """Defense-in-depth: >=10 Mb/s blocks (even if status='underserved') must be served_boosted, never newly_served."""
    st_lat, st_lon = 37.5800, 36.9300
    target_h3 = h3.latlng_to_cell(st_lat, st_lon, 9)
    # Far-away 16.2 Mb/s block (~14 km away, outside radio reach -> +0.0 Mb/s uplift)
    far_lat, far_lon = 37.7050, 36.9300
    far_h3 = h3.latlng_to_cell(far_lat, far_lon, 9)

    df = pd.DataFrame([
        {
            "h3": target_h3,
            "lat": st_lat,
            "lon": st_lon,
            "place_name": "Aksu",
            "province": "Kahramanmaraş",
            "population": 54.0,
            "measured": False,
            "fixed_download_kbps": None,
            "pred_download_kbps": 16200.0,
            "status": "underserved",  # Artificially mismatched status
            "elevation_m": 600.0,
            "schools_count": 0,
            "public_institutions_count": 0,
        },
        {
            "h3": far_h3,
            "lat": far_lat,
            "lon": far_lon,
            "place_name": "Far Hamlet",
            "province": "Kahramanmaraş",
            "population": 40.0,
            "measured": False,
            "fixed_download_kbps": None,
            "pred_download_kbps": 16200.0,
            "status": "underserved",
            "elevation_m": 600.0,
            "schools_count": 0,
            "public_institutions_count": 0,
        },
    ])
    hexes, summary = simulate_footprint_hexes(
        df,
        station_lat=st_lat,
        station_lon=st_lon,
        station_elev_m=600.0,
        target_h3=target_h3,
        elev_by_h3={target_h3: 600.0, far_h3: 600.0},
        mode="new_site",
    )
    by_id = {h["h3"]: h for h in hexes}
    assert by_id[target_h3]["impact_class"] == "served_boosted"
    assert by_id[target_h3]["after_mbps"] > 16.2
    assert by_id[far_h3]["impact_class"] == "unchanged"
    assert by_id[far_h3]["uplift_mbps"] == 0.0
    assert summary["underserved_before"] == 0
    assert summary["newly_served_hexes"] == 0
    assert summary["served_boosted_hexes"] == 1
    assert summary["residents_newly_above_10mbps"] == 0.0


def test_estimate_deployment_economics_force_upgrade_cheaper_than_new_site():
    new_econ = estimate_deployment_economics(
        population=800.0,
        nearest_lte_km=6.5,
        dist_road_km=2.0,
        terrain_cost_weight=1.25,
        force_upgrade=False,
    )
    upg_econ = estimate_deployment_economics(
        population=800.0,
        nearest_lte_km=0.8,
        dist_road_km=2.0,
        terrain_cost_weight=1.25,
        force_upgrade=True,
    )
    assert upg_econ["total_capex_usd"] < new_econ["total_capex_usd"]
    assert "Upgrade" in upg_econ["deployment_type"]
    assert "New" in new_econ["deployment_type"]


def test_estimate_footprint_economics_dual_pool_and_payback():
    # Large realistic multi-village catchment -> commercial viability & finite payback
    large = estimate_footprint_economics(
        newly_served_pop=2400.0,
        improved_underserved_pop=300.0,
        served_boosted_pop=1800.0,
        total_buildings=1100,
        newly_served_buildings=650,
        schools_count=3,
        health_facilities_count=1,
        civic_institutions_count=2,
        nearest_lte_km=5.0,
        dist_road_km=1.5,
        terrain_cost_weight=1.15,
        force_upgrade=False,
    )
    assert large["newly_served_households"] > 0
    assert large["total_impacted_households"] > large["newly_served_households"]
    assert large["cost_per_household_usd"] < large["cost_per_newly_served_household_usd"]
    assert large["est_annual_revenue_usd"] > large["annual_opex_usd"]
    assert large["est_payback_years"] is not None and large["est_payback_years"] < 10.0
    assert large["public_institutions_count"] == 6

    # Tiny remote hamlet -> subsidy required
    tiny = estimate_footprint_economics(
        newly_served_pop=45.0,
        total_buildings=18,
        newly_served_buildings=18,
        nearest_lte_km=18.0,
        dist_road_km=9.0,
        terrain_cost_weight=2.1,
        force_upgrade=False,
    )
    assert tiny["funding_model"] == "Universal Service Fund (Evrensel Hizmet)"
    assert tiny["payback_display"] == "Subsidy Required"
