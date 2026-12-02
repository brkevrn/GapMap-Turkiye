"""Unit & contract tests for the 5 Planner UX, 3D/Nightlights, Telecom Infra, RF Wave & AI Placement upgrades."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.economics import (
    STATION_ECONOMICS_BENCHMARKS,
    allocate_station_cost_to_hexes,
    estimate_footprint_economics,
)
from gapmap.geocoder import (
    LocalTurkeyPlaceIndex,
    fold_turkish,
    geocode_turkiye,
    parse_turkey_coordinates,
)
from gapmap.opencellid import classify_tower_station_type
from gapmap.rf_propagation import (
    STATION_PROFILES,
    compute_terrain_rf_waves,
    evaluate_rf_links_batch,
    existing_tower_rf_profile,
    extract_los_elevation_profile,
    get_station_profile,
    knife_edge_diffraction_db,
)
from gapmap.telecom_infra import _classify_osm_infra_row, curated_backbone_points


def test_telecom_infra_curated_backbone_and_osm_classifier():
    df = curated_backbone_points()
    assert len(df) >= 25
    assert {"ixp", "submarine", "data_center"}.issubset(set(df["category"].unique()))
    assert df["lat"].between(35.8, 42.2).all()
    assert df["lon"].between(25.6, 44.9).all()

    exch = _classify_osm_infra_row("exchange", "", "", "", "", "Kızılay Türk Telekom Santrali")
    assert exch[0] == "exchange"

    dc = _classify_osm_infra_row("data_center", "", "", "", "", "Turkcell Veri Merkezi")
    assert dc[0] == "data_center"

    cab = _classify_osm_infra_row("", "street_cabinet", "", "", "telecom", "")
    assert cab[0] == "fiber_node"

    rel = _classify_osm_infra_row("", "tower", "", "", "", "", "", "communication")
    assert rel[0] == "relay_tower"

    assert _classify_osm_infra_row("", "", "cafe", "", "", "Kahve")[0] is None


def test_tower_station_type_classification_modern_and_legacy():
    nr = classify_tower_station_type(radio="NR", range_m=2200, sectors=3)
    assert nr["station_class"] == "macro_5g" and nr["is_legacy"] is False

    ulak = classify_tower_station_type(radio="LTE", range_m=5000, sectors=3, source="BTK / ULAK Rural")
    assert ulak["station_class"] == "macro_ulak" and ulak["is_legacy"] is False

    high = classify_tower_station_type(radio="LTE", range_m=6200, sectors=3)
    assert high["station_class"] == "macro_high" and high["est_height_m"] >= 35.0

    macro = classify_tower_station_type(radio="LTE", range_m=2000, sectors=3)
    assert macro["station_class"] == "macro_45g"

    micro = classify_tower_station_type(radio="LTE", range_m=700, sectors=1)
    assert micro["station_class"] == "micro_urban"

    pico = classify_tower_station_type(radio="LTE", range_m=150, sectors=1)
    assert pico["station_class"] == "small_cell"

    leg3 = classify_tower_station_type(radio="UMTS", range_m=3200, sectors=2)
    assert leg3["station_class"] == "legacy_3g" and leg3["is_legacy"] is True and leg3["upgrade_candidate"] is True

    leg2 = classify_tower_station_type(radio="GSM", range_m=8000, sectors=3)
    assert leg2["station_class"] == "legacy_2g" and leg2["is_legacy"] is True and leg2["upgrade_candidate"] is True


def test_turkish_geocoder_folding_coordinates_h3_and_offline_snap():
    folded = fold_turkish("Şanlıurfa / Çankaya / İğdır / Ödemiş / Ürgüp")
    assert folded == "sanliurfa cankaya igdir odemis urgup"
    assert parse_turkey_coordinates("39.9208, 32.8541") == (39.9208, 32.8541)
    assert parse_turkey_coordinates("32.8541, 39.9208") == (39.9208, 32.8541)
    assert parse_turkey_coordinates("not coords") is None

    ank_h3 = h3.latlng_to_cell(39.9208, 32.8541, 9)
    ist_h3 = h3.latlng_to_cell(41.0082, 28.9784, 9)
    preds = pd.DataFrame([
        {
            "h3": ank_h3, "lat": 39.9208, "lon": 32.8541,
            "place_name": "Kızılay", "province": "Ankara", "population": 4200.0,
        },
        {
            "h3": ist_h3, "lat": 41.0082, "lon": 28.9784,
            "place_name": "Kadıköy", "province": "İstanbul", "population": 5500.0,
        },
    ])
    idx = LocalTurkeyPlaceIndex(pred_df=preds, facilities_df=None)

    def _snap(lat: float, lon: float):
        if abs(lat - 39.9208) < abs(lat - 41.0082):
            return {"found": True, "h3": ank_h3, "lat": 39.9208, "lon": 32.8541, "dist_km": 0.05}
        return {"found": True, "h3": ist_h3, "lat": 41.0082, "lon": 28.9784, "dist_km": 0.04}

    # Accent-insensitive offline search
    hits = geocode_turkiye("Kizilay Ankara", local_index=idx, nearest_hex_fn=_snap, allow_remote=False)
    assert len(hits) >= 1 and hits[0]["h3"] == ank_h3

    # Direct coordinate input
    coord_hits = geocode_turkiye("41.0082, 28.9784", local_index=idx, nearest_hex_fn=_snap, allow_remote=False)
    assert len(coord_hits) == 1 and coord_hits[0]["h3"] == ist_h3

    # Direct H3 ID input
    h3_hits = geocode_turkiye(ank_h3, local_index=idx, nearest_hex_fn=_snap, allow_remote=False)
    assert len(h3_hits) == 1 and h3_hits[0]["h3"] == ank_h3


def test_rf_propagation_profiles_diffraction_waves_and_los_profile():
    # Fresnel diffraction: clear LoS (nu <= -0.78) yields 0 dB loss; ridge blockage adds substantial dB loss
    assert float(knife_edge_diffraction_db(np.array([-1.5]))[0]) == 0.0
    assert float(knife_edge_diffraction_db(np.array([0.0]))[0]) == pytest.approx(6.0, abs=0.5)
    assert float(knife_edge_diffraction_db(np.array([2.5]))[0]) > 20.0

    # Low-band 800 MHz macro must have wider reach than 3500 MHz 5G NR and rooftop microcell
    p_low = get_station_profile("macro_45g_low")
    p_5g = get_station_profile("macro_5g_nr")
    p_micro = get_station_profile("micro_rooftop")
    assert p_low["max_radius_km"] > p_5g["max_radius_km"] > p_micro["max_radius_km"]
    assert set(STATION_PROFILES.keys()) == set(STATION_ECONOMICS_BENCHMARKS.keys())

    # Legacy 3G/2G existing profile resolver
    leg_prof = existing_tower_rf_profile("UMTS", "legacy_3g", 32.0)
    assert leg_prof["freq_mhz"] == 2100.0
    leg_2g = existing_tower_rf_profile("GSM", "legacy_2g", 35.0)
    assert leg_2g["freq_mhz"] == 900.0

    # Flat terrain batch link evaluation: RSRP decreases monotonically with distance
    class _FlatDem:
        available = True

        def sample_points(self, lats, lons):
            return np.full(len(lats), 850.0, dtype=np.float64)

    t_lats = np.array([39.9208, 39.930, 39.955, 39.990])
    t_lons = np.array([32.8541, 32.8541, 32.8541, 32.8541])
    t_elevs = np.full(4, 850.0, dtype=np.float64)
    links = evaluate_rf_links_batch(
        39.9208, 32.8541, 850.0, t_lats, t_lons, t_elevs, profile=p_low, dem_sampler=_FlatDem()
    )
    assert links["rsrp_dbm"][0] > links["rsrp_dbm"][1] > links["rsrp_dbm"][2] > links["rsrp_dbm"][3]
    assert bool(links["los_clear"].all())

    # Mountain ridge blocking mid-path must reduce RSRP and flag obstruction
    class _RidgeDem:
        available = True

        def sample_points(self, lats, lons):
            lats_arr = np.asarray(lats, dtype=np.float64)
            z = np.full(len(lats_arr), 500.0, dtype=np.float64)
            z[(lats_arr > 39.932) & (lats_arr < 39.942)] = 850.0
            return z

    links_ridge = evaluate_rf_links_batch(
        39.9208,
        32.8541,
        500.0,
        np.array([39.955]),
        np.array([32.8541]),
        np.array([500.0]),
        profile=p_low,
        dem_sampler=_RidgeDem(),
    )
    assert not bool(links_ridge["los_clear"][0])
    assert float(links_ridge["los_obstruction_m"][0]) > 200.0
    assert float(links_ridge["rsrp_dbm"][0]) < float(links["rsrp_dbm"][2]) - 15.0

    # Terrain-warped RF signal waves + 17-point LoS profile
    waves = compute_terrain_rf_waves(
        39.9208, 32.8541, 850.0, profile=p_low, dem_sampler=_FlatDem(), n_rays=36
    )
    assert len(waves["contours"]) == 4
    assert (
        waves["strong_reach_km"]
        <= waves["good_reach_km"]
        <= waves["moderate_reach_km"]
        <= waves["weak_reach_km"]
    )
    prof_pts = extract_los_elevation_profile(
        39.9208, 32.8541, 500.0, 39.955, 32.8541, 500.0, profile=p_low, dem_sampler=_RidgeDem(), n_points=17
    )
    assert len(prof_pts) == 17
    assert max(p["terrain_m"] for p in prof_pts) == pytest.approx(850.0)


def test_proportional_cost_allocation_reconciles_to_exact_dollar():
    econ = estimate_footprint_economics(
        newly_served_pop=1500.0,
        improved_underserved_pop=300.0,
        served_boosted_pop=900.0,
        total_buildings=650,
        newly_served_buildings=410,
        schools_count=2,
        health_facilities_count=1,
        civic_institutions_count=1,
        nearest_lte_km=7.5,
        dist_road_km=1.8,
        terrain_cost_weight=1.35,
        station_profile="macro_45g_low",
        dist_exchange_km=4.2,
    )
    hexes = [
        {"h3": "h1", "population": 600.0, "uplift_mbps": 22.0, "impact_class": "newly_served", "is_target": True},
        {"h3": "h2", "population": 450.0, "uplift_mbps": 18.0, "impact_class": "newly_served", "is_target": False},
        {"h3": "h3", "population": 350.0, "uplift_mbps": 9.0, "impact_class": "served_boosted", "is_target": False},
        {"h3": "h4", "population": 200.0, "uplift_mbps": 0.0, "impact_class": "ridge_blocked", "is_target": False},
    ]
    out = allocate_station_cost_to_hexes(hexes, econ["total_capex_usd"], econ["annual_opex_usd"])
    assert sum(h["allocated_capex_usd"] for h in out) == econ["total_capex_usd"]
    assert sum(h["allocated_annual_opex_usd"] for h in out) == econ["annual_opex_usd"]
    assert out[0]["allocated_capex_usd"] > out[1]["allocated_capex_usd"] > out[2]["allocated_capex_usd"]
    assert out[3]["allocated_capex_usd"] == 0
    assert pytest.approx(sum(h["allocated_cost_share_pct"] for h in out), abs=0.2) == 100.0


def test_backhaul_los_rejects_unconnected_canyon_and_prefers_connected_ridge(tmp_path):
    from gapmap.placement_ai import PlacementAdvisor, evaluate_backhaul_los

    # Terrain: deep valley at lat ~39.90 (elev 500 m) separated by a 1050 m ridge at lat ~39.925
    # from existing tower at lat 39.95 (elev 650 m). A nearby ridge site at lat 39.915 (elev 980 m)
    # sees BOTH the valley target AND the existing tower clearly!
    class _MountainValleyDem:
        available = True

        def sample_points(self, lats, lons):
            la = np.asarray(lats, dtype=np.float64)
            # Gaussian ridge peak (980 m) at lat=39.915 between canyon floor (500 m) and outer plain (650 m)
            base = np.where(la < 39.915, 500.0, 650.0)
            ridge = 480.0 * np.exp(-((la - 39.915) / 0.005) ** 2)
            return np.maximum(base, 500.0 + ridge)

        def sample_point(self, lat, lon):
            return float(self.sample_points([lat], [lon])[0])

    dem = _MountainValleyDem()
    existing_stations = [
        {
            "lat": 39.950,
            "lon": 32.854,
            "elevation_m": 650.0,
            "operator": "Turkcell",
            "label": "Turkcell (LTE)",
            "is_legacy": False,
            "infra_category": "cell_tower",
        }
    ]

    # Canyon floor at 39.900 is blocked by the 980 m ridge from the existing tower at 39.950
    bh_canyon = evaluate_backhaul_los(39.900, 32.854, 500.0, existing_stations, dem_sampler=dem)
    assert bh_canyon["backhaul_los_clear"] is False
    assert bh_canyon["backhaul_connected_count"] == 0
    assert bh_canyon["best_backhaul_obstruction_m"] > 100.0

    # Ridge vantage at 39.915 (980 m) has Clear LoS to the existing tower at 39.950
    bh_ridge = evaluate_backhaul_los(39.915, 32.854, 980.0, existing_stations, dem_sampler=dem)
    assert bh_ridge["backhaul_los_clear"] is True
    assert bh_ridge["backhaul_connected_count"] == 1
    assert bh_ridge["best_backhaul_label"] == "Turkcell (LTE)"

    # Direct fiber exchange within 1.2 km always grants backhaul connectivity
    bh_fiber = evaluate_backhaul_los(
        39.900,
        32.854,
        500.0,
        [
            {
                "lat": 39.905,
                "lon": 32.854,
                "elevation_m": 500.0,
                "label": "Local Telecom Exchange",
                "infra_category": "exchange",
            }
        ],
        dem_sampler=dem,
    )
    assert bh_fiber["backhaul_los_clear"] is True
    assert bh_fiber["backhaul_link_type"] == "Direct Fiber Tie-In"

    # PlacementAdvisor must NEVER pick the unconnected canyon floor over the backhaul-connected ridge!
    h_valley = h3.latlng_to_cell(39.900, 32.854, 9)
    h_ridge = h3.latlng_to_cell(39.915, 32.854, 9)
    cl_df = pd.DataFrame([
        {
            "h3": h_valley, "lat": 39.900, "lon": 32.854, "status": "underserved",
            "population": 1200.0, "pred_download_kbps": 4200.0, "fixed_download_kbps": np.nan,
            "measured": False, "elevation_m": 500.0, "slope_deg": 4.0, "roughness_m": 12.0,
            "terrain_cost_weight": 1.1, "dist_road_km": 0.5, "dist_lte_km": 5.6,
            "schools_count": 1, "health_facilities_count": 0, "public_institutions_count": 1,
            "commercial_hubs_count": 0, "osm_building_count": 180, "building_area_m2": 14000.0,
            "ghsl_height_mean_m": 4.0, "place_name": "Deep Canyon Village", "province": "Rize",
        },
        {
            "h3": h_ridge, "lat": 39.915, "lon": 32.854, "status": "underserved",
            "population": 40.0, "pred_download_kbps": 4500.0, "fixed_download_kbps": np.nan,
            "measured": False, "elevation_m": 980.0, "slope_deg": 9.0, "roughness_m": 25.0,
            "terrain_cost_weight": 1.35, "dist_road_km": 1.2, "dist_lte_km": 3.9,
            "schools_count": 0, "health_facilities_count": 0, "public_institutions_count": 0,
            "commercial_hubs_count": 0, "osm_building_count": 8, "building_area_m2": 600.0,
            "ghsl_height_mean_m": 3.0, "place_name": "Upper Ridge", "province": "Rize",
        },
    ])
    advisor = PlacementAdvisor(models_dir=tmp_path)
    rec = advisor.recommend(
        target_h3=h_valley,
        cluster_df=cl_df,
        candidate_towers=existing_stations,
        priority_h3_set={h_valley},
        elev_map={h_valley: 500.0, h_ridge: 980.0},
        dem_sampler=dem,
        backhaul_stations=existing_stations,
    )
    assert len(rec["recommended_new_sites"]) >= 1
    top_new = rec["recommended_new_sites"][0]
    assert top_new["backhaul_los_clear"] is True
    assert top_new["h3"] == h_ridge
    assert top_new["best_backhaul_is_simulated"] is False

    # Multi-hop Simulated Relay Chaining: once Sim Station #1 is placed on Upper Ridge (39.915),
    # a second station down in Deep Canyon Village (39.900) can now relay-connect via Clear LoS!
    with_sim_relay = [
        *existing_stations,
        {
            "lat": 39.915,
            "lon": 32.854,
            "elevation_m": 980.0,
            "operator": "Simulated Relay",
            "label": "Simulated Relay · Upper Ridge",
            "is_legacy": False,
            "is_simulated": True,
            "infra_category": "simulated_relay",
        },
    ]
    bh_chained = evaluate_backhaul_los(39.900, 32.854, 500.0, with_sim_relay, dem_sampler=dem)
    assert bh_chained["backhaul_los_clear"] is True
    assert bh_chained["best_backhaul_is_simulated"] is True
    assert bh_chained["backhaul_link_type"] == "Simulated Relay Chain LoS"
    assert bh_chained["best_backhaul_label"] == "Simulated Relay · Upper Ridge"


def test_workspace_state_persists_across_relaunch(tmp_path):
    from app.backend.main import GapMapStore

    cfg = {
        "paths": {
            "processed": tmp_path / "processed",
            "interim": tmp_path / "interim",
            "raw": tmp_path / "raw",
            "models": tmp_path / "models",
        },
        "grid": {"analysis_resolution": 9, "siting_resolution": 9},
    }
    store_a = GapMapStore(cfg)
    initial = store_a.load_workspace_state()
    assert initial["exists"] is False
    assert initial["active_simulations"] == []

    payload = {
        "updated_at": 1796188800000,
        "settings": {
            "theme": "dark",
            "terrainMode": True,
            "satelliteMode": False,
            "showTowers": True,
            "includeLegacyTowers": True,
            "operatorFilter": "Turkcell",
            "province": "Mardin",
            "budget": 250,
            "useCost": True,
            "mapView": {"lng": 41.901, "lat": 37.206, "zoom": 11.8},
            "simModal": {"basemap": "earth", "showWaves": True, "showNearbyLos": True},
        },
        "active_simulations": [
            {
                "id": "sim-1",
                "mode": "new_site",
                "targetH3": "892c3274003ffff",
                "targetLabel": "Pınarbaşı, Şırnak",
                "station": {
                    "lat": 37.206,
                    "lon": 41.900,
                    "backhaul_los_clear": True,
                    "best_backhaul_label": "Shared / ULAK (LTE)",
                    "best_backhaul_dist_km": 1.54,
                },
                "summary": {"newly_served_hexes": 14, "mean_after_mbps": 28.4},
                "economics": {"total_capex_usd": 145000, "total_capex_display": "$145,000"},
                "hexes": [{"h3": "892c3274003ffff", "before_mbps": 5.2, "after_mbps": 29.5, "uplift_mbps": 24.3}],
            }
        ],
    }
    res = store_a.save_workspace_state(payload)
    assert res["ok"] is True
    assert res["simulation_count"] == 1

    # Simulate full app relaunch with a brand-new GapMapStore pointing to the same data directory
    store_b = GapMapStore(cfg)
    loaded = store_b.load_workspace_state()
    assert loaded["exists"] is True
    assert loaded["settings"]["theme"] == "dark"
    assert loaded["settings"]["province"] == "Mardin"
    assert loaded["settings"]["budget"] == 250
    assert loaded["settings"]["simModal"]["basemap"] == "earth"
    assert len(loaded["active_simulations"]) == 1
    sim0 = loaded["active_simulations"][0]
    assert sim0["station"]["best_backhaul_label"] == "Shared / ULAK (LTE)"
    assert sim0["hexes"][0]["uplift_mbps"] == pytest.approx(24.3)

    # Deleting simulations persists the updated empty list
    store_b.save_workspace_state({"settings": loaded["settings"], "active_simulations": []})
    assert store_b.load_workspace_state()["active_simulations"] == []

    # Clearing workspace file resets cleanly
    store_b.clear_workspace_state()
    assert store_b.load_workspace_state()["exists"] is False



