"""Unit tests for Potential Improvement Zone scoring, anti-empty-land gates & ROI tiers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from gapmap.improvement import improvement_tier_label, score_improvement_zones


def test_improvement_zones_rejects_empty_land_and_selects_dense_and_institutional():
    df = pd.DataFrame([
        # 0: Empty rural land (15 Mb/s, only 12 people, 3 buildings, 0 institutions) -> REJECTED
        {
            "h3": "empty_rural",
            "population": 12.0,
            "osm_building_count": 3,
            "schools_count": 0,
            "health_facilities_count": 0,
            "public_institutions_count": 0,
            "sites_5km": 1,
            "lte_sites_2km": 0,
            "dist_lte_km": 6.0,
            "dist_road_km": 2.0,
            "terrain_cost_weight": 1.1,
            "network_latency_ms": 38.0,
            "is_non_residential": False,
        },
        # 1: Dense village / town block (13.6 Mb/s, 865 pop, 350 bldgs, 1 school, 4 public, 0 towers) -> ACCEPTED
        {
            "h3": "sarikoy_dense",
            "population": 865.0,
            "osm_building_count": 350,
            "schools_count": 1,
            "health_facilities_count": 1,
            "public_institutions_count": 4,
            "sites_5km": 0,
            "lte_sites_2km": 0,
            "dist_lte_km": 7.9,
            "dist_road_km": 1.0,
            "terrain_cost_weight": 1.05,
            "network_latency_ms": 42.0,
            "is_non_residential": False,
        },
        # 2: Institutional anchor village (14.2 Mb/s, 90 pop, 22 bldgs, 2 schools) -> ACCEPTED via institution anchor
        {
            "h3": "school_anchor",
            "population": 90.0,
            "osm_building_count": 22,
            "schools_count": 2,
            "health_facilities_count": 0,
            "public_institutions_count": 2,
            "sites_5km": 2,
            "lte_sites_2km": 0,
            "dist_lte_km": 3.5,
            "dist_road_km": 1.2,
            "terrain_cost_weight": 1.0,
            "network_latency_ms": 35.0,
            "is_non_residential": False,
        },
        # 3: Already fast-broadband served (45 Mb/s, 1200 pop, 200 bldgs) -> REJECTED (>= 25 Mb/s)
        {
            "h3": "fast_served",
            "population": 1200.0,
            "osm_building_count": 200,
            "schools_count": 2,
            "health_facilities_count": 1,
            "public_institutions_count": 3,
            "sites_5km": 8,
            "lte_sites_2km": 2,
            "dist_lte_km": 0.5,
            "dist_road_km": 0.2,
            "terrain_cost_weight": 1.0,
            "network_latency_ms": 14.0,
            "is_non_residential": False,
        },
        # 4: Below ITU 10 Mb/s floor (6.5 Mb/s, 500 pop) -> REJECTED (belongs in Tier-1 Underserved!)
        {
            "h3": "true_underserved",
            "population": 500.0,
            "osm_building_count": 100,
            "schools_count": 1,
            "health_facilities_count": 0,
            "public_institutions_count": 1,
            "sites_5km": 0,
            "lte_sites_2km": 0,
            "dist_lte_km": 8.0,
            "dist_road_km": 2.0,
            "terrain_cost_weight": 1.2,
            "network_latency_ms": 48.0,
            "is_non_residential": False,
        },
        # 5: Tower-saturated downtown pocket (15 Mb/s, 1200 pop, 60 towers within 5km) -> REJECTED
        {
            "h3": "saturated_urban",
            "population": 1200.0,
            "osm_building_count": 180,
            "schools_count": 1,
            "health_facilities_count": 1,
            "public_institutions_count": 2,
            "sites_5km": 60,
            "lte_sites_2km": 15,
            "dist_lte_km": 0.2,
            "dist_road_km": 0.1,
            "terrain_cost_weight": 1.0,
            "network_latency_ms": 22.0,
            "is_non_residential": False,
        },
        # 6: Non-residential industrial OSB (14 Mb/s, 400 pop, 60 bldgs) -> REJECTED
        {
            "h3": "industrial_osb",
            "population": 400.0,
            "osm_building_count": 60,
            "schools_count": 0,
            "health_facilities_count": 0,
            "public_institutions_count": 0,
            "sites_5km": 4,
            "lte_sites_2km": 1,
            "dist_lte_km": 1.5,
            "dist_road_km": 0.5,
            "terrain_cost_weight": 1.0,
            "network_latency_ms": 28.0,
            "is_non_residential": True,
        },
    ])
    speeds = np.array([15_000.0, 13_600.0, 14_200.0, 45_000.0, 6_500.0, 15_000.0, 14_000.0])
    fgp = np.array([0.80, 0.88, 0.78, 0.05, 0.95, 0.40, 0.70])
    out = score_improvement_zones(df, speeds, fast_gap_prob=fgp)

    assert out["is_improvement"].tolist() == [False, True, True, False, False, False, False]
    assert out["improvement_score"][1] > out["improvement_score"][2] >= 0.40
    assert out["improvement_score"][0] == 0.0
    assert out["improvement_demand"][1] > 0.0
    assert out["improvement_demand"][0] == 0.0


def test_improvement_tier_labels():
    assert improvement_tier_label(None) is None
    assert improvement_tier_label(0.0) is None
    assert improvement_tier_label(0.62, 120.0, 2) == "Prime Commercial ROI"
    assert improvement_tier_label(0.52, 420.0, 1) == "Institutional & Community Anchor"
    assert improvement_tier_label(0.42, 480.0, 0) == "High-Impact Upgrade Zone"


def test_improvement_zones_qualifies_commercial_bank_mall_anchor():
    """An inhabited 10–25 Mb/s block anchored by banks/malls qualifies even below the 150-pop community floor."""
    df = pd.DataFrame([
        {
            "h3": "bank_mall_anchor",
            "population": 85.0,
            "osm_building_count": 20,
            "schools_count": 0,
            "health_facilities_count": 0,
            "public_institutions_count": 0,
            "commercial_hubs_count": 3,
            "sites_5km": 2,
            "lte_sites_2km": 0,
            "dist_lte_km": 3.2,
            "dist_road_km": 0.8,
            "terrain_cost_weight": 1.05,
            "network_latency_ms": 38.0,
            "is_non_residential": False,
        },
        {
            "h3": "empty_no_anchor",
            "population": 85.0,
            "osm_building_count": 20,
            "schools_count": 0,
            "health_facilities_count": 0,
            "public_institutions_count": 0,
            "commercial_hubs_count": 0,
            "sites_5km": 2,
            "lte_sites_2km": 0,
            "dist_lte_km": 3.2,
            "dist_road_km": 0.8,
            "terrain_cost_weight": 1.05,
            "network_latency_ms": 38.0,
            "is_non_residential": False,
        },
    ])
    res = score_improvement_zones(
        df,
        np.array([13_500.0, 13_500.0]),
        fast_gap_prob=np.array([0.85, 0.85]),
        measured=np.array([True, True]),
    )
    assert bool(res["is_improvement"][0]) is True
    assert bool(res["is_improvement"][1]) is False
    assert float(res["improvement_score"][0]) >= 0.40
    assert float(res["improvement_demand"][0]) > 0.0

