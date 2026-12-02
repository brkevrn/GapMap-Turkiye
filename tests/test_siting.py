import h3
import pandas as pd
import pytest

from gapmap.siting import (
    SITING_COLUMNS,
    aggregate_demand_to_siting_grid,
    greedy_max_coverage,
    infrastructure_deficit_multiplier,
    is_tower_saturated_urban,
)


def test_greedy_picks_the_dense_cluster_first():
    centre = h3.latlng_to_cell(39.78, 30.52, 6)
    far = h3.latlng_to_cell(37.0, 40.0, 6)
    cluster = list(h3.grid_disk(centre, 1))
    demand = pd.Series({**{c: 10.0 for c in cluster}, far: 15.0})
    res = greedy_max_coverage(demand, n_sites=2, k=1)
    assert res.loc[0, "h3"] == centre and res.loc[0, "gain"] == 70.0   # 7 hexes × 10
    assert res.loc[1, "h3"] == far
    assert res["cumulative"].iloc[-1] == 85.0


def test_stops_when_nothing_left_and_empty_schema():
    c = h3.latlng_to_cell(39.78, 30.52, 6)
    res = greedy_max_coverage(pd.Series({c: 1.0}), n_sites=5, k=1)
    assert len(res) == 1

    empty = greedy_max_coverage(pd.Series(dtype=float), n_sites=5, k=1)
    assert empty.empty and list(empty.columns) == SITING_COLUMNS
    zero_n = greedy_max_coverage(pd.Series({c: 10.0}), n_sites=0, k=1)
    assert zero_n.empty and list(zero_n.columns) == SITING_COLUMNS


def test_candidates_constraint_and_cost_weighting():
    c1 = h3.latlng_to_cell(39.78, 30.52, 6)
    c2 = h3.latlng_to_cell(37.00, 40.00, 6)
    demand = pd.Series({c1: 100.0, c2: 80.0})
    # Without costs, c1 wins; with c1 costing 5x more than c2, c2 wins (80/1 > 100/5)
    costs = pd.Series({c1: 5.0, c2: 1.0})
    res_cost = greedy_max_coverage(demand, n_sites=1, k=0, costs=costs)
    assert res_cost.loc[0, "h3"] == c2 and res_cost.loc[0, "cost"] == pytest.approx(1.0)

    res_cand = greedy_max_coverage(demand, n_sites=2, k=0, candidates=[c2])
    assert res_cand["h3"].tolist() == [c2]


def test_aggregate_demand_to_siting_grid_conserves_population():
    c7_a = h3.latlng_to_cell(39.78, 30.52, 7)
    c7_b = sorted(h3.grid_disk(c7_a, 1))[1]
    preds = pd.DataFrame({
        "h3": [c7_a, c7_b],
        "population": [1000.0, 500.0],
        "priority": [0.8, 0.4],
        "status": ["underserved", "served"],
    })
    s6 = aggregate_demand_to_siting_grid(preds, siting_resolution=6)
    assert all(h3.get_resolution(c) == 6 for c in s6["h3"])
    assert s6["population"].sum() == pytest.approx(1500.0)
    assert s6["underserved_pop"].sum() == pytest.approx(1000.0)
    assert s6["demand"].sum() == pytest.approx(1000.0 * 0.8 + 500.0 * 0.4)


def test_min_separation_k_prevents_adjacent_duplicate_village_hexagons():
    centre = h3.latlng_to_cell(36.35, 29.25, 8)
    ring1 = [c for c in h3.grid_disk(centre, 1) if c != centre]
    far_village = h3.latlng_to_cell(37.10, 39.65, 8)
    # 3 touching hexes around one village plus 1 separate far village
    demand = pd.Series({
        centre: 1000.0,
        ring1[0]: 950.0,
        ring1[1]: 900.0,
        far_village: 600.0,
    })
    res = greedy_max_coverage(demand, n_sites=3, k=0, min_separation_k=2)
    assert res["h3"].tolist() == [centre, far_village]
    assert h3.grid_distance(res.loc[0, "h3"], res.loc[1, "h3"]) > 2


def test_tower_saturated_urban_filter_and_infra_deficit_multiplier():
    # Keskin-like downtown (70 towers, 2 LTE/2km, 0.85 km, 26.9 Mb/s) vs weak rural village (0 towers, 6.9 km)
    sat = is_tower_saturated_urban(
        sites_5km=[70, 0],
        lte_sites_2km=[2, 0],
        dist_lte_km=[0.85, 6.9],
        pred_download_kbps=[26_900.0, 6_500.0],
    )
    assert sat.tolist() == [True, False]

    mult = infrastructure_deficit_multiplier(
        dist_lte_km=[0.85, 6.9],
        lte_sites_2km=[2, 0],
        sites_5km=[70, 0],
        los_obstruction_m=[0.0, 25.0],
    )
    assert mult[1] > 3.0 * mult[0]
