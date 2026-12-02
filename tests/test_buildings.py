"""Unit tests for Overture Maps satellite building morphology & household estimation (pure Res-9)."""
from __future__ import annotations

import numpy as np
import pytest

from gapmap.buildings import (
    MAX_SINGLE_BUILDING_M2,
    compute_building_morphology,
    estimate_bbox_footprint_m2,
    estimate_households_from_pop_and_buildings,
)


def test_estimate_bbox_footprint_m2_scales_and_caps():
    # ~20 m x 15 m rural house bbox at 39°N
    area = estimate_bbox_footprint_m2(32.8500, 39.9200, 32.85023, 39.920135)
    assert 150.0 < area < 350.0

    # Giant corrupt footprint gets cleanly capped
    huge = estimate_bbox_footprint_m2(32.0, 39.0, 33.0, 40.0)
    assert huge == pytest.approx(MAX_SINGLE_BUILDING_M2)


def test_compute_building_morphology_distinguishes_rural_urban_and_empty():
    out = compute_building_morphology(
        building_count=np.array([0, 20, 40]),
        building_area_m2=np.array([0.0, 2000.0, 18000.0]),
        population=np.array([0.0, 60.0, 1200.0]),
        area_km2=np.array([0.105, 0.105, 0.105]),
    )
    assert list(out.columns) == ["building_density_km2", "mean_building_area_m2", "pop_per_building"]
    assert out.iloc[0]["mean_building_area_m2"] == 0.0
    assert out.iloc[0]["pop_per_building"] == 0.0
    # Rural houses (~100 m², ~3 people/bldg) vs urban apartment blocks (~450 m², ~30 people/bldg)
    assert out.iloc[1]["mean_building_area_m2"] == pytest.approx(100.0)
    assert out.iloc[1]["pop_per_building"] == pytest.approx(3.0)
    assert out.iloc[2]["mean_building_area_m2"] == pytest.approx(450.0)
    assert out.iloc[2]["pop_per_building"] == pytest.approx(30.0)
    assert out.iloc[2]["building_density_km2"] > out.iloc[1]["building_density_km2"] > 0.0


def test_estimate_households_from_pop_and_buildings():
    assert estimate_households_from_pop_and_buildings(0.0, 0) == 0
    # Rural village: ~308 people (~100 pop-HH) & 95 satellite buildings -> ~98 HH
    rural_hh = estimate_households_from_pop_and_buildings(308.0, building_count=95)
    assert 90 <= rural_hh <= 105
    # Dense apartment block: 3,080 people (~1,000 HH) in 60 apartment buildings -> ~1,000 HH
    urban_hh = estimate_households_from_pop_and_buildings(3080.0, building_count=60)
    assert urban_hh >= 1000
