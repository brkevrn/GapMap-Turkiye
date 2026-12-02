import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.config import load_config
from gapmap.features import (
    FEATURE_LABELS,
    assess_local_condition,
    cell_site_features,
    clean_feature_label,
    compute_los_obstruction,
    condition_scale_pct,
    format_factor_value,
    nearest_site_km,
    sites_within_km,
    slugify_operator,
)


def test_slugify_operator_handles_turkish_characters():
    assert slugify_operator("Türk Telekom") == "turk_telekom"
    assert slugify_operator("İletişim Şirketi Ğöç") == "iletisim_sirketi_goc"
    assert slugify_operator("Turkcell") == "turkcell"


def test_nearest_and_within_km_handles_empty_and_nan_sites():
    grid = pd.DataFrame({"h3": ["a", "b"], "lat": [39.78, 39.80], "lon": [30.52, 30.55]})
    empty = pd.DataFrame(columns=["lat", "lon", "radio", "operator"])
    assert np.isnan(nearest_site_km(grid, empty)).all()
    assert (sites_within_km(grid, empty, 5.0) == 0).all()

    nan_sites = pd.DataFrame({"lat": [39.78, np.nan], "lon": [30.52, 30.52]})
    d = nearest_site_km(grid, nan_sites)
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert 2.0 < d[1] < 5.0
    assert sites_within_km(grid, nan_sites, 5.0).tolist() == [1, 1]


def test_cell_site_features_missing_nr_and_operators():
    grid = pd.DataFrame({"h3": ["a"], "lat": [39.78], "lon": [30.52]})
    cells = pd.DataFrame({
        "lat": [39.78, 39.79],
        "lon": [30.52, 30.52],
        "radio": ["LTE", "GSM"],
        "operator": ["Turkcell", "Türk Telekom"],
    })
    out = cell_site_features(grid, cells, radius_km=5)
    assert out.loc[0, "dist_any_km"] == pytest.approx(0.0, abs=1e-6)
    assert out.loc[0, "dist_lte_km"] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(out.loc[0, "dist_nr_km"])
    assert out.loc[0, "dist_turkcell_km"] == pytest.approx(0.0, abs=1e-6)
    assert out.loc[0, "dist_turk_telekom_km"] > 0.5
    assert out.loc[0, "sites_5km"] == 2
    assert out.loc[0, "operator_count_5km"] == 2
    assert out.loc[0, "lte_sites_2km"] == 1
    assert out.loc[0, "lte_sites_10km"] == 1


def test_compute_los_obstruction_detects_intervening_ridge():
    c_rx = h3.latlng_to_cell(39.00, 35.00, 8)
    c_mid = h3.latlng_to_cell(39.00, 35.03, 8)
    c_tx = h3.latlng_to_cell(39.00, 35.06, 8)
    grid = pd.DataFrame({"h3": [c_rx], "lat": [39.00], "lon": [35.00]})
    cells = pd.DataFrame({"lat": [39.00], "lon": [35.06], "radio": ["LTE"]})

    flat_elev = {c_rx: 500.0, c_mid: 500.0, c_tx: 500.0}
    assert compute_los_obstruction(grid, cells, flat_elev, resolution=8)[0] == 0.0

    ridge_elev = {c_rx: 500.0, c_mid: 750.0, c_tx: 500.0}
    assert compute_los_obstruction(grid, cells, ridge_elev, resolution=8)[0] > 150.0


def test_feature_labels_cover_all_configured_model_features():
    cfg = load_config()
    missing = [f for f in cfg["model"]["features"] if f not in FEATURE_LABELS]
    assert missing == []


def test_clean_factor_labels_and_physical_unit_formatting():
    assert format_factor_value("population_k1", 2994.6) == "2,995 people"
    assert format_factor_value("dist_vodafone_km", 55.43) == "55.4 km"
    assert format_factor_value("dist_road_km", 3.5) == "3.5 km"
    assert format_factor_value("elevation_m", 530.2) == "530 m"
    assert format_factor_value("pop_density_km2", 126.5) == "126.5 people/km²"
    assert format_factor_value("slope_deg", 8.42) == "8.4°"
    assert format_factor_value("schools_count", 2) == "2 schools"
    assert format_factor_value("sites_5km", 1) == "1 tower"
    assert clean_feature_label("dist_lte_km", "Distance to nearest 4G/LTE site (km)") == "Nearest 4G/LTE Tower"
    assert "(km)" not in clean_feature_label("dist_road_km")


def test_assess_local_condition_returns_decision_friendly_labels():
    assert "Rural" in assess_local_condition("viirs_ntl_mean", 1.2)
    assert "Remote" in assess_local_condition("dist_town_km", 21.0)
    assert "Flat" in assess_local_condition("roughness_m", 3.0)
    assert "High delay" in assess_local_condition("network_latency_ms", 184.0)
    assert "Responsive" in assess_local_condition("network_latency_ms", 22.0)
    assert "Village" in assess_local_condition("osm_building_count", 24.0)
    # Physical bar scale must increase monotonically with physical magnitude
    assert condition_scale_pct("viirs_ntl_mean", 0.5) < condition_scale_pct("viirs_ntl_mean", 11.8)
    assert condition_scale_pct("viirs_ntl_mean", 11.8) < condition_scale_pct("viirs_ntl_mean", 50.0)
    assert condition_scale_pct("osm_building_count", 5) < condition_scale_pct("osm_building_count", 250)


def test_dist_ixp_and_mesoscale_context_2km():
    import h3

    from gapmap.features import compute_dist_ixp_km, compute_mesoscale_context_2km

    ist_h3 = h3.latlng_to_cell(41.0082, 28.9784, 9)
    van_h3 = h3.latlng_to_cell(38.4942, 43.3800, 9)
    grid = pd.DataFrame({"h3": [ist_h3, van_h3], "lat": [41.0082, 38.4942], "lon": [28.9784, 43.3800]})
    d_ixp = compute_dist_ixp_km(grid)
    assert d_ixp[0] < 1.0
    assert d_ixp[1] > 600.0

    # Two Res-9 siblings inside same Res-7 parent share mesoscale 2km physical context (no population!)
    ring = list(h3.grid_disk(ist_h3, 1))[:2]
    df = pd.DataFrame({
        "h3": ring + [van_h3],
        "viirs_ntl_mean": [40.0, 20.0, 1.0],
        "osm_building_count": [120, 80, 5],
        "osm_road_segments": [60, 40, 2],
        "public_institutions_count": [4, 2, 0],
        "commercial_hubs_count": [3, 1, 0],
    })
    ctx = compute_mesoscale_context_2km(df).set_index("h3")
    assert "population" not in ctx.columns
    assert ctx.loc[ring[0], "viirs_ntl_mean_2km"] == pytest.approx(30.0)
    assert ctx.loc[ring[0], "building_density_2km"] > ctx.loc[van_h3, "building_density_2km"]
    assert ctx.loc[ring[0], "anchor_density_2km"] > 0.0
