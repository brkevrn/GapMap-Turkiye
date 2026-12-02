from pathlib import Path

import h3
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from gapmap.osm import (
    aggregate_facilities_to_h3,
    amenity_to_category,
    build_facility_points_df,
    classify_and_adjust_non_residential,
    compute_landuse_shares_for_hexes,
    format_osm_address,
    format_place_label,
    match_nearest_places,
)
from gapmap.terrain import (
    compute_terrain_cost_weight,
    extract_terrain_from_rasters,
    required_tiles,
    terrain_cost_tier,
    tile_name,
    tile_url,
)


def test_terrain_tile_naming_and_cost_tiers():
    assert tile_name(39, 30) == "Copernicus_DSM_COG_30_N39_00_E030_00_DEM"
    assert tile_url(39, 30).endswith("/Copernicus_DSM_COG_30_N39_00_E030_00_DEM.tif")

    grid = pd.DataFrame({"lat": [39.1, 39.9, 40.2], "lon": [30.2, 30.8, 31.1]})
    assert required_tiles(grid) == [(39, 30), (40, 31)]

    w_flat = compute_terrain_cost_weight([100.0], [1.0], [5.0])[0]
    w_steep = compute_terrain_cost_weight([2200.0], [22.0], [180.0])[0]
    assert 1.0 <= w_flat < 1.25 and terrain_cost_tier(float(w_flat)) == "Low (Flat)"
    assert w_steep > 2.0 and terrain_cost_tier(float(w_steep)) == "Very High (Alpine)"


def test_extract_terrain_from_synthetic_dem(tmp_path: Path):
    # Sloped terrain raster near Eskişehir
    rows, cols = 40, 40
    elev = np.tile(np.linspace(800.0, 1100.0, cols, dtype="float32"), (rows, 1))
    tif = tmp_path / "dem.tif"
    with rasterio.open(
        tif, "w", driver="GTiff", height=rows, width=cols, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(30.45, 39.85, 0.001, 0.001), nodata=-32768.0,
    ) as dst:
        dst.write(elev, 1)

    out = extract_terrain_from_rasters([tif], resolution=7, stride=2)
    assert not out.empty
    assert out["elevation_m"].between(790, 1110).all()
    assert (out["slope_deg"] > 0.5).all()
    assert out["terrain_cost_weight"].between(1.0, 2.5).all()


def test_aggregate_facilities_to_h3():
    c = h3.latlng_to_cell(39.78, 30.52, 7)
    la, lo = h3.cell_to_latlng(c)
    fac = pd.DataFrame({
        "lat": [la, la + 0.0002, la - 0.0002, la, 0.0],
        "lon": [lo, lo + 0.0002, lo - 0.0002, lo, 0.0],
        "amenity": ["school", "university", "hospital", "townhall", "school"],
    })
    out = aggregate_facilities_to_h3(fac, resolution=7, valid_cells={c})
    assert len(out) == 1
    assert out.loc[0, "schools_count"] == 2
    assert out.loc[0, "health_facilities_count"] == 1
    assert out.loc[0, "public_institutions_count"] == 4
    assert aggregate_facilities_to_h3(fac.iloc[0:0], resolution=7).empty
    assert out.loc[0, "h3"] == c


def test_match_nearest_places_and_formatting():
    grid = pd.DataFrame({"h3": ["cell_a", "cell_b"], "lat": [39.78, 37.16], "lon": [30.52, 38.79]})
    places = pd.DataFrame({
        "lat": [39.776, 37.159],
        "lon": [30.520, 38.791],
        "name": ["Odunpazarı", "Şanlıurfa"],
        "place": ["town", "city"],
    })
    matched = match_nearest_places(grid, places)
    assert matched["place_name"].tolist() == ["Odunpazarı", "Şanlıurfa"]
    assert (matched["place_dist_km"] < 1.0).all()
    assert format_place_label("Harran", "town", 1.8) == "Harran (Town, 1.8 km)"
    assert format_place_label("Esentepe", "quarter", 0.4) == "Esentepe (Neighborhood, 0.4 km)"
    assert format_place_label(None, "village", 1.0) is None


def test_facility_points_categorization_address_and_deduplication():
    assert amenity_to_category("school") == "school"
    assert amenity_to_category("pharmacy") == "health"
    assert amenity_to_category("townhall") == "civic"
    assert (
        format_osm_address(
            street="Atatürk Cd.", housenumber="12", neighbourhood="Yenişehir", district="Haliliye", city="Şanlıurfa"
        )
        == "Atatürk Cd. No: 12, Yenişehir, Haliliye, Şanlıurfa"
    )

    c9 = h3.latlng_to_cell(37.16, 38.79, 9)
    la, lo = h3.cell_to_latlng(c9)
    raw = pd.DataFrame({
        "id": ["n1", "w2", "n3"],
        "lat": [la, la + 0.0001, la - 0.0001],
        "lon": [lo, lo + 0.0001, lo - 0.0001],
        "amenity": ["school", "school", "hospital"],
        "name": ["Cumhuriyet İlkokulu", "Cumhuriyet İlkokulu", "Şanlıurfa Devlet Hastanesi"],
        "addr_street": ["", "İstiklal Cd.", "Hastane Sk."],
        "addr_city": ["", "Şanlıurfa", "Şanlıurfa"],
        "phone": ["", "+90 414 000 0000", ""],
    })
    pts = build_facility_points_df(raw, valid_cells_r9={c9})
    # Duplicate school node+way should collapse to 1 richer entry with address & phone
    assert len(pts) == 2
    school_row = pts[pts["category"] == "school"].iloc[0]
    assert school_row["name"] == "Cumhuriyet İlkokulu"
    assert "İstiklal Cd." in school_row["address"]
    assert school_row["h3_r9"] == c9
    assert "h3_r8" not in pts.columns and "h3_r7" not in pts.columns


def test_landuse_industrial_masking_and_worldpop_adjustment():
    c_ind = h3.latlng_to_cell(38.073, 40.031, 8)
    c_res = h3.latlng_to_cell(37.885, 27.586, 8)
    ind_poly = Polygon([(lo, la) for la, lo in h3.cell_to_boundary(c_ind)])
    res_poly = Polygon([(lo, la) for la, lo in h3.cell_to_boundary(c_res)])

    grid = pd.DataFrame({"h3": [c_ind, c_res]})
    lu = compute_landuse_shares_for_hexes(
        grid=grid,
        industrial_polys=[ind_poly],
        other_nonres_polys=[],
        residential_polys=[res_poly],
        resolution=8,
    )
    by_h3 = lu.set_index("h3")
    assert by_h3.loc[c_ind, "industrial_share"] >= 0.99
    assert by_h3.loc[c_res, "residential_share"] >= 0.99

    df = pd.DataFrame({
        "h3": [c_ind, c_res],
        "population": [5387.0, 608.0],
        "area_km2": [0.79, 0.79],
        "log_population": [np.log1p(5387.0), np.log1p(608.0)],
        "industrial_share": [1.0, 0.0],
        "non_residential_share": [1.0, 0.0],
        "residential_share": [0.0, 1.0],
        "industrial_buildings_count": [13, 0],
        "residential_buildings_count": [0, 40],
        "place_name": ["Al", "Hıdırbeyli"],
        "place_dist_km": [1.4, 0.8],
    })
    cleaned = classify_and_adjust_non_residential(df).set_index("h3")
    assert bool(cleaned.loc[c_ind, "is_non_residential"]) is True
    assert cleaned.loc[c_ind, "population"] == 0.0
    assert cleaned.loc[c_ind, "worldpop_population"] == 5387.0
    assert bool(cleaned.loc[c_res, "is_non_residential"]) is False
    assert cleaned.loc[c_res, "population"] == 608.0

    # Industrial park place nodes should not overwrite residential village names
    p_grid = pd.DataFrame({"h3": ["x"], "lat": [38.30], "lon": [38.10]})
    p_nodes = pd.DataFrame({
        "lat": [38.301, 38.315],
        "lon": [38.101, 38.110],
        "name": ["1. Organize Sanayi Bölgesi", "Yeşilyurt"],
        "place": ["suburb", "village"],
    })
    assert match_nearest_places(p_grid, p_nodes)["place_name"].iloc[0] == "Yeşilyurt"


def test_commercial_hubs_banks_malls_categorized_and_counted_separately():
    """Banks, malls, marketplaces, and department stores get category='commercial' and commercial_hubs_count."""
    lat, lon = 39.9208, 32.8541
    raw = pd.DataFrame([
        {"id": "n1", "lat": lat, "lon": lon, "amenity": "bank", "name": "Ziraat Bankası"},
        {"id": "n2", "lat": lat, "lon": lon, "amenity": "mall", "name": "Ankamall AVM"},
        {"id": "n3", "lat": lat, "lon": lon, "amenity": "marketplace", "name": "Merkez Kapalı Pazar"},
        {"id": "n4", "lat": lat, "lon": lon, "amenity": "department_store", "name": "Büyük Mağaza"},
        {"id": "n5", "lat": lat, "lon": lon, "amenity": "school", "name": "Atatürk İlkokulu"},
    ])
    pts = build_facility_points_df(raw)
    assert len(pts) == 5
    by_am = pts.set_index("amenity")
    assert by_am.loc["bank", "category"] == "commercial"
    assert by_am.loc["bank", "amenity_label"] == "Bank"
    assert by_am.loc["mall", "category"] == "commercial"
    assert by_am.loc["mall", "amenity_label"] == "Shopping Centre"
    assert by_am.loc["marketplace", "category"] == "commercial"
    assert by_am.loc["department_store", "category"] == "commercial"
    assert by_am.loc["school", "category"] == "school"

    agg = aggregate_facilities_to_h3(raw[["lat", "lon", "amenity"]], resolution=9)
    assert len(agg) == 1
    assert int(agg["schools_count"].iloc[0]) == 1
    assert int(agg["public_institutions_count"].iloc[0]) == 1  # Banks/malls do NOT inflate public_institutions_count
    assert int(agg["commercial_hubs_count"].iloc[0]) == 4

