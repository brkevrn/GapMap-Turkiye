import h3
import pandas as pd

from gapmap.build import build_feature_table, neighbour_sum


def _grid():
    centre = h3.latlng_to_cell(39.78, 30.52, 7)
    cells = sorted(h3.grid_disk(centre, 1))
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells))
    return centre, pd.DataFrame({"h3": cells, "lat": lat, "lon": lon, "area_km2": 5.0})


def test_neighbour_sum():
    centre, g = _grid()
    g["population"] = 1.0
    s = neighbour_sum(g, "population", 1)
    assert s[g.h3 == centre].iloc[0] == 7.0     # itself + 6 neighbours


def test_feature_table_columns_and_joins():
    centre, g = _grid()
    pop = pd.DataFrame({"h3": [centre], "population": [1000.0]})
    cells = pd.DataFrame({"lat": [39.78], "lon": [30.52], "radio": ["LTE"], "operator": ["Turkcell"]})
    fixed = pd.DataFrame({
        "h3": [centre], "download_kbps": [50000.0], "upload_kbps": [10000.0],
        "latency_ms": [20.0], "tests": [12],
    })
    mobile = pd.DataFrame({
        "h3": [centre], "download_kbps": [30000.0], "upload_kbps": [8000.0],
        "latency_ms": [25.0], "tests": [9],
    })
    t = build_feature_table(g, pop, cells, fixed=fixed, mobile=mobile)
    assert len(t) == 7
    assert t.population.sum() == 1000.0 and t.population.isna().sum() == 0
    assert (t.population_k1 == 1000.0).all()          # every cell touches the centre
    row = t[t.h3 == centre].iloc[0]
    assert row.dist_any_km < 2.0 and row.fixed_tests == 12 and row.mobile_tests == 9
    assert (t[t.h3 != centre].fixed_tests == 0).all()
    assert {"dist_lte_km", "dist_turkcell_km", "sites_5km", "pop_density_km2", "mobile_download_kbps"} <= set(t.columns)
