import h3
import numpy as np
import pandas as pd

from gapmap.charts import (
    svg_population_impact_bar,
    svg_shap_drivers_chart,
    svg_speed_uplift_chart,
)
from gapmap.mapcut import render_hex_map_cutout_html
from gapmap.model import fit, fit_classifier
from gapmap.whatif import simulate_new_site_uplift


def test_simulate_new_site_uplift_produces_positive_speed_gain():
    rng = np.random.default_rng(10)
    X = pd.DataFrame({
        "dist_lte_km": rng.uniform(0.2, 25.0, 200),
        "dist_any_km": rng.uniform(0.2, 25.0, 200),
        "sites_5km": rng.integers(0, 12, 200),
        "population": rng.uniform(50, 3000, 200),
    })
    y = pd.Series(10.8 - 0.14 * X["dist_lte_km"] + 0.04 * X["sites_5km"] + rng.normal(0, 0.08, 200))
    yb = (np.expm1(y) < 10_000).astype(int)
    params = {"n_estimators": 40, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 10, "random_state": 10}
    reg = fit(X, y, params)
    clf = fit_classifier(X, yb, params)

    far_row = pd.DataFrame([{"dist_lte_km": 22.0, "dist_any_km": 20.0, "sites_5km": 0, "population": 800.0}])
    res = simulate_new_site_uplift(far_row, reg.booster_, clf.booster_)
    assert res["before_mbps"] is not None and res["after_mbps"] is not None
    assert res["after_mbps"] > res["before_mbps"]
    assert res["uplift_mbps"] > 0
    assert res["before_risk_pct"] >= res["after_risk_pct"]

    empty_res = simulate_new_site_uplift(X.iloc[0:0], reg.booster_, clf.booster_)
    assert empty_res["before_mbps"] is None


def test_svg_charts_render_valid_escaped_svg():
    s1 = svg_speed_uplift_chart(pred_mbps=7.4, p10_mbps=4.1, p90_mbps=12.8, obs_mbps=6.2, after_mbps=28.5)
    assert s1.startswith("<svg") and s1.endswith("</svg>")
    assert "10 Mb/s Goal" in s1 and "28.5" in s1

    reasons = [
        {"label": "Distance to <LTE> & tower", "value": 14.2, "shap": -0.45, "direction": "negative"},
        {"label": "Population in hex", "value": 1200.0, "shap": 0.18, "direction": "positive"},
    ]
    s2 = svg_shap_drivers_chart(reasons)
    assert s2.startswith("<svg") and s2.endswith("</svg>")
    assert "&lt;LTE&gt;" in s2 and "<LTE>" not in s2

    s2_empty = svg_shap_drivers_chart([])
    assert "unavailable" in s2_empty

    s3 = svg_population_impact_bar(served_pop=1200, underserved_pop=2800)
    assert s3.startswith("<svg") and "2,800" in s3 and "70%" in s3


def test_map_cutout_offline_svg_fallback():
    c6 = h3.latlng_to_cell(37.159, 38.791, 6)
    html_s = render_hex_map_cutout_html(c6, k_ring=1, width=600, height=150, place_label="Harran (Town)", offline=True)
    assert html_s.startswith("<svg") and "Harran (Town)" in html_s and "<polygon" in html_s
