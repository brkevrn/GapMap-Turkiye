from pathlib import Path
from unittest.mock import patch

import pytest

from gapmap.charts import svg_simulation_speed_compliance_chart
from gapmap.economics import estimate_deployment_economics, estimate_footprint_economics
from gapmap.mapcut import render_simulation_footprint_map_html
from gapmap.report import (
    PdfBackendUnavailableError,
    is_pdf_backend_available,
    render_html,
    render_pdf,
)


def _sample_context() -> dict:
    return {
        "project": "GapMap Türkiye",
        "executive_summary": (
            "This community in Eskişehir has 1,280 residents and is 14.3 km from the nearest 4G tower."
        ),
        "speed_chart_svg": "<svg></svg>",
        "shap_chart_svg": "<svg></svg>",
        "economics": estimate_deployment_economics(
            population=1280.0,
            nearest_lte_km=14.3,
            dist_road_km=3.2,
            terrain_cost_weight=1.65,
            schools_count=2,
            health_facilities_count=1,
        ),
        "whatif": {
            "before_mbps": 7.4,
            "after_mbps": 24.1,
            "uplift_mbps": 16.7,
            "uplift_pct": 225.7,
            "before_risk_pct": 78.0,
            "after_risk_pct": 18.0,
            "risk_drop_pp": 60.0,
        },
        "zone": {
            "h3": "872d01000ffffff",
            "province": "Eskişehir",
            "status": "underserved",
            "measured": False,
            "fixed_tests": 0,
            "fixed_download_kbps": None,
            "pred_download_kbps": 7400.0,
            "pred_p10_kbps": 4200.0,
            "pred_p90_kbps": 12500.0,
            "population": 1280.0,
            "population_k1": 3200.0,
            "underserved_prob": 0.78,
            "priority": 0.642,
            "dist_lte_km": 14.3,
            "dist_turkcell_km": 14.3,
            "dist_vodafone_km": 16.1,
            "dist_turk_telekom_km": 15.0,
            "sites_5km": 0,
            "schools_count": 2,
            "health_facilities_count": 1,
            "public_institutions_count": 3,
            "elevation_m": 1150.0,
            "slope_deg": 9.4,
            "terrain_cost_weight": 1.65,
            "terrain_cost_tier": "High (Rugged)",
            "dist_road_km": 3.2,
        },
        "reasons": [
            {
                "feature": "dist_lte_km",
                "label": "Nearest 4G/LTE Tower",
                "value": 14.3,
                "display_value": "14.3 km",
                "shap": -0.412,
                "direction": "negative",
            },
            {
                "feature": "population_k1",
                "label": "Nearby Population (1-ring)",
                "value": 3200.0,
                "display_value": "3,200 people",
                "shap": 0.125,
                "direction": "positive",
            },
        ],
    }


def test_render_html_includes_turkish_kpis_and_escapes_xss_without_default_capex():
    ctx = _sample_context()
    ctx["zone"]["province"] = '<script>alert("xss")</script>Eskişehir'
    html = render_html(ctx)
    assert "GapMap Türkiye" in html
    assert "Region Statistics Report" in html
    assert "14.3 km" in html
    assert "3,200 people" in html
    # Default non-simulated Region Statistics Report intentionally omits CAPEX cost estimates
    assert "Estimated Project Budget" not in html
    assert "Distributed Station Cost" not in html
    assert "TreeSHAP" not in html
    assert "Spatial CV" not in html
    assert "Nearest 4G/LTE Tower" in html
    assert "-0.412" not in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "Helps speed" not in html and "Slows speed" not in html
    assert "Main Reasons Internet Is Slow" not in html


def test_served_vs_underserved_zone_reports_use_distinct_formats():
    # Non-simulated Underserved report shows Region Statistics (zero default CAPEX!)
    u_ctx = _sample_context()
    u_ctx["reasons"][0]["assessment"] = "Remote from nearest town"
    u_html = render_html(u_ctx)
    assert "Region Statistics Report" in u_html
    assert "banner-underserved" in u_html
    assert "Estimated Project Budget" not in u_html
    assert "No Active Station Simulation" in u_html
    assert "Investment Viability &amp; Local Site Conditions" in u_html
    assert "Remote from nearest town" in u_html
    assert "Helps speed" not in u_html and "Slows speed" not in u_html

    # Served report uses adequacy layout with green header (no slow-internet heading, no greenfield tower budget)
    s_ctx = _sample_context()
    s_ctx["zone"]["status"] = "served"
    s_ctx["zone"]["measured"] = True
    s_ctx["zone"]["fixed_tests"] = 45
    s_ctx["zone"]["fixed_download_kbps"] = 48_500.0
    s_ctx["zone"]["pred_download_kbps"] = 46_000.0
    s_ctx["zone"]["dist_ulak_km"] = 4.2
    s_html = render_html(s_ctx)
    assert "banner-served" in s_html
    assert "Service Adequacy" in s_html
    assert "Adequate Broadband Coverage" in s_html
    assert "internet infrastructure improvement" in s_html
    assert "greenfield" not in s_html.lower()
    assert "Planning Assessment &amp; Local Site Profile" in s_html
    assert "4.2 km" in s_html
    assert "Estimated Project Budget" not in s_html
    assert "Main Reasons Internet Is Slow" not in s_html
    assert "Helps speed" not in s_html and "Slows speed" not in s_html

    # Potential Improvement Zone renders amber/orange high-ROI upgrade variant (meets 10 Mb/s, zero default CAPEX)
    imp_ctx = _sample_context()
    imp_ctx["zone"]["status"] = "improvement"
    imp_ctx["zone"]["pred_download_kbps"] = 13_600.0
    imp_ctx["zone"]["improvement_score"] = 0.64
    imp_html = render_html(imp_ctx)
    assert "banner-improvement" in imp_html
    assert "IMPROVEMENT ZONE" in imp_html
    assert "white-space: nowrap; text-align: center;" in imp_html
    assert "Potential Improvement Zone (Score 64/100)" in imp_html
    assert "Estimated Project Budget" not in imp_html
    assert "No Internet Expansion Needed" not in imp_html


def test_render_html_empty_reasons_fallback():
    ctx = _sample_context()
    ctx["reasons"] = []
    html = render_html(ctx)
    assert "Local condition details are unavailable" in html


def test_render_html_with_active_simulation_banner():
    # Underserved zone report with active simulation scenario renders Hexagon Simulation Effect & Cost Report
    ctx = _sample_context()
    ctx["simulation"] = {
        "mode": "upgrade_tower",
        "station_label": "Upgraded Turkcell Tower (LTE)",
        "station_profile_label": "4G LTE Capacity / 5G Carrier Upgrade",
        "dist_km": 2.4,
        "los_clear": True,
        "los_obstruction_m": 0.0,
        "rsrp_dbm": -82.0,
        "signal_tier": "strong",
        "before_mbps": 7.4,
        "after_mbps": 21.8,
        "uplift_mbps": 14.4,
        "impact_class": "newly_served",
        "after_status": "served",
        "affected_hexes": 14,
        "total_population_impacted": 2600.0,
        "allocated_capex_usd": 12_400,
        "allocated_capex_display": "$12,400",
        "allocated_annual_opex_usd": 1_100,
        "allocated_cost_share_pct": 18.5,
    }
    html = render_html(ctx)
    assert "Hexagon Simulation Effect &amp; Cost Report" in html
    assert "Hexagon RF Signal &amp; Simulation Effect" in html
    assert "Upgraded Turkcell Tower (LTE)" in html
    assert "2.40 km" in html
    assert "Clear LoS" in html
    assert "21.8 Mb/s" in html
    assert "Lifted ≥10 Mb/s" in html
    assert "$12,400" in html
    assert "18.5%" in html
    assert "Current Speed vs. Simulated Speed After Expansion (Mb/s)" in html

    # Served neighbor boosted by active simulation also displays simulated banner & distributed cost share
    s_ctx = _sample_context()
    s_ctx["zone"]["status"] = "served"
    s_ctx["zone"]["measured"] = True
    s_ctx["zone"]["fixed_download_kbps"] = 28_000.0
    s_ctx["simulation"] = {
        "mode": "new_site",
        "station_label": "New 4.5G/5G Station near Test Village",
        "dist_km": 1.8,
        "los_clear": True,
        "los_obstruction_m": 0.0,
        "rsrp_dbm": -88.0,
        "signal_tier": "good",
        "before_mbps": 28.0,
        "after_mbps": 34.2,
        "uplift_mbps": 6.2,
        "impact_class": "served_boosted",
        "after_status": "served",
        "affected_hexes": 14,
        "total_population_impacted": 2600.0,
        "allocated_capex_usd": 8_200,
        "allocated_capex_display": "$8,200",
        "allocated_annual_opex_usd": 720,
        "allocated_cost_share_pct": 6.8,
    }
    s_html = render_html(s_ctx)
    assert "Hexagon Simulation Effect &amp; Cost Report" in s_html
    assert "Hexagon RF Signal &amp; Simulation Effect" in s_html
    assert "34.2 Mb/s" in s_html
    assert "$8,200" in s_html
    assert "Current Speed vs. Simulated Speed After Expansion (Mb/s)" in s_html
    assert "Distributed Station Cost Allocation for This Hexagon" in s_html

    # Site report: default non-simulated omits CAPEX; simulated shows Hexagon Simulation Effect & Cost Report
    base_site_ctx = {
        "project": "GapMap Türkiye",
        "executive_summary": "Priority village deployment.",
        "speed_chart_svg": "<svg></svg>",
        "shap_chart_svg": "<svg></svg>",
        "population_bar_svg": "<svg></svg>",
        "economics": None,
        "whatif": ctx["whatif"],
        "simulation": None,
        "reasons": ctx["reasons"],
        "site": {
            "h3": "882d01000ffffff",
            "lat": 39.75,
            "lon": 30.52,
            "rank": 1,
            "budget": 50,
            "province": "Eskişehir",
            "place_label": "Test Village",
            "suggested_action": "New 4.5G/5G Site",
            "nearest_lte_km": 14.3,
            "sites_5km": 0,
            "catchment_population": 1280.0,
            "catchment_underserved_pop": 1280.0,
            "mean_pred_download_kbps": 7400.0,
            "schools_count": 2,
            "health_facilities_count": 1,
            "public_institutions_count": 3,
            "elevation_m": 1150.0,
            "slope_deg": 9.4,
            "terrain_cost_weight": 1.65,
            "terrain_cost_tier": "High (Rugged)",
            "dist_turkcell_km": 14.3,
            "dist_vodafone_km": 16.1,
            "dist_turk_telekom_km": 15.0,
            "dist_ulak_km": 18.2,
            "dist_road_km": 3.2,
            "use_cost_weights": False,
            "measured_download_kbps": None,
            "fixed_tests": 0,
            "nearby_facilities": [],
        },
    }
    base_site_html = render_html(base_site_ctx, template="site_report.html")
    assert "Priority Region Statistics Report" in base_site_html
    assert "Estimated Project Budget" not in base_site_html

    sim_site_ctx = {
        **base_site_ctx,
        "economics": ctx["economics"],
        "simulation": {
            **ctx["simulation"],
            "newly_served_hexes": 5,
            "residents_newly_above_10mbps": 2450.0,
        },
    }
    site_html = render_html(sim_site_ctx, template="site_report.html")
    assert "Hexagon Simulation Effect &amp; Cost Report" in site_html
    assert "Hexagon RF Signal &amp; Simulation Effect" in site_html
    assert "$12,400" in site_html
    assert "<b>5</b> underserved block(s)" in site_html
    assert "2,450 res." in site_html


def test_render_pdf_raises_clean_error_when_backend_missing():
    ctx = _sample_context()
    with patch.dict("sys.modules", {"weasyprint": None}):
        with pytest.raises(PdfBackendUnavailableError, match="WeasyPrint PDF backend is unavailable"):
            render_pdf(ctx)


@pytest.mark.skipif(not is_pdf_backend_available(), reason="WeasyPrint/Pango native DLLs unavailable")
def test_render_pdf_live_bytes_and_file_output(tmp_path: Path):
    out = tmp_path / "zone.pdf"
    pdf = render_pdf(_sample_context(), out_path=out)
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1500
    assert out.exists() and out.read_bytes() == pdf


def test_render_simulation_impact_report_html_single_and_portfolio():
    econ = estimate_footprint_economics(
        newly_served_pop=1850.0,
        improved_underserved_pop=200.0,
        served_boosted_pop=1200.0,
        total_buildings=840,
        newly_served_buildings=520,
        schools_count=2,
        health_facilities_count=1,
        civic_institutions_count=1,
        nearest_lte_km=6.2,
        dist_road_km=2.0,
        terrain_cost_weight=1.25,
        force_upgrade=False,
    )
    hex_rows = [
        {
            "h3": "892d0100003ffff",
            "lat": 39.75,
            "lon": 30.52,
            "place_name": "Test Village",
            "province": "Eskişehir",
            "population": 450.0,
            "building_count": 140,
            "public_institutions_count": 2,
            "is_target": True,
            "dist_km": 0.0,
            "los_obstruction_m": 0.0,
            "los_clear": True,
            "before_mbps": 2.4,
            "after_mbps": 26.8,
            "uplift_mbps": 24.4,
            "impact_class": "newly_served",
        }
    ]
    map_svg = render_simulation_footprint_map_html(
        hexes=hex_rows,
        stations=[{"lat": 39.75, "lon": 30.52, "target_lat": 39.75, "target_lon": 30.52, "los_clear": True}],
        offline=True,
    )
    chart_svg = svg_simulation_speed_compliance_chart(5.2, 24.1, 2.4, 26.8, 35.0, 96.0)
    ctx = {
        "project": "GapMap Türkiye",
        "is_portfolio": False,
        "mode": "new_site",
        "target_label": "Test Village, Eskişehir",
        "station": {"label": "New 4.5G/5G Station near Test Village", "lat": 39.75, "lon": 30.52, "elevation_m": 920.0},
        "stations": [],
        "summary": {
            "resolution": 9,
            "affected_hexes": 18,
            "total_footprint_hexes": 20,
            "underserved_before": 14,
            "newly_served_hexes": 13,
            "improved_underserved_hexes": 1,
            "served_boosted_hexes": 4,
            "ridge_blocked_hexes": 0,
            "total_population_impacted": 3250.0,
            "residents_newly_above_10mbps": 1850.0,
            "total_buildings_impacted": 840,
            "buildings_newly_above_10mbps": 520,
            "public_sites_impacted": 4,
            "schools_impacted": 2,
            "health_facilities_impacted": 1,
            "civic_institutions_impacted": 1,
            "mean_before_mbps": 5.2,
            "mean_after_mbps": 24.1,
            "itu_compliance_before_pct": 35.0,
            "itu_compliance_after_pct": 96.0,
        },
        "economics": econ,
        "executive_summary": "Deploying a new station lifts 13 micro-blocks above 10 Mb/s.",
        "map_cutout_html": map_svg,
        "speed_compliance_svg": chart_svg,
        "benefiting_facilities": [
            {"amenity_label": "School", "name": "Test İlkokulu", "address": "Test Village, Eskişehir"}
        ],
        "affected_rows": hex_rows,
    }
    html = render_html(ctx, template="simulation_report.html")
    assert "General Simulation Report" in html
    assert "840" in html
    assert "Test İlkokulu" in html
    assert "Newly Served Households" in html
    assert "Blended Cost / Impacted HH" in html
    assert "<svg" in html
    # Solo report displays its footprint map, ALL affected micro-blocks with full H3 hex codes, and zero page-1 gap
    assert "Simulated Coverage Footprint Map" in html
    assert 'class="page-break"' not in html
    assert "Affected Micro-Blocks Breakdown &amp; Distributed Cost Allocation (1 Impacted" in html
    assert "892d0100003ffff" in html

    # Portfolio mode removes combined affected-blocks table and renders each expansion's full blocks + H3 codes
    hex_row_2 = {
        **hex_rows[0],
        "h3": "892c36b7063ffff",
        "lat": 37.16,
        "lon": 38.79,
        "place_name": "Second Village",
        "province": "Şanlıurfa",
        "station_index": 2,
    }
    ctx["is_portfolio"] = True
    ctx["affected_rows"] = []
    ctx["economics"] = {
        **econ,
        "gross_capex_usd": 166_700,
        "gross_capex_display": "$166,700",
        "capex_synergy_usd": 14_200,
        "capex_synergy_display": "$14,200",
        "opex_synergy_usd": 1_350,
        "opex_synergy_display": "$1,350",
        "overlap_hexes": 5,
    }
    ctx["stations"] = [
        {
            "index": 1,
            "label": "New 4.5G/5G Station",
            "target_label": "Test Village, Eskişehir",
            "mode": "new_site",
            "affected_hexes": 18,
            "newly_served_hexes": 13,
            "residents_newly_above_10mbps": 1850.0,
            "total_buildings_impacted": 840,
            "mean_before_mbps": 5.2,
            "mean_after_mbps": 24.1,
            "capex_display": "$118,500",
        },
        {
            "index": 2,
            "label": "Upgraded Turkcell Tower (LTE)",
            "target_label": "Second Village, Şanlıurfa",
            "mode": "upgrade_tower",
            "affected_hexes": 12,
            "newly_served_hexes": 9,
            "residents_newly_above_10mbps": 1120.0,
            "total_buildings_impacted": 410,
            "mean_before_mbps": 4.1,
            "mean_after_mbps": 21.6,
            "capex_display": "$48,200",
        },
    ]
    ctx["expansion_details"] = [
        {
            "index": 1,
            "mode": "new_site",
            "target_label": "Test Village, Eskişehir",
            "station": ctx["station"],
            "summary": ctx["summary"],
            "economics": econ,
            "map_cutout_html": map_svg,
            "benefiting_facilities": ctx["benefiting_facilities"],
            "affected_rows": hex_rows,
        },
        {
            "index": 2,
            "mode": "upgrade_tower",
            "target_label": "Second Village, Şanlıurfa",
            "station": {"label": "Upgraded Turkcell Tower (LTE)", "lat": 37.16, "lon": 38.79, "elevation_m": 510.0},
            "summary": ctx["summary"],
            "economics": econ,
            "map_cutout_html": map_svg,
            "benefiting_facilities": [],
            "affected_rows": [hex_row_2],
        },
    ]
    p_html = render_html(ctx, template="simulation_report.html")
    assert "Portfolio Simulation Report" in p_html
    assert "Combined Portfolio Coverage Overview" not in p_html
    assert "All Simulated Expansions Comparison" in p_html
    assert "Combined Portfolio Top Affected Micro-Blocks" not in p_html
    assert "Individual Expansion Results (2 Separate Deployments)" in p_html
    assert "Expansion #1 of 2" in p_html
    assert "Expansion #2 of 2" in p_html
    assert "Sum of Individual Stations CAPEX (Gross)" in p_html
    assert "Overlap Shared Backhaul &amp; Mobilization Synergy (5 overlapping blocks)" in p_html
    assert "Net Adjusted Portfolio CAPEX" in p_html
    assert "892d0100003ffff" in p_html
    assert "892c36b7063ffff" in p_html
    assert "Second Village" in p_html
