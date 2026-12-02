"""Contract integration tests against the real pure H3 Res-9 Turkey artifacts (zero Res-7 / Res-8)."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend.main import create_app
from gapmap.artifacts import load_manifest, load_model_artifact
from gapmap.config import load_config
from gapmap.features import UNIFIED_LOCAL_CONDITIONS
from gapmap.report import is_pdf_backend_available

CFG = load_config()
ANALYSIS_RES = int(CFG["grid"]["analysis_resolution"])
SITING_RES = int(CFG["grid"]["siting_resolution"])
PRED_PATH = CFG["paths"]["processed"] / "predictions.parquet"
MANIFEST_PATH = CFG["paths"]["models"] / "manifest.json"
SHAP_PATH = CFG["paths"]["processed"] / "shap_reasons.parquet"
SITING_PATH = CFG["paths"]["processed"] / f"siting_r{SITING_RES}.parquet"
FACILITIES_PATH = CFG["paths"]["interim"] / "osm_facilities_points.parquet"

pytestmark = pytest.mark.skipif(
    not (PRED_PATH.exists() and MANIFEST_PATH.exists()),
    reason="Real trained pure Res-9 artifacts not present in data/processed/ and models/",
)


def test_zero_res6_res7_res8_parquets_remain():
    """Strict pure Res-9 architecture guard: zero Res-6, Res-7, Res-8, or micro sidecar files remain."""
    inter = CFG["paths"]["interim"]
    proc = CFG["paths"]["processed"]
    for pat in ("*_r6.parquet", "*_r7.parquet", "*_r8.parquet"):
        assert list(inter.glob(pat)) == [], f"Obsolete interim files remain: {list(inter.glob(pat))}"
        assert list(proc.glob(pat)) == [], f"Obsolete processed files remain: {list(proc.glob(pat))}"
    assert not (proc / "micro_r9.parquet").exists()


def test_real_manifest_and_boosters_contract():
    mf = load_manifest(MANIFEST_PATH)
    assert mf.schema_version == "2.0"
    assert ANALYSIS_RES == 9 and SITING_RES == 9
    assert mf.h3_analysis_res == 9 and mf.h3_siting_res == 9
    assert len(mf.features) >= 48
    # Strict self-hexagon contract: zero neighbor rings; public institutions, commercial hubs, RWI & GHSL 3D height
    assert "population_k1" not in mf.features
    assert "population_k2" not in mf.features
    assert "schools_count" in mf.features
    assert "public_institutions_count" in mf.features
    assert "commercial_hubs_count" in mf.features
    assert "mean_building_area_m2" in mf.features
    assert "pop_per_building" in mf.features
    assert "dist_power_line_km" in mf.features
    assert "dist_ixp_km" in mf.features
    assert "viirs_ntl_mean_2km" in mf.features
    assert "mobile_upload_ratio" in mf.features
    assert "rwi_score" in mf.features
    assert "ghsl_height_mean_m" in mf.features
    assert "built_volume_m3" in mf.features
    assert "satclip_pc01" in mf.features
    assert "satclip_pc12" in mf.features
    assert len(mf.features) >= 60
    assert "fixed_download_kbps_8q" not in mf.features
    assert mf.ensemble_summary.get("enabled") is True
    assert mf.ensemble_summary.get("satclip_pca", {}).get("n_components") == 12
    assert mf.ensemble_summary.get("stage3_spatial_layer", {}).get("gnn_enabled") is True
    for name, fname in mf.model_files.items():
        art = load_model_artifact(CFG["paths"]["models"] / fname)
        if hasattr(art, "num_trees"):
            assert art.num_trees() > 0, f"{name} booster has zero trees"
        elif hasattr(art, "models"):
            assert len(art.models) >= 2, f"{name} stacked ensemble missing base learners"


def test_real_parquet_schemas_and_h3_integrity():
    preds = pd.read_parquet(PRED_PATH)
    assert len(preds) > 1_500_000
    assert preds["h3"].is_unique
    assert h3.get_resolution(preds["h3"].iloc[0]) == 9
    assert np.isfinite(preds["pred_download_kbps"]).all()
    assert (preds["pred_p10_kbps"] <= preds["pred_download_kbps"] + 1e-6).all()
    assert (preds["pred_download_kbps"] <= preds["pred_p90_kbps"] + 1e-6).all()
    assert set(preds["status"].unique()) <= {"underserved", "improvement", "served", "uninhabited"}
    assert preds["priority"].between(0.0, 1.0).all()
    assert "fast_broadband_gap_prob" in preds.columns
    assert "improvement_score" in preds.columns

    # Regression guard: calibrated classifier must NOT flood Turkey's unmeasured blocks as underserved
    unm_inh = preds[(~preds["measured"]) & (preds["population"] >= 1)]
    unm_under_share = float((unm_inh["status"] == "underserved").mean())
    assert 0.01 < unm_under_share < 0.20, f"Unrealistic unmeasured underserved share: {unm_under_share:.3f}"

    # Strict ITU 10 Mb/s & Potential Improvement [10, 25) Mb/s consistency guards
    eff_kbps = np.where(
        preds["measured"] & preds["fixed_download_kbps"].notna(),
        preds["fixed_download_kbps"],
        preds["pred_download_kbps"],
    )
    under_mask = preds["status"] == "underserved"
    imp_mask = preds["status"] == "improvement"
    served_mask = preds["status"] == "served"
    assert bool((eff_kbps[under_mask] < 10_000.0).all()), "Found underserved block with effective speed >= 10 Mb/s!"
    assert bool((eff_kbps[served_mask] >= 10_000.0).all()), "Found served block with effective speed < 10 Mb/s!"
    assert 2_000 <= int(imp_mask.sum()) <= 12_000, f"Unexpected improvement zone count: {int(imp_mask.sum())}"
    assert bool(((eff_kbps[imp_mask] >= 10_000.0) & (eff_kbps[imp_mask] < 25_000.0)).all())
    assert bool((preds.loc[imp_mask, "improvement_score"] >= 0.40).all())
    assert bool((preds.loc[imp_mask, "population"] >= 25.0).all()), "Empty rural land leaked into improvement zones!"

    # Served and improvement blocks must carry zero ITU underserved siting priority
    assert float(preds.loc[served_mask, "priority"].max()) == 0.0
    assert float(preds.loc[imp_mask, "priority"].max()) == 0.0

    if SHAP_PATH.exists():
        shap_df = pd.read_parquet(SHAP_PATH)
        assert len(shap_df) >= int((preds["population"] >= 1).sum()) * 5
        assert set(shap_df["direction"].unique()) <= {"negative", "positive"}

    if SITING_PATH.exists():
        sg = pd.read_parquet(SITING_PATH)
        assert len(sg) > 10_000
        assert h3.get_resolution(sg["h3"].iloc[0]) == 9
        sg_eff = np.where(
            sg["measured"] & sg["fixed_download_kbps"].notna(),
            sg["fixed_download_kbps"],
            sg["pred_download_kbps"],
        )
        assert bool((sg_eff < 10_000.0).all()), "Found >= 10 Mb/s block inside siting candidates!"

    if FACILITIES_PATH.exists():
        fp = pd.read_parquet(FACILITIES_PATH)
        assert len(fp) > 60_000
        assert "h3_r9" in fp.columns and "h3_r8" not in fp.columns and "h3_r7" not in fp.columns
        assert set(fp["category"].unique()) <= {"school", "health", "civic", "commercial"}
        assert (fp["category"] == "commercial").sum() > 5_000
        ams = set(fp["amenity"].unique())
        assert {
            "university", "library", "hospital", "government", "courthouse",
            "bank", "mall", "marketplace", "department_store",
        }.issubset(ams)


def test_real_fastapi_pure_res9_tiles_viewport_facilities_siting_and_pdf(monkeypatch):
    monkeypatch.setenv("GAPMAP_OFFLINE_PDF", "1")
    client = TestClient(create_app(cfg=CFG))
    health = client.get("/api/health").json()
    assert health["predictions_available"] is True
    assert health["manifest_available"] is True
    assert health["facilities_available"] is True
    assert health["analysis_resolution"] == 9
    assert health["siting_resolution"] == 9
    assert health["n_hexes"] > 1_500_000

    # 1) Pure Res-9 server-side PNG tiles, exact national counts & nearest-block snap
    tile_r = client.get("/api/tiles/5/19/12.png?status=all&theme=dark")
    assert tile_r.status_code == 200
    assert tile_r.headers["content-type"] == "image/png"
    assert tile_r.content.startswith(b"\x89PNG\r\n\x1a\n")
    tile_imp = client.get("/api/tiles/5/19/12.png?status=improvement&theme=dark")
    assert tile_imp.status_code == 200 and tile_imp.content.startswith(b"\x89PNG\r\n\x1a\n")
    tile_multi = client.get("/api/tiles/5/19/12.png?status=underserved,improvement&theme=dark")
    assert tile_multi.status_code == 200 and tile_multi.content.startswith(b"\x89PNG\r\n\x1a\n")

    cnts = client.get("/api/counts").json()
    assert cnts["total"] > 900_000 and cnts["underserved"] > 10_000
    assert cnts["improvement"] >= 2_000 and cnts["served"] > 500_000
    assert cnts["underserved"] + cnts["improvement"] + cnts["served"] == cnts["total"]
    ank_cnts = client.get("/api/counts?province=Ankara").json()
    assert 0 < ank_cnts["total"] < cnts["total"]

    # High-ROI Potential Improvement siting tier works cleanly alongside ITU Underserved tier
    imp_sr = client.get("/api/sites?budget=100&k_ring=0&tier=improvement")
    assert imp_sr.status_code == 200
    imp_sites = imp_sr.json()["sites"]
    assert imp_sr.json()["tier"] == "improvement"
    assert len(imp_sites) == 100
    assert all((s["improvement_score"] or 0.0) >= 0.40 for s in imp_sites)
    imp_sd = client.get(f"/api/sites/{imp_sites[0]['h3']}?budget=100&k_ring=0&tier=improvement")
    assert imp_sd.status_code == 200 and imp_sd.json()["tier"] == "improvement"

    near = client.get("/api/hex/nearest?lat=39.9208&lon=32.8541").json()
    assert near["found"] is True and h3.get_resolution(near["h3"]) == 9

    # 2) Pure Res-9 viewport bbox slicing (central Ankara bbox)
    r9_bbox = client.get("/api/hexes?bbox=32.80,39.89,32.90,39.95&include_uninhabited=false").json()
    assert len(r9_bbox) > 100
    assert h3.get_resolution(r9_bbox[0]["h3"]) == 9

    # 3) On-demand public institution logo markers inside central Ankara Res-9 block + k=2 ring
    ankara_h9 = h3.latlng_to_cell(39.9208, 32.8541, 9)
    facs = client.get(f"/api/facilities?h3={ankara_h9}&k_ring=2").json()
    assert len(facs) >= 1
    assert facs[0]["category"] in {"school", "health", "civic"}
    assert facs[0]["name"] and facs[0]["address"]
    assert h3.get_resolution(facs[0]["h3_r9"]) == 9
    # Clean pin contract: strictly Type, Name & City/Town (zero phone numbers or website clutter)
    assert all(f["phone"] == "" and f["website"] == "" for f in facs)

    # 4) Real unmeasured populated Res-9 block + clean formatted physical units
    preds = pd.read_parquet(PRED_PATH)
    unm_h3 = str(preds.loc[(~preds["measured"]) & (preds["population"] >= 100), "h3"].iloc[0])
    zr = client.get(f"/api/zones/{unm_h3}")
    assert zr.status_code == 200
    z = zr.json()
    assert z["resolution"] == 9
    assert z["fixed_download_kbps"] is None
    assert z["pred_download_kbps"] > 0
    assert z["building_count"] is not None
    assert z["place_label"] is not None
    assert len(z["reasons"]) == 5
    assert [r["feature"] for r in z["reasons"]] == list(UNIFIED_LOCAL_CONDITIONS)
    assert all(r["display_value"] for r in z["reasons"])
    assert all("(km)" not in r["label"] for r in z["reasons"])

    # 5) Strict self-hexagon (k=0) Res-9 siting optimization up to 1000 sites + detail & executive PDF
    sr = client.get("/api/sites?budget=1000&k_ring=0")
    assert sr.status_code == 200
    sites = sr.json()["sites"]
    assert len(sites) == 1000
    assert h3.get_resolution(sites[0]["h3"]) == 9
    assert sites[0]["gain"] >= sites[-1]["gain"]
    assert sites[0]["covered_cells"] == 1
    assert sites[0]["place_label"] is not None
    assert sites[0]["est_capex_usd"] > 0
    assert sites[0]["est_capex_display"].startswith("$")
    # Balanced sweet-spot contract at Res-9: genuine <10 Mb/s school blocks well represented alongside dense villages
    top50_with_schools = sum(1 for s in sites[:50] if s["schools_count"] >= 1)
    assert 2 <= top50_with_schools <= 30, (
        f"Expected balanced 2-30/50 genuine <10 Mb/s school sites in Top 50, got {top50_with_schools}"
    )

    # Non-residential industrial & tower-saturated downtown copper exclusion guards (native Res-9)
    site_ids = {s["h3"] for s in sites}
    osb_h9 = h3.latlng_to_cell(38.073, 40.031, 9)
    keskin_h9 = h3.latlng_to_cell(39.673, 33.613, 9)
    assert osb_h9 not in site_ids, "Diyarbakir OSB industrial Res-9 block must be excluded"
    assert keskin_h9 not in {s["h3"] for s in sites[:50]}, (
        "Tower-saturated Keskin downtown must not appear in Top 50 expansion sites"
    )
    assert all("organize sanayi" not in (s.get("place_name") or "").lower() for s in sites[:50])

    # Single-village separation guarantee at Res-9: zero sites within min_separation_k=5 (~1.9 km) in Top 50
    top50_ids = [s["h3"] for s in sites[:50]]
    for i, a in enumerate(top50_ids):
        for b in top50_ids[i + 1:]:
            assert h3.grid_distance(a, b) > 5, f"Duplicate village Res-9 blocks within k<=5: {a} and {b}"

    # Operator cell towers endpoint: strictly inside Turkey (zero North Cyprus lat < 35.8) & station_type enriched
    tr_all = client.get("/api/towers")
    assert tr_all.status_code == 200
    all_t = tr_all.json()
    assert len(all_t) > 55_000
    assert all(row["lat"] >= 35.8 for row in all_t), "Northern Cyprus towers leaked into /api/towers!"
    assert all_t[0].get("station_type") and all_t[0].get("band_hint")
    east_t = [row for row in all_t if row["lon"] >= 38.0]
    assert len(east_t) > 4_000

    # Legacy 3G/2G towers toggle + Telecom Backbone Infra + Offline VIIRS Nightlights + Hybrid Geocoder
    leg_t = client.get("/api/towers?include_legacy=true&limit=250000").json()
    assert len(leg_t) > len(all_t)
    assert any(row.get("is_legacy") for row in leg_t)

    infra_r = client.get("/api/telecom-infra")
    assert infra_r.status_code == 200
    infra_pts = infra_r.json()
    assert len(infra_pts) >= 400
    assert {"ixp", "submarine", "data_center", "exchange"}.issubset({p["category"] for p in infra_pts})

    nl_tile = client.get("/api/tiles/nightlights/6/37/24.png")
    assert nl_tile.status_code == 200
    assert nl_tile.headers["content-type"] == "image/png"
    assert nl_tile.content.startswith(b"\x89PNG\r\n\x1a\n")

    geo_r = client.get("/api/geocode?q=Kizilay%20Ankara&limit=5")
    assert geo_r.status_code == 200
    geo_hits = geo_r.json()
    assert len(geo_hits) >= 1 and h3.get_resolution(geo_hits[0]["h3"]) == 9

    top_h3 = sites[0]["h3"]
    sd = client.get(f"/api/sites/{top_h3}?budget=1000&k_ring=0")
    assert sd.status_code == 200
    sd_body = sd.json()
    assert len(sd_body["nearest_operator_towers"]) == 4
    by_op = {t["operator"]: t for t in sd_body["nearest_operator_towers"]}
    assert set(by_op) == {"Turkcell", "Vodafone", "Türk Telekom", "Shared / ULAK"}
    assert sd_body["dist_turkcell_km"] == pytest.approx(by_op["Turkcell"]["dist_km"], abs=0.01)
    assert sd_body["dist_vodafone_km"] == pytest.approx(by_op["Vodafone"]["dist_km"], abs=0.01)
    assert sd_body["dist_turk_telekom_km"] == pytest.approx(by_op["Türk Telekom"]["dist_km"], abs=0.01)
    assert sd_body["dist_ulak_km"] == pytest.approx(by_op["Shared / ULAK"]["dist_km"], abs=0.01)
    assert sd_body["rank"] == 1
    assert sd_body["resolution"] == 9
    assert sd_body["whatif"] is not None and sd_body["whatif"]["after_mbps"] >= 15.0
    assert sd_body["economics"]["currency"] == "USD"
    assert sd_body["economics"]["total_capex_display"].startswith("$")
    assert [r["feature"] for r in sd_body["reasons"]] == list(UNIFIED_LOCAL_CONDITIONS)

    # Model metrics, client config & provinces endpoints
    cfg_resp = client.get("/api/config").json()
    assert cfg_resp["analysis_resolution"] == 9
    assert cfg_resp["siting_resolution"] == 9
    assert cfg_resp["default_sim_radius_k"] == 10
    mr = client.get("/api/model/metrics")
    assert mr.status_code == 200 and len(mr.json()["cv_report"]) >= 5
    provs = client.get("/api/provinces").json()
    assert len(provs) == 81

    # Pure Res-9 Deployment & Existing-Tower Upgrade Simulator contract (RF Waves, 30m DEM LoS & Cost Share)
    sim_new_r = client.get(f"/api/simulate?target_h3={top_h3}&mode=new_site&radius_k=10")
    assert sim_new_r.status_code == 200
    sim_new = sim_new_r.json()
    assert sim_new["target_h3"] == top_h3
    assert sim_new["summary"]["resolution"] == 9
    assert len(sim_new["candidate_towers"]) >= 1
    assert sim_new["signal_waves"] is not None and len(sim_new["signal_waves"]["contours"]) == 4
    assert len(sim_new["los_profile"]) >= 5
    assert len(sim_new["station_profiles"]) >= 5
    assert sim_new["summary"]["newly_served_hexes"] >= 1
    assert sim_new["summary"]["total_buildings_impacted"] >= 1
    assert sim_new["summary"]["target_after_mbps"] >= 15.0
    assert sim_new["economics"]["total_capex_usd"] > 0
    assert sim_new["economics"]["newly_served_households"] >= 1
    assert sim_new["economics"]["payback_display"]
    assert len(sim_new["hexes"]) >= 1
    # Exact $1 reconciliation between per-hexagon distributed CAPEX and total station CAPEX
    assert sum(h["allocated_capex_usd"] for h in sim_new["hexes"]) == sim_new["economics"]["total_capex_usd"]

    # Separate Isolated AI Station-Placement & Upgrade Recommendation Endpoint
    rec_r = client.get(f"/api/simulate/recommend?target_h3={top_h3}&radius_k=10")
    assert rec_r.status_code == 200
    rec = rec_r.json()
    assert rec["model_backed"] is True
    assert rec["recommended_mode"] in {"new_site", "upgrade_tower"}
    assert len(rec["recommended_new_sites"]) >= 1

    sim_upg_r = client.get(f"/api/simulate?target_h3={top_h3}&mode=upgrade_tower&radius_k=10")
    assert sim_upg_r.status_code == 200
    sim_upg = sim_upg_r.json()
    assert sim_upg["mode"] == "upgrade_tower"
    assert sim_upg["summary"]["resolution"] == 9
    assert sim_upg["station"]["operator"] is not None
    assert sim_upg["economics"]["total_capex_usd"] < sim_new["economics"]["total_capex_usd"]

    # Live PDF reports: verify all 4 distinct report filenames and clean PDF bytes
    if is_pdf_backend_available():
        pr = client.get(f"/api/zones/{unm_h3}/report.pdf")
        assert pr.status_code == 200 and pr.content.startswith(b"%PDF-") and len(pr.content) > 2000
        assert f'filename="gapmap_region_stats_{unm_h3}.pdf"' in pr.headers["content-disposition"]
        served_h3 = str(preds.loc[(preds["status"] == "served") & (preds["measured"]), "h3"].iloc[0])
        sr_pdf = client.get(f"/api/zones/{served_h3}/report.pdf")
        assert sr_pdf.status_code == 200 and sr_pdf.content.startswith(b"%PDF-") and len(sr_pdf.content) > 2000
        spr = client.get(f"/api/sites/{top_h3}/report.pdf?budget=1000&k_ring=0")
        assert spr.status_code == 200 and spr.content.startswith(b"%PDF-") and len(spr.content) > 2000
        assert f'filename="gapmap_priority_region_stats_{top_h3}.pdf"' in spr.headers["content-disposition"]

        st_new = sim_new["station"]
        sim_site_pdf = client.get(
            f"/api/sites/{top_h3}/report.pdf?budget=1000&k_ring=0"
            f"&sim_mode=new_site&sim_lat={st_new['lat']}&sim_lon={st_new['lon']}&sim_target_h3={top_h3}"
        )
        assert sim_site_pdf.status_code == 200 and sim_site_pdf.content.startswith(b"%PDF-")
        assert f'filename="gapmap_hex_sim_effect_{top_h3}.pdf"' in sim_site_pdf.headers["content-disposition"]
        neighbor_hex = next((h["h3"] for h in sim_new["hexes"] if h["h3"] != top_h3), top_h3)
        sim_zone_pdf = client.get(
            f"/api/zones/{neighbor_hex}/report.pdf"
            f"?sim_mode=new_site&sim_lat={st_new['lat']}&sim_lon={st_new['lon']}&sim_target_h3={top_h3}"
        )
        assert sim_zone_pdf.status_code == 200 and sim_zone_pdf.content.startswith(b"%PDF-")
        assert f'filename="gapmap_hex_sim_effect_{neighbor_hex}.pdf"' in sim_zone_pdf.headers["content-disposition"]

        sim_impact_pdf = client.get(
            f"/api/simulate/report.pdf?target_h3={top_h3}&mode=new_site&radius_k=10"
        )
        assert sim_impact_pdf.status_code == 200 and sim_impact_pdf.content.startswith(b"%PDF-")
        assert f'filename="gapmap_general_simulation_{top_h3}.pdf"' in sim_impact_pdf.headers["content-disposition"]
        assert len(sim_impact_pdf.content) > 4000

        second_h3 = sites[1]["h3"]
        port_pdf = client.post(
            "/api/simulate/portfolio-report.pdf",
            json={
                "stations": [
                    {"target_h3": top_h3, "mode": "new_site", "radius_k": 10},
                    {"target_h3": second_h3, "mode": "upgrade_tower", "radius_k": 10},
                ]
            },
        )
        assert port_pdf.status_code == 200 and port_pdf.content.startswith(b"%PDF-")
        assert 'filename="gapmap_portfolio_simulation.pdf"' in port_pdf.headers["content-disposition"]
        assert len(port_pdf.content) > 4000
