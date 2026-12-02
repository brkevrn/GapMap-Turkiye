from pathlib import Path
from unittest.mock import patch

import h3
import pytest
from fastapi.testclient import TestClient

from app.backend.main import create_app
from gapmap.report import PdfBackendUnavailableError, is_pdf_backend_available


def test_health_and_root_html(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["predictions_available"] is True
    assert body["manifest_available"] is True
    assert body["shap_available"] is True
    assert body["n_hexes"] == len(synthetic_bundle["predictions"])

    root = client.get("/")
    assert root.status_code == 200
    assert "GapMap Türkiye" in root.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/provinces").json() == ["Eskişehir"]
    cfg_resp = client.get("/api/config")
    assert cfg_resp.status_code == 200
    assert "siting_coverage_k" in cfg_resp.json()
    assert "google_maps_embed_key" in cfg_resp.json()


def test_hexes_filtering_and_no_nan_json(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    all_rows = client.get("/api/hexes").json()
    assert len(all_rows) == len(synthetic_bundle["predictions"])

    no_uninh = client.get("/api/hexes?include_uninhabited=false").json()
    assert all(row["status"] != "uninhabited" for row in no_uninh)
    assert len(no_uninh) == len(all_rows) - 1

    unmeasured = client.get("/api/hexes?measured=false").json()
    assert len(unmeasured) > 0
    assert all(row["fixed_download_kbps"] is None for row in unmeasured)

    limited = client.get("/api/hexes?limit=5").json()
    assert len(limited) == 5

    # Bounding-box slicing around Eskişehir synthetic grid returns subset cleanly
    bbox_rows = client.get("/api/hexes?bbox=30.0,39.0,31.2,40.5").json()
    assert len(bbox_rows) > 0
    assert client.get("/api/hexes?bbox=invalid").status_code == 400

    # Facilities endpoint returns empty list gracefully when POI file is absent and 400 on bad H3
    assert client.get(f"/api/facilities?h3={synthetic_bundle['unmeasured_h3']}").json() == []
    assert client.get("/api/facilities?h3=not-valid").status_code == 400


def test_zone_detail_measured_unmeasured_invalid_and_unknown(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))

    # Unmeasured hex (has NaN fixed_download_kbps in Parquet) MUST serialize cleanly without HTTP 500
    unm = client.get(f"/api/zones/{synthetic_bundle['unmeasured_h3']}")
    assert unm.status_code == 200
    z = unm.json()
    assert z["measured"] is False
    assert z["fixed_download_kbps"] is None
    assert z["pred_download_kbps"] is not None
    assert z["pred_p10_kbps"] <= z["pred_download_kbps"] <= z["pred_p90_kbps"]
    assert z["dist_lte_km"] is not None
    assert z["terrain_cost_weight"] is not None
    assert z["whatif"] is not None and z["whatif"]["after_mbps"] >= z["whatif"]["before_mbps"]
    assert len(z["executive_summary"]) > 20
    assert len(z["reasons"]) == 5
    assert all(r["direction"] in {"negative", "positive"} for r in z["reasons"])
    assert all(r["display_value"] for r in z["reasons"])

    # Measured hex
    meas = client.get(f"/api/zones/{synthetic_bundle['measured_h3']}")
    assert meas.status_code == 200
    assert meas.json()["fixed_download_kbps"] is not None

    # Malformed H3 -> HTTP 400
    bad = client.get("/api/zones/not-a-valid-h3")
    assert bad.status_code == 400

    # Valid H3 outside grid -> HTTP 404
    far_hex = h3.latlng_to_cell(0.0, 0.0, 7)
    missing = client.get(f"/api/zones/{far_hex}")
    assert missing.status_code == 404


def test_zone_live_shap_fallback_when_precomputed_shap_absent(synthetic_bundle):
    shap_file = synthetic_bundle["cfg"]["paths"]["processed"] / "shap_reasons.parquet"
    shap_file.unlink()
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    r = client.get(f"/api/zones/{synthetic_bundle['unmeasured_h3']}")
    assert r.status_code == 200
    assert len(r.json()["reasons"]) == 5


def test_sites_and_model_metrics_endpoints(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    s = client.get("/api/sites?budget=3&k_ring=1")
    assert s.status_code == 200
    payload = s.json()
    assert payload["budget"] == 3
    assert 0.0 <= payload["covered_share"] <= 1.0
    assert len(payload["sites"]) >= 1
    top_site = payload["sites"][0]
    assert top_site["rank"] == 1
    assert h3.get_resolution(top_site["h3"]) == 6

    sd = client.get(f"/api/sites/{top_site['h3']}?budget=3&k_ring=1")
    assert sd.status_code == 200
    sd_body = sd.json()
    assert sd_body["rank"] == 1
    assert sd_body["nearest_lte_km"] is not None
    assert sd_body["catchment_population"] > 0
    assert sd_body["terrain_cost_weight"] >= 1.0
    assert sd_body["whatif"] is not None
    assert len(sd_body["reasons"]) >= 1

    # Invalid site resolution (res-7 passed to res-6 site endpoint) -> 400
    assert client.get(f"/api/sites/{synthetic_bundle['unmeasured_h3']}").status_code == 400

    m = client.get("/api/model/metrics")
    assert m.status_code == 200
    assert m.json()["manifest"]["schema_version"] == "1.0"
    assert len(m.json()["cv_report"]) == 1


def test_missing_predictions_returns_503(tmp_path: Path):
    cfg = {
        "project": {"name": "GapMap Türkiye"},
        "paths": {
            "raw": tmp_path / "raw",
            "interim": tmp_path / "interim",
            "processed": tmp_path / "processed",
            "external": tmp_path / "external",
            "models": tmp_path / "models",
        },
        "grid": {"analysis_resolution": 7, "siting_resolution": 6, "cv_block_resolution": 4},
    }
    client = TestClient(create_app(cfg=cfg))
    assert client.get("/api/health").json()["predictions_available"] is False
    assert client.get("/api/hexes").status_code == 503


def test_zone_report_pdf_unavailable_returns_503(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    with patch("app.backend.main.render_pdf", side_effect=PdfBackendUnavailableError("missing pango")):
        r = client.get(f"/api/zones/{synthetic_bundle['unmeasured_h3']}/report.pdf")
        assert r.status_code == 503
        assert "missing pango" in r.json()["detail"]


@pytest.mark.skipif(not is_pdf_backend_available(), reason="WeasyPrint/Pango native DLLs unavailable")
def test_zone_and_site_report_pdf_live(synthetic_bundle):
    client = TestClient(create_app(cfg=synthetic_bundle["cfg"]))
    h3_id = synthetic_bundle["unmeasured_h3"]
    r = client.get(f"/api/zones/{h3_id}/report.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert f'filename="gapmap_region_stats_{h3_id}.pdf"' in r.headers["content-disposition"]
    assert r.content.startswith(b"%PDF-")

    top_site_h3 = client.get("/api/sites?budget=3&k_ring=1").json()["sites"][0]["h3"]
    sr = client.get(f"/api/sites/{top_site_h3}/report.pdf?budget=3&k_ring=1")
    assert sr.status_code == 200
    assert sr.headers["content-type"] == "application/pdf"
    assert f'filename="gapmap_priority_region_stats_{top_site_h3}.pdf"' in sr.headers["content-disposition"]
    assert sr.content.startswith(b"%PDF-")
