"""End-to-end synthetic integration test across every layer of GapMap Türkiye."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from sklearn.model_selection import GroupKFold

from app.backend.main import create_app
from gapmap.artifacts import ArtifactManifest, load_booster, load_manifest, save_booster, save_manifest
from gapmap.build import build_feature_table
from gapmap.explain import batch_top_reasons
from gapmap.grid import build_grid, load_boundary_geojson
from gapmap.labels import assign_serving_status, label_hexes
from gapmap.model import (
    fit,
    fit_classifier,
    fit_quantiles,
    oof_predictions,
    population_sample_weights,
    spatial_groups,
)
from gapmap.ookla import add_centroids, aggregate_to_h3, combine_periods, filter_bbox
from gapmap.opencellid import read_cells
from gapmap.population import raster_to_h3
from gapmap.report import is_pdf_backend_available
from gapmap.siting import aggregate_demand_to_siting_grid, greedy_max_coverage


def test_full_end_to_end_pipeline_integration(tmp_path: Path):
    """Exercise: GeoJSON -> H3 -> Ookla -> OpenCelliD -> WorldPop -> Features -> Labels ->
    Reweighting -> Spatial CV (zero leakage) -> Models -> Manifest -> SHAP -> Res-6 Siting ->
    FastAPI -> PDF report.
    """
    # 1) Boundary GeoJSON -> H3 res-7 grid (~0.4° x 0.4° around Eskişehir)
    poly = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"shapeName": "TestRegion"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[30.3, 39.6], [30.7, 39.6], [30.7, 40.0], [30.3, 40.0], [30.3, 39.6]]],
            },
        }],
    }
    gj_path = tmp_path / "boundary.geojson"
    gj_path.write_text(json.dumps(poly), encoding="utf-8")
    geom = load_boundary_geojson(gj_path)
    grid = build_grid(geom, resolution=7)
    assert len(grid) > 100
    valid_cells = set(grid["h3"])

    # 2) WorldPop GeoTIFF -> raster_to_h3
    pop_arr = np.full((40, 40), 15.0, dtype="float32")
    pop_arr[0, :] = -99999.0
    tif_path = tmp_path / "pop.tif"
    with rasterio.open(
        tif_path, "w", driver="GTiff", height=40, width=40, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(30.35, 39.95, 0.008, 0.008), nodata=-99999.0,
    ) as dst:
        dst.write(pop_arr, 1)
    pop_df = raster_to_h3(tif_path, resolution=7, valid_cells=valid_cells)
    assert not pop_df.empty

    # 3) OpenCelliD gzipped CSV -> read_cells
    oc_lines = [
        "LTE,286,1,10,1,0,30.50,39.80,1000,10,1,1700000000,1700000001,0",
        "LTE,286,2,10,2,0,30.52,39.82,1000,10,1,1700000000,1700000001,0",
        "GSM,286,3,10,3,0,30.48,39.78,1000,10,1,1700000000,1700000001,0",
    ]
    oc_path = tmp_path / "286.csv.gz"
    with gzip.open(oc_path, "wt", encoding="utf-8") as f:
        f.write("\n".join(oc_lines) + "\n")
    cells = read_cells(oc_path, mcc=286, operators={1: "Turkcell", 2: "Vodafone", 3: "Türk Telekom"},
                       radios=["GSM", "UMTS", "LTE", "NR"])
    assert len(cells) == 3

    # 4) Ookla two quarters -> centroids -> bbox -> H3 -> combine_periods
    rng = np.random.default_rng(123)
    sample_hexes = grid.sample(n=60, random_state=123).reset_index(drop=True)
    dist_c = np.hypot(sample_hexes["lat"] - 39.80, sample_hexes["lon"] - 30.50) * 111.0
    q_frames = []
    for _ in range(2):
        raw_ookla = pd.DataFrame({
            "tile_x": sample_hexes["lon"],
            "tile_y": sample_hexes["lat"],
            "avg_d_kbps": np.where(
                dist_c > np.median(dist_c), rng.uniform(3000, 8000, 60), rng.uniform(22000, 60000, 60)
            ),
            "avg_u_kbps": rng.uniform(1000, 12000, 60),
            "avg_lat_ms": rng.uniform(10, 45, 60),
            "tests": rng.integers(3, 15, 60),
            "devices": rng.integers(2, 10, 60),
        })
        clipped = filter_bbox(add_centroids(raw_ookla), [25.5, 35.7, 45.0, 42.2])
        q_frames.append(aggregate_to_h3(clipped, 7, valid_cells))
    fixed_year = combine_periods(q_frames)
    assert (fixed_year["n_periods"] == 2).all()

    # 5) Feature assembly + canonical labeling
    table = build_feature_table(grid, pop_df, cells, fixed=fixed_year, mobile=None, site_radius_km=5)
    labeled = label_hexes(
        pd.DataFrame({"h3": table["h3"], "download_kbps": table["fixed_download_kbps"], "tests": table["fixed_tests"]}),
        threshold_kbps=10_000, min_tests=5,
    )
    train_mask = labeled["status"] != "unmeasured"
    train = table.loc[train_mask].reset_index(drop=True)
    y = np.log1p(train["fixed_download_kbps"])
    yb = labeled.loc[train_mask, "underserved"].astype(int).reset_index(drop=True)
    feats = [
        "population", "log_population", "pop_density_km2", "population_k1",
        "dist_any_km", "dist_lte_km", "dist_turkcell_km", "dist_vodafone_km",
        "dist_turk_telekom_km", "sites_5km",
    ]

    # 6) Reweighting + spatial block CV (verify zero group overlap across folds!)
    w = population_sample_weights(train["population"], train["fixed_tests"], max_ratio=10.0)
    groups = spatial_groups(train["h3"], block_resolution=5)
    n_splits = min(3, len(set(groups)))
    for tr_idx, te_idx in GroupKFold(n_splits=n_splits).split(train[feats], y, groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))

    params = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5, "random_state": 42}
    oof = oof_predictions(train[feats], y, groups, params, n_splits=n_splits, sample_weight=w)
    assert np.isfinite(oof).all()

    # 7) Fit + save artifacts + verify roundtrip reload + batch SHAP + res-6 siting
    reg = fit(train[feats], y, params, sample_weight=w)
    q_mods = fit_quantiles(train[feats], y, params, alphas=(0.10, 0.90), sample_weight=w)
    clf = fit_classifier(train[feats], yb, params)

    proc = tmp_path / "data" / "processed"
    models = tmp_path / "models"
    proc.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    save_booster(reg, models / "lgbm_fixed_reg.txt")
    reloaded = load_booster(models / "lgbm_fixed_reg.txt")
    np.testing.assert_allclose(reloaded.predict(table[feats].head(5)), reg.predict(table[feats].head(5)), rtol=1e-5)

    mf = ArtifactManifest(features=feats, model_files={"reg_mean": "lgbm_fixed_reg.txt"}, decision_threshold=0.5)
    save_manifest(mf, models / "manifest.json")
    assert load_manifest(models / "manifest.json").features == feats

    pred_mean = np.clip(np.expm1(reg.predict(table[feats])), 0.0, None)
    pred_p10 = np.minimum(np.clip(np.expm1(q_mods[0.10].predict(table[feats])), 0.0, None), pred_mean)
    pred_p90 = np.maximum(np.clip(np.expm1(q_mods[0.90].predict(table[feats])), 0.0, None), pred_mean)
    prob = clf.predict_proba(table[feats])[:, 1]
    measured = (table["fixed_tests"] >= 5) & table["fixed_download_kbps"].notna()
    eff_speed = np.where(measured, table["fixed_download_kbps"], pred_mean)
    status = assign_serving_status(table["population"], eff_speed, 10_000.0, prob, 0.5, measured)
    need = np.where(
        measured,
        np.clip(1.0 - eff_speed / 10_000.0, 0, 1),
        np.maximum(np.clip(1.0 - pred_mean / 10_000.0, 0, 1), prob),
    )
    raw_prio = np.where(table["population"] >= 1.0, need * np.log1p(table["population_k1"]), 0.0)
    prio = np.round(raw_prio / raw_prio.max(), 4) if raw_prio.max() > 0 else np.zeros(len(raw_prio))

    pred_df = pd.DataFrame({
        "h3": table["h3"], "population": table["population"], "population_k1": table["population_k1"],
        "measured": measured, "fixed_tests": table["fixed_tests"], "fixed_download_kbps": table["fixed_download_kbps"],
        "pred_download_kbps": pred_mean, "pred_p10_kbps": pred_p10, "pred_p90_kbps": pred_p90,
        "underserved_prob": prob, "status": status, "priority": prio,
    })
    pred_df.to_parquet(proc / "predictions.parquet", index=False)
    shap_out = batch_top_reasons(reg, table[feats], table["h3"], k=5, mode="abs")
    shap_out.to_parquet(proc / "shap_reasons.parquet", index=False)
    s6 = aggregate_demand_to_siting_grid(pred_df, siting_resolution=6)
    s6.to_parquet(proc / "siting_r6.parquet", index=False)
    sites_df = greedy_max_coverage(s6.set_index("h3")["demand"], n_sites=3, k=1)
    assert len(sites_df) >= 1

    # 8) FastAPI end-to-end serving check
    cfg = {
        "project": {"name": "GapMap Türkiye"},
        "paths": {"raw": tmp_path / "data" / "raw", "interim": tmp_path / "data" / "interim",
                  "processed": proc, "external": tmp_path / "data" / "external", "models": models},
        "grid": {"analysis_resolution": 7, "siting_resolution": 6, "cv_block_resolution": 5},
    }
    client = TestClient(create_app(cfg=cfg))
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/hexes").json()) == len(table)

    unm_h3 = str(pred_df.loc[~pred_df["measured"] & (pred_df["population"] >= 1), "h3"].iloc[0])
    zr = client.get(f"/api/zones/{unm_h3}")
    assert zr.status_code == 200 and len(zr.json()["reasons"]) == 5

    sr = client.get("/api/sites?budget=3&k_ring=1")
    assert sr.status_code == 200 and len(sr.json()["sites"]) == len(sites_df)
    assert all(h3.get_resolution(s["h3"]) == 6 for s in sr.json()["sites"])

    if is_pdf_backend_available():
        pr = client.get(f"/api/zones/{unm_h3}/report.pdf")
        assert pr.status_code == 200 and pr.content.startswith(b"%PDF-")
    else:
        pytest.skip("WeasyPrint/Pango not installed for final PDF step")
