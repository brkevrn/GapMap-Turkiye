"""Shared deterministic synthetic fixtures for fast offline unit & integration tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.artifacts import ArtifactManifest, save_booster, save_manifest
from gapmap.build import build_feature_table
from gapmap.explain import batch_top_reasons
from gapmap.labels import assign_serving_status
from gapmap.model import fit, fit_classifier, fit_quantiles
from gapmap.siting import aggregate_demand_to_siting_grid


@pytest.fixture()
def synthetic_bundle(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    """Build a self-contained ~37-hex Eskişehir dataset + trained artifacts inside tmp_path.

    Runs in <0.4s with zero external downloads and exercises every real GapMap component:
    H3 res-7/res-6 grids, features, LightGBM reg/q10/q90/clf, TreeSHAP, siting, and FastAPI.
    """
    monkeypatch.setenv("GAPMAP_OFFLINE_PDF", "1")
    centre = h3.latlng_to_cell(39.7767, 30.5206, 7)
    cells = sorted(h3.grid_disk(centre, 3))  # 37 res-7 hexes
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells))
    grid = pd.DataFrame({
        "h3": cells,
        "lat": list(lat),
        "lon": list(lon),
        "area_km2": [h3.cell_area(c, unit="km^2") for c in cells],
    })

    rng = np.random.default_rng(42)
    # Distance from centre drives synthetic speed so model learns real signal deterministically
    d_centre = np.hypot(grid["lat"] - 39.7767, grid["lon"] - 30.5206) * 111.0
    pop_vals = np.where(
        np.arange(len(cells)) == len(cells) - 1,
        0.0,
        np.clip(4000 - 250 * d_centre + rng.normal(0, 150, len(cells)), 50, 5000),
    )
    population = pd.DataFrame({"h3": cells, "population": pop_vals})

    towers = pd.DataFrame({
        "lat": [39.7767, 39.7810, 39.7680, 39.7750],
        "lon": [30.5206, 30.5250, 30.5150, 30.5220],
        "radio": ["LTE", "LTE", "GSM", "NR"],
        "operator": ["Turkcell", "Vodafone", "Türk Telekom", "Turkcell"],
    })

    # First 24 hexes have reliable tests (>=5), rest are unmeasured (tests=0 -> NaN fixed_download_kbps)
    measured_idx = np.arange(24)
    # Make far hexes slow (<10 Mb/s) and central hexes fast (>25 Mb/s)
    speeds = np.where(d_centre[measured_idx] > np.median(d_centre[measured_idx]),
                      rng.uniform(3500, 8500, len(measured_idx)),
                      rng.uniform(25000, 65000, len(measured_idx)))
    fixed = pd.DataFrame({
        "h3": grid["h3"].iloc[measured_idx].to_numpy(),
        "download_kbps": speeds,
        "upload_kbps": speeds * 0.25,
        "latency_ms": rng.uniform(12, 45, len(measured_idx)),
        "tests": rng.integers(6, 40, len(measured_idx)),
    })

    feat_df = build_feature_table(grid, population, towers, fixed=fixed, mobile=None, site_radius_km=5)
    feat_df["province"] = "Eskişehir"
    feat_df["place_name"] = "Tepebaşı"
    feat_df["place_type"] = "town"
    feat_df["place_dist_km"] = 1.4
    feat_df["schools_count"] = np.where(np.arange(len(cells)) % 4 == 0, 2, 0)
    feat_df["health_facilities_count"] = np.where(np.arange(len(cells)) % 7 == 0, 1, 0)
    feat_df["public_institutions_count"] = feat_df["schools_count"] + feat_df["health_facilities_count"]
    feat_df["elevation_m"] = 850.0 + 15.0 * d_centre
    feat_df["slope_deg"] = 2.0 + 0.6 * d_centre
    feat_df["roughness_m"] = 20.0 + 3.0 * d_centre
    feat_df["terrain_cost_weight"] = np.clip(1.0 + 0.05 * feat_df["slope_deg"], 1.0, 2.5)
    feat_df["terrain_cost_tier"] = "Moderate (Rolling)"
    feat_df["dist_road_km"] = 0.8 + 0.2 * d_centre

    feats = [
        "population", "log_population", "pop_density_km2", "population_k1",
        "dist_any_km", "dist_lte_km", "dist_turkcell_km", "dist_vodafone_km",
        "dist_turk_telekom_km", "sites_5km",
    ]
    train = feat_df[feat_df["fixed_tests"] >= 5].reset_index(drop=True)
    X_tr = train[feats]
    y_tr = np.log1p(train["fixed_download_kbps"])
    yb_tr = (train["fixed_download_kbps"] < 10_000).astype(int)
    params = {"n_estimators": 25, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 3, "random_state": 42}

    reg = fit(X_tr, y_tr, params)
    q_mods = fit_quantiles(X_tr, y_tr, params, alphas=(0.10, 0.90))
    clf = fit_classifier(X_tr, yb_tr, params)

    data_root = tmp_path / "data"
    processed = data_root / "processed"
    models_dir = tmp_path / "models"
    processed.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    feat_df.to_parquet(processed / "features_r7.parquet", index=False)

    X_all = feat_df[feats]
    pred_mean = np.clip(np.expm1(reg.predict(X_all)), 0.0, None)
    pred_p10 = np.minimum(np.clip(np.expm1(q_mods[0.10].predict(X_all)), 0.0, None), pred_mean)
    pred_p90 = np.maximum(np.clip(np.expm1(q_mods[0.90].predict(X_all)), 0.0, None), pred_mean)
    prob = np.clip(clf.predict_proba(X_all)[:, 1], 0.0, 1.0)
    measured = (feat_df["fixed_tests"] >= 5) & feat_df["fixed_download_kbps"].notna()
    eff_speed = np.where(measured, feat_df["fixed_download_kbps"], pred_mean)
    status = assign_serving_status(feat_df["population"], eff_speed, 10_000.0, prob, 0.5, measured)
    gap = np.clip(1.0 - eff_speed / 10_000.0, 0.0, 1.0)
    need = np.where(measured, gap, np.maximum(gap, prob))
    raw_prio = np.where(feat_df["population"] >= 1.0, need * np.log1p(feat_df["population_k1"]), 0.0)
    prio = np.round(raw_prio / raw_prio.max(), 4) if raw_prio.max() > 0 else np.zeros(len(raw_prio))

    pred_df = pd.DataFrame({
        "h3": feat_df["h3"],
        "population": feat_df["population"],
        "population_k1": feat_df["population_k1"],
        "measured": measured.astype(bool),
        "fixed_tests": feat_df["fixed_tests"],
        "fixed_download_kbps": feat_df["fixed_download_kbps"],
        "pred_download_kbps": pred_mean,
        "pred_p10_kbps": pred_p10,
        "pred_p90_kbps": pred_p90,
        "underserved_prob": np.round(prob, 4),
        "status": status,
        "priority": prio,
        "province": feat_df["province"],
    })
    pred_df.to_parquet(processed / "predictions.parquet", index=False)

    shap_df = batch_top_reasons(reg, X_all, feat_df["h3"], k=5, mode="abs")
    shap_df.to_parquet(processed / "shap_reasons.parquet", index=False)

    siting_input = pred_df.merge(
        feat_df[[
            "h3", "terrain_cost_weight", "elevation_m", "slope_deg",
            "schools_count", "health_facilities_count", "public_institutions_count",
            "dist_lte_km", "dist_road_km",
        ]],
        on="h3",
        how="left",
    )
    siting_df = aggregate_demand_to_siting_grid(siting_input, siting_resolution=6)
    siting_df.to_parquet(processed / "siting_r6.parquet", index=False)

    pd.DataFrame([{"r2_log": 0.75, "mae_log": 0.35}], index=["spatial CV (LightGBM)"]).to_csv(
        processed / "cv_report.csv"
    )

    model_files = {
        "reg_mean": "lgbm_fixed_reg.txt",
        "reg_p10": "lgbm_fixed_q10.txt",
        "reg_p90": "lgbm_fixed_q90.txt",
        "clf_underserved": "lgbm_fixed_clf.txt",
    }
    save_booster(reg, models_dir / model_files["reg_mean"])
    save_booster(q_mods[0.10], models_dir / model_files["reg_p10"])
    save_booster(q_mods[0.90], models_dir / model_files["reg_p90"])
    save_booster(clf, models_dir / model_files["clf_underserved"])
    manifest = ArtifactManifest(
        features=feats,
        model_files=model_files,
        decision_threshold=0.5,
        metrics_summary={"r2_log": 0.75},
    )
    save_manifest(manifest, models_dir / "manifest.json")

    cfg = {
        "project": {"name": "GapMap Türkiye", "country_iso3": "TUR", "crs": "EPSG:4326"},
        "paths": {
            "raw": data_root / "raw",
            "interim": data_root / "interim",
            "processed": processed,
            "external": data_root / "external",
            "models": models_dir,
        },
        "grid": {"analysis_resolution": 7, "siting_resolution": 6, "cv_block_resolution": 4},
        "labels": {"underserved_kbps": 10000, "min_tests": 5},
        "siting": {"budget_sites": 5, "coverage_k": 1, "use_cost_weights": False},
    }
    return {
        "cfg": cfg,
        "predictions": pred_df,
        "features": feat_df,
        "shap": shap_df,
        "siting": siting_df,
        "measured_h3": str(pred_df.loc[pred_df["measured"], "h3"].iloc[0]),
        "unmeasured_h3": str(pred_df.loc[~pred_df["measured"] & (pred_df["population"] >= 1), "h3"].iloc[0]),
        "uninhabited_h3": str(pred_df.loc[pred_df["status"] == "uninhabited", "h3"].iloc[0]),
    }
