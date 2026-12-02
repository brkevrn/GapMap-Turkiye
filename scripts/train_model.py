"""Train the GapMap Türkiye Hybrid Spatial ML speed, latency & underserved-risk models.

Upgrades included:
  - Stabilized Inverse Propensity Weighting (IPW) for crowdsourced sampling-bias correction
  - Hybrid Spatial ML: LightGBM structural trend + Matérn-3/2 Simple Regression-Kriging on OOF residuals
  - Out-of-fold Isotonic probability calibration (tracked via Brier Score & ECE)
  - Split Conformalized Quantile Regression (CQR) guaranteeing ~80% spatial-holdout coverage
  - Auxiliary LightGBM latency regressor for unified 5 Main Local Conditions on every hex
  - Weak-coverage infrastructure-deficit siting + single-village separation (`min_separation_k=5` at Res-9)
  - Independent mobile-free Ookla Mobile Res-9 external validation

Usage:  python scripts/train_model.py
Needs:  data/processed/features_r{res}.parquet
Writes:
  - models/manifest.json, models/calibrator_clf.json
  - models/lgbm_{target}_reg.txt, _q10.txt, _q90.txt, _clf.txt, _lat.txt
  - data/processed/predictions.parquet        (pure H3 Res-9 micro-blocks)
  - data/processed/shap_reasons.parquet       (precomputed TreeSHAP for unified 5 conditions)
  - data/processed/siting_r{siting}.parquet   (weak-coverage siting candidate grid, H3 Res-9)
  - data/processed/cv_report.csv
  - data/processed/external_validation.json
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

from gapmap.artifacts import (
    ArtifactManifest,
    load_manifest,
    save_booster,
    save_manifest,
    sha256_file,
    validate_feature_list,
)
from gapmap.calibration import (
    PlattProbabilityCalibrator,
    apply_conformal_intervals,
    combined_ipw_precision_weights,
    estimate_sampling_variance_kappa,
    expected_calibration_error,
    inverse_propensity_weights,
    oof_conformal_quantiles,
    oof_isotonic_calibrated_proba,
    oof_platt_calibrated_proba,
)
from gapmap.config import DEFAULT_CONFIG, load_config
from gapmap.economics import estimate_deployment_economics
from gapmap.ensemble import (
    EnsembleClassifierWrapper,
    EnsembleRegressorWrapper,
    fit_catboost_classifier,
    fit_catboost_regressor,
    fit_simplex_meta_weights,
    fit_xgboost_classifier,
    fit_xgboost_regressor,
)
from gapmap.explain import batch_unified_conditions
from gapmap.features import UNIFIED_LOCAL_CONDITIONS
from gapmap.improvement import score_improvement_zones
from gapmap.kriging import LocalMaternKriging, oof_hybrid_kriging_predictions
from gapmap.labels import assign_serving_status, label_hexes
from gapmap.model import (
    fit,
    fit_classifier,
    fit_quantiles,
    oof_classifier_proba,
    oof_predictions,
    population_sample_weights,
    spatial_cv_baselines,
    spatial_groups,
    speed_metrics,
    tune_probability_threshold,
)
from gapmap.satclip_features import fit_transform_satclip_pca
from gapmap.siting import (
    aggregate_demand_to_siting_grid,
    greedy_max_coverage,
    infrastructure_deficit_multiplier,
    is_tower_saturated_urban,
)
from gapmap.spatial_gnn import TerrainGraphConfig, TerrainResidualGNN, extract_terrain_node_features


def _train_fast_broadband_classifier(
    X: pd.DataFrame,
    download_kbps: pd.Series,
    groups: np.ndarray,
    clf_params: dict,
    *,
    fast_thr_kbps: float = 25_000.0,
    n_splits: int = 5,
    sample_weight: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    eval_download_kbps: pd.Series | None = None,
):
    """Train & Platt-calibrate the P(speed < 25 Mb/s) fast-broadband deficit classifier in spatial CV."""
    y_25_tr = (download_kbps.astype(float) < fast_thr_kbps).astype(int).reset_index(drop=True)
    oof_raw = oof_classifier_proba(X, y_25_tr, groups, clf_params, n_splits=n_splits, sample_weight=sample_weight)

    if eval_mask is not None and eval_download_kbps is not None:
        em = np.asarray(eval_mask, dtype=bool)
        y_eval = (eval_download_kbps.astype(float) < fast_thr_kbps).astype(int).to_numpy()
        oof_raw_e = oof_raw[em]
        groups_e = groups[em]
    else:
        y_eval = y_25_tr.to_numpy()
        oof_raw_e = oof_raw
        groups_e = groups

    oof_platt = oof_platt_calibrated_proba(y_eval, oof_raw_e, groups_e, n_splits=n_splits)
    brier_raw = float(brier_score_loss(y_eval, oof_raw_e))
    brier_platt = float(brier_score_loss(y_eval, oof_platt))
    ece_raw = expected_calibration_error(y_eval, oof_raw_e)
    ece_platt = expected_calibration_error(y_eval, oof_platt)
    use_platt = brier_platt <= brier_raw + 0.0005
    oof_final = oof_platt if use_platt else oof_raw_e
    roc_25 = float(roc_auc_score(y_eval, oof_final))
    pr_25 = float(average_precision_score(y_eval, oof_final))

    clf25 = fit_classifier(X, y_25_tr, clf_params, sample_weight=sample_weight)
    cal25 = PlattProbabilityCalibrator().fit(oof_raw_e, y_eval)
    summary = {
        "threshold_kbps": float(fast_thr_kbps),
        "positive_count": int(y_eval.sum()),
        "positive_rate": round(float(y_eval.mean()), 4),
        "roc_auc": round(roc_25, 4),
        "pr_auc": round(pr_25, 4),
        "brier_raw": round(brier_raw, 4),
        "brier_platt": round(brier_platt, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_platt": round(ece_platt, 4),
        "method": "platt_sigmoid" if use_platt else "raw",
    }
    print(
        f"Fast-Broadband (<{fast_thr_kbps/1000:.0f} Mb/s) Classifier spatial CV: "
        f"ROC-AUC={roc_25:.3f}, PR-AUC={pr_25:.3f}, Brier={brier_platt:.4f}, ECE={ece_platt:.4f} "
        f"(pos={int(y_eval.sum()):,}/{len(y_eval):,})",
        flush=True,
    )
    return clf25, cal25, use_platt, summary


def _build_siting_grid_with_economics(
    t: pd.DataFrame,
    *,
    cfg: dict,
    res: int,
    siting_res: int,
    pred_cols: list[str],
    demand_col: str,
) -> pd.DataFrame:
    """Aggregate positive-demand micro-blocks into a siting grid enriched with USD economics."""
    siting_input_cols = list(pred_cols)
    for extra_col in (
        demand_col, "terrain_cost_weight", "elevation_m", "slope_deg",
        "schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
        "dist_lte_km", "dist_road_km", "sites_5km", "lte_sites_2km", "los_obstruction_m",
        "improvement_score", "fast_broadband_gap_prob",
    ):
        if extra_col in t.columns and extra_col not in siting_input_cols:
            siting_input_cols.append(extra_col)
    siting_source = t.loc[t[demand_col] > 0, siting_input_cols] if res == siting_res else t[siting_input_cols]
    siting_df = aggregate_demand_to_siting_grid(
        siting_source, siting_resolution=siting_res, demand_col=demand_col
    )
    if not siting_df.empty:
        capex_list: list[int] = []
        cpr_list: list[int] = []
        tier_list: list[str] = []
        for row in siting_df.to_dict(orient="records"):
            econ = estimate_deployment_economics(
                population=float(row.get("population", 0.0)),
                nearest_lte_km=row.get("dist_lte_km"),
                dist_road_km=row.get("dist_road_km"),
                terrain_cost_weight=row.get("cost_weight", 1.0),
                schools_count=int(row.get("schools_count", 0) or 0),
                health_facilities_count=int(row.get("health_facilities_count", 0) or 0),
                commercial_hubs_count=int(row.get("commercial_hubs_count", 0) or 0),
            )
            capex_list.append(econ["total_capex_usd"])
            cpr_list.append(econ["cost_per_resident_usd"])
            tier_list.append(econ["effectiveness_tier"])
        siting_df["est_capex_usd"] = capex_list
        siting_df["cost_per_resident_usd"] = cpr_list
        siting_df["effectiveness_tier"] = tier_list
        med_capex = float(np.median(capex_list)) if capex_list else 1.0
        siting_df["economic_cost_weight"] = np.round(
            np.asarray(capex_list, dtype=float) / max(med_capex, 1.0), 3
        )
    if res != siting_res:
        places_s_path = cfg["paths"]["interim"] / f"osm_places_r{siting_res}.parquet"
        if places_s_path.exists():
            places_s = pd.read_parquet(places_s_path)
            siting_df = siting_df.merge(places_s, on="h3", how="left")
    return siting_df


def _assign_status_priority_and_siting(
    t: pd.DataFrame,
    *,
    cfg: dict,
    kind: str,
    thr: float,
    res: int,
    siting_res: int,
    pred_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign 4-state status (ITU <10 Mb/s underserved + high-ROI improvement), priority & both siting grids."""
    non_res_mask = (
        t["is_non_residential"].fillna(False).astype(bool)
        if "is_non_residential" in t.columns
        else pd.Series(False, index=t.index)
    )
    measured = t["measured"].fillna(False).astype(bool)
    pred_mean = t["pred_download_kbps"].to_numpy(dtype=float)
    pred_prob = t["underserved_prob"].fillna(0.0).to_numpy(dtype=float)
    fast_gap_prob = (
        t["fast_broadband_gap_prob"].fillna(0.5).to_numpy(dtype=float)
        if "fast_broadband_gap_prob" in t.columns
        else None
    )
    effective_speed = np.where(measured, t[f"{kind}_download_kbps"].to_numpy(dtype=float), pred_mean)

    # Evaluate Potential Improvement Zones (10-25 Mb/s high-impact residential/institutional blocks)
    imp_cfg = {**(cfg.get("improvement") or {}), "min_speed_kbps": thr}
    imp_out = score_improvement_zones(
        t,
        effective_speed,
        fast_gap_prob=fast_gap_prob,
        measured=measured,
        non_residential_mask=non_res_mask,
        improvement_cfg=imp_cfg,
    )
    t["improvement_score"] = np.round(imp_out["improvement_score"], 4)
    t["improvement_demand"] = imp_out["improvement_demand"]

    t["status"] = assign_serving_status(
        t["population"],
        effective_speed,
        threshold_kbps=thr,
        measured=measured,
        allow_prob_override=False,
        improvement_mask=imp_out["is_improvement"],
    )
    if non_res_mask.any():
        t.loc[non_res_mask, "status"] = "uninhabited"

    # Weak-Coverage Expansion Priority (strictly restricted to genuinely <10 Mb/s residential blocks):
    # 1) Excludes tower-saturated urban copper pockets from new-tower siting
    # 2) Scales by infrastructure deficit (distant 4G, sparse towers, LoS mountain obstruction)
    # 3) Balances ITU 10 Mb/s shortfall depth, population, and schools/public institutions
    sites_5 = t["sites_5km"].fillna(0.0).to_numpy(dtype=float)
    lte_2 = t["lte_sites_2km"].fillna(0.0).to_numpy(dtype=float) if "lte_sites_2km" in t.columns else np.zeros(len(t))
    dist_lte = t["dist_lte_km"].fillna(5.0).to_numpy(dtype=float)
    los_m = t["los_obstruction_m"].fillna(0.0).to_numpy(dtype=float) if "los_obstruction_m" in t.columns else None

    tower_sat = is_tower_saturated_urban(sites_5, lte_2, dist_lte, pred_mean)
    infra_mult = infrastructure_deficit_multiplier(dist_lte, lte_2, sites_5, los_m)

    itu_shortfall = np.clip(1.0 - effective_speed / thr, 0.0, 1.0)
    severity = np.where(
        measured,
        np.maximum(itu_shortfall, 0.05),
        np.maximum(itu_shortfall, 0.25 * pred_prob),
    )
    is_underserved = (t["status"] == "underserved") & (~non_res_mask)
    pop_arr = t["population"].fillna(0.0).to_numpy(dtype=float)
    schools = t["schools_count"].fillna(0.0).to_numpy(dtype=float) if "schools_count" in t.columns else 0.0
    health = (
        t["health_facilities_count"].fillna(0.0).to_numpy(dtype=float)
        if "health_facilities_count" in t.columns
        else 0.0
    )
    pub_all = (
        t["public_institutions_count"].fillna(0.0).to_numpy(dtype=float)
        if "public_institutions_count" in t.columns
        else (schools + health)
    )
    civic = np.maximum(pub_all - schools - health, 0.0)
    comm_hubs = (
        t["commercial_hubs_count"].fillna(0.0).to_numpy(dtype=float)
        if "commercial_hubs_count" in t.columns
        else 0.0
    )
    # Scale social & commercial anchor equivalents for H3 Res-9 micro-blocks (~0.105 km²)
    eq_beneficiaries = (
        pop_arr
        + 120.0 * np.minimum(schools, 3.0)
        + 36.0 * np.minimum(health, 3.0)
        + 25.0 * np.minimum(comm_hubs, 3.0)
        + 15.0 * np.minimum(civic, 3.0)
    )
    social_mult = np.clip(
        1.0
        + 0.25 * np.minimum(schools, 3.0)
        + 0.10 * np.minimum(health, 3.0)
        + 0.08 * np.minimum(comm_hubs, 3.0)
        + 0.05 * np.minimum(civic, 3.0),
        1.0,
        2.2,
    )
    eligible_expansion = (pop_arr >= 1.0) & is_underserved & (~tower_sat)
    siting_demand = np.where(
        eligible_expansion,
        eq_beneficiaries * (severity ** 1.15) * social_mult * infra_mult,
        0.0,
    )
    n_sat_excluded = int(((pop_arr >= 1.0) & is_underserved & tower_sat).sum())
    print(
        f"\n[Siting Guard] Excluded {n_sat_excluded:,} tower-saturated urban copper pockets "
        "(>=40 towers/5km & LTE<=1.2km & struct>=20 Mb/s) from new-station expansion candidates",
        flush=True,
    )

    t["siting_demand"] = np.round(siting_demand, 2)
    raw_prio = np.where(eligible_expansion, (severity ** 1.15) * social_mult * infra_mult, 0.0)
    prio_max = float(np.max(raw_prio)) if len(raw_prio) else 0.0
    t["priority"] = np.round(raw_prio / prio_max, 4) if prio_max > 0 else 0.0

    # Ensure new improvement columns are present in pred_cols
    for new_col in ("fast_broadband_gap_prob", "improvement_score"):
        if new_col in t.columns and new_col not in pred_cols:
            pred_cols.append(new_col)

    siting_df = _build_siting_grid_with_economics(
        t, cfg=cfg, res=res, siting_res=siting_res, pred_cols=pred_cols, demand_col="siting_demand"
    )
    imp_siting_df = _build_siting_grid_with_economics(
        t, cfg=cfg, res=res, siting_res=siting_res, pred_cols=pred_cols, demand_col="improvement_demand"
    )
    return t, siting_df, imp_siting_df


def refresh_status_and_siting(*, train_clf25: bool = False) -> None:
    """Fast deterministic refresh of predictions & siting tables (optionally training <25 Mb/s classifier)."""
    t0 = time.perf_counter()
    cfg = load_config()
    mc = cfg["model"]
    res = int(cfg["grid"]["analysis_resolution"])
    siting_res = int(cfg["grid"]["siting_resolution"])
    thr = float(cfg["labels"]["underserved_kbps"])
    fast_thr = float((cfg.get("improvement") or {}).get("fast_broadband_kbps", 25_000.0))
    kind = str(mc["target"])
    feats_list = validate_feature_list(list(mc["features"]), target=kind)
    seed = int(mc["random_state"])
    processed_dir = cfg["paths"]["processed"]
    models_dir = cfg["paths"]["models"]

    pred_out = processed_dir / "predictions.parquet"
    feat_path = processed_dir / f"features_r{res}.parquet"
    preds = pd.read_parquet(pred_out)
    pred_cols = list(preds.columns)

    feats_df = pd.read_parquet(feat_path)
    aux_cols = [
        "h3", "is_non_residential", "terrain_cost_weight", "elevation_m", "slope_deg",
        "schools_count", "health_facilities_count", "public_institutions_count", "commercial_hubs_count",
        "dist_lte_km", "dist_road_km", "sites_5km", "lte_sites_2km", "los_obstruction_m",
        "osm_building_count", "building_area_m2",
        "prov_fixed_bb_per100", "prov_fiber_share",
    ]
    if train_clf25:
        aux_cols = list(dict.fromkeys([*aux_cols, *feats_list, f"{kind}_tests", f"{kind}_download_kbps"]))
    keep_aux = [c for c in aux_cols if c in feats_df.columns and (c == "h3" or c not in preds.columns)]
    t = preds.merge(feats_df[keep_aux], on="h3", how="left")

    fast_cv_summary: dict | None = None
    cal25_fname = ""
    clf25_fname = f"lgbm_{kind}_clf25.txt"
    if train_clf25:
        speed_view = pd.DataFrame({
            "h3": t["h3"],
            "download_kbps": t[f"{kind}_download_kbps"],
            "tests": t[f"{kind}_tests"],
        })
        labeled = label_hexes(speed_view, threshold_kbps=thr, min_tests=int(mc["min_tests_train"]))
        non_res_mask = (
            t["is_non_residential"].fillna(False).astype(bool)
            if "is_non_residential" in t.columns
            else pd.Series(False, index=t.index)
        )
        train_mask = (labeled["status"] != "unmeasured") & (~non_res_mask)
        train_sub = t.loc[train_mask].reset_index(drop=True)
        groups = spatial_groups(train_sub["h3"], int(cfg["grid"]["cv_block_resolution"]))
        clf_params = {**mc.get("lgbm_clf_params", mc["lgbm_params"]), "random_state": seed}
        clf25, cal25, use_platt25, fast_cv_summary = _train_fast_broadband_classifier(
            train_sub[feats_list],
            train_sub[f"{kind}_download_kbps"],
            groups,
            clf_params,
            fast_thr_kbps=fast_thr,
            n_splits=int(mc["n_splits"]),
        )
        save_booster(clf25, models_dir / clf25_fname)
        if use_platt25:
            cal25_fname = "calibrator_clf25.json"
            cal25.save(models_dir / cal25_fname)
        raw25 = np.clip(clf25.predict_proba(t[feats_list])[:, 1], 0.0, 1.0)
        prob25 = cal25.transform(raw25) if use_platt25 else raw25
        t["fast_broadband_gap_prob"] = np.round(prob25, 4)

    t, siting_df, imp_siting_df = _assign_status_priority_and_siting(
        t, cfg=cfg, kind=kind, thr=thr, res=res, siting_res=siting_res, pred_cols=pred_cols
    )
    t[pred_cols].sort_values("h3").to_parquet(pred_out, index=False)
    siting_out = processed_dir / f"siting_r{siting_res}.parquet"
    siting_df.sort_values("h3").to_parquet(siting_out, index=False)
    imp_siting_out = processed_dir / f"siting_improvement_r{siting_res}.parquet"
    imp_siting_df.sort_values("h3").to_parquet(imp_siting_out, index=False)

    # Update manifest.json with clf25 artifact & spatial CV metrics
    manifest_path = models_dir / "manifest.json"
    if train_clf25 and manifest_path.exists():
        mf = load_manifest(manifest_path)
        mf.model_files["clf_fast_gap"] = clf25_fname
        mf.calibrator_clf25_file = cal25_fname
        mf.fast_broadband_kbps = fast_thr
        if fast_cv_summary is not None:
            mf.calibration_summary["fast_broadband_25mbps_cv"] = fast_cv_summary
        if DEFAULT_CONFIG.exists():
            mf.config_sha256 = sha256_file(DEFAULT_CONFIG)
        save_manifest(mf, manifest_path)

    # Update BTK underserved correlation inside external_validation.json while keeping mobile consistency intact
    ext_out = processed_dir / "external_validation.json"
    ext_val = json.loads(ext_out.read_text(encoding="utf-8")) if ext_out.exists() else {}
    inh = t[t["population"] >= 1.0].copy()
    if "province" in inh.columns and "prov_fixed_bb_per100" in inh.columns:
        inh["_pop_pred"] = inh["population"] * inh["pred_download_kbps"]
        inh["_pop_under"] = np.where(inh["status"] == "underserved", inh["population"], 0.0)
        prov_agg = inh.groupby("province", as_index=False).agg(
            pop=("population", "sum"),
            pop_pred=("_pop_pred", "sum"),
            pop_under=("_pop_under", "sum"),
            btk_fixed_bb_per100=("prov_fixed_bb_per100", "first"),
        )
        prov_agg["pred_mean_mbps"] = prov_agg["pop_pred"] / prov_agg["pop"].clip(lower=1.0) / 1000.0
        prov_agg["pred_underserved_pct"] = 100.0 * prov_agg["pop_under"] / prov_agg["pop"].clip(lower=1.0)
        v_bb = prov_agg.dropna(subset=["btk_fixed_bb_per100", "pred_mean_mbps"])
        if len(v_bb) >= 10:
            r_bb, _ = pearsonr(v_bb["pred_mean_mbps"], v_bb["btk_fixed_bb_per100"])
            rho_bb, sp_bb = spearmanr(v_bb["pred_mean_mbps"], v_bb["btk_fixed_bb_per100"])
            rho_u, _ = spearmanr(v_bb["pred_underserved_pct"], v_bb["btk_fixed_bb_per100"])
            ext_val["btk_fixed_penetration"] = {
                "n_provinces": int(len(v_bb)),
                "pearson_r_speed_vs_bb": round(float(r_bb), 3),
                "spearman_rho_speed_vs_bb": round(float(rho_bb), 3),
                "p_value": float(f"{sp_bb:.2e}"),
                "spearman_rho_underserved_vs_bb": round(float(rho_u), 3),
            }
            ext_out.write_text(json.dumps(ext_val, indent=2), encoding="utf-8")

    n_under = int((t["status"] == "underserved").sum())
    pop_under = float(t.loc[t["status"] == "underserved", "population"].sum())
    n_imp = int((t["status"] == "improvement").sum())
    pop_imp = float(t.loc[t["status"] == "improvement", "population"].sum())
    elapsed = time.perf_counter() - t0
    print(
        f"Refreshed 4-state status: {n_under:,} underserved (<10 Mb/s, {pop_under:,.0f} res.) | "
        f"{n_imp:,} Potential Improvement Zones (10-25 Mb/s, {pop_imp:,.0f} res.) | "
        f"siting={len(siting_df):,}, imp_siting={len(imp_siting_df):,} ({elapsed:.1f}s)",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    mc = cfg["model"]
    res = int(cfg["grid"]["analysis_resolution"])
    siting_res = int(cfg["grid"]["siting_resolution"])
    thr = float(cfg["labels"]["underserved_kbps"])
    min_tests = int(cfg["labels"]["min_tests"])
    kind = str(mc["target"])
    feats = validate_feature_list(list(mc["features"]), target=kind)
    seed = int(mc["random_state"])

    feat_path = cfg["paths"]["processed"] / f"features_r{res}.parquet"
    t = pd.read_parquet(feat_path)

    # Canonical clean 2025 benchmark labels via gapmap.labels.label_hexes (exact evaluation & live map truth)
    speed_view = pd.DataFrame({
        "h3": t["h3"],
        "download_kbps": t[f"{kind}_download_kbps"],
        "tests": t[f"{kind}_tests"],
    })
    labeled_clean = label_hexes(speed_view, threshold_kbps=thr, min_tests=int(mc["min_tests_train"]))
    non_res_mask = (
        t["is_non_residential"].fillna(False).astype(bool)
        if "is_non_residential" in t.columns
        else pd.Series(False, index=t.index)
    )
    clean_eval_mask = (labeled_clean["status"] != "unmeasured") & (~non_res_mask)

    # Checkpoint A: Optional drift-calibrated 8-quarter panel + Empirical Bayes precision weighting
    # Evaluation ALWAYS remains strictly anchored to clean_eval_mask (2025 >=5 tests, non-OSB) for apples-to-apples CV.
    use_8q_panel = bool(mc.get("use_8q_training_panel", False)) and {
        f"{kind}_download_kbps_8q",
        f"{kind}_tests_8q",
    }.issubset(t.columns)
    use_eb = bool(mc.get("empirical_bayes_weighting", False))
    min_tests_eb = int(mc.get("min_tests_train_eb", mc["min_tests_train"]))

    train_dl_col = f"{kind}_download_kbps_8q" if use_8q_panel else f"{kind}_download_kbps"
    train_tests_col = f"{kind}_tests_8q" if use_8q_panel else f"{kind}_tests"
    min_tests_pool = min_tests_eb if use_eb else int(mc["min_tests_train"])

    if use_8q_panel or (use_eb and min_tests_pool < int(mc["min_tests_train"])):
        pool_mask = (
            (t[train_tests_col].fillna(0) >= min_tests_pool)
            & t[train_dl_col].notna()
            & (t[train_dl_col] > 0)
            & (~non_res_mask)
        )
        # Guarantee every clean 2025 benchmark block is present in the CV pool
        train_mask = pool_mask | clean_eval_mask
    else:
        train_mask = clean_eval_mask

    train = t.loc[train_mask].reset_index(drop=True)
    is_eval = clean_eval_mask.loc[train_mask].to_numpy(dtype=bool)
    n_train_tests = train[train_tests_col].fillna(0).to_numpy(dtype=float)

    # Preserve exact 2025 ground truth on clean_eval_mask rows; use drift-calibrated 8Q elsewhere
    raw_train_dl = np.where(
        is_eval,
        train[f"{kind}_download_kbps"].to_numpy(dtype=float),
        train[train_dl_col].to_numpy(dtype=float),
    )
    y_raw = pd.Series(np.log1p(np.clip(raw_train_dl, 0.0, None)), index=train.index)
    y = y_raw.copy()
    if use_eb and (n_train_tests < 5).any():
        lo_q, hi_q = np.quantile(y_raw.to_numpy(dtype=float), [0.005, 0.995])
        low_n = n_train_tests < 5
        y.iloc[low_n] = np.clip(y.iloc[low_n].to_numpy(dtype=float), lo_q, hi_q)

    y_bin_tr = pd.Series((raw_train_dl < thr).astype(int), index=train.index)
    y_eval = pd.Series(
        np.log1p(train.loc[is_eval, f"{kind}_download_kbps"].to_numpy(dtype=float))
    )
    y_bin_eval = pd.Series(
        (train.loc[is_eval, f"{kind}_download_kbps"].to_numpy(dtype=float) < thr).astype(int)
    )

    X = train[feats]
    reweight_mode = str(mc.get("reweight_mode", "ipw"))
    max_ratio = float(mc.get("reweight_max_ratio", 10.0))

    # Sampling-bias correction: Stabilized Inverse Propensity Weighting (IPW) over inhabited Turkey
    inh_pool_mask = ((t["population"] >= 1.0) | train_mask) & (~non_res_mask)
    inh_pool = t.loc[inh_pool_mask]
    is_meas_pool = train_mask.loc[inh_pool_mask].to_numpy(dtype=bool)
    w_ipw, ipw_diag = inverse_propensity_weights(
        inh_pool[feats], is_meas_pool, power=0.65, min_weight=0.25, max_weight=max_ratio, random_state=seed
    )
    w_pop = population_sample_weights(train["population"], train[train_tests_col], max_ratio=max_ratio)
    w_tests = np.log1p(np.maximum(n_train_tests, 1.0))

    eb_diag: dict[str, object] = {
        "enabled": use_eb,
        "use_8q_training_panel": use_8q_panel,
        "min_tests_train_eb": min_tests_pool,
        "n_train_pool": int(len(train)),
        "n_eval_clean_2025": int(is_eval.sum()),
    }
    w_clf: np.ndarray | None = None
    if reweight_mode == "ipw":
        if use_eb:
            kappa_eb, kappa_info = estimate_sampling_variance_kappa(y, n_train_tests)
            w, w_eb_info = combined_ipw_precision_weights(
                w_ipw, n_train_tests, kappa=kappa_eb, max_weight=max_ratio
            )
            w_clf = n_train_tests / (n_train_tests + max(kappa_eb, 3.0))
            eb_diag.update({"kappa": round(float(kappa_eb), 3), "kappa_info": kappa_info, "weights": w_eb_info})
        else:
            w = w_ipw
    elif reweight_mode == "population":
        w = w_pop
    elif reweight_mode == "tests":
        w = w_tests
    elif reweight_mode == "none":
        w = None
    else:
        raise ValueError(f"Unknown reweight_mode: {reweight_mode!r}")

    groups = spatial_groups(train["h3"], int(cfg["grid"]["cv_block_resolution"]))
    groups_r5 = spatial_groups(train["h3"], 5)
    groups_eval = groups[is_eval]
    params = {**mc["lgbm_params"], "random_state": seed}
    clf_params = {**mc.get("lgbm_clf_params", mc["lgbm_params"]), "random_state": seed}
    n_splits = int(mc["n_splits"])
    kriging_enabled = bool(mc.get("kriging_enabled", True))
    kriging_k = int(mc.get("kriging_neighbors", 16))

    print(
        f"Training pool: {len(train):,} hexes (clean 2025 >= {mc['min_tests_train']} eval={int(is_eval.sum()):,}, "
        f"panel={'8Q-drift-cal' if use_8q_panel else '2025'}, min_tests_pool={min_tests_pool}, EB={use_eb}); "
        f"{len(feats)} features; {len(set(groups)):,} Res-4 blocks; reweight={reweight_mode}",
        flush=True,
    )
    print(f"IPW propensity diagnostics: {ipw_diag}", flush=True)
    if use_eb:
        print(
            f"Empirical Bayes precision weighting: kappa={eb_diag.get('kappa')} | {eb_diag.get('weights')}",
            flush=True,
        )

    # 1) Strict spatial block CV across Pure LightGBM, Stacked Ensemble + Stage-3 PE-GNN/Kriging, XGBoost, RF & median
    # Models train on the full spatial-fold training pool; ALL reported CV metrics score strictly on clean 2025 eval!
    use_stacking = bool(mc.get("ensemble_stacking", False))
    use_chaining = bool(mc.get("cross_target_chaining", False))
    satclip_k = int(mc.get("satclip_pca_components", 0))
    use_spatial_gnn = bool(mc.get("spatial_gnn_enabled", False))
    cat_params = dict(mc.get("catboost_params") or {
        "iterations": 750, "learning_rate": 0.04, "depth": 7, "l2_leaf_reg": 8.0,
    })
    xgb_params = dict(mc.get("xgboost_params") or {
        "n_estimators": 420, "learning_rate": 0.03, "max_depth": 6,
        "min_child_weight": 35.0, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 1.0, "reg_lambda": 6.0,
    })

    # Priority 6: Optional local offline Microsoft SatCLIP-ViT16-L40 embeddings (strictly in-fold PCA during CV!)
    satclip_npy = cfg["paths"]["interim"] / f"satclip_r{res}_f16.npy"
    satclip_h3_p = cfg["paths"]["interim"] / f"satclip_r{res}_h3.parquet"
    use_satclip = satclip_k > 0 and satclip_npy.exists() and satclip_h3_p.exists()
    sat_cols: list[str] = []
    emb_tr_pool: np.ndarray | None = None
    emb_all_mmap: np.ndarray | None = None
    if use_satclip:
        h3_sat = pd.read_parquet(satclip_h3_p)["h3"].astype(str).to_numpy()
        if len(h3_sat) == len(t) and bool((t["h3"].astype(str).to_numpy() == h3_sat).all()):
            emb_all_mmap = np.load(satclip_npy, mmap_mode="r")
            train_global_idx = np.flatnonzero(train_mask.to_numpy(dtype=bool))
            emb_tr_pool = np.asarray(emb_all_mmap[train_global_idx], dtype=np.float32)
            sat_cols = [f"satclip_pc{j + 1:02d}" for j in range(satclip_k)]
            print(
                f"Priority 6 SatCLIP-ViT16-L40 enabled: strictly in-fold PCA-{satclip_k} "
                f"({len(feats)} + {satclip_k} = {len(feats) + satclip_k} model features)",
                flush=True,
            )
        else:
            use_satclip = False
            print("[Warn] SatCLIP index alignment mismatch — skipping SatCLIP PCA.", flush=True)

    model_feats = validate_feature_list(feats + sat_cols, target=kind)

    def _fold_X(tr_idx: np.ndarray, te_idx: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
        Xtr_f = X.iloc[tr_idx].copy()
        Xte_f = X.iloc[te_idx].copy()
        if use_satclip and emb_tr_pool is not None:
            p_tr_s, p_te_s, _, _ = fit_transform_satclip_pca(
                emb_tr_pool[tr_idx], emb_tr_pool[te_idx], n_components=satclip_k, random_state=seed
            )
            for j, col in enumerate(sat_cols):
                Xtr_f[col] = p_tr_s[:, j]
                Xte_f[col] = p_te_s[:, j]
        return Xtr_f, Xte_f

    # Production SatCLIP PCA fitted strictly on training pool -> projected to all 1.72M Res-9 cells
    satclip_diag: dict[str, object] = {"enabled": use_satclip, "n_components": satclip_k if use_satclip else 0}
    if use_satclip and emb_tr_pool is not None and emb_all_mmap is not None:
        p_tr_prod, _, sat_scaler, sat_pca = fit_transform_satclip_pca(
            emb_tr_pool, emb_tr_pool[:2], n_components=satclip_k, random_state=seed
        )
        satclip_diag["explained_variance_ratio_sum"] = round(float(sat_pca.explained_variance_ratio_.sum()), 4)
        X_prod = X.copy()
        for j, col in enumerate(sat_cols):
            X_prod[col] = p_tr_prod[:, j]
        # Project all 1.72M Res-9 cells in clean batches and persist into features_r9.parquet for live What-If/API
        n_all = len(t)
        sat_all_mat = np.empty((n_all, satclip_k), dtype=np.float32)
        for st_i in range(0, n_all, 65_536):
            en_i = min(st_i + 65_536, n_all)
            zb = sat_scaler.transform(np.asarray(emb_all_mmap[st_i:en_i], dtype=np.float32))
            sat_all_mat[st_i:en_i] = sat_pca.transform(zb).astype(np.float32)
        for j, col in enumerate(sat_cols):
            t[col] = np.round(sat_all_mat[:, j], 5)
        t.to_parquet(feat_path, index=False)
        print(
            f"Projected production SatCLIP PCA-{satclip_k} (var={satclip_diag['explained_variance_ratio_sum']:.3f}) "
            f"onto {n_all:,} Res-9 cells -> updated {feat_path.name}",
            flush=True,
        )
    else:
        X_prod = X

    baselines = spatial_cv_baselines(
        X, y, groups, params, n_splits=n_splits, sample_weight=w, random_state=seed
    )
    oof_lgb = baselines["lightgbm"]
    oof_lgb_pop = oof_predictions(X, y, groups, params, n_splits=n_splits, sample_weight=w_pop)
    oof_lgb_testw = oof_predictions(X, y, groups, params, n_splits=n_splits, sample_weight=w_tests)

    phys_feats = [f for f in feats if not f.startswith("mobile_")]
    oof_lgb_phys = (
        oof_predictions(train[phys_feats], y, groups, params, n_splits=n_splits, sample_weight=w)
        if len(phys_feats) < len(feats)
        else oof_lgb
    )

    lat_arr = train["lat"].to_numpy(dtype=float)
    lon_arr = train["lon"].to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    phys_tr = extract_terrain_node_features(train) if use_spatial_gnn else None
    splits_r4 = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    splits_r5 = list(GroupKFold(n_splits=n_splits).split(X, y, groups_r5))

    # Auxiliary Network Latency Regressor trained first so OOF log-latency feeds Stage-2b cross-target stacking
    lat_col = f"{kind}_latency_ms"
    lat_valid = (
        is_eval
        & train[lat_col].notna().to_numpy()
        & (train[lat_col] > 0).to_numpy()
        & (train[lat_col] <= 400.0).to_numpy()
    )
    lat_params = {
        "n_estimators": 160, "learning_rate": 0.04, "num_leaves": 20, "max_depth": 5,
        "min_child_samples": 60, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "reg_alpha": 1.0, "reg_lambda": 5.0, "random_state": seed,
    }
    lat_X = X_prod.loc[lat_valid, model_feats]
    lat_y = np.log1p(train.loc[lat_valid, lat_col].astype(float))
    oof_lat_all = np.full(len(train), np.nan, dtype=float)
    for tr, te in splits_r4:
        Xtr_f, Xte_f = _fold_X(tr, te)
        tr_l_m = lat_valid[tr]
        lm = fit(Xtr_f.iloc[tr_l_m], np.log1p(train.iloc[tr[tr_l_m]][lat_col].astype(float)), lat_params)
        oof_lat_all[te] = lm.predict(Xte_f)
    oof_lat = oof_lat_all[lat_valid]
    lat_mae_ms = float(mean_absolute_error(np.expm1(lat_y), np.expm1(oof_lat)))
    lat_r2 = float(r2_score(lat_y, oof_lat))
    lat_model = fit(lat_X, lat_y, lat_params)
    print(f"Auxiliary Latency Regressor spatial CV: MAE={lat_mae_ms:.1f} ms, R²_log={lat_r2:.3f}", flush=True)

    ensemble_summary: dict[str, object] = {
        "enabled": use_stacking,
        "cross_target_chaining": use_chaining,
        "satclip_pca": satclip_diag,
    }
    oof_cat = np.full(len(y), np.nan, dtype=float)
    oof_xgb_tuned = np.full(len(y), np.nan, dtype=float)
    stack_weights: dict[str, float] = {"lgb": 1.0}
    stage3_blend_weights: dict[str, float] = {"krige": 1.0, "gnn": 0.0}

    if use_stacking:
        tr_preds_r4: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        oof_lgb_st = np.full(len(y), np.nan, dtype=float)
        for tr, te in splits_r4:
            sw_tr = None if w is None else w[tr]
            Xtr_f, Xte_f = _fold_X(tr, te)
            m_l = fit(Xtr_f, pd.Series(y_arr[tr]), params, sample_weight=sw_tr)
            m_c = fit_catboost_regressor(Xtr_f, y_arr[tr], sample_weight=sw_tr, random_state=seed, **cat_params)
            m_x = fit_xgboost_regressor(Xtr_f, y_arr[tr], sample_weight=sw_tr, random_state=seed, **xgb_params)
            oof_lgb_st[te] = m_l.predict(Xte_f)
            oof_cat[te] = m_c.predict(Xte_f)
            oof_xgb_tuned[te] = m_x.predict(Xte_f)
            tr_preds_r4.append((tr, te, m_l.predict(Xtr_f), m_c.predict(Xtr_f), m_x.predict(Xtr_f)))

        oof_struct_r4 = np.full(len(y), np.nan, dtype=float)
        delta_kr_r4 = np.zeros(len(y), dtype=float)
        delta_gnn_r4 = np.zeros(len(y), dtype=float)
        for fi, (tr, te, pl_tr, pc_tr, px_tr) in enumerate(tr_preds_r4):
            tr_e = tr[is_eval[tr]] if is_eval[tr].sum() > 100 else tr
            w3, _ = fit_simplex_meta_weights(
                {"lgb": oof_lgb_st[tr_e], "cat": oof_cat[tr_e], "xgb": oof_xgb_tuned[tr_e]},
                y_arr[tr_e], fit_intercept=False,
            )
            p_te = w3["lgb"] * oof_lgb_st[te] + w3["cat"] * oof_cat[te] + w3["xgb"] * oof_xgb_tuned[te]
            p_tr_in = w3["lgb"] * pl_tr + w3["cat"] * pc_tr + w3["xgb"] * px_tr
            oof_struct_r4[te] = p_te
            res_tr = y_arr[tr] - p_tr_in
            if kriging_enabled:
                kr = LocalMaternKriging(k_neighbors=kriging_k).fit(lat_arr[tr], lon_arr[tr], res_tr)
                delta_kr_r4[te] = kr.predict(lat_arr[te], lon_arr[te])
            if use_spatial_gnn and phys_tr is not None:
                gnn_f = TerrainResidualGNN(TerrainGraphConfig(
                    k_neighbors=kriging_k, max_dist_km=45.0, hidden_dim=32,
                    epochs=45, batch_size=4096, lr=4e-3, weight_decay=2e-3, random_state=seed + fi,
                ))
                gnn_f.fit(
                    lat_arr[tr], lon_arr[tr], res_tr, phys_tr[tr],
                    sample_weight=None if w is None else w[tr],
                )
                delta_gnn_r4[te] = gnn_f.predict(lat_arr[te], lon_arr[te], phys_tr[te])

        if use_spatial_gnn and kriging_enabled:
            oof_hybrid_r4 = np.full(len(y), np.nan, dtype=float)
            for tr, te in splits_r4:
                tr_e = tr[is_eval[tr]] if is_eval[tr].sum() > 100 else tr
                wb, _ = fit_simplex_meta_weights(
                    {"krige": oof_struct_r4[tr_e] + delta_kr_r4[tr_e], "gnn": oof_struct_r4[tr_e] + delta_gnn_r4[tr_e]},
                    y_arr[tr_e], fit_intercept=False,
                )
                oof_hybrid_r4[te] = oof_struct_r4[te] + wb["krige"] * delta_kr_r4[te] + wb["gnn"] * delta_gnn_r4[te]
            stage3_blend_weights, _ = fit_simplex_meta_weights(
                {
                    "krige": oof_struct_r4[is_eval] + delta_kr_r4[is_eval],
                    "gnn": oof_struct_r4[is_eval] + delta_gnn_r4[is_eval],
                },
                y_arr[is_eval],
                fit_intercept=False,
            )
            print(f"Stage-3 OOF Kriging + PE-GNN blend weights: {stage3_blend_weights}", flush=True)
        elif use_spatial_gnn:
            oof_hybrid_r4 = oof_struct_r4 + delta_gnn_r4
            stage3_blend_weights = {"krige": 0.0, "gnn": 1.0}
        elif kriging_enabled:
            oof_hybrid_r4 = oof_struct_r4 + delta_kr_r4
            stage3_blend_weights = {"krige": 1.0, "gnn": 0.0}
        else:
            oof_hybrid_r4 = oof_struct_r4
            stage3_blend_weights = {"krige": 0.0, "gnn": 0.0}

        # Fit final simplex meta-weights strictly on clean-2025 OOF predictions
        stack_weights, _ = fit_simplex_meta_weights(
            {"lgb": oof_lgb_st[is_eval], "cat": oof_cat[is_eval], "xgb": oof_xgb_tuned[is_eval]},
            y_arr[is_eval], fit_intercept=False,
        )
        print(f"Stage-2a Stacked Regressor OOF simplex weights: {stack_weights}", flush=True)

        # Res-5 near-measured Hybrid CV on Stack3 + Stage-3 PE-GNN/Kriging
        oof_lgb_r5 = np.full(len(y), np.nan, dtype=float)
        oof_hybrid_r5 = np.full(len(y), np.nan, dtype=float)
        for fi, (tr, te) in enumerate(splits_r5):
            sw_tr = None if w is None else w[tr]
            Xtr_f, Xte_f = _fold_X(tr, te)
            m_l = fit(Xtr_f, pd.Series(y_arr[tr]), params, sample_weight=sw_tr)
            m_c = fit_catboost_regressor(Xtr_f, y_arr[tr], sample_weight=sw_tr, random_state=seed, **cat_params)
            m_x = fit_xgboost_regressor(Xtr_f, y_arr[tr], sample_weight=sw_tr, random_state=seed, **xgb_params)
            p_te = (
                stack_weights["lgb"] * m_l.predict(Xte_f)
                + stack_weights["cat"] * m_c.predict(Xte_f)
                + stack_weights["xgb"] * m_x.predict(Xte_f)
            )
            p_tr = (
                stack_weights["lgb"] * m_l.predict(Xtr_f)
                + stack_weights["cat"] * m_c.predict(Xtr_f)
                + stack_weights["xgb"] * m_x.predict(Xtr_f)
            )
            oof_lgb_r5[te] = p_te
            res_tr5 = y_arr[tr] - p_tr
            if kriging_enabled:
                kr5 = LocalMaternKriging(k_neighbors=kriging_k).fit(lat_arr[tr], lon_arr[tr], res_tr5)
                dk5 = kr5.predict(lat_arr[te], lon_arr[te])
            else:
                dk5 = np.zeros(len(te), dtype=float)
            if use_spatial_gnn and phys_tr is not None:
                gnn5 = TerrainResidualGNN(TerrainGraphConfig(
                    k_neighbors=kriging_k, max_dist_km=45.0, hidden_dim=32,
                    epochs=45, batch_size=4096, lr=4e-3, weight_decay=2e-3, random_state=seed + fi,
                ))
                gnn5.fit(lat_arr[tr], lon_arr[tr], res_tr5, phys_tr[tr], sample_weight=sw_tr)
                dg5 = gnn5.predict(lat_arr[te], lon_arr[te], phys_tr[te])
            else:
                dg5 = np.zeros(len(te), dtype=float)
            oof_hybrid_r5[te] = p_te + stage3_blend_weights["krige"] * dk5 + stage3_blend_weights["gnn"] * dg5
        ensemble_summary["reg_simplex_weights"] = stack_weights
        ensemble_summary["reg_members"] = ["lgb", "cat", "xgb"]
    else:
        oof_struct_r4 = oof_lgb
        if kriging_enabled:
            _, oof_hybrid_r4, _ = oof_hybrid_kriging_predictions(
                X, y, train["lat"], train["lon"], groups, params,
                n_splits=n_splits, sample_weight=w, k_neighbors=kriging_k,
            )
            oof_lgb_r5, oof_hybrid_r5, _ = oof_hybrid_kriging_predictions(
                X, y, train["lat"], train["lon"], groups_r5, params,
                n_splits=n_splits, sample_weight=w, k_neighbors=kriging_k,
            )
        else:
            oof_hybrid_r4 = oof_lgb
            oof_lgb_r5 = oof_lgb
            oof_hybrid_r5 = oof_lgb

    # Stage-2b Calibrated Deficit Classifiers (<10 Mb/s ITU & <25 Mb/s Fast-Broadband)
    fast_thr = float((cfg.get("improvement") or {}).get("fast_broadband_kbps", 25_000.0))
    y_bin25_tr = pd.Series((raw_train_dl < fast_thr).astype(int), index=train.index)
    y_bin25_eval = pd.Series((train.loc[is_eval, f"{kind}_download_kbps"].to_numpy(dtype=float) < fast_thr).astype(int))

    if use_stacking:
        p10_oof = {k: np.full(len(y), np.nan, dtype=float) for k in ("lgb", "cat", "xgb")}
        p25_oof = {k: np.full(len(y), np.nan, dtype=float) for k in ("lgb", "cat", "xgb")}
        for tr, te in splits_r4:
            sw_c = None if w_clf is None else w_clf[tr]
            Xtr, Xte = _fold_X(tr, te)
            y10_tr_f, y25_tr_f = y_bin_tr.iloc[tr], y_bin25_tr.iloc[tr]
            p10_oof["lgb"][te] = fit_classifier(Xtr, y10_tr_f, clf_params, sample_weight=sw_c).predict_proba(Xte)[:, 1]
            p25_oof["lgb"][te] = fit_classifier(Xtr, y25_tr_f, clf_params, sample_weight=sw_c).predict_proba(Xte)[:, 1]
            c10_cb = fit_catboost_classifier(Xtr, y10_tr_f, sample_weight=sw_c, random_state=seed)
            c25_cb = fit_catboost_classifier(Xtr, y25_tr_f, sample_weight=sw_c, random_state=seed)
            p10_oof["cat"][te] = c10_cb.predict_proba(Xte)[:, 1]
            p25_oof["cat"][te] = c25_cb.predict_proba(Xte)[:, 1]
            c10_xg = fit_xgboost_classifier(Xtr, y10_tr_f, sample_weight=sw_c, random_state=seed)
            c25_xg = fit_xgboost_classifier(Xtr, y25_tr_f, sample_weight=sw_c, random_state=seed)
            p10_oof["xgb"][te] = c10_xg.predict_proba(Xte)[:, 1]
            p25_oof["xgb"][te] = c25_xg.predict_proba(Xte)[:, 1]

        aux_eval_dict = (
            {"pred_log_speed": oof_struct_r4[is_eval], "pred_log_latency": oof_lat_all[is_eval]}
            if use_chaining
            else None
        )
        p10_e = {k: v[is_eval] for k, v in p10_oof.items()}
        p25_e = {k: v[is_eval] for k, v in p25_oof.items()}

        def _oof_l2_proba(pe: dict[str, np.ndarray], ye: np.ndarray) -> np.ndarray:
            out_p = np.full(len(ye), np.nan, dtype=float)
            for tr_e, te_e in GroupKFold(n_splits=n_splits).split(ye[:, None], ye, groups_eval):
                aux_tr = None if aux_eval_dict is None else {k: v[tr_e] for k, v in aux_eval_dict.items()}
                c_w, c_b, aux_c, aux_st, _ = EnsembleClassifierWrapper.fit_level2_meta(
                    {k: v[tr_e] for k, v in pe.items()}, ye[tr_e], aux_oof=aux_tr, C=1.0
                )
                z = np.full(len(te_e), c_b, dtype=float)
                for k, wv in c_w.items():
                    pc = np.clip(pe[k][te_e], 1e-6, 1.0 - 1e-6)
                    z += wv * np.log(pc / (1.0 - pc))
                if aux_eval_dict is not None:
                    for col, ac in aux_c.items():
                        mu, sd = aux_st[col]
                        val = np.nan_to_num(aux_eval_dict[col][te_e], nan=mu)
                        z += ac * ((val - mu) / max(sd, 1e-6))
                out_p[te_e] = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return out_p

        oof_prob_raw = p10_e["lgb"]
        oof_prob_final = _oof_l2_proba(p10_e, y_bin_eval.to_numpy())
        oof_prob_platt = oof_prob_final
        oof_prob_iso = oof_isotonic_calibrated_proba(y_bin_eval, oof_prob_raw, groups_eval, n_splits=n_splits)
        brier_raw = float(brier_score_loss(y_bin_eval, oof_prob_raw))
        brier_platt = float(brier_score_loss(y_bin_eval, oof_prob_final))
        brier_iso = float(brier_score_loss(y_bin_eval, oof_prob_iso))
        ece_raw = expected_calibration_error(y_bin_eval, oof_prob_raw)
        ece_platt = expected_calibration_error(y_bin_eval, oof_prob_final)
        ece_iso = expected_calibration_error(y_bin_eval, oof_prob_iso)
        use_platt = False  # Self-calibrated inside EnsembleClassifierWrapper

        oof_prob25_final = _oof_l2_proba(p25_e, y_bin25_eval.to_numpy())
        brier25_raw = float(brier_score_loss(y_bin25_eval, p25_e["lgb"]))
        brier25_l2 = float(brier_score_loss(y_bin25_eval, oof_prob25_final))
        ece25_raw = expected_calibration_error(y_bin25_eval, p25_e["lgb"])
        ece25_l2 = expected_calibration_error(y_bin25_eval, oof_prob25_final)
        roc_25 = float(roc_auc_score(y_bin25_eval, oof_prob25_final))
        pr_25 = float(average_precision_score(y_bin25_eval, oof_prob25_final))
        fast_cv_summary = {
            "threshold_kbps": float(fast_thr),
            "positive_count": int(y_bin25_eval.sum()),
            "positive_rate": round(float(y_bin25_eval.mean()), 4),
            "roc_auc": round(roc_25, 4),
            "pr_auc": round(pr_25, 4),
            "brier_raw": round(brier25_raw, 4),
            "brier_platt": round(brier25_l2, 4),
            "ece_raw": round(ece25_raw, 4),
            "ece_platt": round(ece25_l2, 4),
            "method": "level2_cross_target_logit_stack" if use_chaining else "simplex_logit_stack",
        }
        print(
            f"Fast-Broadband (<{fast_thr/1000:.0f} Mb/s) Stacked Classifier spatial CV: "
            f"ROC-AUC={roc_25:.4f}, PR-AUC={pr_25:.4f}, Brier={brier25_l2:.4f}, ECE={ece25_l2:.4f}",
            flush=True,
        )
    else:
        oof_prob_raw_all = oof_classifier_proba(X, y_bin_tr, groups, clf_params, n_splits=n_splits, sample_weight=w_clf)
        oof_prob_raw = oof_prob_raw_all[is_eval]
        oof_prob_platt = oof_platt_calibrated_proba(y_bin_eval, oof_prob_raw, groups_eval, n_splits=n_splits)
        oof_prob_iso = oof_isotonic_calibrated_proba(y_bin_eval, oof_prob_raw, groups_eval, n_splits=n_splits)
        brier_raw = float(brier_score_loss(y_bin_eval, oof_prob_raw))
        brier_platt = float(brier_score_loss(y_bin_eval, oof_prob_platt))
        brier_iso = float(brier_score_loss(y_bin_eval, oof_prob_iso))
        ece_raw = expected_calibration_error(y_bin_eval, oof_prob_raw)
        ece_platt = expected_calibration_error(y_bin_eval, oof_prob_platt)
        ece_iso = expected_calibration_error(y_bin_eval, oof_prob_iso)
        use_platt = brier_platt <= brier_raw + 0.0005
        oof_prob_final = oof_prob_platt if use_platt else oof_prob_raw

    min_prec = float(mc.get("min_clf_precision", 0.30))
    prob_thr = tune_probability_threshold(y_bin_eval, oof_prob_final, min_precision=min_prec)

    # Split Conformalized Quantile Regression (CQR) calibrated strictly on clean 2025 spatial holdouts
    _, _, q_conf_log, cqr_diag = oof_conformal_quantiles(
        X_prod, y, groups, params, alphas=(0.10, 0.90), n_splits=n_splits, sample_weight=w, eval_mask=is_eval
    )
    cal_method_str = (
        ("level2_cross_target_logit_stack" if use_chaining else "simplex_logit_stack")
        if use_stacking
        else ("platt_sigmoid" if use_platt else "raw")
    )
    print(
        f"Calibration: Brier raw={brier_raw:.4f} | stack/platt={brier_platt:.4f} | iso={brier_iso:.4f} || "
        f"ECE raw={ece_raw:.4f} | stack/platt={ece_platt:.4f} | iso={ece_iso:.4f} (active={cal_method_str})",
        flush=True,
    )
    print(f"CQR 80% spatial-holdout coverage: {cqr_diag}", flush=True)

    # Random CV (optimistic leakage reference, evaluated on clean 2025 subset)
    rnd = np.full(len(y), np.nan)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X_prod):
        sw = None if w is None else w[tr]
        rnd[te] = fit(X_prod.iloc[tr], y.iloc[tr], params, sw).predict(X_prod.iloc[te])

    # Slice all OOF predictions strictly to clean 2025 >=5 holdout benchmark (`is_eval`)
    if use_stacking and use_spatial_gnn:
        primary_label = f"spatial CV Res-4 (Hybrid Stack3+PE-GNN+Kriging, {reweight_mode})"
    elif use_stacking:
        primary_label = f"spatial CV Res-4 (Hybrid Stack3+Kriging, {reweight_mode})"
    else:
        primary_label = f"spatial CV Res-4 (Hybrid LightGBM+Kriging, {reweight_mode})"
    rows = {
        primary_label: speed_metrics(y_eval, oof_hybrid_r4[is_eval], thr, oof_prob_final, prob_thr),
    }
    if use_stacking:
        rows[f"spatial CV Res-4 (Stack3 LGB+Cat+XGB structural, {reweight_mode})"] = speed_metrics(
            y_eval, oof_struct_r4[is_eval], thr, oof_prob_final, prob_thr
        )
        rows["spatial CV Res-4 (CatBoost, structural)"] = speed_metrics(y_eval, oof_cat[is_eval], thr)
        rows["spatial CV Res-4 (XGBoost tuned, structural)"] = speed_metrics(y_eval, oof_xgb_tuned[is_eval], thr)
    rows.update({
        f"spatial CV Res-4 (LightGBM, {reweight_mode}-weighted)": speed_metrics(
            y_eval, oof_lgb[is_eval], thr, oof_prob_final, prob_thr
        ),
        "spatial CV Res-5 (Hybrid near-measured)": speed_metrics(y_eval, oof_hybrid_r5[is_eval], thr),
        "spatial CV Res-5 (structural only)": speed_metrics(y_eval, oof_lgb_r5[is_eval], thr),
        "spatial CV Res-4 (LightGBM, population-weighted)": speed_metrics(y_eval, oof_lgb_pop[is_eval], thr),
        "spatial CV Res-4 (LightGBM, structural EO/RF/OSM only)": speed_metrics(y_eval, oof_lgb_phys[is_eval], thr),
        "spatial CV Res-4 (LightGBM, test-weighted)": speed_metrics(y_eval, oof_lgb_testw[is_eval], thr),
        "spatial CV Res-4 (XGBoost)": speed_metrics(y_eval, baselines["xgboost"][is_eval], thr),
        "spatial CV Res-4 (Random Forest)": speed_metrics(y_eval, baselines["random_forest"][is_eval], thr),
        "random CV (LightGBM, optimistic)": speed_metrics(y_eval, rnd[is_eval], thr),
        "baseline (median)": speed_metrics(y_eval, baselines["median"][is_eval], thr),
    })
    eval_df_view = train.loc[is_eval]
    rural = (eval_df_view["pop_density_km2"] < eval_df_view["pop_density_km2"].quantile(0.25)).to_numpy()
    mtn = (eval_df_view["slope_deg"].fillna(0.0) > 8.0).to_numpy()
    east = (eval_df_view["lon"].to_numpy(dtype=float) >= 38.0)
    rows["spatial CV Res-4, lowest-density 25% (Hybrid)"] = speed_metrics(
        y_eval[rural], oof_hybrid_r4[is_eval][rural], thr, oof_prob_final[rural], prob_thr
    )
    rows["spatial CV Res-4, lowest-density 25% (Pure LGBM)"] = speed_metrics(
        y_eval[rural], oof_lgb[is_eval][rural], thr, oof_prob_final[rural], prob_thr
    )
    rows["spatial CV Res-4, mountainous slope>8 (Hybrid)"] = speed_metrics(
        y_eval[mtn], oof_hybrid_r4[is_eval][mtn], thr, oof_prob_final[mtn], prob_thr
    )
    rows["spatial CV Res-4, East/SE Anatolia lon>=38 (Hybrid)"] = speed_metrics(
        y_eval[east], oof_hybrid_r4[is_eval][east], thr, oof_prob_final[east], prob_thr
    )
    report = pd.DataFrame(rows).T
    pd.set_option("display.width", 190)
    print(f"\nTuned spatial-OOF classifier threshold: {prob_thr:.3f}")
    print("\n", report.round(3).to_string())
    processed_dir = cfg["paths"]["processed"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(processed_dir / "cv_report.csv")

    # 2) Final production models -> save versioned artifact bundle
    q_models = fit_quantiles(X_prod, y, params, alphas=(0.10, 0.90), sample_weight=w)
    models_dir = cfg["paths"]["models"]
    models_dir.mkdir(parents=True, exist_ok=True)

    if use_stacking:
        reg_lgb = fit(X_prod, y, params, w)
        reg_cat = fit_catboost_regressor(X_prod, y_arr, sample_weight=w, random_state=seed, **cat_params)
        reg_xgb = fit_xgboost_regressor(X_prod, y_arr, sample_weight=w, random_state=seed, **xgb_params)
        reg_model: Any = EnsembleRegressorWrapper(
            models={"lgb": reg_lgb, "cat": reg_cat, "xgb": reg_xgb},
            weights=stack_weights,
            intercept=0.0,
            features=model_feats,
        )

        # Fit Level-2 meta-stackers strictly on clean-2025 OOF scores
        c10_coef, c10_b, c10_aux_c, c10_aux_st, c10_sw = EnsembleClassifierWrapper.fit_level2_meta(
            p10_e, y_bin_eval.to_numpy(), aux_oof=aux_eval_dict, C=1.0
        )
        c25_coef, c25_b, c25_aux_c, c25_aux_st, c25_sw = EnsembleClassifierWrapper.fit_level2_meta(
            p25_e, y_bin25_eval.to_numpy(), aux_oof=aux_eval_dict, C=1.0
        )
        aux_prod_models = {"pred_log_speed": reg_model, "pred_log_latency": lat_model} if use_chaining else {}
        clf_model: Any = EnsembleClassifierWrapper(
            models={
                "lgb": fit_classifier(X_prod, y_bin_tr, clf_params, sample_weight=w_clf),
                "cat": fit_catboost_classifier(X_prod, y_bin_tr, sample_weight=w_clf, random_state=seed),
                "xgb": fit_xgboost_classifier(X_prod, y_bin_tr, sample_weight=w_clf, random_state=seed),
            },
            coef=c10_coef,
            intercept=c10_b,
            features=model_feats,
            aux_models=aux_prod_models,
            meta_aux_coef=c10_aux_c,
            meta_aux_stats=c10_aux_st,
        )
        clf25_model: Any = EnsembleClassifierWrapper(
            models={
                "lgb": fit_classifier(X_prod, y_bin25_tr, clf_params, sample_weight=w_clf),
                "cat": fit_catboost_classifier(X_prod, y_bin25_tr, sample_weight=w_clf, random_state=seed),
                "xgb": fit_xgboost_classifier(X_prod, y_bin25_tr, sample_weight=w_clf, random_state=seed),
            },
            coef=c25_coef,
            intercept=c25_b,
            features=model_feats,
            aux_models=aux_prod_models,
            meta_aux_coef=c25_aux_c,
            meta_aux_stats=c25_aux_st,
        )
        ensemble_summary["clf10_meta"] = {
            "simplex_weights": c10_sw, "coef": c10_coef, "intercept": c10_b, "aux_coef": c10_aux_c
        }
        ensemble_summary["clf25_meta"] = {
            "simplex_weights": c25_sw, "coef": c25_coef, "intercept": c25_b, "aux_coef": c25_aux_c
        }

        reg_path = reg_model.save(models_dir, prefix=f"stack_{kind}_reg")
        clf_path = clf_model.save(models_dir, prefix=f"stack_{kind}_clf")
        clf25_path = clf25_model.save(models_dir, prefix=f"stack_{kind}_clf25")
        model_files = {
            "reg_mean": reg_path.name,
            "reg_p10": f"lgbm_{kind}_q10.txt",
            "reg_p90": f"lgbm_{kind}_q90.txt",
            "clf_underserved": clf_path.name,
            "clf_fast_gap": clf25_path.name,
            "reg_latency": f"lgbm_{kind}_lat.txt",
        }
        save_booster(q_models[0.10], models_dir / model_files["reg_p10"])
        save_booster(q_models[0.90], models_dir / model_files["reg_p90"])
        save_booster(lat_model, models_dir / model_files["reg_latency"])
        cal_fname = ""
        cal25_fname = ""
        platt_cal = None
        platt25_cal = None
        use_platt25 = False
        imp = reg_model.feature_importance_gain()
        print("\nStacked Ensemble weighted feature importance (gain, %):\n", imp.round(1).to_string())
    else:
        reg_model = fit(X_prod, y, params, w)
        clf_model = fit_classifier(X_prod, y_bin_tr, clf_params, sample_weight=w_clf)
        platt_cal = PlattProbabilityCalibrator().fit(oof_prob_raw, y_bin_eval)
        clf25_model, platt25_cal, use_platt25, fast_cv_summary = _train_fast_broadband_classifier(
            X_prod,
            pd.Series(raw_train_dl, index=train.index),
            groups,
            clf_params,
            fast_thr_kbps=fast_thr,
            n_splits=n_splits,
            sample_weight=w_clf,
            eval_mask=is_eval,
            eval_download_kbps=train.loc[is_eval, f"{kind}_download_kbps"],
        )
        model_files = {
            "reg_mean": f"lgbm_{kind}_reg.txt",
            "reg_p10": f"lgbm_{kind}_q10.txt",
            "reg_p90": f"lgbm_{kind}_q90.txt",
            "clf_underserved": f"lgbm_{kind}_clf.txt",
            "clf_fast_gap": f"lgbm_{kind}_clf25.txt",
            "reg_latency": f"lgbm_{kind}_lat.txt",
        }
        save_booster(reg_model, models_dir / model_files["reg_mean"])
        save_booster(q_models[0.10], models_dir / model_files["reg_p10"])
        save_booster(q_models[0.90], models_dir / model_files["reg_p90"])
        save_booster(clf_model, models_dir / model_files["clf_underserved"])
        save_booster(clf25_model, models_dir / model_files["clf_fast_gap"])
        save_booster(lat_model, models_dir / model_files["reg_latency"])
        cal_fname = "calibrator_clf.json" if use_platt else ""
        if use_platt:
            platt_cal.save(models_dir / cal_fname)
        cal25_fname = "calibrator_clf25.json" if use_platt25 else ""
        if use_platt25:
            platt25_cal.save(models_dir / cal25_fname)
        imp = pd.Series(reg_model.booster_.feature_importance("gain"), index=model_feats).sort_values(ascending=False)
        print("\nFeature importance (gain, %):\n", (100 * imp / imp.sum()).round(1).to_string())

    # Fit production Stage-3 Spatial Layer: Matérn-3/2 Kriging + optional Terrain-Aware Residual PE-GNN
    oof_residuals = y_arr - oof_struct_r4
    kriging_model = LocalMaternKriging(k_neighbors=kriging_k).fit(
        lat_arr,
        lon_arr,
        oof_residuals,
    )
    krige_params_dict = kriging_model.params_.to_dict() if kriging_model.params_ else {}
    print(f"Fitted Matérn-3/2 variogram on OOF residuals: {krige_params_dict}", flush=True)

    pegnn_model: TerrainResidualGNN | None = None
    pegnn_fname = ""
    if use_spatial_gnn and phys_tr is not None:
        pegnn_model = TerrainResidualGNN(TerrainGraphConfig(
            k_neighbors=kriging_k, max_dist_km=45.0, hidden_dim=32,
            epochs=45, batch_size=4096, lr=4e-3, weight_decay=2e-3, random_state=seed,
        ))
        pegnn_model.fit(lat_arr, lon_arr, oof_residuals, phys_tr, sample_weight=w)
        pegnn_fname = f"terrain_pegnn_{kind}.pt"
        pegnn_model.save(models_dir / pegnn_fname)
        print(
            f"Fitted production Terrain-Aware PE-GNN ({pegnn_fname}): {pegnn_model.learned_decay_summary()}",
            flush=True,
        )
    ensemble_summary["stage3_spatial_layer"] = {
        "gnn_enabled": bool(pegnn_model is not None),
        "krige_weight": round(float(stage3_blend_weights.get("krige", 1.0)), 4),
        "gnn_weight": round(float(stage3_blend_weights.get("gnn", 0.0)), 4),
        "pegnn_file": pegnn_fname,
        "learned_decays": pegnn_model.learned_decay_summary() if pegnn_model is not None else {},
    }

    # 3) Full-country Hybrid Spatial inference + CQR intervals + Calibrated probabilities
    X_all = t[model_feats]
    pred_struct_log = np.asarray(reg_model.predict(X_all), dtype=float)
    q10_struct_log = np.asarray(q_models[0.10].predict(X_all), dtype=float)
    q90_struct_log = np.asarray(q_models[0.90].predict(X_all), dtype=float)
    pred_lat_log_all = np.asarray(lat_model.predict(X_all), dtype=float)

    if kriging_enabled:
        krige_raw_adj, krige_std = kriging_model.predict(
            t["lat"].to_numpy(dtype=float),
            t["lon"].to_numpy(dtype=float),
            return_std=True,
        )
    else:
        krige_raw_adj = np.zeros(len(t), dtype=float)
        krige_std = np.zeros(len(t), dtype=float)

    if pegnn_model is not None:
        phys_all = extract_terrain_node_features(t)
        gnn_raw_adj = pegnn_model.predict(
            t["lat"].to_numpy(dtype=float),
            t["lon"].to_numpy(dtype=float),
            phys_all,
            batch_size=32_768,
        )
        krige_adj = (
            float(stage3_blend_weights["krige"]) * krige_raw_adj
            + float(stage3_blend_weights["gnn"]) * gnn_raw_adj
        )
    else:
        krige_adj = krige_raw_adj

    pred_hybrid_log = pred_struct_log + krige_adj
    p10_cqr_log, p90_cqr_log = apply_conformal_intervals(
        q10_struct_log + krige_adj,
        q90_struct_log + krige_adj,
        q_conf_log,
        point_pred=pred_hybrid_log,
    )
    pred_mean = np.clip(np.expm1(pred_hybrid_log), 0.0, None)
    pred_p10 = np.clip(np.expm1(p10_cqr_log), 0.0, None)
    pred_p90 = np.clip(np.expm1(p90_cqr_log), 0.0, None)
    pred_p10 = np.minimum(pred_p10, pred_mean)
    pred_p90 = np.maximum(pred_p90, pred_mean)

    if use_stacking:
        aux_all = (
            {"pred_log_speed": pred_struct_log, "pred_log_latency": pred_lat_log_all}
            if use_chaining
            else None
        )
        pred_prob = np.clip(clf_model.predict_proba(X_all, aux_values=aux_all)[:, 1], 0.0, 1.0)
        pred_prob25 = np.clip(clf25_model.predict_proba(X_all, aux_values=aux_all)[:, 1], 0.0, 1.0)
    else:
        raw_prob = np.clip(clf_model.predict_proba(X_all)[:, 1], 0.0, 1.0)
        pred_prob = platt_cal.transform(raw_prob) if (use_platt and platt_cal is not None) else raw_prob
        raw_prob25 = np.clip(clf25_model.predict_proba(X_all)[:, 1], 0.0, 1.0)
        pred_prob25 = platt25_cal.transform(raw_prob25) if (use_platt25 and platt25_cal is not None) else raw_prob25

    # Unified 3-tier Network Latency (Fixed observed -> Mobile observed -> Auxiliary LightGBM est.)
    pred_lat_all = np.clip(np.expm1(pred_lat_log_all), 8.0, 200.0)
    measured = (t[f"{kind}_tests"] >= min_tests) & t[f"{kind}_download_kbps"].notna()
    obs_fixed_lat = t[lat_col].to_numpy(dtype=float) if lat_col in t.columns else np.full(len(t), np.nan)
    obs_mob_lat = (
        t["mobile_latency_ms"].to_numpy(dtype=float)
        if "mobile_latency_ms" in t.columns
        else np.full(len(t), np.nan)
    )
    has_fixed_lat = measured.to_numpy(dtype=bool) & np.isfinite(obs_fixed_lat) & (obs_fixed_lat > 0)
    has_mob_lat = (~has_fixed_lat) & np.isfinite(obs_mob_lat) & (obs_mob_lat > 0)
    net_lat_ms = np.where(has_fixed_lat, obs_fixed_lat, np.where(has_mob_lat, obs_mob_lat, pred_lat_all))
    net_lat_src = np.where(has_fixed_lat, "Fixed", np.where(has_mob_lat, "Mobile", "Est."))

    t["pred_download_kbps"] = np.round(pred_mean, 1)
    t["pred_p10_kbps"] = np.round(pred_p10, 1)
    t["pred_p90_kbps"] = np.round(pred_p90, 1)
    t["kriging_delta_log"] = np.round(krige_adj, 4)
    t["kriging_std_log"] = np.round(krige_std, 4)
    t["network_latency_ms"] = np.round(net_lat_ms, 1)
    t["latency_source"] = net_lat_src
    t["underserved_prob"] = np.round(pred_prob, 4)
    t["fast_broadband_gap_prob"] = np.round(pred_prob25, 4)
    t["measured"] = measured.astype(bool)

    pred_cols = [
        "h3", "lat", "lon", "population", "population_k1", "measured", f"{kind}_tests", f"{kind}_download_kbps",
        "pred_download_kbps", "pred_p10_kbps", "pred_p90_kbps", "kriging_delta_log", "kriging_std_log",
        "network_latency_ms", "latency_source", "underserved_prob", "fast_broadband_gap_prob",
        "improvement_score", "status", "priority",
    ]
    for meta_col in ("province", "place_name", "place_type", "place_dist_km", "terrain_cost_tier"):
        if meta_col in t.columns:
            pred_cols.append(meta_col)

    t, siting_df, imp_siting_df = _assign_status_priority_and_siting(
        t, cfg=cfg, kind=kind, thr=thr, res=res, siting_res=siting_res, pred_cols=pred_cols
    )
    pred_out = processed_dir / "predictions.parquet"
    t[pred_cols].sort_values("h3").to_parquet(pred_out, index=False)

    # 4) Batch exact TreeSHAP for the UNIFIED 5 Main Local Conditions across all inhabited/measured hexes
    shap_mask = (t["population"] >= 1.0) | t["measured"]
    print(
        f"\nComputing exact TreeSHAP for the 5 unified Main Local Conditions "
        f"({', '.join(UNIFIED_LOCAL_CONDITIONS)}) on {int(shap_mask.sum()):,} inhabited/measured hexes...",
        flush=True,
    )
    shap_df = batch_unified_conditions(
        reg_model,
        X_all.loc[shap_mask],
        t.loc[shap_mask, "h3"],
        latency_ms=t.loc[shap_mask, "network_latency_ms"],
        latency_source=t.loc[shap_mask, "latency_source"],
        conditions=UNIFIED_LOCAL_CONDITIONS,
    )
    shap_df = shap_df.sort_values(["h3", "rank"]).reset_index(drop=True)
    shap_out = processed_dir / "shap_reasons.parquet"
    shap_df.to_parquet(shap_out, index=False)

    # 5) Save both siting grids (ITU <10 Mb/s Underserved + 10-25 Mb/s High-ROI Improvement)
    siting_out = processed_dir / f"siting_r{siting_res}.parquet"
    siting_df.sort_values("h3").to_parquet(siting_out, index=False)
    imp_siting_out = processed_dir / f"siting_improvement_r{siting_res}.parquet"
    imp_siting_df.sort_values("h3").to_parquet(imp_siting_out, index=False)

    # 5b) External Independent Validation (BTK official provincial stats + mobile-free Ookla Mobile)
    ext_val: dict[str, object] = {}
    inh = t[t["population"] >= 1.0].copy()
    if "province" in inh.columns and "prov_fixed_bb_per100" in inh.columns:
        inh["_pop_pred"] = inh["population"] * inh["pred_download_kbps"]
        inh["_pop_under"] = np.where(inh["status"] == "underserved", inh["population"], 0.0)
        prov_agg = inh.groupby("province", as_index=False).agg(
            pop=("population", "sum"),
            pop_pred=("_pop_pred", "sum"),
            pop_under=("_pop_under", "sum"),
            btk_fixed_bb_per100=("prov_fixed_bb_per100", "first"),
            btk_fiber_share=("prov_fiber_share", "first"),
        )
        prov_agg["pred_mean_mbps"] = prov_agg["pop_pred"] / prov_agg["pop"].clip(lower=1.0) / 1000.0
        prov_agg["pred_underserved_pct"] = 100.0 * prov_agg["pop_under"] / prov_agg["pop"].clip(lower=1.0)
        v_bb = prov_agg.dropna(subset=["btk_fixed_bb_per100", "pred_mean_mbps"])
        if len(v_bb) >= 10:
            r_bb, _ = pearsonr(v_bb["pred_mean_mbps"], v_bb["btk_fixed_bb_per100"])
            rho_bb, sp_bb = spearmanr(v_bb["pred_mean_mbps"], v_bb["btk_fixed_bb_per100"])
            rho_u, _ = spearmanr(v_bb["pred_underserved_pct"], v_bb["btk_fixed_bb_per100"])
            ext_val["btk_fixed_penetration"] = {
                "n_provinces": int(len(v_bb)),
                "pearson_r_speed_vs_bb": round(float(r_bb), 3),
                "spearman_rho_speed_vs_bb": round(float(rho_bb), 3),
                "p_value": float(f"{sp_bb:.2e}"),
                "spearman_rho_underserved_vs_bb": round(float(rho_u), 3),
            }
        v_fib = prov_agg.dropna(subset=["btk_fiber_share", "pred_mean_mbps"])
        if len(v_fib) >= 10:
            r_f, _ = pearsonr(v_fib["pred_mean_mbps"], v_fib["btk_fiber_share"])
            rho_f, sp_f = spearmanr(v_fib["pred_mean_mbps"], v_fib["btk_fiber_share"])
            ext_val["btk_fiber_share"] = {
                "n_provinces": int(len(v_fib)),
                "pearson_r": round(float(r_f), 3),
                "spearman_rho": round(float(rho_f), 3),
                "p_value": float(f"{sp_f:.2e}"),
            }
    if "mobile_download_kbps" in inh.columns:
        unm_mob = inh[(~inh["measured"]) & inh["mobile_download_kbps"].notna() & (inh["mobile_download_kbps"] > 0)]
        if len(unm_mob) >= 100:
            phys_reg = fit(train[phys_feats], y, params, w) if len(phys_feats) < len(feats) else reg_model
            phys_pred_unm = np.clip(np.expm1(phys_reg.predict(unm_mob[phys_feats])), 0.0, None)
            rho_m, sp_m = spearmanr(phys_pred_unm, unm_mob["mobile_download_kbps"])
            ext_val["unmeasured_mobile_consistency"] = {
                f"n_unmeasured_res{res}_hexes": int(len(unm_mob)),
                "spearman_rho_structural_fixed_vs_obs_mobile": round(float(rho_m), 3),
                "p_value": float(f"{sp_m:.2e}"),
                "note": "Evaluated with mobile-free structural model (zero feature overlap)",
            }
    ext_out = processed_dir / "external_validation.json"
    ext_out.write_text(json.dumps(ext_val, indent=2), encoding="utf-8")
    if ext_val:
        print("\nExternal Independent Validation (BTK Regulator & Ookla Mobile):", flush=True)
        print(json.dumps(ext_val, indent=2), flush=True)

    # Audit Top 15 sites with single-hex village separation (min_separation_k=2)
    min_sep_k = int(cfg["siting"].get("min_separation_k", 2))
    sample_sites = greedy_max_coverage(
        siting_df.set_index("h3")["demand"],
        n_sites=int(cfg["siting"]["budget_sites"]),
        k=int(cfg["siting"]["coverage_k"]),
        min_separation_k=min_sep_k,
    )
    if not sample_sites.empty:
        top15 = sample_sites.head(15).merge(
            siting_df[[
                "h3", "province", "place_name", "underserved_pop", "schools_count",
                "dist_lte_km", "sites_5km", "pred_download_kbps", "fixed_download_kbps",
            ]],
            on="h3",
            how="left",
        )
        top15["pred_mbps"] = (top15["pred_download_kbps"] / 1000.0).round(1)
        top15["obs_mbps"] = (top15["fixed_download_kbps"] / 1000.0).round(1)
        cols15 = [
            "rank", "province", "place_name", "underserved_pop", "schools_count",
            "dist_lte_km", "sites_5km", "obs_mbps", "pred_mbps", "gain",
        ]
        print(f"\nTop 15 weak-coverage sites (k=0, min_separation_k={min_sep_k}):")
        print(top15[cols15].to_string(index=False))

    # 6) Save versioned manifest.json
    primary_row = rows[primary_label]
    cal_summary = {
        "ipw": ipw_diag,
        "empirical_bayes": eb_diag,
        "cqr": cqr_diag,
        "probability_calibration": {
            "method": cal_method_str,
            "brier_raw": round(brier_raw, 4),
            "brier_platt": round(brier_platt, 4),
            "brier_isotonic": round(brier_iso, 4),
            "ece_raw": round(ece_raw, 4),
            "ece_platt": round(ece_platt, 4),
            "ece_isotonic": round(ece_iso, 4),
        },
        "latency_cv": {
            "mae_ms": round(lat_mae_ms, 2),
            "r2_log": round(lat_r2, 3),
        },
        "fast_broadband_25mbps_cv": fast_cv_summary,
    }
    manifest = ArtifactManifest(
        schema_version="2.0" if use_stacking else "1.0",
        target=kind,
        h3_analysis_res=res,
        h3_siting_res=siting_res,
        threshold_kbps=thr,
        min_tests=min_tests,
        reweight_mode=reweight_mode,
        features=model_feats,
        model_files=model_files,
        decision_threshold=prob_thr,
        config_sha256=sha256_file(DEFAULT_CONFIG) if DEFAULT_CONFIG.exists() else "",
        metrics_summary={
            k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in primary_row.items()
        },
        calibrator_file=cal_fname,
        calibrator_clf25_file=cal25_fname,
        fast_broadband_kbps=fast_thr,
        conformal_q_log=round(float(q_conf_log), 4),
        conformal_target_coverage=0.80,
        kriging_params=krige_params_dict,
        calibration_summary=cal_summary,
        ensemble_summary=ensemble_summary,
        unified_conditions=list(UNIFIED_LOCAL_CONDITIONS),
    )
    manifest_out = save_manifest(manifest, models_dir / "manifest.json")

    inh = t[t["population"] >= 1]
    blind = inh[~inh["measured"]]
    elapsed = time.perf_counter() - t0
    n_under_blind = int((blind["status"] == "underserved").sum())
    n_below10_blind = int((blind["pred_download_kbps"] < thr).sum())
    print(
        f"\nPredicted for {len(blind):,} inhabited unmeasured hexes: "
        f"{n_under_blind:,} flagged underserved ({100 * n_under_blind / max(len(blind), 1):.2f}%, "
        f"{blind.loc[blind['status'] == 'underserved', 'population'].sum():,.0f} people) | "
        f"pred<10 Mb/s: {n_below10_blind:,}",
        flush=True,
    )
    n_top50_schools = (
        int((sample_sites.head(50).merge(siting_df[["h3", "schools_count"]], on="h3")["schools_count"] >= 1).sum())
        if not sample_sites.empty
        else 0
    )
    print(
        f"Siting ({len(sample_sites)} res-{siting_res} sites, min_sep_k={min_sep_k}): "
        f"schools in Top 50 = {n_top50_schools}/50"
        if not sample_sites.empty
        else "Siting: no positive demand",
        flush=True,
    )
    print(f"Saved: {manifest_out}, {pred_out}, {shap_out}, {siting_out} (elapsed {elapsed:.1f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GapMap Hybrid Spatial ML or refresh serving status/siting.")
    parser.add_argument(
        "--refresh-status",
        action="store_true",
        help="Re-apply 4-state status & rebuild predictions/siting tables without retraining boosters.",
    )
    parser.add_argument(
        "--train-improvement",
        action="store_true",
        help="Train & Platt-calibrate the <25 Mb/s classifier and refresh Potential Improvement Zones & siting.",
    )
    args = parser.parse_args()
    if args.train_improvement:
        refresh_status_and_siting(train_clf25=True)
    elif args.refresh_status:
        refresh_status_and_siting(train_clf25=False)
    else:
        main()
