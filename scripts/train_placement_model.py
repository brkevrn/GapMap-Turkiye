"""Train GapMap Türkiye's isolated AI Station-Placement & Upgrade Recommendation Models.

Strictly isolated from the perfected `v2.0` speed/risk/latency/PE-GNN models — NEVER alters
any existing model file, `predictions.parquet`, or `cv_report.csv`.

Produces:
  - `models/placement_advisor_lgbm.txt`  (Spatial Res-4 CV site-suitability regressor)
  - `models/placement_action_clf.txt`    (Spatial Res-4 CV Upgrade vs. New Build classifier)
  - `models/placement_advisor_meta.json` (Validation metrics & feature schema)
  - `data/processed/placement_ai_cv.csv` (Spatial Res-4 CV audit report)

Usage:
    python scripts/train_placement_model.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, ndcg_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree

from gapmap.config import load_config
from gapmap.features import EARTH_R_KM
from gapmap.opencellid import classify_tower_station_type
from gapmap.placement_ai import (
    ACTION_CLASSES,
    ACTION_FEATURES,
    PLACEMENT_FEATURES,
    _select_candidate_rows,
    build_action_feature_row,
    derive_ground_truth_action,
    evaluate_candidate_full,
    extract_candidate_features,
)
from gapmap.terrain import CopernicusDEMSampler


def _build_training_clusters(
    preds: pd.DataFrame,
    feats: pd.DataFrame,
    siting_u: pd.DataFrame,
    siting_i: pd.DataFrame,
    towers_all: pd.DataFrame,
    infra_df: pd.DataFrame,
    dem: CopernicusDEMSampler,
    n_clusters: int = 360,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate stratified nationwide Turkish cluster training examples with real DEM RF outcomes."""
    rng = np.random.default_rng(seed)

    # Index predictions + features cleanly in memory for fast disk lookups
    feat_cols = [
        c for c in (
            "h3", "elevation_m", "slope_deg", "roughness_m", "terrain_cost_weight",
            "dist_lte_km", "dist_road_km", "schools_count", "health_facilities_count",
            "public_institutions_count", "commercial_hubs_count", "osm_building_count",
            "building_area_m2", "ghsl_height_mean_m",
        )
        if c in feats.columns
    ]
    merged = preds.merge(feats[feat_cols], on="h3", how="left")
    merged_idx = {str(h): i for i, h in enumerate(merged["h3"])}

    prio_set: set[str] = set()
    if not siting_u.empty:
        prio_set.update(siting_u["h3"].astype(str).head(500).tolist())
    if not siting_i.empty:
        prio_set.update(siting_i["h3"].astype(str).head(500).tolist())

    # Build fast BallTrees for towers (4G/5G + legacy 3G/2G) & exchanges
    t_sub = towers_all.dropna(subset=["lat", "lon", "operator"]).reset_index(drop=True)
    t_tree = BallTree(np.radians(t_sub[["lat", "lon"]].to_numpy(dtype=np.float64)), metric="haversine")

    exch_df = (
        infra_df[infra_df["category"].isin(["exchange", "data_center", "ixp"])].reset_index(drop=True)
        if not infra_df.empty
        else pd.DataFrame(columns=["lat", "lon"])
    )
    exch_tree = (
        BallTree(np.radians(exch_df[["lat", "lon"]].to_numpy(dtype=np.float64)), metric="haversine")
        if not exch_df.empty
        else None
    )

    def _dist_exch_km(la: float, lo: float) -> float:
        if exch_tree is None:
            return 8.0
        d_rad, _ = exch_tree.query(np.radians([[la, lo]]), k=1)
        return float(d_rad[0, 0]) * EARTH_R_KM

    # Stratified sample across underserved, improvement, and priority sites across all regions
    pool_u = merged[(merged["status"] == "underserved") & (merged["population"] >= 20.0)].copy()
    pool_i = merged[(merged["status"] == "improvement") & (merged["population"] >= 50.0)].copy()
    pool_u["_r4"] = [h3.cell_to_parent(c, 4) for c in pool_u["h3"]]
    pool_i["_r4"] = [h3.cell_to_parent(c, 4) for c in pool_i["h3"]]

    n_u = int(n_clusters * 0.62)
    n_i = n_clusters - n_u
    # Spread across Res-4 blocks (up to 2 samples per Res-4 block so every province & mountain belt is represented)
    u_picks = (
        pool_u.sample(frac=1.0, random_state=seed)
        .groupby("_r4", sort=False)
        .head(2)
        .head(n_u)["h3"]
        .tolist()
    )
    i_picks = (
        pool_i.sample(frac=1.0, random_state=seed + 1)
        .groupby("_r4", sort=False)
        .head(2)
        .head(n_i)["h3"]
        .tolist()
    )
    target_ids = list(dict.fromkeys(u_picks + i_picks))
    rng.shuffle(target_ids)
    print(
        f"[PlacementAI] Sampling {len(target_ids)} geographically stratified clusters "
        f"(underserved={len(u_picks)}, improvement={len(i_picks)})...",
        flush=True,
    )

    cand_rows_all: list[pd.DataFrame] = []
    action_rows_all: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for c_idx, th3 in enumerate(target_ids):
        if th3 not in merged_idx:
            continue
        t_row = merged.iloc[merged_idx[th3]]
        t_lat, t_lon = float(t_row["lat"]), float(t_row["lon"])
        r4_blk = h3.cell_to_parent(th3, 4)

        # Cluster disk k=10 (~3.8 km radius)
        disk = list(h3.grid_disk(th3, 10))
        d_idxs = [merged_idx[c] for c in disk if c in merged_idx]
        if len(d_idxs) < 4:
            continue
        cl_df = merged.iloc[d_idxs].copy()
        cl_df = cl_df[(cl_df["population"].fillna(0.0) >= 1.0) | (cl_df["h3"] == th3)].reset_index(drop=True)
        if len(cl_df) < 3:
            continue

        elev_map = {
            str(h): float(e)
            for h, e in zip(cl_df["h3"], cl_df["elevation_m"].fillna(0.0))
        }

        # Find up to 6 closest existing towers (4G/5G + legacy 3G/2G) within 10 km
        dists_rad, idxs = t_tree.query(np.radians([[t_lat, t_lon]]), k=min(12, len(t_sub)))
        near_towers: list[dict[str, Any]] = []
        seen_t: set[tuple[str, str, int, int]] = set()
        for dr, ti in zip(dists_rad[0], idxs[0]):
            d_km = float(dr) * EARTH_R_KM
            if d_km > 10.0:
                continue
            tr = t_sub.iloc[int(ti)]
            key = (
                str(tr["operator"]),
                str(tr["radio"]),
                int(round(float(tr["lat"]) * 200)),
                int(round(float(tr["lon"]) * 200)),
            )
            if key in seen_t:
                continue
            seen_t.add(key)
            cls_info = classify_tower_station_type(
                radio=str(tr["radio"]),
                range_m=int(tr.get("range", 0) or 0),
                sectors=int(tr.get("sectors", 1) or 1),
                source=str(tr.get("source", "")),
            )
            near_towers.append({
                "lat": float(tr["lat"]),
                "lon": float(tr["lon"]),
                "operator": str(tr["operator"]),
                "radio": str(tr["radio"]),
                "station_type": cls_info["station_type"],
                "is_legacy": cls_info["is_legacy"],
                "dist_km": round(d_km, 2),
                "elevation_m": float(
                    dem.sample_point(float(tr["lat"]), float(tr["lon"])) or t_row.get("elevation_m") or 0.0
                ),
            })
            if len(near_towers) >= 5:
                break

        cands = _select_candidate_rows(
            cluster_df=cl_df,
            target_h3=th3,
            candidate_towers=near_towers,
            priority_h3_set=prio_set,
            max_new_candidates=14,
        )
        if len(cands) < 3:
            continue

        feat_df = extract_candidate_features(
            candidates=cands,
            cluster_df=cl_df,
            target_h3=th3,
            priority_h3_set=prio_set,
            dem_sampler=dem,
            dist_exchange_km_fn=_dist_exch_km,
        )

        # Evaluate exact RF + Economics ground-truth utility for every candidate in cluster
        evals: list[dict[str, Any]] = []
        utils: list[float] = []
        for cand in cands:
            ev = evaluate_candidate_full(
                cand=cand,
                cluster_df=cl_df,
                target_h3=th3,
                priority_h3_set=prio_set,
                elev_map=elev_map,
                dem_sampler=dem,
                dist_exchange_km_fn=_dist_exch_km,
            )
            evals.append(ev)
            utils.append(float(ev["utility"]))

        feat_df["target_utility"] = utils
        feat_df["cluster_id"] = c_idx
        feat_df["r4_group"] = r4_blk
        cand_rows_all.append(feat_df)

        # Build cluster-level Action Decision training example
        new_evals = [ev for ev in evals if ev["mode"] == "new_site"]
        upg_evals = [ev for ev in evals if ev["mode"] == "upgrade_tower"]
        if not new_evals:
            continue
        best_new = max(new_evals, key=lambda e: float(e["utility"]))
        best_upg = max(upg_evals, key=lambda e: float(e["utility"])) if upg_evals else None

        cl_meta = {
            "cluster_under_pop": float(cl_df.loc[cl_df["status"] == "underserved", "population"].sum()),
            "cluster_imp_pop": float(cl_df.loc[cl_df["status"] == "improvement", "population"].sum()),
            "cluster_priority_cnt": float(cl_df["h3"].astype(str).isin(prio_set).sum()),
            "cluster_mean_bldg_h_m": float(cl_df["ghsl_height_mean_m"].fillna(0.0).mean())
            if "ghsl_height_mean_m" in cl_df.columns
            else 2.0,
            "cluster_mean_slope_deg": float(cl_df["slope_deg"].fillna(3.0).mean())
            if "slope_deg" in cl_df.columns
            else 3.0,
            "cluster_backhaul_km": min(
                float(t_row.get("dist_lte_km") or 5.0),
                _dist_exch_km(t_lat, t_lon),
                float(t_row.get("dist_road_km") or 4.0) + 1.5,
            ),
            "target_is_improvement": 1.0 if str(t_row.get("status", "")) == "improvement" else 0.0,
        }
        act_feats = build_action_feature_row(best_new, best_upg, cl_meta)
        act_label = derive_ground_truth_action(best_new, best_upg, cl_meta)
        act_feats["action_label"] = ACTION_CLASSES.index(act_label)
        act_feats["action_name"] = act_label
        act_feats["r4_group"] = r4_blk
        action_rows_all.append(act_feats)

        if (c_idx + 1) % 60 == 0:
            print(
                f"  [{c_idx + 1}/{len(target_ids)}] clusters simulated "
                f"({sum(len(d) for d in cand_rows_all):,} candidates, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    cand_df = pd.concat(cand_rows_all, ignore_index=True)
    act_df = pd.DataFrame(action_rows_all)
    return cand_df, act_df


def main() -> None:
    t_start = time.perf_counter()
    cfg = load_config()
    proc = cfg["paths"]["processed"]
    inter = cfg["paths"]["interim"]
    models_dir = cfg["paths"]["models"]
    dem = CopernicusDEMSampler(cfg["paths"]["raw"] / "dem", max_cached_tiles=48)

    preds = pd.read_parquet(proc / "predictions.parquet")
    feats = pd.read_parquet(proc / "features_r9.parquet")
    siting_u = pd.read_parquet(proc / "siting_r9.parquet") if (proc / "siting_r9.parquet").exists() else pd.DataFrame()
    siting_i = (
        pd.read_parquet(proc / "siting_improvement_r9.parquet")
        if (proc / "siting_improvement_r9.parquet").exists()
        else pd.DataFrame()
    )
    towers_all = pd.read_parquet(inter / "opencellid_tur.parquet")
    infra_path = inter / "telecom_infra_points.parquet"
    infra_df = pd.read_parquet(infra_path) if infra_path.exists() else pd.DataFrame()

    cand_df, act_df = _build_training_clusters(
        preds=preds,
        feats=feats,
        siting_u=siting_u,
        siting_i=siting_i,
        towers_all=towers_all,
        infra_df=infra_df,
        dem=dem,
        n_clusters=360,
        seed=42,
    )
    print(
        f"[PlacementAI] Dataset ready: {len(cand_df):,} candidate evaluations across "
        f"{cand_df['cluster_id'].nunique()} clusters; action class counts:\n"
        f"{act_df['action_name'].value_counts().to_string()}",
        flush=True,
    )

    # 1) Strict 5-fold Spatial Res-4 CV for Placement Suitability Regressor (log1p utility)
    X_c = cand_df[list(PLACEMENT_FEATURES)].astype(float)
    y_c = np.log1p(np.clip(cand_df["target_utility"].to_numpy(dtype=float), 0.0, None))
    g_c = cand_df["r4_group"].astype(str).to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(cand_df), dtype=float)
    rank_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 25,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 1.0,
        "reg_lambda": 4.0,
        "random_state": 42,
        "verbose": -1,
    }
    for tr_i, va_i in gkf.split(X_c, y_c, g_c):
        ds_tr = lgb.Dataset(X_c.iloc[tr_i], label=y_c[tr_i])
        m = lgb.train(rank_params, ds_tr, num_boost_round=320)
        oof_pred[va_i] = m.predict(X_c.iloc[va_i])

    # Evaluate per-cluster ranking quality on Spatial Res-4 holdouts!
    cand_df["oof_pred_log"] = oof_pred
    cand_df["oof_pred_util"] = np.expm1(np.clip(oof_pred, 0.0, 12.0))
    ndcg3_list: list[float] = []
    top1_capture: list[float] = []
    top3_capture: list[float] = []
    for _, grp in cand_df.groupby("cluster_id"):
        if len(grp) < 3:
            continue
        yt = np.clip(grp["target_utility"].to_numpy(dtype=float), 0.0, None)
        yp = np.clip(grp["oof_pred_util"].to_numpy(dtype=float), 0.0, None)
        if float(yt.max()) <= 0.0:
            continue
        ndcg3_list.append(float(ndcg_score([yt], [yp], k=3)))
        best_true = float(yt.max())
        pred_order = np.argsort(-yp)
        top1_capture.append(float(yt[pred_order[0]]) / best_true)
        top3_capture.append(float(yt[pred_order[:3]].max()) / best_true)

    rho, _ = spearmanr(cand_df["target_utility"], cand_df["oof_pred_util"])
    r2_log = float(1.0 - np.sum((y_c - oof_pred) ** 2) / max(np.sum((y_c - y_c.mean()) ** 2), 1e-9))

    # Fit production Placement Suitability Regressor
    prod_rank = lgb.train(rank_params, lgb.Dataset(X_c, label=y_c), num_boost_round=320)
    rank_out = models_dir / "placement_advisor_lgbm.txt"
    prod_rank.save_model(str(rank_out))

    # 2) Strict 5-fold Spatial Res-4 CV for Action & Station-Type Classifier
    X_a = act_df[list(ACTION_FEATURES)].astype(float)
    y_a = act_df["action_label"].to_numpy(dtype=int)
    g_a = act_df["r4_group"].astype(str).to_numpy()
    oof_probs = np.zeros((len(act_df), len(ACTION_CLASSES)), dtype=float)
    clf_params = {
        "objective": "multiclass",
        "num_class": len(ACTION_CLASSES),
        "metric": "multi_logloss",
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 10,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "random_state": 42,
        "verbose": -1,
    }
    for tr_i, va_i in gkf.split(X_a, y_a, g_a):
        ds_tr = lgb.Dataset(X_a.iloc[tr_i], label=y_a[tr_i])
        mc = lgb.train(clf_params, ds_tr, num_boost_round=180)
        oof_probs[va_i] = mc.predict(X_a.iloc[va_i])

    oof_cls = np.argmax(oof_probs, axis=1)
    act_acc = float(accuracy_score(y_a, oof_cls))
    act_f1 = float(f1_score(y_a, oof_cls, average="macro", zero_division=0))
    # Binary Upgrade (classes 0,1) vs Build New (classes 2,3,4) ROC-AUC
    y_bin = np.isin(y_a, [0, 1]).astype(int)
    p_bin = oof_probs[:, 0] + oof_probs[:, 1]
    upg_roc = float(roc_auc_score(y_bin, p_bin)) if len(np.unique(y_bin)) > 1 else 0.0

    prod_clf = lgb.train(clf_params, lgb.Dataset(X_a, label=y_a), num_boost_round=180)
    clf_out = models_dir / "placement_action_clf.txt"
    prod_clf.save_model(str(clf_out))

    # Save isolated metadata + Spatial Res-4 CV report (does NOT touch v2.0 speed models!)
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "isolated_from_v2_speed_bundle": True,
        "n_clusters": int(cand_df["cluster_id"].nunique()),
        "n_candidate_evaluations": int(len(cand_df)),
        "n_res4_blocks": int(cand_df["r4_group"].nunique()),
        "placement_features": list(PLACEMENT_FEATURES),
        "action_features": list(ACTION_FEATURES),
        "action_classes": list(ACTION_CLASSES),
        "cv_metrics_spatial_res4": {
            "placement_r2_log": round(r2_log, 4),
            "placement_spearman_rho": round(float(rho), 4),
            "placement_ndcg_at_3": round(float(np.mean(ndcg3_list)), 4),
            "placement_top1_utility_capture_pct": round(100.0 * float(np.mean(top1_capture)), 1),
            "placement_top3_utility_capture_pct": round(100.0 * float(np.mean(top3_capture)), 1),
            "action_accuracy": round(act_acc, 4),
            "action_macro_f1": round(act_f1, 4),
            "upgrade_vs_new_roc_auc": round(upg_roc, 4),
        },
        "action_class_distribution": {k: int(v) for k, v in act_df["action_name"].value_counts().items()},
        "model_files": {
            "placement_ranker": rank_out.name,
            "action_classifier": clf_out.name,
        },
    }
    meta_out = models_dir / "placement_advisor_meta.json"
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cv_df = pd.DataFrame([
        {
            "model": "Placement Suitability Regressor (LightGBM, Spatial Res-4 CV)",
            "n_samples": len(cand_df),
            "n_clusters": int(cand_df["cluster_id"].nunique()),
            "r2_log": round(r2_log, 4),
            "spearman_rho": round(float(rho), 4),
            "ndcg_at_3": round(float(np.mean(ndcg3_list)), 4),
            "top1_utility_capture_pct": round(100.0 * float(np.mean(top1_capture)), 1),
            "top3_utility_capture_pct": round(100.0 * float(np.mean(top3_capture)), 1),
        },
        {
            "model": "Upgrade vs. New Build Action Classifier (LightGBM, Spatial Res-4 CV)",
            "n_samples": len(act_df),
            "n_clusters": len(act_df),
            "accuracy": round(act_acc, 4),
            "macro_f1": round(act_f1, 4),
            "upgrade_vs_new_roc_auc": round(upg_roc, 4),
        },
    ])
    cv_df.to_csv(proc / "placement_ai_cv.csv", index=False)

    print(
        f"\n[DONE] Isolated Placement & Upgrade AI trained in {time.perf_counter() - t_start:.1f}s!\n"
        f"  Spatial Res-4 Placement CV -> R²_log={r2_log:.4f}, Spearman={rho:.4f}, "
        f"NDCG@3={np.mean(ndcg3_list):.4f}, Top-1 Capture={100 * np.mean(top1_capture):.1f}%, "
        f"Top-3 Capture={100 * np.mean(top3_capture):.1f}%\n"
        f"  Spatial Res-4 Action CV    -> Accuracy={act_acc:.4f}, Macro-F1={act_f1:.4f}, "
        f"Upgrade-vs-New ROC-AUC={upg_roc:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
