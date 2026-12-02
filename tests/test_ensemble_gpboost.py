"""Unit tests for Priority 5 monotonic constraints, GPBoost Vecchia, stacking, and exact additive TreeSHAP."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapmap.ensemble import (
    EnsembleClassifierWrapper,
    EnsembleRegressorWrapper,
    fit_catboost_classifier,
    fit_catboost_regressor,
    fit_simplex_meta_weights,
    fit_xgboost_classifier,
    fit_xgboost_regressor,
)
from gapmap.explain import shap_values
from gapmap.gpboost_model import GPBoostSpatialRegressor
from gapmap.model import fit, fit_classifier, monotonic_constraints_for


def test_monotonic_constraints_directions():
    feats = ["viirs_ntl_mean", "dist_lte_km", "rwi_score", "ghsl_height_mean_m", "elevation_m", "dist_ixp_km"]
    core = monotonic_constraints_for(feats, mode="core", sign=1)
    full = monotonic_constraints_for(feats, mode="full", sign=1)
    clf_core = monotonic_constraints_for(feats, mode="core", sign=-1)
    none_v = monotonic_constraints_for(feats, mode="none", sign=1)

    assert core == [1, -1, 1, 1, 0, 0]
    assert full == [1, -1, 1, 1, 0, -1]
    assert clf_core == [-1, 1, -1, -1, 0, 0]
    assert none_v == [0, 0, 0, 0, 0, 0]


def test_gpboost_spatial_regressor_fit_predict_shap_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(7)
    n = 180
    X = pd.DataFrame({
        "viirs_ntl_mean": rng.uniform(0.0, 20.0, size=n),
        "dist_lte_km": rng.uniform(0.2, 10.0, size=n),
        "rwi_score": rng.normal(0.0, 0.5, size=n),
    })
    lat = rng.uniform(38.0, 40.0, size=n)
    lon = rng.uniform(30.0, 34.0, size=n)
    spatial_eff = 0.8 * np.sin((lat - 38.0) * 2.0) + 0.5 * np.cos((lon - 30.0) * 2.0)
    y = 9.0 + 0.08 * X["viirs_ntl_mean"] - 0.12 * X["dist_lte_km"] + 0.4 * X["rwi_score"] + spatial_eff

    m = GPBoostSpatialRegressor(num_neighbors=12, num_boost_round=30, params={"min_child_samples": 10})
    m.fit(X, y, lat, lon, monotone_constraints=[1, -1, 1])

    comps = m.predict_components(X.iloc[:10], lat[:10], lon[:10], predict_var=True)
    assert comps["total"].shape == (10,)
    assert np.allclose(comps["total"], comps["fixed_effect"] + comps["random_effect"])
    assert np.all(comps["random_effect_std"] >= 0.0)

    sv = m.shap_values(X.iloc[:10])
    assert sv.shape == (10, 3) and np.all(np.isfinite(sv))

    saved = m.save(tmp_path / "gpboost_test.json")
    loaded = GPBoostSpatialRegressor.load(saved)
    comps2 = loaded.predict_components(X.iloc[:10], lat[:10], lon[:10])
    assert np.allclose(comps["total"], comps2["total"], atol=1e-5)


def test_ensemble_regressor_simplex_stack_save_load_and_exact_additive_shap(tmp_path: Path):
    rng = np.random.default_rng(11)
    n = 240
    X = pd.DataFrame({
        "viirs_ntl_mean": rng.uniform(0.0, 30.0, size=n),
        "dist_lte_km": rng.uniform(0.2, 12.0, size=n),
        "rwi_score": rng.normal(0.0, 0.6, size=n),
    })
    y = pd.Series(
        9.5
        + 0.06 * X["viirs_ntl_mean"]
        - 0.10 * X["dist_lte_km"]
        + 0.5 * X["rwi_score"]
        + rng.normal(0, 0.15, n)
    )

    mc = [1, -1, 1]
    m_lgb = fit(X, y, {"n_estimators": 30, "num_leaves": 15, "min_child_samples": 10, "monotone_constraints": mc})
    m_cat = fit_catboost_regressor(X, y, iterations=40, depth=4, monotone_constraints=mc)
    m_xgb = fit_xgboost_regressor(X, y, n_estimators=30, max_depth=4, min_child_weight=5, monotone_constraints=mc)

    oof_dict = {"lgb": m_lgb.predict(X), "cat": m_cat.predict(X), "xgb": m_xgb.predict(X)}
    weights, intercept = fit_simplex_meta_weights(oof_dict, y, fit_intercept=False)
    assert pytest.approx(sum(weights.values()), abs=1e-4) == 1.0
    assert all(v >= 0.0 for v in weights.values())

    stack = EnsembleRegressorWrapper(
        models={"lgb": m_lgb, "cat": m_cat, "xgb": m_xgb},
        weights=weights,
        intercept=intercept,
        features=list(X.columns),
    )
    preds1 = stack.predict(X.iloc[:20])
    sv1 = shap_values(stack, X.iloc[:20])
    assert sv1.shape == (20, 3) and np.all(np.isfinite(sv1))
    # Verify Shapley additivity up to constant base value: (pred - pred.mean()) == (sv.sum(1) - sv.sum(1).mean())
    diff_pred = preds1 - preds1.mean()
    diff_shap = sv1.sum(axis=1) - sv1.sum(axis=1).mean()
    assert np.allclose(diff_pred, diff_shap, atol=1e-4)

    # Save & reload round-trip matches identically
    meta = stack.save(tmp_path, prefix="test_stack_reg")
    loaded = EnsembleRegressorWrapper.load(meta)
    assert np.allclose(preds1, loaded.predict(X.iloc[:20]), atol=1e-4)
    assert np.allclose(sv1, loaded.shap_values(X.iloc[:20]), atol=1e-4)


def test_ensemble_classifier_chaining_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(19)
    n = 260
    X = pd.DataFrame({
        "viirs_ntl_mean": rng.uniform(0.0, 20.0, size=n),
        "dist_lte_km": rng.uniform(0.2, 12.0, size=n),
    })
    y_speed = pd.Series(9.0 + 0.1 * X["viirs_ntl_mean"] - 0.15 * X["dist_lte_km"] + rng.normal(0, 0.3, n))
    y_bin = (y_speed < 9.2).astype(int)

    aux_reg = fit(X, y_speed, {"n_estimators": 25, "num_leaves": 10, "min_child_samples": 10})
    X_aug = X.copy()
    X_aug["oof_pred_log_speed"] = aux_reg.predict(X)

    c_lgb = fit_classifier(X_aug, y_bin, {"n_estimators": 25, "num_leaves": 10, "min_child_samples": 10})
    c_cat = fit_catboost_classifier(X_aug, y_bin, iterations=35, depth=4)
    c_xgb = fit_xgboost_classifier(X_aug, y_bin, n_estimators=25, max_depth=3, min_child_weight=5)

    oof_p = {
        "lgb": c_lgb.predict_proba(X_aug)[:, 1],
        "cat": c_cat.predict_proba(X_aug)[:, 1],
        "xgb": c_xgb.predict_proba(X_aug)[:, 1],
    }
    coef, intercept = EnsembleClassifierWrapper.fit_logit_meta(oof_p, y_bin)
    clf_stack = EnsembleClassifierWrapper(
        models={"lgb": c_lgb, "cat": c_cat, "xgb": c_xgb},
        coef=coef,
        intercept=intercept,
        features=list(X_aug.columns),
        aux_features=["oof_pred_log_speed"],
        aux_models={"oof_pred_log_speed": aux_reg},
    )
    # Inference works even when raw X lacks `oof_pred_log_speed` (auto-chained via aux_models!)
    p1 = clf_stack.predict_proba(X.iloc[:15])[:, 1]
    assert p1.shape == (15,) and np.all((p1 >= 0.0) & (p1 <= 1.0))

    meta = clf_stack.save(tmp_path, prefix="test_stack_clf")
    loaded = EnsembleClassifierWrapper.load(meta, aux_models={"oof_pred_log_speed": aux_reg})
    p2 = loaded.predict_proba(X.iloc[:15])[:, 1]
    assert np.allclose(p1, p2, atol=1e-4)


def test_level2_cross_target_meta_classifier_roundtrip(tmp_path: Path):
    from gapmap.artifacts import load_model_artifact

    rng = np.random.default_rng(23)
    n = 300
    X = pd.DataFrame({
        "viirs_ntl_mean": rng.uniform(0.0, 20.0, size=n),
        "dist_lte_km": rng.uniform(0.2, 12.0, size=n),
    })
    y_speed = pd.Series(9.0 + 0.1 * X["viirs_ntl_mean"] - 0.14 * X["dist_lte_km"] + rng.normal(0, 0.3, n))
    y_lat = pd.Series(3.0 - 0.04 * X["viirs_ntl_mean"] + 0.05 * X["dist_lte_km"] + rng.normal(0, 0.15, n))
    y_bin = (y_speed < 9.3).astype(int)

    m_sp = fit(X, y_speed, {"n_estimators": 25, "num_leaves": 10, "min_child_samples": 10})
    m_lt = fit(X, y_lat, {"n_estimators": 25, "num_leaves": 10, "min_child_samples": 10})
    c_l = fit_classifier(X, y_bin, {"n_estimators": 25, "num_leaves": 10, "min_child_samples": 10})
    c_c = fit_catboost_classifier(X, y_bin, iterations=35, depth=4)
    c_x = fit_xgboost_classifier(X, y_bin, n_estimators=25, max_depth=3, min_child_weight=5)

    oof_p = {"lgb": c_l.predict_proba(X)[:, 1], "cat": c_c.predict_proba(X)[:, 1], "xgb": c_x.predict_proba(X)[:, 1]}
    aux_oof = {"pred_log_speed": m_sp.predict(X), "pred_log_latency": m_lt.predict(X)}
    coef, intercept, aux_c, aux_st, sw = EnsembleClassifierWrapper.fit_level2_meta(oof_p, y_bin, aux_oof=aux_oof)
    assert pytest.approx(sum(sw.values()), abs=1e-4) == 1.0
    assert set(aux_c.keys()) == {"pred_log_speed", "pred_log_latency"}

    w_clf = EnsembleClassifierWrapper(
        models={"lgb": c_l, "cat": c_c, "xgb": c_x},
        coef=coef,
        intercept=intercept,
        features=list(X.columns),
        aux_models={"pred_log_speed": m_sp, "pred_log_latency": m_lt},
        meta_aux_coef=aux_c,
        meta_aux_stats=aux_st,
    )
    assert w_clf.is_self_calibrated is True
    p_auto = w_clf.predict_proba(X.iloc[:20])[:, 1]
    p_pre = w_clf.predict_proba(
        X.iloc[:20],
        aux_values={"pred_log_speed": m_sp.predict(X.iloc[:20]), "pred_log_latency": m_lt.predict(X.iloc[:20])},
    )[:, 1]
    assert np.allclose(p_auto, p_pre, atol=1e-6)

    saved = w_clf.save(tmp_path, prefix="l2_clf")
    reloaded = load_model_artifact(saved, aux_models={"pred_log_speed": m_sp, "pred_log_latency": m_lt})
    assert np.allclose(p_auto, reloaded.predict(X.iloc[:20]), atol=1e-4)
