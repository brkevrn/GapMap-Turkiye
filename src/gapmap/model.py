"""LightGBM/XGBoost/RF models, population reweighting, quantile uncertainty, and spatial block CV."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from .grid import to_parent

# Domain-grounded monotonic directions for fixed broadband download speed (+1 faster, -1 slower, 0 unconstrained).
# Strictly directional RF/EO/socioeconomic/3D-height covariates only; ambiguous densities stay 0.
CORE_MONOTONICITY: dict[str, int] = {
    "viirs_ntl_mean": 1,
    "viirs_ntl_mean_2km": 1,
    "sites_5km": 1,
    "lte_sites_2km": 1,
    "lte_sites_10km": 1,
    "operator_count_5km": 1,
    "mobile_download_kbps": 1,
    "mobile_upload_kbps": 1,
    "rwi_score": 1,
    "ghsl_height_mean_m": 1,
    "ghsl_height_max_m": 1,
    "built_volume_m3": 1,
    "dist_any_km": -1,
    "dist_lte_km": -1,
    "dist_turkcell_km": -1,
    "dist_vodafone_km": -1,
    "dist_turk_telekom_km": -1,
    "los_obstruction_m": -1,
    "slope_deg": -1,
    "roughness_m": -1,
    "mobile_latency_ms": -1,
}

FULL_MONOTONICITY: dict[str, int] = {
    **CORE_MONOTONICITY,
    "dist_road_km": -1,
    "dist_town_km": -1,
    "dist_city_km": -1,
    "dist_ixp_km": -1,
    "dist_power_line_km": -1,
    "dist_railway_km": -1,
    "dist_motorway_km": -1,
    "dist_telecom_node_km": -1,
}


def monotonic_constraints_for(
    features: list[str],
    *,
    mode: str = "core",
    sign: int = 1,
) -> list[int]:
    """Return ordered monotonic constraint vector (`-1, 0, +1`) matching `features`.

    Use `sign = +1` for download speed regressors and `sign = -1` for `<threshold` deficit classifiers.
    `mode` in `{"none", "core", "full"}`.
    """
    m = str(mode).lower()
    if m == "none":
        return [0] * len(features)
    table = FULL_MONOTONICITY if m == "full" else CORE_MONOTONICITY
    s = 1 if int(sign) >= 0 else -1
    return [s * int(table.get(f, 0)) for f in features]


def spatial_groups(cells, block_resolution: int = 4) -> np.ndarray:
    """Group id = parent H3 cell, so neighbouring hexes never split across train/test."""
    return np.asarray(to_parent(cells, block_resolution))


def population_sample_weights(
    population: pd.Series | np.ndarray,
    tests: pd.Series | np.ndarray,
    max_ratio: float = 10.0,
    power: float = 0.5,
) -> np.ndarray:
    """Population-proportional bias-correction weights (Lee et al. 2023; Kalamadi et al. 2026).

    Crowdsourced tests over-sample dense urban cells (high tests/person). Weighting by
    `(population / tests)^power` (stabilised around the median and clipped to
    `[1/max_ratio, max_ratio]`) gives under-sampled populated areas proportional influence
    without letting extreme outliers destabilise tree splits. Returned weights have mean 1.0.
    """
    pop = np.maximum(np.asarray(population, dtype=float), 1.0)
    tst = np.maximum(np.asarray(tests, dtype=float), 1.0)
    raw = (pop / tst) ** power
    med = float(np.median(raw))
    if med <= 0 or not np.isfinite(med):
        return np.ones(len(raw), dtype=float)
    w = np.clip(raw / med, 1.0 / max_ratio, max_ratio)
    return w / float(np.mean(w))


def _lgbm_defaults(params: dict) -> dict:
    p = dict(params)
    p.setdefault("n_jobs", -1)
    p.setdefault("verbose", -1)
    return p


def spatial_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups,
    params: dict,
    n_splits: int = 5,
    sample_weight=None,
) -> pd.DataFrame:
    """Return per-fold MAE and R² for a LightGBM regressor under spatial block CV."""
    rows = []
    lp = _lgbm_defaults(params)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        m = lgb.LGBMRegressor(**lp)
        sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        m.fit(X.iloc[tr], y.iloc[tr], sample_weight=sw)
        p = m.predict(X.iloc[te])
        rows.append({"fold": k, "mae": mean_absolute_error(y.iloc[te], p), "r2": r2_score(y.iloc[te], p)})
    return pd.DataFrame(rows)


def fit(X: pd.DataFrame, y: pd.Series, params: dict, sample_weight=None) -> lgb.LGBMRegressor:
    m = lgb.LGBMRegressor(**_lgbm_defaults(params))
    m.fit(X, y, sample_weight=sample_weight)
    return m


def fit_quantiles(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    alphas: tuple[float, ...] = (0.10, 0.90),
    sample_weight=None,
) -> dict[float, lgb.LGBMRegressor]:
    """Fit LightGBM quantile regressors (e.g. P10 and P90 prediction intervals)."""
    models: dict[float, lgb.LGBMRegressor] = {}
    base = _lgbm_defaults(params)
    for alpha in alphas:
        qp = {**base, "objective": "quantile", "alpha": float(alpha)}
        m = lgb.LGBMRegressor(**qp)
        m.fit(X, y, sample_weight=sample_weight)
        models[float(alpha)] = m
    return models


def fit_classifier(
    X: pd.DataFrame,
    y_bin: pd.Series | np.ndarray,
    params: dict,
    sample_weight=None,
) -> lgb.LGBMClassifier:
    """Fit a calibrated natural-prior LightGBM binary classifier for P(underserved | X).

    Uses natural class prior (`scale_pos_weight=1.0` unless explicitly configured) so
    predicted probabilities match empirical underserved frequencies rather than being
    inflated in odds space.
    """
    yb = np.asarray(y_bin, dtype=int)
    cp = _lgbm_defaults(params)
    cp.pop("objective", None)
    cp.pop("alpha", None)
    clf = lgb.LGBMClassifier(**cp)
    clf.fit(X, yb, sample_weight=sample_weight)
    return clf


def oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    groups,
    params: dict,
    n_splits: int = 5,
    sample_weight=None,
) -> np.ndarray:
    """Out-of-fold regression predictions: every row is predicted without its spatial block."""
    oof = np.full(len(y), np.nan)
    lp = _lgbm_defaults(params)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = lgb.LGBMRegressor(**lp)
        sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        m.fit(X.iloc[tr], y.iloc[tr], sample_weight=sw)
        oof[te] = m.predict(X.iloc[te])
    return oof


def oof_classifier_proba(
    X: pd.DataFrame,
    y_bin: pd.Series | np.ndarray,
    groups,
    params: dict,
    n_splits: int = 5,
    sample_weight=None,
) -> np.ndarray:
    """Out-of-fold underserved probabilities under strict spatial block CV."""
    yb = np.asarray(y_bin, dtype=int)
    oof = np.full(len(yb), np.nan, dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yb, groups):
        sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
        clf = fit_classifier(X.iloc[tr], yb[tr], params, sample_weight=sw)
        oof[te] = clf.predict_proba(X.iloc[te])[:, 1]
    return oof


def tune_probability_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    min_precision: float = 0.25,
    min_recall: float = 0.05,
) -> float:
    """Choose a decision threshold on calibrated spatial OOF probabilities.

    Maximises F1 subject to `precision >= min_precision` AND `recall >= min_recall` (with minimum
    prediction count support on large datasets). If no supported threshold reaches `min_precision`,
    selects the highest-precision supported threshold (`recall >= min_recall`) instead of dropping
    to a low-precision F1 threshold that would over-flag unmeasured rural regions.
    """
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_prob, dtype=float)
    n_pos = int(yt.sum())
    if n_pos == 0:
        return 0.5
    min_pred = max(1, min(25, int(0.02 * n_pos))) if len(yt) >= 500 else 1
    best_t, best_f1 = 0.5, -1.0
    hi_prec_t, hi_prec, hi_prec_f1 = 0.5, -1.0, -1.0
    fallback_t, fallback_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 86):
        pred = yp >= t
        n_pred = int(pred.sum())
        tp = int((yt & pred).sum())
        if tp == 0 or n_pred < min_pred:
            continue
        prec = tp / n_pred
        rec = tp / n_pos
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > fallback_f1:
            fallback_f1, fallback_t = f1, float(t)
        if rec >= min_recall:
            if prec >= min_precision and f1 > best_f1:
                best_f1, best_t = f1, float(t)
            if (prec > hi_prec + 1e-6) or (abs(prec - hi_prec) <= 1e-6 and f1 > hi_prec_f1):
                hi_prec, hi_prec_f1, hi_prec_t = prec, f1, float(t)
    if best_f1 >= 0:
        return round(best_t, 3)
    if hi_prec >= 0:
        return round(hi_prec_t, 3)
    return round(fallback_t, 3)


def spatial_cv_baselines(
    X: pd.DataFrame,
    y: pd.Series,
    groups,
    lgbm_params: dict,
    n_splits: int = 5,
    sample_weight=None,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Compare LightGBM against XGBoost, Random Forest, and median under identical spatial blocks."""
    import xgboost as xgb

    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    oof_lgb = np.full(len(y), np.nan)
    oof_xgb = np.full(len(y), np.nan)
    oof_rf = np.full(len(y), np.nan)
    sw_arr = None if sample_weight is None else np.asarray(sample_weight)

    lp = _lgbm_defaults({**lgbm_params, "random_state": random_state})
    for tr, te in splits:
        sw = None if sw_arr is None else sw_arr[tr]
        X_tr, y_tr, X_te = X.iloc[tr], y.iloc[tr], X.iloc[te]

        m_lgb = lgb.LGBMRegressor(**lp)
        m_lgb.fit(X_tr, y_tr, sample_weight=sw)
        oof_lgb[te] = m_lgb.predict(X_te)

        m_xgb = xgb.XGBRegressor(
            n_estimators=min(int(lgbm_params.get("n_estimators", 400)), 400),
            learning_rate=float(lgbm_params.get("learning_rate", 0.05)),
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )
        m_xgb.fit(X_tr, y_tr, sample_weight=sw)
        oof_xgb[te] = m_xgb.predict(X_te)

        m_rf = RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=-1,
        )
        m_rf.fit(X_tr, y_tr, sample_weight=sw)
        oof_rf[te] = m_rf.predict(X_te)

    return {
        "lightgbm": oof_lgb,
        "xgboost": oof_xgb,
        "random_forest": oof_rf,
        "median": np.full(len(y), float(np.median(y))),
    }


def speed_metrics(
    y_log: np.ndarray,
    p_log: np.ndarray,
    threshold_kbps: float = 10_000,
    y_prob: np.ndarray | None = None,
    prob_threshold: float = 0.5,
) -> dict:
    """Metrics on log1p(kbps) targets, plus Mb/s errors and `< threshold` classification metrics."""
    y_log, p_log = np.asarray(y_log, dtype=float), np.asarray(p_log, dtype=float)
    y, p = np.expm1(y_log), np.expm1(p_log)
    slow, pred_slow = y < threshold_kbps, p < threshold_kbps
    tp = int((slow & pred_slow).sum())
    rec = tp / int(slow.sum()) if slow.sum() else float("nan")
    prec = tp / int(pred_slow.sum()) if pred_slow.sum() else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (np.isfinite(prec) and np.isfinite(rec) and (prec + rec) > 0) else 0.0
    out: dict[str, float | int] = {
        "n": int(len(y)),
        "r2_log": float(r2_score(y_log, p_log)),
        "mae_log": float(mean_absolute_error(y_log, p_log)),
        "median_abs_err_mbps": float(np.median(np.abs(y - p)) / 1000.0),
        "median_ratio_err": float(np.median(np.exp(np.abs(y_log - p_log)))),
        "slow_actual": int(slow.sum()),
        "slow_recall": float(rec),
        "slow_precision": float(prec),
        "slow_f1": float(f1),
    }
    if y_prob is not None:
        yp = np.asarray(y_prob, dtype=float)
        c_pred = yp >= prob_threshold
        c_tp = int((slow & c_pred).sum())
        c_rec = c_tp / int(slow.sum()) if slow.sum() else float("nan")
        c_prec = c_tp / int(c_pred.sum()) if c_pred.sum() else float("nan")
        c_f1 = (
            2 * c_prec * c_rec / (c_prec + c_rec)
            if (np.isfinite(c_prec) and np.isfinite(c_rec) and (c_prec + c_rec) > 0)
            else 0.0
        )
        out["clf_recall"] = float(c_rec)
        out["clf_precision"] = float(c_prec)
        out["clf_f1"] = float(c_f1)
        out["brier"] = float(brier_score_loss(slow.astype(int), np.clip(yp, 0.0, 1.0)))
        if 0 < slow.sum() < len(slow):
            out["pr_auc"] = float(average_precision_score(slow.astype(int), yp))
            out["roc_auc"] = float(roc_auc_score(slow.astype(int), yp))
        else:
            out["pr_auc"] = float("nan")
            out["roc_auc"] = float("nan")
    return out
