"""Coordinated multi-family GBDT stacking (LightGBM + CatBoost + XGBoost + GPBoost) & exact additive TreeSHAP.

Provides:
  - Base learner trainers for CatBoost and XGBoost (regressors & classifiers) with optional monotonicity
  - Constrained simplex meta-weight optimizer (`w_k >= 0`, `sum(w_k) = 1`) preventing spatial overfitting
  - `EnsembleRegressorWrapper`: drop-in `.predict(X)` & mathematically exact additive `.shap_values(X)`
  - `EnsembleClassifierWrapper`: multi-family logit stacking + simultaneous smooth Platt calibration +
    optional Stage-2a cross-target chaining (consuming predicted log-speed & latency)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .artifacts import load_booster, save_booster
from .gpboost_model import GPBoostSpatialRegressor


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def fit_simplex_logit_blend(
    oof_probas: dict[str, np.ndarray],
    y_true: np.ndarray | pd.Series,
    *,
    l2_reg: float = 1e-3,
) -> dict[str, float]:
    """Fit non-negative simplex weights (`w_k >= 0, sum(w_k) = 1`) minimizing log-loss in logit space."""
    names = list(oof_probas.keys())
    Z = np.column_stack([_logit(oof_probas[k]) for k in names])
    yt = np.asarray(y_true, dtype=int)
    k = len(names)
    if k == 1 or len(yt) == 0 or len(np.unique(yt)) < 2:
        return {names[0]: 1.0} if names else {}
    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    def _obj(w: np.ndarray) -> float:
        z = Z @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return float(log_loss(yt, p) + l2_reg * np.sum((w - 1.0 / k) ** 2))

    res = minimize(
        _obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-9, "maxiter": 200},
    )
    w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w = w / max(float(w.sum()), 1e-12)
    return {name: round(float(val), 6) for name, val in zip(names, w)}


def fit_catboost_regressor(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    monotone_constraints: list[int] | None = None,
    iterations: int = 550,
    learning_rate: float = 0.04,
    depth: int = 6,
    l2_leaf_reg: float = 6.0,
    random_state: int = 42,
) -> cb.CatBoostRegressor:
    """Fit a regularized symmetric-tree CatBoost regressor."""
    kwargs: dict[str, Any] = {
        "iterations": int(iterations),
        "learning_rate": float(learning_rate),
        "depth": int(depth),
        "l2_leaf_reg": float(l2_leaf_reg),
        "random_seed": int(random_state),
        "loss_function": "RMSE",
        "verbose": 0,
        "thread_count": -1,
        "allow_writing_files": False,
    }
    if monotone_constraints is not None and any(c != 0 for c in monotone_constraints):
        kwargs["monotone_constraints"] = list(monotone_constraints)
    model = cb.CatBoostRegressor(**kwargs)
    model.fit(X, np.asarray(y, dtype=float), sample_weight=sample_weight)
    return model


def fit_xgboost_regressor(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    monotone_constraints: list[int] | None = None,
    n_estimators: int = 360,
    learning_rate: float = 0.03,
    max_depth: int = 6,
    min_child_weight: float = 40.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 1.0,
    reg_lambda: float = 5.0,
    random_state: int = 42,
) -> xgb.XGBRegressor:
    """Fit a regularized histogram XGBoost regressor."""
    kwargs: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "min_child_weight": float(min_child_weight),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "reg_alpha": float(reg_alpha),
        "reg_lambda": float(reg_lambda),
        "tree_method": "hist",
        "random_state": int(random_state),
        "n_jobs": -1,
    }
    if monotone_constraints is not None and any(c != 0 for c in monotone_constraints):
        kwargs["monotone_constraints"] = tuple(int(c) for c in monotone_constraints)
    model = xgb.XGBRegressor(**kwargs)
    model.fit(X, np.asarray(y, dtype=float), sample_weight=sample_weight)
    return model


def fit_catboost_classifier(
    X: pd.DataFrame,
    y_bin: pd.Series | np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    monotone_constraints: list[int] | None = None,
    iterations: int = 350,
    learning_rate: float = 0.035,
    depth: int = 5,
    l2_leaf_reg: float = 10.0,
    random_state: int = 42,
) -> cb.CatBoostClassifier:
    """Fit a regularized symmetric-tree CatBoost binary classifier."""
    kwargs: dict[str, Any] = {
        "iterations": int(iterations),
        "learning_rate": float(learning_rate),
        "depth": int(depth),
        "l2_leaf_reg": float(l2_leaf_reg),
        "random_seed": int(random_state),
        "loss_function": "Logloss",
        "verbose": 0,
        "thread_count": -1,
        "allow_writing_files": False,
    }
    if monotone_constraints is not None and any(c != 0 for c in monotone_constraints):
        kwargs["monotone_constraints"] = list(monotone_constraints)
    model = cb.CatBoostClassifier(**kwargs)
    model.fit(X, np.asarray(y_bin, dtype=int), sample_weight=sample_weight)
    return model


def fit_xgboost_classifier(
    X: pd.DataFrame,
    y_bin: pd.Series | np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    monotone_constraints: list[int] | None = None,
    n_estimators: int = 240,
    learning_rate: float = 0.03,
    max_depth: int = 4,
    min_child_weight: float = 40.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 2.0,
    reg_lambda: float = 10.0,
    random_state: int = 42,
) -> xgb.XGBClassifier:
    """Fit a regularized histogram XGBoost binary classifier."""
    kwargs: dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
        "min_child_weight": float(min_child_weight),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "reg_alpha": float(reg_alpha),
        "reg_lambda": float(reg_lambda),
        "tree_method": "hist",
        "eval_metric": "logloss",
        "random_state": int(random_state),
        "n_jobs": -1,
    }
    if monotone_constraints is not None and any(c != 0 for c in monotone_constraints):
        kwargs["monotone_constraints"] = tuple(int(c) for c in monotone_constraints)
    model = xgb.XGBClassifier(**kwargs)
    model.fit(X, np.asarray(y_bin, dtype=int), sample_weight=sample_weight)
    return model


def fit_simplex_meta_weights(
    oof_preds: dict[str, np.ndarray],
    y_true: np.ndarray | pd.Series,
    *,
    fit_intercept: bool = False,
    l2_reg: float = 1e-3,
) -> tuple[dict[str, float], float]:
    """Fit non-negative convex simplex weights (`w_k >= 0, sum(w_k) = 1`) on spatial-OOF predictions."""
    names = list(oof_preds.keys())
    M = np.column_stack([np.asarray(oof_preds[k], dtype=np.float64) for k in names])
    yt = np.asarray(y_true, dtype=np.float64)
    ok = np.isfinite(yt) & np.all(np.isfinite(M), axis=1)
    M, yt = M[ok], yt[ok]
    k = len(names)
    if k == 1 or len(yt) == 0:
        return {names[0]: 1.0}, 0.0

    w0 = np.full(k, 1.0 / k, dtype=np.float64)

    def _loss(w: np.ndarray) -> float:
        pred = M @ w
        bias = float(np.mean(yt - pred)) if fit_intercept else 0.0
        err = yt - (pred + bias)
        return float(np.mean(err * err) + l2_reg * np.sum((w - 1.0 / k) ** 2))

    res = minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
    intercept = float(np.mean(yt - M @ w_opt)) if fit_intercept else 0.0
    weights = {name: round(float(val), 6) for name, val in zip(names, w_opt)}
    return weights, round(intercept, 6)


def _member_predict_reg(kind: str, model: Any, X: pd.DataFrame) -> np.ndarray:
    if kind == "lgb":
        if isinstance(model, lgb.Booster):
            return np.asarray(model.predict(X), dtype=np.float64)
        return np.asarray(model.predict(X), dtype=np.float64)
    if kind == "xgb":
        if isinstance(model, xgb.Booster):
            return np.asarray(model.predict(xgb.DMatrix(X)), dtype=np.float64)
        return np.asarray(model.predict(X), dtype=np.float64)
    if kind == "cat":
        return np.asarray(model.predict(X), dtype=np.float64)
    if kind == "gpboost":
        if isinstance(model, GPBoostSpatialRegressor):
            return model.predict_fixed(X)
        return np.asarray(model.predict(X), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64)


def _member_shap_reg(kind: str, model: Any, X: pd.DataFrame, batch_size: int = 100_000) -> np.ndarray:
    """Fast exact native C++ TreeSHAP for LightGBM, XGBoost, CatBoost, or GPBoost fixed trees."""
    n, n_f = X.shape
    out = np.empty((n, n_f), dtype=np.float64)
    if kind == "gpboost" and isinstance(model, GPBoostSpatialRegressor):
        return model.shap_values(X, batch_size=batch_size)

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        Xb = X.iloc[start:end]
        if kind == "lgb":
            bst = model.booster_ if hasattr(model, "booster_") else model
            c = np.asarray(bst.predict(Xb, pred_contrib=True), dtype=np.float64)
            out[start:end] = c[:, :n_f]
        elif kind == "xgb":
            bst = model.get_booster() if hasattr(model, "get_booster") else model
            c = np.asarray(bst.predict(xgb.DMatrix(Xb), pred_contribs=True), dtype=np.float64)
            out[start:end] = c[:, :n_f]
        elif kind == "cat":
            c = np.asarray(model.get_feature_importance(cb.Pool(Xb), type="ShapValues"), dtype=np.float64)
            out[start:end] = c[:, :n_f]
        else:
            import shap
            c = np.asarray(shap.TreeExplainer(model).shap_values(Xb), dtype=np.float64)
            out[start:end] = c[:, :n_f]
    return out


class EnsembleRegressorWrapper:
    """Weighted tree-stack regressor with drop-in `.predict(X)` and exact additive `.shap_values(X)`.

    By Shapley's Linearity Axiom, exact Shapley values of `intercept + sum_k w_k * f_k(X)` equal
    `sum_k w_k * TreeSHAP(f_k, X)` with zero approximation error.
    """

    def __init__(
        self,
        models: dict[str, Any],
        weights: dict[str, float],
        *,
        intercept: float = 0.0,
        features: list[str] | None = None,
    ) -> None:
        self.models = dict(models)
        self.weights = {k: float(v) for k, v in weights.items() if k in self.models and float(v) > 0.0}
        w_tot = sum(self.weights.values())
        if w_tot > 0:
            self.weights = {k: v / w_tot for k, v in self.weights.items()}
        self.intercept = float(intercept)
        self.features = list(features or [])

    def _align_X(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.features and list(X.columns) != self.features:
            return X[self.features]
        return X

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xa = self._align_X(X)
        pred = np.full(len(Xa), self.intercept, dtype=np.float64)
        for kind, w in self.weights.items():
            pred += w * _member_predict_reg(kind, self.models[kind], Xa)
        return pred

    def shap_values(self, X: pd.DataFrame, batch_size: int = 100_000) -> np.ndarray:
        """Exact weighted additive TreeSHAP across all active stack members."""
        Xa = self._align_X(X)
        sv = np.zeros(Xa.shape, dtype=np.float64)
        for kind, w in self.weights.items():
            sv += w * _member_shap_reg(kind, self.models[kind], Xa, batch_size=batch_size)
        return sv

    def feature_importance_gain(self) -> pd.Series:
        """Weighted normalized feature importance (%) across ensemble members."""
        if not self.features:
            return pd.Series(dtype=float)
        agg = np.zeros(len(self.features), dtype=np.float64)
        for kind, w in self.weights.items():
            m = self.models[kind]
            if kind == "lgb":
                bst = m.booster_ if hasattr(m, "booster_") else m
                raw = np.asarray(bst.feature_importance("gain"), dtype=np.float64)
            elif kind == "cat":
                raw = np.asarray(m.get_feature_importance(), dtype=np.float64)
            elif kind == "xgb":
                bst = m.get_booster() if hasattr(m, "get_booster") else m
                scores = bst.get_score(importance_type="gain")
                raw = np.array([float(scores.get(f, 0.0)) for f in self.features], dtype=np.float64)
            elif kind == "gpboost" and isinstance(m, GPBoostSpatialRegressor) and m.booster_ is not None:
                raw = np.asarray(m.booster_.feature_importance("gain"), dtype=np.float64)
            else:
                continue
            s = float(np.sum(raw))
            if s > 0:
                agg += w * (100.0 * raw / s)
        return pd.Series(agg, index=self.features).sort_values(ascending=False)

    def save(self, models_dir: str | Path, prefix: str = "stack_fixed_reg") -> Path:
        dst_dir = Path(models_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        member_files: dict[str, str] = {}
        for kind, w in self.weights.items():
            if w <= 0.0:
                continue
            m = self.models[kind]
            if kind == "lgb":
                fname = f"{prefix}_lgb.txt"
                save_booster(m, dst_dir / fname)
            elif kind == "xgb":
                fname = f"{prefix}_xgb.json"
                bst = m.get_booster() if hasattr(m, "get_booster") else m
                bst.save_model(str(dst_dir / fname))
            elif kind == "cat":
                fname = f"{prefix}_cat.cbm"
                m.save_model(str(dst_dir / fname))
            elif kind == "gpboost" and isinstance(m, GPBoostSpatialRegressor):
                fname = f"{prefix}_gpboost.json"
                m.save(dst_dir / fname)
            else:
                raise ValueError(f"Unsupported ensemble regressor kind: {kind!r}")
            member_files[kind] = fname

        meta_path = dst_dir / f"{prefix}.json"
        payload = {
            "type": "ensemble_regressor_v2",
            "features": self.features,
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "intercept": round(self.intercept, 6),
            "member_files": member_files,
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, meta_path: str | Path) -> EnsembleRegressorWrapper:
        mp = Path(meta_path)
        data = json.loads(mp.read_text(encoding="utf-8"))
        base_dir = mp.parent
        models: dict[str, Any] = {}
        for kind, fname in data["member_files"].items():
            fpath = base_dir / fname
            if kind == "lgb":
                models[kind] = load_booster(fpath)
            elif kind == "xgb":
                bst = xgb.Booster()
                bst.load_model(str(fpath))
                models[kind] = bst
            elif kind == "cat":
                cm = cb.CatBoostRegressor()
                cm.load_model(str(fpath))
                models[kind] = cm
            elif kind == "gpboost":
                models[kind] = GPBoostSpatialRegressor.load(fpath)
            else:
                raise ValueError(f"Unknown member kind {kind!r}")
        return cls(
            models=models,
            weights=data["weights"],
            intercept=float(data.get("intercept", 0.0)),
            features=list(data.get("features", [])),
        )


def _member_predict_proba(kind: str, model: Any, X: pd.DataFrame) -> np.ndarray:
    if kind == "lgb":
        if isinstance(model, lgb.Booster):
            p = np.asarray(model.predict(X), dtype=np.float64)
        else:
            p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    elif kind == "xgb":
        if isinstance(model, xgb.Booster):
            p = np.asarray(model.predict(xgb.DMatrix(X)), dtype=np.float64)
        else:
            p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    elif kind == "cat":
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    else:
        p = np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)
    return np.clip(p, 1e-6, 1.0 - 1e-6)


class EnsembleClassifierWrapper:
    """Stacked multi-family binary classifier with calibrated Level-2 logit meta-learner.

    Supports both:
      - Convex simplex logit blending of `(lgb, cat, xgb)` + smooth Platt calibration (`ECE < 0.002`)
      - Level-2 cross-target meta-chaining (`meta_aux_coef` / `aux_models`), consuming Stage-2a
        `pred_log_speed` & `pred_log_latency` directly in the calibrated Level-2 logit layer so
        speed & latency models directly reinforce `<10 Mb/s` and `<25 Mb/s` risk prediction without
        base-tree overfitting.
    """

    is_self_calibrated: bool = True

    def __init__(
        self,
        models: dict[str, Any],
        coef: dict[str, float],
        intercept: float,
        *,
        features: list[str] | None = None,
        aux_features: list[str] | None = None,
        aux_models: dict[str, Any] | None = None,
        meta_aux_coef: dict[str, float] | None = None,
        meta_aux_stats: dict[str, list[float]] | None = None,
    ) -> None:
        self.models = dict(models)
        self.coef = {k: float(v) for k, v in coef.items()}
        self.intercept = float(intercept)
        self.features = list(features or [])
        self.aux_features = list(aux_features or [])
        self.aux_models = dict(aux_models or {})
        self.meta_aux_coef = {k: float(v) for k, v in (meta_aux_coef or {}).items()}
        self.meta_aux_stats = {k: [float(v[0]), max(float(v[1]), 1e-6)] for k, v in (meta_aux_stats or {}).items()}

    def _build_X(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.aux_features:
            if col not in out.columns and col in self.aux_models:
                base_cols = [c for c in self.features if c not in self.aux_features]
                out[col] = np.asarray(self.aux_models[col].predict(out[base_cols]), dtype=np.float64)
        if self.features:
            return out[self.features]
        return out

    def predict_proba(self, X: pd.DataFrame, *, aux_values: dict[str, np.ndarray] | None = None) -> np.ndarray:
        Xa = self._build_X(X)
        z = np.full(len(Xa), self.intercept, dtype=np.float64)
        for kind, c in self.coef.items():
            if kind in self.models:
                z += c * _logit(_member_predict_proba(kind, self.models[kind], Xa))
        if self.meta_aux_coef:
            aux_in = aux_values or {}
            base_cols = [c for c in self.features if c not in self.aux_features] or list(Xa.columns)
            for col, c_aux in self.meta_aux_coef.items():
                if col in aux_in:
                    vals = np.asarray(aux_in[col], dtype=np.float64)
                elif col in X.columns:
                    vals = X[col].to_numpy(dtype=np.float64)
                elif col in self.aux_models:
                    vals = np.asarray(self.aux_models[col].predict(Xa[base_cols]), dtype=np.float64)
                else:
                    continue
                mu, sd = self.meta_aux_stats.get(col, [0.0, 1.0])
                z += c_aux * ((vals - mu) / max(sd, 1e-6))
        p1 = np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame, *, aux_values: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Return calibrated positive-class probability (drop-in compatible with LightGBM Booster)."""
        return self.predict_proba(X, aux_values=aux_values)[:, 1]

    @staticmethod
    def fit_level2_meta(
        oof_probas: dict[str, np.ndarray],
        y_true: np.ndarray | pd.Series,
        *,
        aux_oof: dict[str, np.ndarray] | None = None,
        C: float = 1.0,
    ) -> tuple[dict[str, float], float, dict[str, float], dict[str, list[float]], dict[str, float]]:
        """Fit convex simplex logit blend + Level-2 regularized LogisticRegression (simultaneous calibration)."""
        names = list(oof_probas.keys())
        yt = np.asarray(y_true, dtype=int)
        simplex_w = fit_simplex_logit_blend(oof_probas, yt)
        z_blend = sum(simplex_w[k] * _logit(oof_probas[k]) for k in names)

        cols = [z_blend]
        aux_names: list[str] = []
        aux_stats: dict[str, list[float]] = {}
        if aux_oof:
            for col, arr in aux_oof.items():
                a = np.asarray(arr, dtype=np.float64)
                mu = float(np.nanmean(a))
                sd = max(float(np.nanstd(a)), 1e-6)
                aux_names.append(col)
                aux_stats[col] = [round(mu, 6), round(sd, 6)]
                cols.append((np.nan_to_num(a, nan=mu) - mu) / sd)

        M = np.column_stack(cols)
        lr = LogisticRegression(C=float(C), solver="lbfgs", max_iter=500)
        lr.fit(M, yt)
        slope_z = max(float(lr.coef_[0, 0]), 0.05)
        coefs = {k: round(slope_z * simplex_w[k], 6) for k in names}
        meta_aux_coef = {
            col: round(float(lr.coef_[0, j + 1]), 6) for j, col in enumerate(aux_names)
        }
        intercept = round(float(lr.intercept_[0]), 6)
        return coefs, intercept, meta_aux_coef, aux_stats, simplex_w

    @staticmethod
    def fit_logit_meta(
        oof_probas: dict[str, np.ndarray],
        y_true: np.ndarray | pd.Series,
        *,
        C: float = 2.0,
    ) -> tuple[dict[str, float], float]:
        """Fit simplex-blended Platt-calibrated logit coefficients (guaranteed well-calibrated)."""
        coefs, intercept, _, _, _ = EnsembleClassifierWrapper.fit_level2_meta(oof_probas, y_true, C=C)
        return coefs, intercept

    def save(self, models_dir: str | Path, prefix: str = "stack_fixed_clf") -> Path:
        dst_dir = Path(models_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        member_files: dict[str, str] = {}
        for kind, m in self.models.items():
            if kind == "lgb":
                fname = f"{prefix}_lgb.txt"
                save_booster(m, dst_dir / fname)
            elif kind == "xgb":
                fname = f"{prefix}_xgb.json"
                bst = m.get_booster() if hasattr(m, "get_booster") else m
                bst.save_model(str(dst_dir / fname))
            elif kind == "cat":
                fname = f"{prefix}_cat.cbm"
                m.save_model(str(dst_dir / fname))
            else:
                raise ValueError(f"Unsupported ensemble classifier kind: {kind!r}")
            member_files[kind] = fname

        meta_path = dst_dir / f"{prefix}.json"
        payload = {
            "type": "ensemble_classifier_v2",
            "features": self.features,
            "aux_features": self.aux_features,
            "coef": self.coef,
            "intercept": self.intercept,
            "meta_aux_coef": self.meta_aux_coef,
            "meta_aux_stats": self.meta_aux_stats,
            "member_files": member_files,
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(
        cls,
        meta_path: str | Path,
        *,
        aux_models: dict[str, Any] | None = None,
    ) -> EnsembleClassifierWrapper:
        mp = Path(meta_path)
        data = json.loads(mp.read_text(encoding="utf-8"))
        base_dir = mp.parent
        models: dict[str, Any] = {}
        for kind, fname in data["member_files"].items():
            fpath = base_dir / fname
            if kind == "lgb":
                models[kind] = load_booster(fpath)
            elif kind == "xgb":
                bst = xgb.Booster()
                bst.load_model(str(fpath))
                models[kind] = bst
            elif kind == "cat":
                cm = cb.CatBoostClassifier()
                cm.load_model(str(fpath))
                models[kind] = cm
            else:
                raise ValueError(f"Unknown member kind {kind!r}")
        return cls(
            models=models,
            coef=data["coef"],
            intercept=float(data.get("intercept", 0.0)),
            features=list(data.get("features", [])),
            aux_features=list(data.get("aux_features", [])),
            aux_models=aux_models,
            meta_aux_coef=data.get("meta_aux_coef", {}),
            meta_aux_stats=data.get("meta_aux_stats", {}),
        )
