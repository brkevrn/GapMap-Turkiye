"""Joint Gaussian Process Tree Boosting (`GPBoost`, Sigrist JMLR 2022) on H3 Res-9 coordinates.

Jointly optimizes non-linear gradient-boosted regression trees F(X) and a Vecchia Matérn-3/2
spatial Gaussian Process random effect S(s) inside a single marginal likelihood.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gpboost as gpb
import numpy as np
import pandas as pd

from .kriging import project_latlon_km


def _deduplicate_coords(xy: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Add deterministic sub-meter jitter ONLY if duplicate coordinates exist (guards GP Cholesky)."""
    out = np.asarray(xy, dtype=np.float64).copy()
    if len(out) <= 1:
        return out
    rounded = np.round(out, 5)
    _, inv, counts = np.unique(rounded, axis=0, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        rng = np.random.default_rng(42)
        dup_mask = counts[inv] > 1
        out[dup_mask] += rng.normal(0.0, eps, size=(int(dup_mask.sum()), 2))
    return out


class GPBoostSpatialRegressor:
    """Vecchia Matérn-3/2 GPBoost regressor with clean fixed + spatial random-effect decomposition."""

    def __init__(
        self,
        *,
        num_neighbors: int = 20,
        cov_fct_shape: float = 1.5,
        params: dict[str, Any] | None = None,
        num_boost_round: int = 260,
        random_state: int = 42,
    ) -> None:
        self.num_neighbors = int(num_neighbors)
        self.cov_fct_shape = float(cov_fct_shape)
        self.params = dict(params or {})
        self.num_boost_round = int(num_boost_round)
        self.random_state = int(random_state)
        self.ref_lat_deg_: float = 39.0
        self.features_: list[str] = []
        self.booster_: gpb.Booster | None = None
        self.cov_params_: dict[str, float] = {}
        self._train_origin_xy_: np.ndarray = np.zeros((1, 2), dtype=np.float64)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        lat: np.ndarray | pd.Series,
        lon: np.ndarray | pd.Series,
        *,
        monotone_constraints: list[int] | None = None,
    ) -> GPBoostSpatialRegressor:
        self.features_ = list(X.columns)
        xy, ref_lat = project_latlon_km(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        self.ref_lat_deg_ = float(ref_lat)
        xy = _deduplicate_coords(xy)
        self._train_origin_xy_ = xy[:1].copy()

        k_nb = min(self.num_neighbors, max(len(xy) - 1, 1))
        gp_approx = "vecchia" if len(xy) > 250 else "none"
        gp_model = gpb.GPModel(
            gp_coords=xy,
            cov_function="matern",
            cov_fct_shape=self.cov_fct_shape,
            gp_approx=gp_approx,
            num_neighbors=k_nb,
            likelihood="gaussian",
            vecchia_ordering="random",
            seed=self.random_state,
        )
        gp_model.set_optim_params(params={"trace": False, "maxit": 200})

        bp: dict[str, Any] = {
            "objective": "regression_l2",
            "learning_rate": float(self.params.get("learning_rate", 0.035)),
            "num_leaves": int(self.params.get("num_leaves", 31)),
            "max_depth": int(self.params.get("max_depth", 6)),
            "min_data_in_leaf": int(self.params.get("min_child_samples", 80)),
            "feature_fraction": float(self.params.get("colsample_bytree", 0.8)),
            "lambda_l1": float(self.params.get("reg_alpha", 1.0)),
            "lambda_l2": float(self.params.get("reg_lambda", 5.0)),
            "seed": self.random_state,
            "verbose": -1,
        }
        if monotone_constraints is not None and any(c != 0 for c in monotone_constraints):
            bp["monotone_constraints"] = list(monotone_constraints)

        ds = gpb.Dataset(data=X, label=np.asarray(y, dtype=np.float64))
        self.booster_ = gpb.train(
            params=bp,
            train_set=ds,
            gp_model=gp_model,
            num_boost_round=self.num_boost_round,
            verbose_eval=False,
        )
        try:
            cp_df = gp_model.get_cov_pars()
            self.cov_params_ = {str(c): round(float(cp_df.iloc[0][c]), 5) for c in cp_df.columns}
        except Exception:
            self.cov_params_ = {}
        return self

    def predict_components(
        self,
        X: pd.DataFrame,
        lat: np.ndarray | pd.Series,
        lon: np.ndarray | pd.Series,
        *,
        predict_var: bool = False,
        batch_size: int = 100_000,
    ) -> dict[str, np.ndarray]:
        """Return `fixed_effect`, `random_effect`, `total`, and optional `random_effect_std`."""
        if self.booster_ is None:
            raise RuntimeError("GPBoostSpatialRegressor must be fitted before predict")
        la = np.asarray(lat, dtype=float)
        lo = np.asarray(lon, dtype=float)
        xy, _ = project_latlon_km(la, lo, ref_lat_deg=self.ref_lat_deg_)
        n = len(X)
        fixed = np.empty(n, dtype=np.float64)
        re = np.empty(n, dtype=np.float64)
        re_std = np.zeros(n, dtype=np.float64) if predict_var else None

        for start in range(0, n, int(batch_size)):
            end = min(start + int(batch_size), n)
            pr = self.booster_.predict(
                data=X.iloc[start:end],
                gp_coords_pred=xy[start:end],
                pred_latent=True,
                predict_var=predict_var,
            )
            fixed[start:end] = np.asarray(pr["fixed_effect"], dtype=np.float64)
            re[start:end] = np.asarray(pr["random_effect_mean"], dtype=np.float64)
            if predict_var and re_std is not None and pr.get("random_effect_cov") is not None:
                re_std[start:end] = np.sqrt(np.clip(np.asarray(pr["random_effect_cov"], dtype=np.float64), 0.0, None))

        out = {"fixed_effect": fixed, "random_effect": re, "total": fixed + re}
        if re_std is not None:
            out["random_effect_std"] = re_std
        return out

    def predict_fixed(self, X: pd.DataFrame) -> np.ndarray:
        """Predict ONLY the structural tree component F(X) (no spatial random effect; fast for What-If)."""
        if self.booster_ is None:
            raise RuntimeError("GPBoostSpatialRegressor must be fitted before predict")
        dummy_coords = np.repeat(self._train_origin_xy_, len(X), axis=0)
        pr = self.booster_.predict(data=X, gp_coords_pred=dummy_coords, pred_latent=True, predict_var=False)
        return np.asarray(pr["fixed_effect"], dtype=np.float64)

    def predict(
        self,
        X: pd.DataFrame,
        lat: np.ndarray | pd.Series | None = None,
        lon: np.ndarray | pd.Series | None = None,
    ) -> np.ndarray:
        """Predict total F(X) + S(s) when lat/lon provided, or structural F(X) when omitted."""
        if lat is None or lon is None:
            return self.predict_fixed(X)
        return self.predict_components(X, lat, lon)["total"]

    def shap_values(self, X: pd.DataFrame, batch_size: int = 100_000) -> np.ndarray:
        """Compute exact native C++ TreeSHAP values for the tree fixed-effect component F(X)."""
        if self.booster_ is None:
            raise RuntimeError("GPBoostSpatialRegressor must be fitted before shap_values")
        n = len(X)
        n_f = X.shape[1]
        out = np.empty((n, n_f), dtype=np.float64)
        for start in range(0, n, int(batch_size)):
            end = min(start + int(batch_size), n)
            dummy_coords = np.repeat(self._train_origin_xy_, end - start, axis=0)
            contrib = np.asarray(
                self.booster_.predict(data=X.iloc[start:end], gp_coords_pred=dummy_coords, pred_contrib=True),
                dtype=np.float64,
            )
            out[start:end] = contrib[:, :n_f]
        return out

    def save(self, model_path: str | Path) -> Path:
        """Save GPBoost booster + Vecchia GPModel and projection metadata."""
        if self.booster_ is None:
            raise RuntimeError("Cannot save unfitted GPBoostSpatialRegressor")
        dst = Path(model_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self.booster_.save_model(str(dst))
        meta_path = dst.with_suffix(".meta.json")
        meta = {
            "ref_lat_deg": self.ref_lat_deg_,
            "features": self.features_,
            "num_neighbors": self.num_neighbors,
            "cov_fct_shape": self.cov_fct_shape,
            "cov_params": self.cov_params_,
            "train_origin_xy": self._train_origin_xy_.tolist(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return dst

    @classmethod
    def load(cls, model_path: str | Path) -> GPBoostSpatialRegressor:
        src = Path(model_path)
        meta_path = src.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        obj = cls(
            num_neighbors=int(meta.get("num_neighbors", 20)),
            cov_fct_shape=float(meta.get("cov_fct_shape", 1.5)),
        )
        obj.ref_lat_deg_ = float(meta.get("ref_lat_deg", 39.0))
        obj.features_ = list(meta.get("features", []))
        obj.cov_params_ = dict(meta.get("cov_params", {}))
        origin = meta.get("train_origin_xy")
        if origin:
            obj._train_origin_xy_ = np.asarray(origin, dtype=np.float64)
        obj.booster_ = gpb.Booster(model_file=str(src))
        return obj
