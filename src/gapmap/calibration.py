"""Sampling-bias correction (IPW), Isotonic probability calibration & Split Conformal CQR.

Addresses three core challenges in crowdsourced telecom mapping:
  1. Sampling selection bias (Inverse Propensity Weighting, `P(measured | X_struct)`):
     upweights underrepresented rural cells so regression predictions do not stay urban-biased.
  2. Underserved probability calibration (Isotonic Regression): aligns predicted `underserved_prob`
     with true out-of-sample underserved frequencies (tracked via Brier Score & ECE).
  3. Split Conformalized Quantile Regression (CQR; Romano, Patterson & Candès, 2019): guarantees
     valid finite-sample coverage (e.g. 80%) for `[pred_p10, pred_p90]` on spatial holdouts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def inverse_propensity_weights(
    X_all: pd.DataFrame,
    is_measured: np.ndarray | pd.Series,
    power: float = 0.65,
    min_weight: float = 0.25,
    max_weight: float = 10.0,
    random_state: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate stabilized Inverse Propensity Weights (IPW) for measured training rows.

    Fits a shallow, regularized propensity classifier `P(measured = 1 | X_struct)` on all
    inhabited cells and computes tempered stabilized weights `(P(M=1) / p_hat(x))^power`
    clipped to `[min_weight, max_weight]` and normalized to mean 1.0 on measured rows.
    """
    meas = np.asarray(is_measured, dtype=bool)
    n_meas = int(meas.sum())
    if n_meas == 0 or n_meas == len(meas):
        return np.ones(n_meas, dtype=float), {"propensity_auc": 0.5, "ess_ratio": 1.0}

    # Strictly exclude speed/mobile/spatial-lag columns from propensity features
    prop_cols = [
        c for c in X_all.columns
        if not str(c).startswith(("fixed_", "mobile_", "prov_", "btk_", "tuik_", "nbr_", "nearest_measured_"))
    ]
    Xp = X_all[prop_cols]
    y_m = meas.astype(int)
    clf = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(Xp, y_m)
    p_hat = np.clip(clf.predict_proba(Xp)[:, 1], 0.005, 0.995)
    p_bar = float(np.mean(y_m))
    auc = float(roc_auc_score(y_m, p_hat))

    p_meas = p_hat[meas]
    raw_w = (p_bar / p_meas) ** float(power)
    w = np.clip(raw_w, float(min_weight), float(max_weight))
    w = w / float(np.mean(w))
    ess = float((w.sum() ** 2) / np.sum(w ** 2))
    diag = {
        "propensity_auc": round(auc, 3),
        "p_meas_mean_measured": round(float(np.mean(p_meas)), 4),
        "p_meas_mean_unmeasured": round(float(np.mean(p_hat[~meas])), 4),
        "weight_min": round(float(np.min(w)), 3),
        "weight_max": round(float(np.max(w)), 3),
        "ess_ratio": round(ess / max(n_meas, 1), 3),
    }
    return w, diag


def expected_calibration_error(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp[mask]))
        ece += (cnt / len(yt)) * abs(acc - conf)
    return float(ece)


class IsotonicProbabilityCalibrator:
    """JSON-serializable monotonic Isotonic probability calibrator (zero pickle risk)."""

    def __init__(self, x_knots: list[float] | None = None, y_knots: list[float] | None = None) -> None:
        self.x_knots = list(x_knots or [])
        self.y_knots = list(y_knots or [])

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray | pd.Series) -> IsotonicProbabilityCalibrator:
        p = np.clip(np.asarray(raw_proba, dtype=float), 0.0, 1.0)
        y = np.asarray(y_true, dtype=float)
        if len(p) < 10 or len(np.unique(y)) < 2:
            self.x_knots = [0.0, 1.0]
            self.y_knots = [0.0, 1.0]
            return self
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p, y)
        self.x_knots = [round(float(v), 6) for v in iso.X_thresholds_]
        self.y_knots = [round(float(v), 6) for v in iso.y_thresholds_]
        return self

    def transform(self, raw_proba: np.ndarray | pd.Series) -> np.ndarray:
        p = np.clip(np.asarray(raw_proba, dtype=float), 0.0, 1.0)
        if len(self.x_knots) < 2:
            return p
        return np.clip(np.interp(p, self.x_knots, self.y_knots), 0.0, 1.0)

    def save(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = {"type": "isotonic_1d", "x_knots": self.x_knots, "y_knots": self.y_knots}
        dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dst

    @classmethod
    def load(cls, path: str | Path) -> IsotonicProbabilityCalibrator:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(x_knots=data.get("x_knots", []), y_knots=data.get("y_knots", []))


class PlattProbabilityCalibrator:
    """Strictly monotonic, smooth Platt (logit-scale) sigmoid probability calibrator.

    Preserves exact ranking (`ROC-AUC` & `PR-AUC` unchanged) with zero step-function
    plateaus, and serializes cleanly as 2 JSON floats (`slope`, `intercept`).
    """

    def __init__(self, slope: float = 1.0, intercept: float = 0.0) -> None:
        self.slope = float(slope)
        self.intercept = float(intercept)

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc))

    def fit(self, raw_proba: np.ndarray, y_true: np.ndarray | pd.Series) -> PlattProbabilityCalibrator:
        p = np.asarray(raw_proba, dtype=float)
        y = np.asarray(y_true, dtype=int)
        if len(p) < 10 or len(np.unique(y)) < 2:
            self.slope, self.intercept = 1.0, 0.0
            return self
        z = self._logit(p).reshape(-1, 1)
        lr = LogisticRegression(C=10.0, solver="lbfgs")
        lr.fit(z, y)
        self.slope = max(float(lr.coef_[0, 0]), 0.05)
        self.intercept = float(lr.intercept_[0])
        return self

    def transform(self, raw_proba: np.ndarray | pd.Series) -> np.ndarray:
        z = self.slope * self._logit(np.asarray(raw_proba, dtype=float)) + self.intercept
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), 0.0, 1.0)

    def save(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = {"type": "platt_sigmoid", "slope": round(self.slope, 6), "intercept": round(self.intercept, 6)}
        dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return dst

    @classmethod
    def load(cls, path: str | Path) -> PlattProbabilityCalibrator:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(slope=float(data.get("slope", 1.0)), intercept=float(data.get("intercept", 0.0)))


def load_calibrator(path: str | Path) -> PlattProbabilityCalibrator | IsotonicProbabilityCalibrator:
    """Load either a Platt sigmoid or Isotonic JSON probability calibrator."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") == "platt_sigmoid":
        return PlattProbabilityCalibrator(
            slope=float(data.get("slope", 1.0)),
            intercept=float(data.get("intercept", 0.0)),
        )
    return IsotonicProbabilityCalibrator(x_knots=data.get("x_knots", []), y_knots=data.get("y_knots", []))


def oof_platt_calibrated_proba(
    y_true: np.ndarray | pd.Series,
    raw_oof_prob: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Strictly out-of-fold Platt sigmoid calibration evaluated under spatial blocks."""
    yt = np.asarray(y_true, dtype=int)
    rp = np.asarray(raw_oof_prob, dtype=float)
    cal = np.full(len(yt), np.nan, dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(rp[:, None], yt, groups):
        pl = PlattProbabilityCalibrator().fit(rp[tr], yt[tr])
        cal[te] = pl.transform(rp[te])
    return cal


def oof_isotonic_calibrated_proba(
    y_true: np.ndarray | pd.Series,
    raw_oof_prob: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Strictly out-of-fold Isotonic calibration evaluated under spatial blocks."""
    yt = np.asarray(y_true, dtype=int)
    rp = np.asarray(raw_oof_prob, dtype=float)
    cal = np.full(len(yt), np.nan, dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(rp[:, None], yt, groups):
        iso = IsotonicProbabilityCalibrator().fit(rp[tr], yt[tr])
        cal[te] = iso.transform(rp[te])
    return cal


def conformal_quantile_margin(
    y_true: np.ndarray | pd.Series,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Split Conformalized Quantile Regression (CQR) margin in log-speed space.

    Computes nonconformity scores `E_i = max(q_lo_i - y_i, y_i - q_hi_i)` and returns
    the finite-sample `(1 - alpha) * (1 + 1/n)` quantile `Q_conf`. Adding `[-Q_conf, +Q_conf]`
    guarantees `>= (1 - alpha)` marginal coverage on exchangeable/spatial holdouts.
    """
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(q_lo, dtype=float)
    hi = np.asarray(q_hi, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    yt, lo, hi = yt[ok], lo[ok], hi[ok]
    n = len(yt)
    if n < 10:
        return 0.0
    scores = np.maximum(lo - yt, yt - hi)
    level = min(1.0, float(np.ceil((1.0 - float(alpha)) * (n + 1))) / n)
    return float(np.quantile(scores, level, method="higher"))


def apply_conformal_intervals(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    q_margin: float,
    point_pred: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply CQR margin to `[q_lo, q_hi]` in log-speed space, ensuring valid ordering."""
    lo = np.asarray(q_lo, dtype=float) - float(q_margin)
    hi = np.asarray(q_hi, dtype=float) + float(q_margin)
    if point_pred is not None:
        pp = np.asarray(point_pred, dtype=float)
        lo = np.minimum(lo, pp)
        hi = np.maximum(hi, pp)
    lo = np.maximum(lo, 0.0)
    hi = np.maximum(hi, lo)
    return lo, hi


def oof_conformal_quantiles(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    params: dict[str, Any],
    alphas: tuple[float, float] = (0.10, 0.90),
    n_splits: int = 5,
    sample_weight: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    """Run spatial-block OOF quantile predictions and audit raw vs CQR spatial coverage."""
    from .model import fit_quantiles

    n = len(y)
    oof_lo = np.full(n, np.nan, dtype=float)
    oof_hi = np.full(n, np.nan, dtype=float)
    sw_a = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    target_alpha = 1.0 - (alphas[1] - alphas[0])

    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        sw = None if sw_a is None else sw_a[tr]
        qm = fit_quantiles(X.iloc[tr], y.iloc[tr], params, alphas=alphas, sample_weight=sw)
        oof_lo[te] = qm[alphas[0]].predict(X.iloc[te])
        oof_hi[te] = qm[alphas[1]].predict(X.iloc[te])

    y_a = np.asarray(y, dtype=float)
    if eval_mask is not None:
        em = np.asarray(eval_mask, dtype=bool)
        y_e, lo_e, hi_e, g_e = y_a[em], oof_lo[em], oof_hi[em], np.asarray(groups)[em]
    else:
        y_e, lo_e, hi_e, g_e = y_a, oof_lo, oof_hi, np.asarray(groups)

    raw_cov = float(np.mean((y_e >= lo_e) & (y_e <= hi_e)))

    # Evaluate strictly out-of-fold CQR coverage across spatial blocks
    cqr_in = np.zeros(len(y_e), dtype=bool)
    fold_margins: list[float] = []
    for tr, te in GroupKFold(n_splits=n_splits).split(y_e[:, None], y_e, g_e):
        q_m = conformal_quantile_margin(y_e[tr], lo_e[tr], hi_e[tr], alpha=target_alpha)
        fold_margins.append(q_m)
        lo_c, hi_c = apply_conformal_intervals(lo_e[te], hi_e[te], q_m)
        cqr_in[te] = (y_e[te] >= lo_c) & (y_e[te] <= hi_c)

    q_final = conformal_quantile_margin(y_e, lo_e, hi_e, alpha=target_alpha)
    diag = {
        "target_coverage": round(1.0 - target_alpha, 3),
        "raw_spatial_oof_coverage": round(raw_cov, 4),
        "cqr_spatial_oof_coverage": round(float(np.mean(cqr_in)), 4),
        "conformal_q_log": round(q_final, 4),
        "mean_fold_q_log": round(float(np.mean(fold_margins)), 4),
    }
    return oof_lo, oof_hi, q_final, diag


def estimate_sampling_variance_kappa(
    y_log: np.ndarray | pd.Series,
    n_tests: np.ndarray | pd.Series,
    *,
    min_kappa: float = 1.5,
    max_kappa: float = 12.0,
) -> tuple[float, dict[str, float]]:
    """Estimate Empirical Bayes / Fay-Herriot variance ratio kappa = sigma^2_within / sigma^2_between.

    Fits Var(y | bucket) ~ sigma^2_between + sigma^2_within * E[1 / n_tests | bucket] across
    test-count buckets so low-test cells get precision-calibrated weights `n / (n + kappa)`.
    """
    y = np.asarray(y_log, dtype=float)
    n = np.asarray(n_tests, dtype=float)
    ok = np.isfinite(y) & np.isfinite(n) & (n >= 1.0)
    y, n = y[ok], n[ok]
    if len(y) < 100:
        return 4.0, {"sigma2_between": 0.0, "sigma2_within": 0.0, "kappa": 4.0}

    edges = [1.0, 2.0, 5.0, 10.0, 25.0, 60.0, 150.0, 1e9]
    inv_n_means: list[float] = []
    bucket_vars: list[float] = []
    bucket_counts: list[float] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n >= lo) & (n < hi)
        cnt = int(m.sum())
        if cnt >= 30:
            inv_n_means.append(float(np.mean(1.0 / n[m])))
            bucket_vars.append(float(np.var(y[m])))
            bucket_counts.append(float(cnt))

    if len(inv_n_means) < 3:
        return 4.0, {"sigma2_between": float(np.var(y)), "sigma2_within": 0.0, "kappa": 4.0}

    x = np.asarray(inv_n_means, dtype=float)
    v = np.asarray(bucket_vars, dtype=float)
    w = np.sqrt(np.asarray(bucket_counts, dtype=float))
    # Weighted OLS for v = a + b * x
    w_sum = float(np.sum(w))
    x_bar = float(np.sum(w * x) / w_sum)
    v_bar = float(np.sum(w * v) / w_sum)
    denom = float(np.sum(w * (x - x_bar) ** 2))
    slope = float(np.sum(w * (x - x_bar) * (v - v_bar)) / denom) if denom > 1e-12 else 0.0
    sigma2_within = max(slope, 0.0)
    sigma2_between = max(v_bar - sigma2_within * x_bar, float(np.min(v)) * 0.5, 1e-4)
    raw_kappa = sigma2_within / sigma2_between
    kappa = float(np.clip(raw_kappa, float(min_kappa), float(max_kappa)))
    diag = {
        "sigma2_between": round(sigma2_between, 4),
        "sigma2_within": round(sigma2_within, 4),
        "raw_kappa": round(raw_kappa, 3),
        "kappa": round(kappa, 3),
    }
    return kappa, diag


def combined_ipw_precision_weights(
    ipw_weights: np.ndarray | pd.Series,
    n_tests: np.ndarray | pd.Series,
    *,
    kappa: float = 4.0,
    min_weight: float = 0.20,
    max_weight: float = 10.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Combine rural IPW weights with Fay-Herriot precision factor `n / (n + kappa)`.

    Preserves rural propensity upweighting while gently downweighting 1-4 test noisy labels.
    """
    ipw = np.asarray(ipw_weights, dtype=float)
    n = np.maximum(np.asarray(n_tests, dtype=float), 1.0)
    k = max(float(kappa), 0.1)
    prec = n / (n + k)
    raw = ipw * prec
    w = np.clip(raw, float(min_weight), float(max_weight))
    mean_w = float(np.mean(w))
    if mean_w > 0:
        w = w / mean_w
    ess = float((w.sum() ** 2) / max(float(np.sum(w ** 2)), 1e-12))
    diag = {
        "kappa": round(k, 3),
        "precision_min": round(float(np.min(prec)), 3),
        "precision_mean": round(float(np.mean(prec)), 3),
        "weight_min": round(float(np.min(w)), 3),
        "weight_max": round(float(np.max(w)), 3),
        "ess_ratio": round(ess / max(len(w), 1), 3),
    }
    return w, diag
