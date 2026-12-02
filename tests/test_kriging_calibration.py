"""Unit tests for Hybrid Matérn Regression-Kriging, IPW, Platt/Isotonic calibration & Split CQR."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gapmap.calibration import (
    IsotonicProbabilityCalibrator,
    PlattProbabilityCalibrator,
    apply_conformal_intervals,
    conformal_quantile_margin,
    expected_calibration_error,
    inverse_propensity_weights,
    load_calibrator,
)
from gapmap.kriging import LocalMaternKriging, fit_matern_variogram


def test_local_matern_kriging_recovers_spatial_field_and_decays_far_away():
    rng = np.random.default_rng(7)
    # 120 measured points around Ankara with a smooth zero-mean pocket (+0.8 south, -0.8 north)
    lat = rng.uniform(39.75, 40.05, 120)
    lon = rng.uniform(32.65, 33.05, 120)
    field = 0.8 * np.cos((lat - 39.75) * np.pi / 0.30) + rng.normal(0.0, 0.06, 120)

    vg = fit_matern_variogram(lat, lon, field)
    assert vg.sill > 0.0 and vg.range_km >= 1.5

    kr = LocalMaternKriging(k_neighbors=12).fit(lat, lon, field, variogram=vg)
    south_pred, near_std = kr.predict(np.array([39.77]), np.array([32.85]), return_std=True)
    north_pred = kr.predict(np.array([40.03]), np.array([32.85]))
    far_pred, far_std = kr.predict(np.array([36.0]), np.array([44.0]), return_std=True)
    assert south_pred[0] > 0.45
    assert north_pred[0] < -0.45
    assert abs(far_pred[0]) < 1e-6
    assert far_std[0] > near_std[0]


def test_inverse_propensity_weights_upweights_rural_rare_measurements():
    rng = np.random.default_rng(11)
    n = 600
    pop = rng.lognormal(mean=4.0, sigma=1.4, size=n)
    dist = rng.uniform(0.2, 12.0, size=n)
    # Urban high-pop / close-tower cells are measured much more frequently
    prob_m = 1.0 / (1.0 + np.exp(-(0.004 * pop - 0.35 * dist + 0.5)))
    is_meas = rng.uniform(0.0, 1.0, size=n) < prob_m
    X = pd.DataFrame({"population": pop, "dist_lte_km": dist})

    w, diag = inverse_propensity_weights(X, is_meas, power=0.65, min_weight=0.25, max_weight=10.0, random_state=11)
    assert len(w) == int(is_meas.sum())
    assert abs(float(np.mean(w)) - 1.0) < 1e-6
    assert diag["propensity_auc"] > 0.65
    # Rural measured cells (far from tower) should receive larger weights than urban measured cells
    meas_dist = dist[is_meas]
    assert float(w[meas_dist > np.median(meas_dist)].mean()) > float(w[meas_dist <= np.median(meas_dist)].mean())


def test_platt_and_isotonic_calibrator_roundtrip_json(tmp_path: Path):
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 1.5, 400)
    true_p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0.0, 1.0, 400) < true_p).astype(int)
    # Overconfident raw probabilities
    raw_p = 1.0 / (1.0 + np.exp(-2.5 * z))

    platt = PlattProbabilityCalibrator().fit(raw_p, y)
    p_path = platt.save(tmp_path / "platt.json")
    platt2 = load_calibrator(p_path)
    cal_p = platt2.transform(raw_p)
    assert expected_calibration_error(y, cal_p) < expected_calibration_error(y, raw_p)

    iso = IsotonicProbabilityCalibrator().fit(raw_p, y)
    i_path = iso.save(tmp_path / "iso.json")
    iso2 = load_calibrator(i_path)
    np.testing.assert_allclose(iso2.transform(raw_p), iso.transform(raw_p), atol=1e-5)


def test_conformal_quantile_margin_achieves_target_coverage():
    rng = np.random.default_rng(99)
    n = 1000
    y = rng.normal(10.0, 1.0, n)
    # Deliberately too-narrow raw quantile bands (~50% coverage instead of 80%)
    q_lo = np.full(n, 9.3)
    q_hi = np.full(n, 10.7)
    q_m = conformal_quantile_margin(y[:500], q_lo[:500], q_hi[:500], alpha=0.20)
    assert q_m > 0.4
    lo_c, hi_c = apply_conformal_intervals(q_lo[500:], q_hi[500:], q_m)
    cov = float(np.mean((y[500:] >= lo_c) & (y[500:] <= hi_c)))
    assert 0.76 <= cov <= 0.85


def test_empirical_bayes_kappa_and_combined_ipw_precision_weights():
    from gapmap.calibration import combined_ipw_precision_weights, estimate_sampling_variance_kappa

    rng = np.random.default_rng(7)
    n_tests = np.concatenate([
        np.full(200, 1.0), np.full(200, 3.0), np.full(200, 12.0), np.full(200, 80.0), np.full(200, 300.0)
    ])
    true_mu = rng.normal(10.0, 0.5, len(n_tests))
    y_obs = true_mu + rng.normal(0.0, 1.2 / np.sqrt(n_tests))
    kappa, diag = estimate_sampling_variance_kappa(y_obs, n_tests)
    assert 1.5 <= kappa <= 12.0
    assert diag["sigma2_within"] > 0.0

    ipw = np.ones(len(n_tests), dtype=float)
    w, wdiag = combined_ipw_precision_weights(ipw, n_tests, kappa=kappa)
    assert np.isclose(np.mean(w), 1.0, atol=1e-6)
    # 300-test blocks strictly outweigh 1-test blocks given equal IPW
    assert float(np.mean(w[n_tests == 300])) > float(np.mean(w[n_tests == 1]))
    assert wdiag["precision_min"] < wdiag["precision_mean"]


def test_oof_spatial_lags_zero_self_and_fold_leakage():
    from gapmap.spatial_lags import compute_oof_spatial_lags, compute_spatial_lag_from_reference

    # Two clusters 0.5 km apart in different folds; extreme self value must never leak into own lag
    lat = np.array([39.900, 39.904, 39.908, 39.912, 39.916, 40.500, 40.504, 40.508, 40.512, 40.516])
    lon = np.array([32.800, 32.800, 32.800, 32.800, 32.800, 32.800, 32.800, 32.800, 32.800, 32.800])
    vals = np.array([0.80, 0.80, 0.80, 0.80, 0.80, 0.12, 0.12, 0.12, 0.12, 0.12])
    groups = np.array(["g0", "g1", "g2", "g3", "g4", "g0", "g1", "g2", "g3", "g4"])

    lag_oof, dist_oof = compute_oof_spatial_lags(lat, lon, vals, groups, k=4, range_km=4.0, n_splits=5)
    # Cluster 1 (fiber ~0.80) strictly higher lag than Cluster 2 (ADSL ~0.12) without using self
    assert float(np.mean(lag_oof[:5])) > 0.65
    assert float(np.mean(lag_oof[5:])) < 0.25
    assert np.all(dist_oof > 0.1)

    # Direct self-exclusion guard: point 0 has extreme value 1.9, neighbor 1 has 0.15
    lag_ref, dist_ref = compute_spatial_lag_from_reference(
        np.array([39.900]), np.array([32.800]),
        np.array([39.900, 39.905]), np.array([32.800, 32.800]),
        np.array([1.90, 0.15]),
        k=2, range_km=4.0, exclude_self_km=0.05, prior_value=0.20,
    )
    assert lag_ref[0] < 0.25
    assert dist_ref[0] > 0.4
