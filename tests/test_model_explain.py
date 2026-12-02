import h3
import numpy as np
import pandas as pd
import pytest

from gapmap.explain import batch_top_reasons, shap_values, top_reasons
from gapmap.model import (
    fit,
    fit_classifier,
    fit_quantiles,
    oof_classifier_proba,
    oof_predictions,
    population_sample_weights,
    spatial_cv,
    spatial_groups,
    speed_metrics,
    tune_probability_threshold,
)


def test_model_and_shap_on_synthetic_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"dist_lte_km": rng.uniform(0, 30, 400), "population": rng.uniform(0, 5000, 400)})
    y = pd.Series(10 - 0.2 * X["dist_lte_km"] + rng.normal(0, 0.1, 400))
    groups = np.repeat(np.arange(20), 20)
    params = {"n_estimators": 50, "learning_rate": 0.1, "num_leaves": 15, "random_state": 0}
    cv = spatial_cv(X, y, groups, params, n_splits=4)
    assert cv["r2"].mean() > 0.8

    oof = oof_predictions(X, y, groups, params, n_splits=4)
    assert np.isfinite(oof).all()

    m = fit(X, y, params)
    sv = shap_values(m, X)
    far = int(X["dist_lte_km"].idxmax())
    near = int(X["dist_lte_km"].idxmin())
    r_far = top_reasons(X.iloc[far], sv[far], k=1)[0]
    assert r_far["feature"] == "dist_lte_km" and r_far["direction"] == "negative"

    r_near = top_reasons(X.iloc[near], sv[near], k=5, mode="abs")
    assert len(r_near) == 2  # clamped to n_features
    assert any(r["direction"] == "positive" for r in r_near)

    batch = batch_top_reasons(m, X.head(10), [f"cell_{i}" for i in range(10)], k=2, mode="abs")
    assert len(batch) == 20
    assert {"h3", "rank", "feature", "label", "value", "shap", "direction"} <= set(batch.columns)


def test_population_sample_weights_upweights_undersampled_areas():
    pop = np.array([1000.0, 1000.0, 50000.0])
    tests = np.array([5.0, 100.0, 20000.0])
    w = population_sample_weights(pop, tests, max_ratio=10.0)
    assert w.mean() == pytest.approx(1.0)
    # 1000 pop / 5 tests (ratio 200) must outweigh 50000 pop / 20000 tests (ratio 2.5)
    assert w[0] > w[1] > w[2]


def test_classifier_quantiles_and_spatial_groups():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"dist_lte_km": rng.uniform(0, 40, 300), "population": rng.uniform(10, 2000, 300)})
    y = pd.Series(np.where(X["dist_lte_km"] > 25, np.log1p(5000.0), np.log1p(45000.0)) + rng.normal(0, 0.2, 300))
    yb = (np.expm1(y) < 10_000).astype(int)
    groups = np.repeat(np.arange(15), 20)
    params = {"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 10, "random_state": 1}

    probs = oof_classifier_proba(X, yb, groups, params, n_splits=5)
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    thr = tune_probability_threshold(yb, probs, min_precision=0.3)
    m = speed_metrics(y, y, 10_000, y_prob=probs, prob_threshold=thr)
    assert m["roc_auc"] > 0.9 and m["clf_recall"] > 0.7

    clf = fit_classifier(X, yb, params)
    assert clf.predict_proba(X).shape == (300, 2)

    q = fit_quantiles(X, y, params, alphas=(0.10, 0.90))
    assert float(np.mean(q[0.90].predict(X) >= q[0.10].predict(X))) > 0.9

    c = h3.latlng_to_cell(39.78, 30.52, 7)
    sg = spatial_groups([c], block_resolution=4)
    assert h3.get_resolution(sg[0]) == 4


def test_speed_metrics_perfect_and_zero_slow_edge():
    y = np.log1p(np.array([5000.0, 20000.0, 50000.0]))
    m = speed_metrics(y, y, 10_000)
    assert m["r2_log"] == 1.0 and m["slow_recall"] == 1.0 and m["slow_f1"] == 1.0 and m["median_abs_err_mbps"] == 0.0

    y_fast = np.log1p(np.array([25000.0, 30000.0, 50000.0]))
    m_fast = speed_metrics(y_fast, y_fast, 10_000)
    assert m_fast["slow_actual"] == 0 and np.isnan(m_fast["slow_recall"])
