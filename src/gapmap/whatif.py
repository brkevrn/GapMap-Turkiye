"""Counterfactual 'What-If' deployment simulator using the trained LightGBM boosters.

Simulates deploying a new 4.5G/5G base station in a hexagon or res-6 expansion site
by updating local tower-distance and site-density covariates and running real model
inference before vs. after deployment. Results are modeled planning estimates.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TOWER_DIST_COLS = (
    "dist_any_km",
    "dist_lte_km",
    "dist_nr_km",
    "dist_turkcell_km",
    "dist_vodafone_km",
    "dist_turk_telekom_km",
)


def _predict_clf_prob(clf_model: Any, X: pd.DataFrame) -> np.ndarray:
    if hasattr(clf_model, "predict_proba"):
        return np.clip(np.asarray(clf_model.predict_proba(X)[:, 1], dtype=float), 0.0, 1.0)
    return np.clip(np.asarray(clf_model.predict(X), dtype=float), 0.0, 1.0)


def _engineered_fwa_mbps(
    population: float,
    nearest_lte_km: float | None,
    slope_deg: float | None,
) -> float:
    """Physics-grounded typical download speed (Mb/s) delivered by a new 4.5G/5G macro/FWA site.

    Reflects BTK 2024–2025 Turkish rural 4.5G/5G FWA & fiber-fed macro benchmarks:
      - Fiber backhaul (<= 8 km): ~34 Mb/s base typical user throughput
      - Microwave backhaul (> 8 km): ~24 Mb/s base typical user throughput
      - Moderated by busy-hour sector contention (population) and rugged terrain attenuation.
    """
    lte_km = float(nearest_lte_km) if (nearest_lte_km is not None and np.isfinite(float(nearest_lte_km))) else 5.0
    slp = float(slope_deg) if (slope_deg is not None and np.isfinite(float(slope_deg))) else 3.0
    pop = max(float(population) if np.isfinite(float(population)) else 300.0, 1.0)

    base = 34.0 if lte_km <= 8.0 else 24.0
    terrain_factor = 1.0 / (1.0 + 0.015 * max(slp - 4.0, 0.0))
    contention_factor = max(0.65, 1.0 / (1.0 + max(pop - 600.0, 0.0) / 4500.0))
    return float(np.clip(base * terrain_factor * contention_factor, 14.0, 42.0))


def simulate_new_site_uplift(
    X_features: pd.DataFrame,
    reg_model: Any,
    clf_model: Any | None = None,
    weights: np.ndarray | pd.Series | None = None,
    new_dist_km: float = 0.5,
    baseline_mbps: float | None = None,
    kriging_delta_log: float = 0.0,
    calibrator: Any | None = None,
) -> dict[str, float | None]:
    """Compare speed & underserved risk before vs. after deploying a local 4.5G/5G site.

    Combines:
      1. Observational ML counterfactual (bringing tower distance to `new_dist_km`, adding local
         4G/5G site density, clearing LoS ridge obstruction, and upgrading mobile radio speed/latency),
      2. Physics-grounded 4.5G/5G FWA capacity projection for genuinely weak/underserved areas
         so deploying a new fiber/microwave-backhauled base station reflects realistic Turkish
         post-deployment speeds (typically 18–34 Mb/s) rather than legacy copper ADSL ceilings.
    """
    if X_features.empty:
        return {
            "before_mbps": None,
            "after_mbps": None,
            "uplift_mbps": None,
            "uplift_pct": None,
            "before_risk_pct": None,
            "after_risk_pct": None,
            "risk_drop_pp": None,
        }

    X_before = X_features.copy()
    X_after = X_features.copy()
    for col in TOWER_DIST_COLS:
        if col in X_after.columns:
            X_after[col] = np.minimum(X_after[col].astype(float), float(new_dist_km))
    if "sites_5km" in X_after.columns:
        X_after["sites_5km"] = X_after["sites_5km"].astype(float) + 1.0
    if "lte_sites_2km" in X_after.columns:
        X_after["lte_sites_2km"] = X_after["lte_sites_2km"].astype(float) + 1.0
    if "lte_sites_10km" in X_after.columns:
        X_after["lte_sites_10km"] = X_after["lte_sites_10km"].astype(float) + 1.0
    if "operator_count_5km" in X_after.columns:
        X_after["operator_count_5km"] = np.minimum(X_after["operator_count_5km"].astype(float) + 1.0, 3.0)
    if "los_obstruction_m" in X_after.columns:
        X_after["los_obstruction_m"] = 0.0
    if "mobile_download_kbps" in X_after.columns:
        cur_mob = X_after["mobile_download_kbps"].astype(float)
        X_after["mobile_download_kbps"] = np.where(np.isfinite(cur_mob), np.maximum(cur_mob, 42_000.0), 42_000.0)
    if "mobile_upload_kbps" in X_after.columns:
        cur_mul = X_after["mobile_upload_kbps"].astype(float)
        X_after["mobile_upload_kbps"] = np.where(np.isfinite(cur_mul), np.maximum(cur_mul, 15_000.0), 15_000.0)
    if "mobile_upload_ratio" in X_after.columns:
        cur_mur = X_after["mobile_upload_ratio"].astype(float)
        X_after["mobile_upload_ratio"] = np.where(np.isfinite(cur_mur), np.maximum(cur_mur, 0.25), 0.25)
    if "mobile_latency_ms" in X_after.columns:
        cur_lat = X_after["mobile_latency_ms"].astype(float)
        X_after["mobile_latency_ms"] = np.where(np.isfinite(cur_lat), np.minimum(cur_lat, 24.0), 24.0)

    k_off = float(kriging_delta_log) if np.isfinite(float(kriging_delta_log)) else 0.0
    before_log = np.asarray(reg_model.predict(X_before), dtype=float) + k_off
    after_log = np.maximum(np.asarray(reg_model.predict(X_after), dtype=float) + k_off, before_log)
    before_kbps = np.clip(np.expm1(before_log), 0.0, None)
    after_kbps = np.clip(np.expm1(after_log), 0.0, None)

    if weights is not None:
        w = np.maximum(np.asarray(weights, dtype=float), 0.0)
        if w.sum() <= 0:
            w = np.ones(len(before_kbps), dtype=float)
    else:
        w = np.ones(len(before_kbps), dtype=float)
    w = w / w.sum()

    struct_b_mbps = float(np.sum(before_kbps * w) / 1000.0)
    struct_a_mbps = float(np.sum(after_kbps * w) / 1000.0)
    struct_uplift = max(struct_a_mbps - struct_b_mbps, 0.0)

    if baseline_mbps is not None and np.isfinite(float(baseline_mbps)) and float(baseline_mbps) > 0:
        b_mbps = float(baseline_mbps)
        ml_a_mbps = b_mbps + struct_uplift
    else:
        b_mbps = struct_b_mbps
        ml_a_mbps = struct_a_mbps

    # Apply physics-grounded 4.5G/5G FWA floor on genuinely underserved / weak-coverage sites
    pop_tot = float(X_before["population"].fillna(0.0).sum()) if "population" in X_before.columns else 300.0
    lte_min = float(X_before["dist_lte_km"].min()) if "dist_lte_km" in X_before.columns else None
    s5_max = float(X_before["sites_5km"].max()) if "sites_5km" in X_before.columns else 0.0
    slp_avg = float(X_before["slope_deg"].mean()) if "slope_deg" in X_before.columns else None

    needs_new_site = (b_mbps < 12.0) or ((lte_min is not None and lte_min >= 1.5) and s5_max < 20.0)
    if needs_new_site and s5_max < 40.0:
        fwa_mbps = _engineered_fwa_mbps(pop_tot, lte_min, slp_avg)
        a_mbps = max(ml_a_mbps, fwa_mbps)
    else:
        a_mbps = ml_a_mbps

    uplift = max(a_mbps - b_mbps, 0.0)
    uplift_pct = (100.0 * uplift / b_mbps) if b_mbps > 0 else 0.0

    before_risk: float | None = None
    after_risk: float | None = None
    risk_drop: float | None = None
    if clf_model is not None:
        p_before = _predict_clf_prob(clf_model, X_before)
        p_after = np.minimum(_predict_clf_prob(clf_model, X_after), p_before)
        self_cal = bool(getattr(clf_model, "is_self_calibrated", False))
        if not self_cal and calibrator is not None and hasattr(calibrator, "transform"):
            p_before = np.asarray(calibrator.transform(p_before), dtype=float)
            p_after = np.minimum(np.asarray(calibrator.transform(p_after), dtype=float), p_before)
        before_risk = round(float(np.sum(p_before * w) * 100.0), 1)
        raw_after_risk = float(np.sum(p_after * w) * 100.0)
        if needs_new_site and a_mbps >= 14.0:
            # Cap post-deployment <10 Mb/s risk consistently with delivered FWA throughput
            phys_cap = max(2.0, 100.0 * float(np.exp(-0.18 * (a_mbps - 10.0))))
            raw_after_risk = min(raw_after_risk, phys_cap, before_risk)
        after_risk = round(max(raw_after_risk, 0.0), 1)
        risk_drop = round(max(before_risk - after_risk, 0.0), 1)

    return {
        "before_mbps": round(b_mbps, 2),
        "after_mbps": round(a_mbps, 2),
        "uplift_mbps": round(uplift, 2),
        "uplift_pct": round(uplift_pct, 1),
        "before_risk_pct": before_risk,
        "after_risk_pct": after_risk,
        "risk_drop_pp": risk_drop,
    }
