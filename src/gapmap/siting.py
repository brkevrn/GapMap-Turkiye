"""Greedy maximal-coverage site selection on the H3 grid.

Each candidate site (a hex at the siting resolution) covers itself and its k-ring
neighbours. Greedy selection reaches at least (1 - 1/e) ≈ 63% of the optimum
(Nemhauser, Wolsey & Fisher, 1978). Optional per-site `costs` enable cost-aware
budgeted greedy selection (ranking by marginal gain per unit cost).
"""
from __future__ import annotations

import heapq

import h3
import numpy as np
import pandas as pd

SITING_COLUMNS = ["h3", "rank", "gain", "cumulative", "cost", "covered_cells"]


def aggregate_demand_to_siting_grid(
    predictions: pd.DataFrame,
    siting_resolution: int = 8,
    cost_col: str | None = "terrain_cost_weight",
    demand_col: str | None = "siting_demand",
) -> pd.DataFrame:
    """Aggregate prediction demand onto the siting candidate grid (same or coarser H3 res).

    Uses explicit `demand_col` (e.g. school-first SDG 4/9.c policy demand) when present,
    falling back to `population * priority` (or `population` if `priority` is absent).
    Also preserves optional facility counts, locality metadata, and terrain difficulty.
    """
    base_cols = ["h3", "lat", "lon", "population", "underserved_pop", "demand", "cost_weight"]
    if predictions.empty:
        return pd.DataFrame(columns=base_cols)
    df = predictions.copy()
    first_res = h3.get_resolution(str(df["h3"].iloc[0]))
    if first_res == siting_resolution:
        df["h3_site"] = df["h3"].astype(str)
    else:
        df["h3_site"] = [h3.cell_to_parent(c, siting_resolution) for c in df["h3"]]
    pop = df["population"].fillna(0.0).astype(float)
    prio = df["priority"].fillna(0.0).astype(float) if "priority" in df.columns else 1.0
    df["_pop"] = pop
    if demand_col and demand_col in df.columns:
        df["_demand"] = df[demand_col].fillna(0.0).astype(float).clip(lower=0.0)
    else:
        df["_demand"] = pop * prio
    if "status" in df.columns:
        df["_underserved_pop"] = np.where(df["status"] == "underserved", pop, 0.0)
    else:
        df["_underserved_pop"] = 0.0
    if cost_col and cost_col in df.columns:
        df["_cost"] = df[cost_col].fillna(1.0).astype(float).clip(lower=0.1)
    else:
        df["_cost"] = 1.0

    agg_spec: dict[str, tuple[str, str]] = {
        "population": ("_pop", "sum"),
        "underserved_pop": ("_underserved_pop", "sum"),
        "demand": ("_demand", "sum"),
        "cost_weight": ("_cost", "mean"),
    }
    for sum_col in (
        "schools_count",
        "health_facilities_count",
        "public_institutions_count",
        "commercial_hubs_count",
    ):
        if sum_col in df.columns:
            agg_spec[sum_col] = (sum_col, "sum")
    for mean_col in (
        "elevation_m", "slope_deg", "dist_lte_km", "dist_road_km",
        "sites_5km", "lte_sites_2km", "los_obstruction_m",
        "pred_download_kbps", "fixed_download_kbps",
        "improvement_score", "fast_broadband_gap_prob",
    ):
        if mean_col in df.columns:
            agg_spec[mean_col] = (mean_col, "mean")
    if first_res == siting_resolution:
        for meta_col in ("province", "place_name", "place_type", "place_dist_km", "measured"):
            if meta_col in df.columns:
                agg_spec[meta_col] = (meta_col, "first")

    agg = df.groupby("h3_site", as_index=False).agg(**agg_spec).rename(columns={"h3_site": "h3"})
    coords = [h3.cell_to_latlng(c) for c in agg["h3"]]
    agg["lat"] = [pt[0] for pt in coords]
    agg["lon"] = [pt[1] for pt in coords]
    extra = [c for c in agg.columns if c not in base_cols]
    return agg[base_cols + extra]


def is_tower_saturated_urban(
    sites_5km: pd.Series | np.ndarray,
    lte_sites_2km: pd.Series | np.ndarray,
    dist_lte_km: pd.Series | np.ndarray,
    pred_download_kbps: pd.Series | np.ndarray,
) -> np.ndarray:
    """Identify tower-saturated urban/downtown pockets (e.g. legacy copper ADSL under 70+ towers).

    These hexes already have dense multi-operator 4G/5G coverage (`>= 40` towers within 5 km,
    `>= 2` LTE sites within 2 km, nearest LTE `<= 1.2 km`, structural speed `>= 20 Mb/s`) and
    need fixed-line fiber/VDSL replacement rather than a brand-new greenfield macro tower.
    """
    s5 = np.asarray(sites_5km, dtype=float)
    l2 = np.asarray(lte_sites_2km, dtype=float)
    dl = np.asarray(dist_lte_km, dtype=float)
    sp = np.asarray(pred_download_kbps, dtype=float)
    return (
        ((s5 >= 40.0) & (l2 >= 2.0) & (dl <= 1.2) & (sp >= 16_000.0))
        | ((s5 >= 120.0) & (l2 >= 3.0) & (dl <= 1.0))
    )


def infrastructure_deficit_multiplier(
    dist_lte_km: pd.Series | np.ndarray,
    lte_sites_2km: pd.Series | np.ndarray,
    sites_5km: pd.Series | np.ndarray,
    los_obstruction_m: pd.Series | np.ndarray | None = None,
) -> np.ndarray:
    """Weight siting demand toward genuinely radio/infrastructure-weak underserved areas.

    Returns a smooth multiplier in `[0.25, 2.0]`:
      - Deep rural dead zone (`dist_lte >= 4 km`, `lte_2km == 0`, `sites_5km <= 2`) -> ~1.5x–2.0x
      - Semi-rural weak coverage (`dist_lte ~ 2 km`, `lte_2km == 0`)                -> ~1.1x–1.3x
      - Dense tower-rich urban edge (`dist_lte < 1 km`, `sites_5km >= 30`)          -> ~0.25x–0.45x
    """
    dl = np.nan_to_num(np.asarray(dist_lte_km, dtype=float), nan=5.0)
    l2 = np.nan_to_num(np.asarray(lte_sites_2km, dtype=float), nan=0.0)
    s5 = np.nan_to_num(np.asarray(sites_5km, dtype=float), nan=0.0)
    los = (
        np.nan_to_num(np.asarray(los_obstruction_m, dtype=float), nan=0.0)
        if los_obstruction_m is not None
        else np.zeros_like(dl)
    )
    # Distance gap component: 0 at <=0.5 km, rises smoothly to +0.75 by 6 km
    dist_boost = np.clip((dl - 0.5) / 7.5, 0.0, 0.75)
    # Local 4G sparsity bonus (+0.30 if zero 4G towers within 2 km; slight penalty if >= 3)
    lte_bonus = np.where(l2 <= 0.0, 0.30, np.where(l2 == 1.0, 0.05, -0.25))
    # Overall 5 km tower saturation decay: 1.0 when <=5 towers, down to 0.35 when >=40 towers
    sat_factor = 1.0 / (1.0 + np.maximum(s5 - 5.0, 0.0) / 20.0)
    # Terrain LoS ridge penalty bonus (up to +0.20 for blocked mountain valleys)
    los_boost = np.clip(los / 120.0, 0.0, 0.20)
    raw = (0.70 + dist_boost + lte_bonus + los_boost) * np.clip(sat_factor, 0.35, 1.0)
    return np.clip(raw, 0.25, 2.0)


def greedy_max_coverage(
    demand: pd.Series,
    n_sites: int,
    k: int = 1,
    candidates=None,
    costs: pd.Series | None = None,
    min_separation_k: int = 0,
) -> pd.DataFrame:
    """Pick up to `n_sites` hexes that cover the most demand (optionally per unit cost).

    demand: Series indexed by H3 cell (siting resolution), e.g. population × priority score.
    candidates: optional iterable of allowed site hexes (default: all hexes with positive demand).
    costs: optional positive cost weights indexed by H3 cell; when supplied, ranks by gain / cost.
    min_separation_k: spatial non-maximum suppression radius in H3 grid rings (e.g. `2` at Res-8
        ≈ 1.8 km) so each village/settlement receives at most one optimal expansion hexagon even
        when `k=0` is used for strict single-hex reporting.
    Returns one row per chosen site with marginal and cumulative covered demand.
    """
    if n_sites <= 0 or demand.empty:
        return pd.DataFrame(columns=SITING_COLUMNS)
    demand = demand[demand > 0].astype(float)
    if demand.empty:
        return pd.DataFrame(columns=SITING_COLUMNS)

    demand_dict = demand.to_dict()
    demand_keys = set(demand_dict.keys())
    cand = list(dict.fromkeys(candidates)) if candidates is not None else list(demand.index)
    if not cand:
        return pd.DataFrame(columns=SITING_COLUMNS)

    cost_map: dict[str, float] = {}
    if costs is not None:
        for c in cand:
            val = float(costs.get(c, 1.0))
            cost_map[c] = val if (np.isfinite(val) and val > 0) else 1.0
    else:
        cost_map = {c: 1.0 for c in cand}

    cover = {c: (set(h3.grid_disk(c, k)) & demand_keys) for c in cand}
    covered: set[str] = set()
    excluded: set[str] = set()
    sep_k = max(int(min_separation_k), 0)

    # Lazy greedy max-heap of (-score, cell), where score = gain / cost
    heap: list[tuple[float, str]] = []
    for c, s in cover.items():
        if not s:
            continue
        init_gain = sum(demand_dict[x] for x in s)
        heap.append((-(init_gain / cost_map[c]), c))
    heapq.heapify(heap)

    chosen: list[dict] = []
    total = 0.0
    while heap and len(chosen) < n_sites:
        _, c = heapq.heappop(heap)
        if sep_k > 0 and c in excluded:
            continue
        uncovered = cover[c] - covered
        gain = sum(demand_dict[x] for x in uncovered)
        score = gain / cost_map[c]
        if heap and score < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-score, c))
            continue
        if gain <= 0:
            break
        covered |= uncovered
        if sep_k > 0:
            excluded.update(h3.grid_disk(c, sep_k))
        total += gain
        chosen.append({
            "h3": c,
            "rank": len(chosen) + 1,
            "gain": float(gain),
            "cumulative": float(total),
            "cost": float(cost_map[c]),
            "covered_cells": int(len(uncovered)),
        })
    return pd.DataFrame(chosen, columns=SITING_COLUMNS)
