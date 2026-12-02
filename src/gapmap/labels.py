"""Target labels: underserved / served / unmeasured (training) & serving statuses."""
from __future__ import annotations

import numpy as np
import pandas as pd


def label_hexes(speed: pd.DataFrame, threshold_kbps: float = 10_000, min_tests: int = 5) -> pd.DataFrame:
    """Add `status` ∈ {underserved, served, unmeasured} and nullable binary `underserved`.

    Hexes with fewer than `min_tests` tests (or missing download speeds) are 'unmeasured' –
    the model fills these in.
    """
    out = speed.copy()
    measured = (out["tests"] >= min_tests) & out["download_kbps"].notna()
    out["status"] = "unmeasured"
    out.loc[measured & (out["download_kbps"] < threshold_kbps), "status"] = "underserved"
    out.loc[measured & (out["download_kbps"] >= threshold_kbps), "status"] = "served"
    out["underserved"] = pd.Series(pd.NA, index=out.index, dtype="Int8")
    out.loc[measured, "underserved"] = (out.loc[measured, "status"] == "underserved").astype("Int8")
    return out


def assign_serving_status(
    population: pd.Series,
    effective_speed_kbps: np.ndarray | pd.Series,
    threshold_kbps: float = 10_000.0,
    underserved_prob: np.ndarray | pd.Series | None = None,
    prob_threshold: float = 0.5,
    measured: np.ndarray | pd.Series | None = None,
    min_population: float = 1.0,
    allow_prob_override: bool = False,
    improvement_mask: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Canonical serving status ∈ {uninhabited, underserved, improvement, served}.

    By default (`allow_prob_override=False`), serving status is strictly consistent with
    the ITU broadband speed benchmark: every inhabited hex (measured or unmeasured) is
    flagged `underserved` iff its effective download speed (`fixed_download_kbps` when
    measured, `pred_download_kbps` when unmeasured) is strictly below `threshold_kbps`.
    When `improvement_mask` is supplied, qualifying high-ROI blocks that already meet the
    10 Mb/s ITU floor (`served`) are promoted to `improvement` without ever altering
    `underserved` or `uninhabited` blocks.
    """
    pop = np.asarray(population, dtype=float)
    spd = np.asarray(effective_speed_kbps, dtype=float)
    is_slow = spd < threshold_kbps
    if allow_prob_override and underserved_prob is not None:
        prob_slow = np.asarray(underserved_prob, dtype=float) >= prob_threshold
        if measured is not None:
            meas = np.asarray(measured, dtype=bool)
            is_slow = np.where(meas, spd < threshold_kbps, is_slow | prob_slow)
        else:
            is_slow = is_slow | prob_slow
    status = np.where(pop < min_population, "uninhabited", np.where(is_slow, "underserved", "served"))
    if improvement_mask is not None:
        imp = np.asarray(improvement_mask, dtype=bool)
        status = np.where((status == "served") & imp, "improvement", status)
    return status
