"""Turkish 4.5G/5G & fiber/microwave broadband expansion cost & subscriber economics estimator (USD).

All figures are transparent planning estimates in US dollars (USD / $), derived from:
  - ITU / GSMA & Oughton et al. (2022) rural macro base-station CAPEX/OPEX models
  - Turkish fiber civil-works / trenching & Universal Service (Evrensel Hizmet) benchmarks
  - Copernicus DEM terrain difficulty multipliers (elevation, slope, roughness)
  - TÜİK 2025 average Turkish household size (3.08 people/household)

USD is used deliberately: telecom equipment is priced internationally in dollars, and it avoids
daily exchange-rate drift making the estimates stale.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .buildings import estimate_households_from_pop_and_buildings

TURKEY_AVG_HOUSEHOLD_SIZE = 3.08       # TÜİK 2025 address-based household average
HOUSEHOLD_TAKEUP_RATE = 0.65           # Multi-operator RAN-shared / sole-provider catchment adoption
SERVED_CAPACITY_RETENTION_RATE = 0.35  # Share of boosted served households benefiting from congestion relief
DEFAULT_RURAL_ARPU_USD_MONTH = 10.0    # Ex-tax blended TR benchmark (BTK Q4 2025 $7.6 / Turkcell FY25 $10.1–$12.1)
MAX_ACTIVE_SUBS_PER_STATION = 1_500    # Realistic 3-sector 4.5G/5G macro busy-hour broadband capacity ceiling

# Official Turkish statutory telecom levies on operator revenue (Laws 406 & 5369, excl. consumer 20% KDV + 10% ÖİV)
TURKEY_TREASURY_SHARE_RATE = 0.15      # 15.0% Hazine Payı (Law No. 406 Ek Madde 37)
TURKEY_USF_LEVY_RATE = 0.01            # 1.0% Evrensel Hizmet Katkı Payı (Law No. 5369 Madde 6)
TURKEY_BTK_FEE_RATE = 0.0035           # 0.35% BTK Kurum Katkı Payı (Law No. 406 Ek Madde 37)
TURKEY_STATUTORY_LEVY_RATE = (
    TURKEY_TREASURY_SHARE_RATE + TURKEY_USF_LEVY_RATE + TURKEY_BTK_FEE_RATE
)  # 16.35% mandatory statutory revenue levies
CORE_SGA_OPEX_RATE = 0.25              # 25.0% core network transport, billing, sales & customer care
TELECOM_CONTRIBUTION_MARGIN = round(1.0 - TURKEY_STATUTORY_LEVY_RATE - CORE_SGA_OPEX_RATE, 6)  # 58.65%
TURKEY_CORP_TAX_RATE = 0.25            # 25.0% Turkish Corporate Income Tax (Kurumlar Vergisi)
ASSET_DEPRECIATION_YEARS = 10.0        # 10-year straight-line telecom infrastructure depreciation shield

# Base USD benchmarks (World Bank / Oughton et al. 2022 & Turkish telecom rollout ranges)
NEW_MACRO_ACTIVE_USD = 35_000.0
NEW_MACRO_CIVIL_USD = 50_000.0
UPGRADE_ACTIVE_USD = 38_000.0
UPGRADE_CIVIL_USD = 8_000.0
FIBER_TIE_IN_USD = 6_000.0
FIBER_PER_KM_USD = 12_000.0       # Rural open-terrain direct burial / duct baseline
MICROWAVE_HOP_USD = 30_000.0      # Full 2-end point-to-point microwave relay hop when fiber > 8 km (World Bank)
FIBER_MAX_KM = 8.0
ANNUAL_OPEX_RATE = 0.12           # 12% of site CAPEX/year (power, maintenance, lease)

# Station-type-specific USD benchmarks (active RAN, passive civil, max active subscribers, label)
STATION_ECONOMICS_BENCHMARKS: dict[str, dict[str, Any]] = {
    "macro_45g_low": {
        "deployment_type": "New 4.5G LTE-A Rural Macro (800/1800 MHz)",
        "radio_usd": 35_000.0,
        "civil_usd": 50_000.0,
        "max_subs": 1_500,
        "is_upgrade": False,
        "force_microwave": False,
    },
    "macro_45g_mid": {
        "deployment_type": "New 4.5G LTE-A Town Macro (1800/2100 MHz)",
        "radio_usd": 40_000.0,
        "civil_usd": 48_000.0,
        "max_subs": 1_800,
        "is_upgrade": False,
        "force_microwave": False,
    },
    "macro_5g_nr": {
        "deployment_type": "New 5G NR C-Band + 700 MHz Macro",
        "radio_usd": 62_000.0,
        "civil_usd": 52_000.0,
        "max_subs": 2_800,
        "is_upgrade": False,
        "force_microwave": False,
    },
    "micro_rooftop": {
        "deployment_type": "New Urban Rooftop / Microcell (2100 MHz)",
        "radio_usd": 16_000.0,
        "civil_usd": 14_000.0,
        "max_subs": 600,
        "is_upgrade": False,
        "force_microwave": False,
    },
    "fwa_microwave": {
        "deployment_type": "New Remote Rural FWA + Microwave Mast (900 MHz)",
        "radio_usd": 32_000.0,
        "civil_usd": 54_000.0,
        "max_subs": 1_000,
        "is_upgrade": False,
        "force_microwave": True,
    },
    "upgrade_3g_to_45g": {
        "deployment_type": "Existing 3G/2G Mast -> 4.5G/5G Modernization",
        "radio_usd": 34_000.0,
        "civil_usd": 10_000.0,
        "max_subs": 1_500,
        "is_upgrade": True,
        "force_microwave": False,
    },
    "upgrade_4g_ca_5g": {
        "deployment_type": "Existing 4G Mast -> 5G / Carrier Aggregation Upgrade",
        "radio_usd": 38_000.0,
        "civil_usd": 8_000.0,
        "max_subs": 2_200,
        "is_upgrade": True,
        "force_microwave": False,
    },
}

# Funding thresholds (USD build cost per household)
COMMERCIAL_MAX_PER_HH_USD = 180
SHARED_MAX_PER_HH_USD = 450

COST_SOURCES_NOTE = (
    "Planning estimates only (not contractor quotes), in US dollars, calibrated to "
    "ITU/GSMA & World Bank / Oughton et al. (2022) 4.5G/5G macro & backhaul benchmarks, "
    "Copernicus DEM terrain slopes, TÜİK 2025 household size (3.08 people/HH), "
    "BTK Q4 2025 & Turkcell FY25 ex-tax ARPU ($10/mo benchmark; 65% take-up assumes multi-operator RAN sharing "
    "or sole local provider; single-operator standalone share is typically 30–40%), a 1,500 active-subscriber/site "
    "radio capacity cap, Turkish statutory mobile levies (15% Hazine Payı + 1% Evrensel Hizmet + 0.35% BTK = 16.35%), "
    "25% core/SG&A, dedicated site OPEX, and 25% Kurumlar Vergisi (10-year depreciation shield)."
)


def format_usd(amount: float | None) -> str:
    """Format a USD value cleanly for executive tables & cards (e.g. '$1.42M', '$18,500')."""
    if amount is None or not math.isfinite(float(amount)):
        return "N/A"
    v = max(0.0, float(amount))
    if v >= 1_000_000.0:
        return f"${v / 1_000_000.0:.2f}M"
    return f"${int(round(v)):,}"


def _finite(val: Any, default: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def estimate_deployment_economics(
    population: float,
    nearest_lte_km: float | None = None,
    dist_road_km: float | None = None,
    terrain_cost_weight: float | None = None,
    pop_density_km2: float | None = None,
    schools_count: int = 0,
    health_facilities_count: int = 0,
    commercial_hubs_count: int = 0,
    force_upgrade: bool | None = None,
    station_profile: str | None = None,
    dist_exchange_km: float | None = None,
) -> dict[str, Any]:
    """Estimate deployment CAPEX, annual OPEX, 3-year TCO, and per-subscriber economics in USD.

    Higher subscriber density lowers cost per household/resident (economies of scale), while
    steeper terrain (`terrain_cost_weight` in [1.0, 2.5]) and longer backhaul raise civil costs.
    Pass `force_upgrade=True` / `False` or `station_profile` to explicitly cost a specific station type.
    """
    pop = max(_finite(population, 0.0), 0.0)
    lte_km = _finite(nearest_lte_km, 10.0)
    road_km = _finite(dist_road_km, 2.0)
    exch_km = _finite(dist_exchange_km, 999.0)
    t_weight = max(1.0, min(2.5, _finite(terrain_cost_weight, 1.0)))
    density = _finite(pop_density_km2, pop)
    schools = max(int(schools_count or 0), 0)
    health = max(int(health_facilities_count or 0), 0)
    comm_hubs = max(int(commercial_hubs_count or 0), 0)

    prof = STATION_ECONOMICS_BENCHMARKS.get(str(station_profile or "").strip().lower())
    if prof is not None:
        is_upgrade = bool(prof["is_upgrade"]) if force_upgrade is None else bool(force_upgrade)
        deployment_type = str(prof["deployment_type"])
        radio = float(prof["radio_usd"])
        civil = float(prof["civil_usd"]) * ((0.6 + 0.4 * t_weight) if is_upgrade else t_weight)
        force_mw = bool(prof.get("force_microwave", False))
    else:
        is_upgrade = bool(force_upgrade) if force_upgrade is not None else (lte_km <= 2.5)
        deployment_type = "Existing Tower Upgrade (4.5G/5G)" if is_upgrade else "New 4.5G/5G Macro Site"
        force_mw = False
        # 1) Active Radio Equipment & Passive Civil/Tower Prep (terrain raises civil works)
        if is_upgrade:
            radio = UPGRADE_ACTIVE_USD
            civil = UPGRADE_CIVIL_USD * (0.6 + 0.4 * t_weight)
        else:
            radio = NEW_MACRO_ACTIVE_USD
            civil = NEW_MACRO_CIVIL_USD * t_weight

    # 2) Backhaul Connection: Fiber spur along roads / nearest exchange (<= 8 km) or Microwave relay hops (> 8 km)
    backhaul_km = max(0.5, min(road_km, lte_km, exch_km))
    if is_upgrade and backhaul_km <= 1.5 and not force_mw:
        backhaul_mode = "Existing Fiber Backhaul Tie-In"
        backhaul = FIBER_TIE_IN_USD
    elif (not force_mw) and backhaul_km <= FIBER_MAX_KM:
        surface_mult = 1.65 if density >= 2_500.0 else (1.25 if density >= 800.0 else 1.0)
        backhaul_mode = f"Fiber Optic Connection ({backhaul_km:.1f} km)"
        backhaul = backhaul_km * FIBER_PER_KM_USD * t_weight * surface_mult
    else:
        hops = max(1, min(4, math.ceil(max(backhaul_km, 8.5) / 15.0)))
        backhaul_mode = f"Microwave Backhaul Relay ({hops} {'hop' if hops == 1 else 'hops'})"
        backhaul = hops * MICROWAVE_HOP_USD * (0.85 + 0.15 * t_weight)

    remote_opex_mult = 1.15 if (t_weight >= 1.55 or road_km >= 5.0) else 1.0
    annual_opex = (radio + civil) * ANNUAL_OPEX_RATE * remote_opex_mult + (
        2_500.0 if backhaul_km > FIBER_MAX_KM else 1_500.0
    )

    radio_usd = round(radio)
    civil_usd = round(civil)
    backhaul_usd = round(backhaul)
    total_capex_usd = radio_usd + civil_usd + backhaul_usd
    capex_low_usd = round(total_capex_usd * 0.80)
    capex_high_usd = round(total_capex_usd * 1.20)
    annual_opex_usd = round(annual_opex)
    three_year_tco_usd = total_capex_usd + 3 * annual_opex_usd

    # 3) Subscriber Economies of Scale (TÜİK 2025: 3.08 people/household)
    households = max(1, round(pop / TURKEY_AVG_HOUSEHOLD_SIZE))
    est_subscribers = max(
        1, round(households * HOUSEHOLD_TAKEUP_RATE + schools * 15 + comm_hubs * 10 + health * 5)
    )
    cost_per_resident_usd = round(total_capex_usd / max(pop, 1.0))
    cost_per_household_usd = round(total_capex_usd / households)
    cost_per_subscriber_usd = round(total_capex_usd / est_subscribers)

    # 4) Executive Viability & Funding Model Classification (USD build cost per household)
    if cost_per_household_usd <= COMMERCIAL_MAX_PER_HH_USD:
        effectiveness_tier = "High Cost-Effectiveness"
        funding_model = "Commercial Operator Investment"
        viability_note = (
            "Large local subscriber base spreads build cost efficiently; strong standalone business case."
        )
    elif cost_per_household_usd <= SHARED_MAX_PER_HH_USD:
        effectiveness_tier = "Moderate Cost-Effectiveness"
        funding_model = "Shared Tower / Co-Investment"
        viability_note = (
            "Best served through passive tower sharing across Turkcell, Vodafone, and Türk Telekom."
        )
    else:
        effectiveness_tier = "Remote / Public-Support Priority"
        funding_model = "Universal Service Fund (Evrensel Hizmet)"
        viability_note = (
            "Lower subscriber density or steeper terrain raises unit cost; strong candidate for public subsidy."
        )

    return {
        "currency": "USD",
        "deployment_type": deployment_type,
        "backhaul_mode": backhaul_mode,
        "backhaul_km": round(backhaul_km, 1),
        "radio_equipment_usd": int(radio_usd),
        "civil_terrain_usd": int(civil_usd),
        "backhaul_usd": int(backhaul_usd),
        "total_capex_usd": int(total_capex_usd),
        "capex_low_usd": int(capex_low_usd),
        "capex_high_usd": int(capex_high_usd),
        "annual_opex_usd": int(annual_opex_usd),
        "three_year_tco_usd": int(three_year_tco_usd),
        "estimated_households": int(households),
        "estimated_subscribers": int(est_subscribers),
        "cost_per_resident_usd": int(cost_per_resident_usd),
        "cost_per_household_usd": int(cost_per_household_usd),
        "cost_per_subscriber_usd": int(cost_per_subscriber_usd),
        "effectiveness_tier": effectiveness_tier,
        "funding_model": funding_model,
        "viability_note": viability_note,
        "total_capex_display": format_usd(total_capex_usd),
        "capex_range_display": f"{format_usd(capex_low_usd)} – {format_usd(capex_high_usd)}",
        "radio_equipment_display": format_usd(radio_usd),
        "civil_terrain_display": format_usd(civil_usd),
        "backhaul_display": format_usd(backhaul_usd),
        "annual_opex_display": format_usd(annual_opex_usd),
        "three_year_tco_display": format_usd(three_year_tco_usd),
        "cost_per_resident_display": format_usd(cost_per_resident_usd),
        "cost_per_household_display": format_usd(cost_per_household_usd),
        "cost_per_subscriber_display": format_usd(cost_per_subscriber_usd),
        "sources_note": COST_SOURCES_NOTE,
    }


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(a, 0.0))))


def _compute_after_tax_cashflow(est_annual_rev: int, annual_opex: int, capex: int) -> dict[str, Any]:
    """Compute Turkish statutory levies (16.35%), site EBITDA, corporate tax (25%), and after-tax payback."""
    statutory_levies = round(est_annual_rev * TURKEY_STATUTORY_LEVY_RATE)
    core_sga = round(est_annual_rev * CORE_SGA_OPEX_RATE)
    ebitda = est_annual_rev - statutory_levies - core_sga - annual_opex
    depreciation = capex / ASSET_DEPRECIATION_YEARS
    taxable_income = max(0.0, ebitda - depreciation)
    corp_tax = round(taxable_income * TURKEY_CORP_TAX_RATE)
    after_tax_cf = ebitda - corp_tax
    if after_tax_cf > 0:
        payback_yrs: float | None = max(round(capex / after_tax_cf, 1), 0.1)
        payback_disp = f"{payback_yrs:.1f} yrs" if payback_yrs <= 15.0 else ">15 yrs"
    else:
        payback_yrs = None
        payback_disp = "Subsidy Required"
    ebitda_disp = format_usd(ebitda) if ebitda >= 0 else f"-{format_usd(abs(ebitda))}"
    return {
        "statutory_levies_annual_usd": int(statutory_levies),
        "statutory_levies_display": format_usd(statutory_levies),
        "est_annual_ebitda_usd": int(ebitda),
        "est_annual_ebitda_display": ebitda_disp,
        "est_annual_corp_tax_usd": int(corp_tax),
        "est_net_annual_cashflow_usd": int(after_tax_cf),
        "est_payback_years": payback_yrs,
        "payback_display": payback_disp,
    }


def _viability_classification(
    *,
    cost_per_imp_hh: int,
    cost_per_new_hh: int | None,
    payback_yrs: float | None,
    payback_disp: str,
    total_impacted_hh: int,
    newly_served_hh: int,
    tot_bldg: int,
    overlap_note: str = "",
) -> tuple[str, str, str]:
    """Consistent funding tier, model & narrative shared by single-station and portfolio economics."""
    if cost_per_imp_hh <= COMMERCIAL_MAX_PER_HH_USD and (payback_yrs is not None and payback_yrs <= 5.0):
        tier = "High Cost-Effectiveness"
        funding = "Commercial Operator Investment"
        v_note = (
            f"Full coverage catchment ({total_impacted_hh:,} impacted households across {tot_bldg:,} buildings) "
            f"spreads build cost to {format_usd(cost_per_imp_hh)}/hh with ~{payback_disp} after-tax payback "
            f"(assumes multi-operator RAN sharing or sole local broadband provider).{overlap_note}"
        )
    elif cost_per_imp_hh <= SHARED_MAX_PER_HH_USD and (payback_yrs is not None and payback_yrs <= 12.0):
        tier = "Moderate Cost-Effectiveness"
        funding = "Shared Tower / Co-Investment"
        new_part = f" ({format_usd(cost_per_new_hh)}/newly served hh)" if cost_per_new_hh is not None else ""
        v_note = (
            f"Multi-operator RAN/tower sharing across Turkcell, Vodafone & Türk Telekom brings area-wide unit cost "
            f"to {format_usd(cost_per_imp_hh)}/hh{new_part} (~{payback_disp} after-tax payback).{overlap_note}"
        )
    else:
        tier = "Remote / Public-Support Priority"
        funding = "Universal Service Fund (Evrensel Hizmet)"
        hh_desc = (
            f"{newly_served_hh:,} newly connected & {total_impacted_hh:,} total impacted households"
            if newly_served_hh > 0
            else f"{total_impacted_hh:,} total impacted households"
        )
        pb_reason = (
            "negative operating cashflow after Turkish statutory levies & site OPEX"
            if payback_yrs is None
            else f"extended {payback_disp} after-tax payback beyond 10-year asset life"
            if payback_yrs > 12.0
            else "lower subscriber density or steeper terrain"
        )
        v_note = (
            f"Catchment ({hh_desc}, {tot_bldg:,} buildings) faces {pb_reason}, "
            f"warranting Universal Service (Evrensel Hizmet) public co-funding alongside RAN sharing.{overlap_note}"
        )
    return tier, funding, v_note


def estimate_footprint_economics(
    newly_served_pop: float,
    improved_underserved_pop: float = 0.0,
    served_boosted_pop: float = 0.0,
    total_buildings: int = 0,
    newly_served_buildings: int = 0,
    schools_count: int = 0,
    health_facilities_count: int = 0,
    civic_institutions_count: int = 0,
    commercial_hubs_count: int = 0,
    nearest_lte_km: float | None = None,
    dist_road_km: float | None = None,
    terrain_cost_weight: float | None = None,
    pop_density_km2: float | None = None,
    force_upgrade: bool | None = None,
    monthly_arpu_usd: float = DEFAULT_RURAL_ARPU_USD_MONTH,
    station_profile: str | None = None,
    dist_exchange_km: float | None = None,
) -> dict[str, Any]:
    """Area-wide dual-pool tower economics covering ALL affected hexagons in a station's footprint.

    Separates newly connected underserved demand from capacity-relieved already-served neighbors
    and grounds household counts with satellite-verified building counts.
    """
    new_pop = max(_finite(newly_served_pop, 0.0), 0.0)
    imp_pop = max(_finite(improved_underserved_pop, 0.0), 0.0)
    srv_pop = max(_finite(served_boosted_pop, 0.0), 0.0)
    under_impacted_pop = new_pop + imp_pop
    total_impacted_pop = under_impacted_pop + srv_pop

    tot_bldg = max(int(total_buildings or 0), 0)
    new_bldg = min(max(int(newly_served_buildings or 0), 0), tot_bldg) if tot_bldg > 0 else max(
        int(newly_served_buildings or 0), 0
    )
    schools = max(int(schools_count or 0), 0)
    health = max(int(health_facilities_count or 0), 0)
    civic = max(int(civic_institutions_count or 0), 0)
    comm_hubs = max(int(commercial_hubs_count or 0), 0)
    pub_total = schools + health + civic

    # Base hardware, civil, terrain & backhaul CAPEX/OPEX for the physical station
    base = estimate_deployment_economics(
        population=max(total_impacted_pop, 1.0),
        nearest_lte_km=nearest_lte_km,
        dist_road_km=dist_road_km,
        terrain_cost_weight=terrain_cost_weight,
        pop_density_km2=pop_density_km2,
        schools_count=schools,
        health_facilities_count=health,
        commercial_hubs_count=comm_hubs,
        force_upgrade=force_upgrade,
        station_profile=station_profile,
        dist_exchange_km=dist_exchange_km,
    )
    capex = int(base["total_capex_usd"])
    annual_opex = int(base["annual_opex_usd"])
    prof = STATION_ECONOMICS_BENCHMARKS.get(str(station_profile or "").strip().lower())
    max_subs_cap = int(prof["max_subs"]) if prof is not None else MAX_ACTIVE_SUBS_PER_STATION

    # Dual-pool household & subscriber demand grounded in TÜİK 3.08 + Overture satellite buildings
    newly_served_hh = estimate_households_from_pop_and_buildings(
        under_impacted_pop, building_count=new_bldg, avg_household_size=TURKEY_AVG_HOUSEHOLD_SIZE
    )
    served_boosted_hh = estimate_households_from_pop_and_buildings(
        srv_pop, building_count=max(tot_bldg - new_bldg, 0), avg_household_size=TURKEY_AVG_HOUSEHOLD_SIZE
    )
    total_impacted_hh = max(1, newly_served_hh + served_boosted_hh)

    inst_equiv_subs = schools * 15 + comm_hubs * 10 + health * 5 + civic * 5
    raw_newly_subs = (
        max(1, round(newly_served_hh * HOUSEHOLD_TAKEUP_RATE + inst_equiv_subs))
        if (newly_served_hh > 0 or (under_impacted_pop > 0 and inst_equiv_subs > 0))
        else 0
    )
    raw_total_subs = max(
        1,
        round(
            newly_served_hh * HOUSEHOLD_TAKEUP_RATE
            + served_boosted_hh * SERVED_CAPACITY_RETENTION_RATE
            + inst_equiv_subs
        ),
    )
    # Physical radio sector capacity cap scaled by station type
    total_impacted_subs = min(raw_total_subs, max_subs_cap)
    newly_served_subs = min(raw_newly_subs, total_impacted_subs)

    # Unit costs across BOTH pools (cleanly None/"N/A" when 0 underserved blocks exist)
    cost_per_new_res = round(capex / under_impacted_pop) if under_impacted_pop >= 1.0 else None
    cost_per_new_hh = round(capex / newly_served_hh) if newly_served_hh >= 1 else None
    cost_per_new_sub = round(capex / newly_served_subs) if newly_served_subs >= 1 else None
    cost_per_imp_res = round(capex / max(total_impacted_pop, 1.0))
    cost_per_imp_hh = round(capex / total_impacted_hh)
    cost_per_imp_sub = round(capex / total_impacted_subs)

    # Transparent after-tax business-case revenue, statutory levies & payback
    arpu = max(float(monthly_arpu_usd), 1.0)
    est_annual_rev = round(total_impacted_subs * arpu * 12.0)
    cf = _compute_after_tax_cashflow(est_annual_rev=est_annual_rev, annual_opex=annual_opex, capex=capex)

    tier, funding, v_note = _viability_classification(
        cost_per_imp_hh=cost_per_imp_hh,
        cost_per_new_hh=cost_per_new_hh,
        payback_yrs=cf["est_payback_years"],
        payback_disp=cf["payback_display"],
        total_impacted_hh=total_impacted_hh,
        newly_served_hh=newly_served_hh,
        tot_bldg=tot_bldg,
    )

    out = dict(base)
    out.update({
        # Update headline CostEstimate fields to reflect true full-catchment economics!
        "estimated_households": int(total_impacted_hh),
        "estimated_subscribers": int(total_impacted_subs),
        "cost_per_resident_usd": int(cost_per_imp_res),
        "cost_per_household_usd": int(cost_per_imp_hh),
        "cost_per_subscriber_usd": int(cost_per_imp_sub),
        "cost_per_resident_display": format_usd(cost_per_imp_res),
        "cost_per_household_display": format_usd(cost_per_imp_hh),
        "cost_per_subscriber_display": format_usd(cost_per_imp_sub),
        "effectiveness_tier": tier,
        "funding_model": funding,
        "viability_note": v_note,
        # Rich dual-pool footprint metrics for Simulator Studio & Simulation Impact Report PDF
        "newly_served_population": round(under_impacted_pop, 1),
        "total_impacted_population": round(total_impacted_pop, 1),
        "newly_served_households": int(newly_served_hh),
        "served_boosted_households": int(served_boosted_hh),
        "total_impacted_households": int(total_impacted_hh),
        "newly_served_subscribers": int(newly_served_subs),
        "total_impacted_subscribers": int(total_impacted_subs),
        "total_buildings": int(tot_bldg),
        "newly_served_buildings": int(new_bldg),
        "schools_count": int(schools),
        "health_facilities_count": int(health),
        "civic_institutions_count": int(civic),
        "public_institutions_count": int(pub_total),
        "commercial_hubs_count": int(comm_hubs),
        "cost_per_newly_served_resident_usd": int(cost_per_new_res) if cost_per_new_res is not None else None,
        "cost_per_newly_served_household_usd": int(cost_per_new_hh) if cost_per_new_hh is not None else None,
        "cost_per_newly_served_subscriber_usd": int(cost_per_new_sub) if cost_per_new_sub is not None else None,
        "cost_per_newly_served_resident_display": format_usd(cost_per_new_res) if cost_per_new_res is not None else "—",
        "cost_per_newly_served_household_display": format_usd(cost_per_new_hh) if cost_per_new_hh is not None else "—",
        "cost_per_newly_served_subscriber_display": (
            format_usd(cost_per_new_sub) if cost_per_new_sub is not None else "—"
        ),
        "monthly_arpu_usd": round(arpu, 2),
        "est_annual_revenue_usd": int(est_annual_rev),
        "est_annual_revenue_display": format_usd(est_annual_rev),
        **cf,
    })
    return out


def estimate_portfolio_economics(
    station_economics: list[dict[str, Any]],
    station_coords: list[tuple[float, float]],
    station_boosted_h3_sets: list[set[str]],
    *,
    newly_served_pop: float,
    improved_underserved_pop: float = 0.0,
    served_boosted_pop: float = 0.0,
    total_buildings: int = 0,
    newly_served_buildings: int = 0,
    schools_count: int = 0,
    health_facilities_count: int = 0,
    civic_institutions_count: int = 0,
    commercial_hubs_count: int = 0,
    monthly_arpu_usd: float = DEFAULT_RURAL_ARPU_USD_MONTH,
) -> dict[str, Any]:
    """Financially exact multi-station portfolio economics with deduplicated demand & overlap synergy adjustment.

    Accounting guarantees:
      1. When footprints are disjoint and stations are independent (> 6 km apart), Net Portfolio CAPEX
         and OPEX equal the exact sum of individual station CAPEX and OPEX (synergy = $0).
      2. When footprints overlap (shared impacted blocks) or stations are co-located / clustered:
         - Active radio hardware is NEVER artificially discounted.
         - Co-located stations (< 0.5 km) share passive tower/civil works (75% civil saving),
           primary backhaul trunk (85% above $6k tie-in), and site lease/power O&M (35% OPEX).
         - Partially overlapping / clustered stations share regional fiber/microwave backhaul trunk
           (15–50% above $6k tie-in), field mobilization/civil crews (5–18% civil), and regional O&M (5–15%).
      3. Demand (residents, buildings, households, subscribers, revenue) is ALWAYS computed strictly on
         the deduplicated union of unique impacted blocks — zero double-counting of overlapping customers.
      4. Net CAPEX == Net Radio + Net Civil + Net Backhaul == Gross CAPEX - CAPEX Synergy (exact to $1),
         Net 3-Yr TCO == Net CAPEX + 3 * Net OPEX (exact to $1), and tier/funding/payback are computed
         directly from Net Portfolio totals.
    """
    n_st = len(station_economics)
    if n_st == 0:
        return estimate_footprint_economics(0.0)

    gross_radio = sum(int(e.get("radio_equipment_usd", 0)) for e in station_economics)
    gross_civil = sum(int(e.get("civil_terrain_usd", 0)) for e in station_economics)
    gross_bh = sum(int(e.get("backhaul_usd", 0)) for e in station_economics)
    gross_capex = gross_radio + gross_civil + gross_bh
    gross_opex = sum(int(e.get("annual_opex_usd", 0)) for e in station_economics)
    gross_tco = gross_capex + 3 * gross_opex

    raw_boosted_sum = sum(len(s) for s in station_boosted_h3_sets)
    union_boosted: set[str] = set().union(*station_boosted_h3_sets) if station_boosted_h3_sets else set()
    overlap_hexes = max(0, raw_boosted_sum - len(union_boosted))

    # Anchor-first ordering: largest coverage footprint builds the primary trunk; overlapping sites share it
    order = sorted(range(n_st), key=lambda idx: (-len(station_boosted_h3_sets[idx]), idx))
    covered_so_far: set[str] = set()
    placed_coords: list[tuple[float, float]] = []
    saved_civil = 0
    saved_bh = 0
    saved_opex = 0
    overlapping_stations = 0
    colocated_stations = 0

    for idx in order:
        e_i = station_economics[idx]
        lat_i, lon_i = station_coords[idx]
        h_set = station_boosted_h3_sets[idx]
        civil_i = int(e_i.get("civil_terrain_usd", 0))
        bh_i = int(e_i.get("backhaul_usd", 0))
        opex_i = int(e_i.get("annual_opex_usd", 0))

        if placed_coords:
            min_d = min(_haversine_km(lat_i, lon_i, la, lo) for la, lo in placed_coords)
            shared_cnt = len(h_set & covered_so_far)
            ov_ratio = shared_cnt / max(len(h_set), 1)
            if min_d < 0.5:
                colocated_stations += 1
                overlapping_stations += 1
                saved_civil += round(civil_i * 0.75)
                saved_bh += round(max(bh_i - FIBER_TIE_IN_USD, 0.0) * 0.85)
                saved_opex += round(opex_i * 0.35)
            elif ov_ratio > 0.0 or min_d <= 6.0:
                overlapping_stations += 1
                prox = max(0.0, 1.0 - min_d / 8.0)
                eff_ov = max(ov_ratio, 0.5 * prox)
                bh_rate = min(0.50, 0.15 + 0.40 * eff_ov)
                civ_rate = min(0.18, 0.05 + 0.15 * eff_ov)
                opex_rate = min(0.15, 0.05 + 0.12 * eff_ov)
                saved_bh += round(max(bh_i - FIBER_TIE_IN_USD, 0.0) * bh_rate)
                saved_civil += round(civil_i * civ_rate)
                saved_opex += round(opex_i * opex_rate)

        covered_so_far |= h_set
        placed_coords.append((lat_i, lon_i))

    net_radio = gross_radio
    net_civil = max(0, gross_civil - saved_civil)
    net_bh = max(0, gross_bh - saved_bh)
    capex_synergy = (gross_civil - net_civil) + (gross_bh - net_bh)
    net_capex = net_radio + net_civil + net_bh
    net_opex = max(0, gross_opex - saved_opex)
    opex_synergy = gross_opex - net_opex
    net_tco = net_capex + 3 * net_opex

    # Deduplicated demand & unit economics on the exact union of impacted micro-blocks
    new_pop = max(_finite(newly_served_pop, 0.0), 0.0)
    imp_pop = max(_finite(improved_underserved_pop, 0.0), 0.0)
    srv_pop = max(_finite(served_boosted_pop, 0.0), 0.0)
    under_impacted_pop = new_pop + imp_pop
    total_impacted_pop = under_impacted_pop + srv_pop

    tot_bldg = max(int(total_buildings or 0), 0)
    new_bldg = min(max(int(newly_served_buildings or 0), 0), tot_bldg) if tot_bldg > 0 else max(
        int(newly_served_buildings or 0), 0
    )
    schools = max(int(schools_count or 0), 0)
    health = max(int(health_facilities_count or 0), 0)
    civic = max(int(civic_institutions_count or 0), 0)
    comm_hubs = max(int(commercial_hubs_count or 0), 0)
    pub_total = schools + health + civic

    newly_served_hh = estimate_households_from_pop_and_buildings(
        under_impacted_pop, building_count=new_bldg, avg_household_size=TURKEY_AVG_HOUSEHOLD_SIZE
    )
    served_boosted_hh = estimate_households_from_pop_and_buildings(
        srv_pop, building_count=max(tot_bldg - new_bldg, 0), avg_household_size=TURKEY_AVG_HOUSEHOLD_SIZE
    )
    total_impacted_hh = max(1, newly_served_hh + served_boosted_hh)

    inst_equiv_subs = schools * 15 + comm_hubs * 10 + health * 5 + civic * 5
    raw_newly_subs = (
        max(1, round(newly_served_hh * HOUSEHOLD_TAKEUP_RATE + inst_equiv_subs))
        if (newly_served_hh > 0 or (under_impacted_pop > 0 and inst_equiv_subs > 0))
        else 0
    )
    raw_total_subs = max(
        1,
        round(
            newly_served_hh * HOUSEHOLD_TAKEUP_RATE
            + served_boosted_hh * SERVED_CAPACITY_RETENTION_RATE
            + inst_equiv_subs
        ),
    )
    # Physical radio sector capacity scales linearly with active radio installations in the portfolio
    portfolio_sub_cap = n_st * MAX_ACTIVE_SUBS_PER_STATION
    total_impacted_subs = min(raw_total_subs, portfolio_sub_cap)
    newly_served_subs = min(raw_newly_subs, total_impacted_subs)

    cost_per_new_res = round(net_capex / under_impacted_pop) if under_impacted_pop >= 1.0 else None
    cost_per_new_hh = round(net_capex / newly_served_hh) if newly_served_hh >= 1 else None
    cost_per_new_sub = round(net_capex / newly_served_subs) if newly_served_subs >= 1 else None
    cost_per_imp_res = round(net_capex / max(total_impacted_pop, 1.0))
    cost_per_imp_hh = round(net_capex / total_impacted_hh)
    cost_per_imp_sub = round(net_capex / total_impacted_subs)

    arpu = max(float(monthly_arpu_usd), 1.0)
    est_annual_rev = round(total_impacted_subs * arpu * 12.0)
    cf = _compute_after_tax_cashflow(est_annual_rev=est_annual_rev, annual_opex=net_opex, capex=net_capex)

    if capex_synergy > 0:
        ov_detail = (
            f"{overlap_hexes:,} overlapping blocks / {overlapping_stations} clustered site(s)"
            if overlap_hexes > 0
            else f"{overlapping_stations} adjacent site(s) within 6 km"
        )
        overlap_note = (
            f" Reflects {format_usd(capex_synergy)} shared backhaul/mobilization CAPEX synergy "
            f"and {format_usd(opex_synergy)}/yr O&M savings across {ov_detail}, with strictly deduplicated customers."
        )
    else:
        overlap_note = " Disjoint station footprints: zero overlap adjustment applied (exact sum of station costs)."

    tier, funding, v_note = _viability_classification(
        cost_per_imp_hh=cost_per_imp_hh,
        cost_per_new_hh=cost_per_new_hh,
        payback_yrs=cf["est_payback_years"],
        payback_disp=cf["payback_display"],
        total_impacted_hh=total_impacted_hh,
        newly_served_hh=newly_served_hh,
        tot_bldg=tot_bldg,
        overlap_note=overlap_note,
    )

    capex_low = round(net_capex * 0.80)
    capex_high = round(net_capex * 1.20)
    return {
        "currency": "USD",
        "deployment_type": f"Portfolio ({n_st} Stations)",
        "backhaul_mode": (
            f"Shared-Trunk Backhaul ({n_st} sites · {overlapping_stations} clustered)"
            if capex_synergy > 0
            else f"Independent Backhaul ({n_st} sites)"
        ),
        "backhaul_km": round(sum(float(e.get("backhaul_km", 0.0)) for e in station_economics), 1),
        "radio_equipment_usd": int(net_radio),
        "civil_terrain_usd": int(net_civil),
        "backhaul_usd": int(net_bh),
        "gross_capex_usd": int(gross_capex),
        "gross_capex_display": format_usd(gross_capex),
        "gross_annual_opex_usd": int(gross_opex),
        "gross_annual_opex_display": format_usd(gross_opex),
        "gross_three_year_tco_usd": int(gross_tco),
        "capex_synergy_usd": int(capex_synergy),
        "capex_synergy_display": format_usd(capex_synergy),
        "civil_synergy_usd": int(gross_civil - net_civil),
        "backhaul_synergy_usd": int(gross_bh - net_bh),
        "opex_synergy_usd": int(opex_synergy),
        "opex_synergy_display": format_usd(opex_synergy),
        "overlap_hexes": int(overlap_hexes),
        "overlapping_stations": int(overlapping_stations),
        "colocated_stations": int(colocated_stations),
        "total_capex_usd": int(net_capex),
        "capex_low_usd": int(capex_low),
        "capex_high_usd": int(capex_high),
        "annual_opex_usd": int(net_opex),
        "three_year_tco_usd": int(net_tco),
        "estimated_households": int(total_impacted_hh),
        "estimated_subscribers": int(total_impacted_subs),
        "cost_per_resident_usd": int(cost_per_imp_res),
        "cost_per_household_usd": int(cost_per_imp_hh),
        "cost_per_subscriber_usd": int(cost_per_imp_sub),
        "effectiveness_tier": tier,
        "funding_model": funding,
        "viability_note": v_note,
        "total_capex_display": format_usd(net_capex),
        "capex_range_display": f"{format_usd(capex_low)} – {format_usd(capex_high)}",
        "radio_equipment_display": format_usd(net_radio),
        "civil_terrain_display": format_usd(net_civil),
        "backhaul_display": format_usd(net_bh),
        "annual_opex_display": format_usd(net_opex),
        "three_year_tco_display": format_usd(net_tco),
        "cost_per_resident_display": format_usd(cost_per_imp_res),
        "cost_per_household_display": format_usd(cost_per_imp_hh),
        "cost_per_subscriber_display": format_usd(cost_per_imp_sub),
        "newly_served_population": round(under_impacted_pop, 1),
        "total_impacted_population": round(total_impacted_pop, 1),
        "newly_served_households": int(newly_served_hh),
        "served_boosted_households": int(served_boosted_hh),
        "total_impacted_households": int(total_impacted_hh),
        "newly_served_subscribers": int(newly_served_subs),
        "total_impacted_subscribers": int(total_impacted_subs),
        "total_buildings": int(tot_bldg),
        "newly_served_buildings": int(new_bldg),
        "schools_count": int(schools),
        "health_facilities_count": int(health),
        "civic_institutions_count": int(civic),
        "public_institutions_count": int(pub_total),
        "commercial_hubs_count": int(comm_hubs),
        "cost_per_newly_served_resident_usd": int(cost_per_new_res) if cost_per_new_res is not None else None,
        "cost_per_newly_served_household_usd": int(cost_per_new_hh) if cost_per_new_hh is not None else None,
        "cost_per_newly_served_subscriber_usd": int(cost_per_new_sub) if cost_per_new_sub is not None else None,
        "cost_per_newly_served_resident_display": format_usd(cost_per_new_res) if cost_per_new_res is not None else "—",
        "cost_per_newly_served_household_display": format_usd(cost_per_new_hh) if cost_per_new_hh is not None else "—",
        "cost_per_newly_served_subscriber_display": (
            format_usd(cost_per_new_sub) if cost_per_new_sub is not None else "—"
        ),
        "monthly_arpu_usd": round(arpu, 2),
        "est_annual_revenue_usd": int(est_annual_rev),
        "est_annual_revenue_display": format_usd(est_annual_rev),
        **cf,
        "sources_note": COST_SOURCES_NOTE,
    }


def allocate_station_cost_to_hexes(
    hex_rows: list[dict[str, Any]],
    total_capex_usd: int,
    annual_opex_usd: int = 0,
) -> list[dict[str, Any]]:
    """Proportionally divide and distribute a station's CAPEX & OPEX across all impacted hexagons.

    Guarantees exact accounting reconciliation:
      - `sum(h["allocated_capex_usd"]) == total_capex_usd` exactly to $1 (largest-remainder rounding)
      - `sum(h["allocated_cost_share_pct"]) == 100.0` across impacted hexagons
      - Unchanged / ridge-blocked non-target hexagons receive `$0` (0.0% share)
      - Cost per resident inside any impacted hexagon aligns identically with the General Simulation Report.
    """
    impacted_classes = {"newly_served", "improved_underserved", "served_boosted"}
    capex_tot = max(int(round(total_capex_usd)), 0)
    opex_tot = max(int(round(annual_opex_usd)), 0)

    active_indices = [
        i
        for i, h in enumerate(hex_rows)
        if h.get("impact_class") in impacted_classes or bool(h.get("is_target", False))
    ]
    for h in hex_rows:
        h["allocated_capex_usd"] = 0
        h["allocated_capex_display"] = "$0"
        h["allocated_annual_opex_usd"] = 0
        h["allocated_cost_share_pct"] = 0.0

    if not active_indices or capex_tot <= 0:
        return hex_rows

    # Primary allocation weight: impacted residents (fallback to buildings or 1.0 when pop == 0)
    weights = np.array(
        [
            max(float(hex_rows[i].get("population") or 0.0), 0.0)
            for i in active_indices
        ],
        dtype=np.float64,
    )
    if float(weights.sum()) <= 0.0:
        weights = np.array(
            [max(float(hex_rows[i].get("building_count") or 0.0), 1.0) for i in active_indices],
            dtype=np.float64,
        )
    w_sum = float(weights.sum())
    shares = weights / max(w_sum, 1e-9)

    # Exact largest-remainder integer distribution so sum == capex_tot to $1
    raw_capex = shares * capex_tot
    floors = np.floor(raw_capex).astype(np.int64)
    rem = int(capex_tot - int(floors.sum()))
    if rem > 0:
        order = np.argsort(-(raw_capex - floors))
        floors[order[:rem]] += 1

    raw_opex = shares * opex_tot
    opex_floors = np.floor(raw_opex).astype(np.int64)
    opex_rem = int(opex_tot - int(opex_floors.sum()))
    if opex_rem > 0:
        o_order = np.argsort(-(raw_opex - opex_floors))
        opex_floors[o_order[:opex_rem]] += 1

    for pos, idx in enumerate(active_indices):
        alloc_c = int(floors[pos])
        alloc_o = int(opex_floors[pos])
        hex_rows[idx]["allocated_capex_usd"] = alloc_c
        hex_rows[idx]["allocated_capex_display"] = format_usd(alloc_c)
        hex_rows[idx]["allocated_annual_opex_usd"] = alloc_o
        hex_rows[idx]["allocated_cost_share_pct"] = round(float(shares[pos]) * 100.0, 2)

    return hex_rows
