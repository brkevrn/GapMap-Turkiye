"""Inline vector SVG charts for print-ready one-page executive WeasyPrint PDFs."""
from __future__ import annotations

import html
import math
from typing import Any

from .features import condition_scale_pct


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _short_label(label: str, max_len: int = 28) -> str:
    s = str(label).strip()
    return s if len(s) <= max_len else (s[: max_len - 1].rstrip() + "…")


def svg_speed_uplift_chart(
    pred_mbps: float,
    p10_mbps: float | None = None,
    p90_mbps: float | None = None,
    obs_mbps: float | None = None,
    after_mbps: float | None = None,
    threshold_mbps: float = 10.0,
) -> str:
    """Horizontal speed benchmark & modeled deployment uplift SVG chart (width 330px)."""
    w, h = 330, 122
    left, right = 94, 286
    span = right - left

    vals = [threshold_mbps * 1.4, pred_mbps]
    if p90_mbps is not None and math.isfinite(p90_mbps):
        vals.append(p90_mbps)
    if obs_mbps is not None and math.isfinite(obs_mbps):
        vals.append(obs_mbps)
    if after_mbps is not None and math.isfinite(after_mbps):
        vals.append(after_mbps)
    vmax = max(vals)
    # Round up cleanly to nice upper bound
    axis_max = max(20.0, math.ceil((vmax * 1.15) / 10.0) * 10.0)

    def sx(v: float) -> float:
        return left + max(0.0, min(v, axis_max)) / axis_max * span

    has_obs = obs_mbps is not None and math.isfinite(obs_mbps)
    rows: list[tuple[str, float, str, bool]] = [
        ("Regional Est." if has_obs else "Current Speed", pred_mbps, "#0F3D6E", True)
    ]
    if has_obs:
        assert obs_mbps is not None
        obs_color = "#B91C1C" if obs_mbps < threshold_mbps else "#475569"
        rows.append(("Measured Speed", obs_mbps, obs_color, False))
    if after_mbps is not None and math.isfinite(after_mbps):
        rows.append(("After Upgrade", after_mbps, "#1D4ED8", False))

    bar_h = 16
    row_step = 28 if len(rows) == 3 else 36
    y0 = 18

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect x="0" y="0" width="330" height="122" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>',
    ]

    # Grid lines & ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tv = axis_max * frac
        gx = sx(tv)
        parts.append(f'<line x1="{gx:.1f}" y1="12" x2="{gx:.1f}" y2="{h - 22}" stroke="#E2E8F0" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{gx:.1f}" y="{h - 9}" font-size="8" fill="#64748B" text-anchor="middle">{tv:.0f}</text>'
        )
    parts.append(
        f'<text x="{right + 20:.1f}" y="{h - 9}" font-size="7.5" fill="#64748B" text-anchor="middle">Mb/s</text>'
    )

    # Bars
    for i, (lbl, val, color, has_ci) in enumerate(rows):
        y = y0 + i * row_step
        bw = max(2.0, sx(val) - left)
        parts.append(
            f'<text x="{left - 6}" y="{y + 11}" font-size="8.5" font-weight="600" fill="#1E293B" '
            f'text-anchor="end">{_esc(lbl)}</text>'
        )
        parts.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        if has_ci and p10_mbps is not None and p90_mbps is not None:
            x1, x2 = sx(p10_mbps), sx(p90_mbps)
            ym = y + bar_h / 2.0
            parts.append(
                f'<line x1="{x1:.1f}" y1="{ym:.1f}" x2="{x2:.1f}" y2="{ym:.1f}" '
                'stroke="#0A2B50" stroke-width="1.4"/>'
            )
            parts.append(
                f'<line x1="{x1:.1f}" y1="{ym - 3:.1f}" x2="{x1:.1f}" y2="{ym + 3:.1f}" '
                'stroke="#0A2B50" stroke-width="1.4"/>'
            )
            parts.append(
                f'<line x1="{x2:.1f}" y1="{ym - 3:.1f}" x2="{x2:.1f}" y2="{ym + 3:.1f}" '
                'stroke="#0A2B50" stroke-width="1.4"/>'
            )
        val_x = min(sx(max(val, p90_mbps or val) if has_ci else val) + 4, w - 34)
        parts.append(
            f'<text x="{val_x:.1f}" y="{y + 11.5}" font-size="8.5" font-weight="700" fill="{color}">{val:.1f}</text>'
        )

    # ITU 10 Mb/s dashed threshold line
    tx = sx(threshold_mbps)
    parts.append(
        f'<line x1="{tx:.1f}" y1="10" x2="{tx:.1f}" y2="{h - 21}" '
        'stroke="#C53030" stroke-width="1.3" stroke-dasharray="3,2"/>'
    )
    parts.append(
        f'<text x="{tx + 2:.1f}" y="11" font-size="7.5" font-weight="700" fill="#C53030">'
        f"{threshold_mbps:.0f} Mb/s Goal</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def svg_shap_drivers_chart(
    reasons: list[dict[str, Any]],
    max_items: int = 5,
    served: bool = False,
) -> str:
    """Clean horizontal blue bar chart of local site conditions and relative importance (width 330px)."""
    w, h = 330, 122
    items = reasons[:max_items]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect x="0" y="0" width="330" height="122" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>',
    ]
    if not items:
        parts.append(
            '<text x="165" y="64" font-size="9" fill="#64748B" text-anchor="middle">'
            "Local condition details unavailable</text></svg>"
        )
        return "".join(parts)

    label_x = 122
    bar_x = 128
    bar_max_w = 112.0
    val_x = 322

    hdr_txt = "Relative scale" if served else "Relative site scale"
    parts.append(
        f'<text x="{bar_x}" y="11" font-size="7.3" font-weight="600" fill="#475569">{hdr_txt}</text>'
    )
    parts.append(
        f'<text x="{val_x}" y="11" font-size="7.3" font-weight="600" fill="#475569" '
        'text-anchor="end">Measured / Est.</text>'
    )

    row_step = 20
    y0 = 20
    for i, r in enumerate(items):
        y = y0 + i * row_step
        feat = str(r.get("feature", ""))
        val = r.get("value")
        pct = condition_scale_pct(feat, float(val) if val is not None else None)
        bw = max(5.0, (pct / 100.0) * bar_max_w)
        lbl = _short_label(r.get("label", feat), 22)
        val_txt = _short_label(str(r.get("display_value") or f"{float(val or 0):.1f}"), 15)
        parts.append(
            f'<text x="{label_x}" y="{y + 10}" font-size="7.7" fill="#1E293B" text-anchor="end">{_esc(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_max_w:.1f}" height="9" rx="2.5" fill="#E2E8F0"/>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y + 2}" width="{bw:.1f}" height="9" rx="2.5" fill="#1D4ED8"/>'
        )
        parts.append(
            f'<text x="{val_x}" y="{y + 10}" font-size="7.4" font-weight="700" fill="#0F3D6E" '
            f'text-anchor="end">{_esc(val_txt)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def svg_population_impact_bar(served_pop: float, underserved_pop: float) -> str:
    """Compact stacked horizontal SVG bar comparing underserved vs served catchment residents."""
    w, h = 674, 28
    u = max(float(underserved_pop), 0.0)
    s = max(float(served_pop), 0.0)
    tot = u + s
    u_pct = (100.0 * u / tot) if tot > 0 else 0.0
    u_w = (w - 4) * (u / tot) if tot > 0 else 0.0
    s_w = (w - 4) - u_w
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect x="2" y="4" width="{w - 4}" height="16" rx="4" fill="#E2E8F0"/>',
    ]
    if u_w > 0.5:
        parts.append(f'<rect x="2" y="4" width="{u_w:.1f}" height="16" rx="4" fill="#C53030"/>')
    if s_w > 0.5:
        parts.append(f'<rect x="{2 + u_w:.1f}" y="4" width="{s_w:.1f}" height="16" rx="3" fill="#0F3D6E"/>')
    parts.append(
        f'<text x="10" y="15" font-size="8.5" font-weight="700" fill="#FFFFFF">'
        f'Underserved (&lt;10 Mb/s): {u:,.0f} ({u_pct:.0f}%)</text>'
        if u_w > 175
        else f'<text x="{w - 8}" y="15" font-size="8.5" font-weight="700" fill="#FFFFFF" text-anchor="end">'
             f'Underserved: {u:,.0f} ({u_pct:.0f}%) · Served: {s:,.0f}</text>'
    )
    if u_w > 175 and s_w > 150:
        parts.append(
            f'<text x="{w - 10}" y="15" font-size="8.5" font-weight="700" fill="#FFFFFF" text-anchor="end">'
            f'Served: {s:,.0f} ({100.0 - u_pct:.0f}%)</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_simulation_speed_compliance_chart(
    mean_before_mbps: float,
    mean_after_mbps: float,
    target_before_mbps: float,
    target_after_mbps: float,
    compliance_before_pct: float,
    compliance_after_pct: float,
    threshold_mbps: float = 10.0,
) -> str:
    """Side-by-side footprint speed shift & ITU 10 Mb/s population compliance SVG (width 674px)."""
    w, h = 674, 118
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect x="0" y="0" width="330" height="118" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>',
        '<rect x="344" y="0" width="330" height="118" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.8"/>',
    ]

    # Left Panel: Footprint Speed Comparison (Mb/s)
    peak_v = max(mean_before_mbps, mean_after_mbps, target_before_mbps, target_after_mbps)
    axis_max = max(25.0, math.ceil(peak_v * 1.18 / 10.0) * 10.0)
    lx0, lx1 = 106.0, 286.0
    lspan = lx1 - lx0

    def sx(v: float) -> float:
        return lx0 + max(0.0, min(float(v), axis_max)) / axis_max * lspan

    parts.append(
        '<text x="10" y="14" font-size="8" font-weight="700" fill="#0F3D6E">'
        "Footprint Speed Shift (Mb/s)</text>"
    )
    l_rows = [
        ("Target Before", target_before_mbps, "#94A3B8"),
        ("Target After", target_after_mbps, "#16A34A"),
        ("Area Avg Before", mean_before_mbps, "#64748B"),
        ("Area Avg After", mean_after_mbps, "#1D4ED8"),
    ]
    for idx, (lbl, val, col) in enumerate(l_rows):
        y = 24 + idx * 21
        bw = max(2.0, sx(val) - lx0)
        parts.append(
            f'<text x="{lx0 - 6}" y="{y + 10}" font-size="7.8" font-weight="600" '
            f'fill="#1E293B" text-anchor="end">{_esc(lbl)}</text>'
        )
        parts.append(f'<rect x="{lx0}" y="{y + 1}" width="{bw:.1f}" height="12" rx="2.5" fill="{col}"/>')
        parts.append(
            f'<text x="{min(lx0 + bw + 4, 322):.1f}" y="{y + 10}" '
            f'font-size="7.8" font-weight="700" fill="{col}">{val:.1f}</text>'
        )

    tx = sx(threshold_mbps)
    parts.append(
        f'<line x1="{tx:.1f}" y1="20" x2="{tx:.1f}" y2="108" '
        'stroke="#C53030" stroke-width="1.2" stroke-dasharray="3,2"/>'
    )
    parts.append(
        f'<text x="{tx + 2:.1f}" y="114" font-size="7.2" font-weight="700" '
        'fill="#C53030">10 Mb/s ITU Goal</text>'
    )

    # Right Panel: ITU 10 Mb/s Population Compliance Jump (%)
    rx0, rx1 = 446.0, 628.0
    rspan = rx1 - rx0
    parts.append(
        '<text x="354" y="14" font-size="8" font-weight="700" fill="#0F3D6E">'
        "Residents Meeting 10 Mb/s Goal (%)</text>"
    )
    cb = max(0.0, min(100.0, float(compliance_before_pct)))
    ca = max(0.0, min(100.0, float(compliance_after_pct)))
    r_rows = [
        ("Before Deploy", cb, "#C53030" if cb < 50.0 else "#64748B"),
        ("After Deploy", ca, "#16A34A"),
    ]
    for idx, (lbl, pct, col) in enumerate(r_rows):
        y = 32 + idx * 34
        bw = max(3.0, (pct / 100.0) * rspan)
        parts.append(
            f'<text x="{rx0 - 6}" y="{y + 13}" font-size="8.2" font-weight="600" '
            f'fill="#1E293B" text-anchor="end">{_esc(lbl)}</text>'
        )
        parts.append(f'<rect x="{rx0}" y="{y + 1}" width="{rspan:.1f}" height="18" rx="3.5" fill="#E2E8F0"/>')
        parts.append(f'<rect x="{rx0}" y="{y + 1}" width="{bw:.1f}" height="18" rx="3.5" fill="{col}"/>')
        parts.append(
            f'<text x="{rx1 + 6:.1f}" y="{y + 13.5}" '
            f'font-size="8.6" font-weight="700" fill="{col}">{pct:.0f}%</text>'
        )

    delta_pp = max(ca - cb, 0.0)
    parts.append(
        f'<text x="509" y="106" font-size="8.2" font-weight="700" fill="#166534" text-anchor="middle">'
        f'Compliance Lift: +{delta_pp:.1f} percentage points across footprint</text>'
    )
    parts.append("</svg>")
    return "".join(parts)
