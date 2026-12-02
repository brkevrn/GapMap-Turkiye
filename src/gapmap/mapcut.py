"""Detailed street/village map cutout generator with H3 polygon overlay for executive PDFs.

Stitches high-DPI CARTO Voyager raster tiles (© OpenStreetMap contributors, © CARTO; no API
key needed), crops around the selected H3 cell, draws the exact H3 hexagon boundary (and
k-ring coverage footprint for expansion sites) + scale bar, and returns an inline data URI.
Falls back cleanly to a crisp vector SVG locator when offline or in unit tests.
"""
from __future__ import annotations

import base64
import html
import io
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import h3
from PIL import Image, ImageDraw

TILE_URL_TEMPLATES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
)
TILE_PX = 256


def _latlon_to_world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n * TILE_PX
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * TILE_PX
    return x, y


@lru_cache(maxsize=256)
def _fetch_tile_bytes(z: int, x: int, y: int, timeout: float = 4.0) -> bytes | None:
    n = 1 << z
    x_wrap = x % n
    if y < 0 or y >= n:
        return None
    for tmpl in TILE_URL_TEMPLATES:
        url = tmpl.format(z=z, x=x_wrap, y=y)
        req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye-Research/0.4"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            continue
    return None


def _offline_svg_fallback(
    h3_cell: str,
    k_ring: int,
    width: int,
    height: int,
    place_label: str | None = None,
) -> str:
    """Clean vector fallback when external map tiles are disabled or unreachable."""
    lat, lon = h3.cell_to_latlng(h3_cell)
    cells = list(h3.grid_disk(h3_cell, k_ring)) if k_ring > 0 else [h3_cell]
    polys = [h3.cell_to_boundary(c) for c in cells]
    all_pts = [pt for poly in polys for pt in poly]
    lats = [p[0] for p in all_pts]
    lons = [p[1] for p in all_pts]
    cos_lat = max(math.cos(math.radians(lat)), 0.2)
    min_la, max_la = min(lats), max(lats)
    min_lo, max_lo = min(lons), max(lons)
    span_x = max((max_lo - min_lo) * cos_lat, 0.01)
    span_y = max(max_la - min_la, 0.01)
    pad = 24
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    mid_lo = (min_lo + max_lo) / 2.0
    mid_la = (min_la + max_la) / 2.0

    def to_xy(la: float, lo: float) -> str:
        px = width / 2.0 + (lo - mid_lo) * cos_lat * scale
        py = height / 2.0 - (la - mid_la) * scale
        return f"{px:.1f},{py:.1f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="border-radius:6px; border:1px solid #CBD5E1; display:block;">',
        f'<rect width="{width}" height="{height}" fill="#EEF2F6"/>',
    ]
    for c, poly in zip(cells, polys):
        pts = " ".join(to_xy(la, lo) for la, lo in poly)
        if c == h3_cell:
            parts.append(
                f'<polygon points="{pts}" fill="rgba(15,61,110,0.35)" stroke="#0F3D6E" stroke-width="2.2"/>'
            )
        else:
            parts.append(
                f'<polygon points="{pts}" fill="rgba(29,78,216,0.14)" stroke="#1D4ED8" stroke-width="1.2"/>'
            )
    cx, cy = width / 2.0, height / 2.0
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#DC2626" stroke="#FFFFFF" stroke-width="1.5"/>')
    caption = html.escape(place_label or f"{lat:.3f}°N, {lon:.3f}°E", quote=True)
    parts.append(
        f'<rect x="8" y="{height - 22}" width="220" height="16" rx="3" fill="rgba(15,23,42,0.82)"/>'
        f'<text x="14" y="{height - 11}" font-size="8.5" fill="#FFFFFF">{caption}</text>'
        "</svg>"
    )
    return "".join(parts)


def render_hex_map_cutout_html(
    h3_cell: str,
    k_ring: int = 0,
    width: int = 674,
    height: int = 168,
    place_label: str | None = None,
    offline: bool = False,
) -> str:
    """Return an embeddable HTML snippet (<img> PNG or fallback <svg>) showing the hex on a map."""
    if offline:
        return _offline_svg_fallback(h3_cell, k_ring, width, height, place_label)

    res = h3.get_resolution(h3_cell)
    if res <= 6:
        zoom = 10 if k_ring >= 1 else 11
    elif res == 7:
        zoom = 12 if k_ring >= 1 else 13
    elif res == 8:
        zoom = 13 if k_ring >= 1 else 14
    else:
        zoom = 14 if k_ring >= 1 else 15

    lat, lon = h3.cell_to_latlng(h3_cell)
    cx, cy = _latlon_to_world_px(lat, lon, zoom)
    left_px = cx - width / 2.0
    top_px = cy - height / 2.0

    tx0 = int(math.floor(left_px / TILE_PX))
    ty0 = int(math.floor(top_px / TILE_PX))
    tx1 = int(math.floor((left_px + width) / TILE_PX))
    ty1 = int(math.floor((top_px + height) / TILE_PX))
    coords = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(coords)))) as pool:
        tiles_raw = list(pool.map(lambda xy: _fetch_tile_bytes(zoom, xy[0], xy[1]), coords))

    if not any(tiles_raw):
        return _offline_svg_fallback(h3_cell, k_ring, width, height, place_label)

    canvas = Image.new("RGBA", (width, height), (236, 241, 247, 255))
    for (tx, ty), raw in zip(coords, tiles_raw):
        if not raw:
            continue
        try:
            tile_img = Image.open(io.BytesIO(raw)).convert("RGBA")
        except Exception:
            continue
        dx = int(round(tx * TILE_PX - left_px))
        dy = int(round(ty * TILE_PX - top_px))
        canvas.alpha_composite(tile_img, dest=(dx, dy))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    def _to_canvas(la: float, lo: float) -> tuple[float, float]:
        wx, wy = _latlon_to_world_px(la, lo, zoom)
        return (wx - left_px, wy - top_px)

    # Outer k-ring coverage footprint first
    if k_ring > 0:
        for nb in h3.grid_disk(h3_cell, k_ring):
            if nb == h3_cell:
                continue
            pts = [_to_canvas(la, lo) for la, lo in h3.cell_to_boundary(nb)]
            draw.polygon(pts, fill=(29, 78, 216, 42), outline=(29, 78, 216, 170), width=2)

    # Target H3 hexagon polygon
    main_pts = [_to_canvas(la, lo) for la, lo in h3.cell_to_boundary(h3_cell)]
    draw.polygon(main_pts, fill=(15, 61, 110, 72), outline=(255, 255, 255, 235), width=4)
    draw.polygon(main_pts, outline=(15, 61, 110, 255), width=2)

    # Center location pin
    px, py = _to_canvas(lat, lon)
    draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(255, 255, 255, 240))
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(220, 38, 38, 255))

    # Crisp metric scale bar (bottom-left)
    meters_per_px = 156543.03392 * math.cos(math.radians(lat)) / (2.0 ** zoom) / (TILE_PX / 256.0)
    if res <= 6:
        target_km = 5.0
    elif res == 7:
        target_km = 2.0
    else:
        target_km = 1.0 if k_ring >= 1 else 0.5
    bar_px = max(24, min(140, int(round((target_km * 1000.0) / meters_per_px))))
    scale_label = f"{int(target_km * 1000)} m" if target_km < 1.0 else f"{target_km:g} km"
    draw.rectangle((10, height - 24, 18 + bar_px + 42, height - 8), fill=(15, 23, 42, 195))
    draw.rectangle((14, height - 15, 14 + bar_px, height - 12), fill=(255, 255, 255, 255))
    draw.text((18 + bar_px, height - 21), scale_label, fill=(255, 255, 255, 255))

    # Map attribution chip (bottom-right)
    draw.rectangle((width - 154, height - 20, width - 6, height - 6), fill=(255, 255, 255, 215))
    draw.text((width - 148, height - 18), "© Esri · OpenStreetMap", fill=(51, 65, 85, 255))

    merged = Image.alpha_composite(canvas, overlay).convert("RGB")
    buf = io.BytesIO()
    merged.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    alt = html.escape(place_label or f"Map cutout for {h3_cell}", quote=True)
    return (
        f'<img src="data:image/png;base64,{b64}" alt="{alt}" '
        f'style="width:100%; height:auto; display:block; border-radius:6px; border:1px solid #CBD5E1;"/>'
    )


_IMPACT_RGBA: dict[str, tuple[int, int, int, int]] = {
    "newly_served": (22, 163, 74, 115),
    "improved_underserved": (217, 119, 6, 120),
    "served_boosted": (2, 132, 199, 95),
    "ridge_blocked": (100, 116, 139, 105),
    "unchanged": (148, 163, 184, 52),
}

_IMPACT_SVG_FILL: dict[str, str] = {
    "newly_served": "rgba(22,163,74,0.45)",
    "improved_underserved": "rgba(217,119,6,0.46)",
    "served_boosted": "rgba(2,132,199,0.38)",
    "ridge_blocked": "rgba(100,116,139,0.42)",
    "unchanged": "rgba(148,163,184,0.22)",
}


def _sim_offline_svg(
    hexes: list[dict],
    stations: list[dict],
    width: int,
    height: int,
    title: str = "",
    signal_waves: list[dict] | None = None,
) -> str:
    """Clean vector fallback showing all color-coded simulated hexes, RF waves & stations when offline."""
    polys: list[tuple[dict, list[tuple[float, float]]]] = []
    all_pts: list[tuple[float, float]] = []
    for h in hexes:
        try:
            poly = list(h3.cell_to_boundary(str(h["h3"])))
            polys.append((h, poly))
            all_pts.extend(poly)
        except Exception:
            continue
    for st in stations:
        all_pts.append((float(st["lat"]), float(st["lon"])))

    if not all_pts:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<rect width="{width}" height="{height}" fill="#EEF2F6"/></svg>'
        )

    lats = [p[0] for p in all_pts]
    lons = [p[1] for p in all_pts]
    mid_la = 0.5 * (min(lats) + max(lats))
    mid_lo = 0.5 * (min(lons) + max(lons))
    cos_lat = max(math.cos(math.radians(mid_la)), 0.2)
    span_x = max((max(lons) - min(lons)) * cos_lat, 0.015)
    span_y = max(max(lats) - min(lats), 0.015)
    pad = 22
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)

    def to_xy(la: float, lo: float) -> tuple[float, float]:
        return (width / 2.0 + (lo - mid_lo) * cos_lat * scale, height / 2.0 - (la - mid_la) * scale)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="border-radius:6px; border:1px solid #CBD5E1; display:block;">',
        f'<rect width="{width}" height="{height}" fill="#EEF2F6"/>',
    ]
    wave_svg_style = {
        "weak": ("rgba(251,146,60,0.12)", "#F97316"),
        "moderate": ("rgba(245,158,11,0.16)", "#D97706"),
        "good": ("rgba(20,184,166,0.18)", "#0D9488"),
        "strong": ("rgba(16,185,129,0.24)", "#059669"),
    }
    for w in signal_waves or []:
        ring = w.get("polygon") or []
        if len(ring) < 3:
            continue
        pts = " ".join(
            f"{to_xy(float(p[1]), float(p[0]))[0]:.1f},{to_xy(float(p[1]), float(p[0]))[1]:.1f}"
            for p in ring
        )
        wfill, wstroke = wave_svg_style.get(str(w.get("tier", "weak")), ("rgba(56,189,248,0.14)", "#0284C7"))
        parts.append(
            f'<polygon points="{pts}" fill="{wfill}" stroke="{wstroke}" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
    for h, poly in polys:
        pts = " ".join(f"{to_xy(la, lo)[0]:.1f},{to_xy(la, lo)[1]:.1f}" for la, lo in poly)
        cls = str(h.get("impact_class", "unchanged"))
        fill = _IMPACT_SVG_FILL.get(cls, _IMPACT_SVG_FILL["unchanged"])
        stroke = "#4F46E5" if h.get("is_target") else "#FFFFFF"
        sw = "2.0" if h.get("is_target") else "0.9"
        parts.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    multi_station = len(stations) > 1
    for idx_s, st in enumerate(stations, start=1):
        sx, sy = to_xy(float(st["lat"]), float(st["lon"]))
        if multi_station:
            parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="14" fill="rgba(22,163,74,0.22)" '
                f'stroke="#16A34A" stroke-width="1.4"/>'
            )
        if st.get("target_lat") is not None and st.get("target_lon") is not None:
            tx, ty = to_xy(float(st["target_lat"]), float(st["target_lon"]))
            lcol = "#16A34A" if st.get("los_clear", True) else "#DC2626"
            parts.append(
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
                f'stroke="{lcol}" stroke-width="2.2"/>'
            )
        rad = "8.5" if multi_station else "5.5"
        parts.append(
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{rad}" '
            f'fill="#4F46E5" stroke="#FFFFFF" stroke-width="2"/>'
        )
        if multi_station:
            s_num = html.escape(str(st.get("index", idx_s)), quote=True)
            parts.append(
                f'<text x="{sx:.1f}" y="{sy + 3.0:.1f}" text-anchor="middle" '
                f'font-size="8.5" font-weight="700" fill="#FFFFFF">{s_num}</text>'
            )

    caption = html.escape(title or "Simulated Coverage Footprint", quote=True)
    parts.append(
        f'<rect x="8" y="{height - 22}" width="260" height="16" rx="3" fill="rgba(15,23,42,0.82)"/>'
        f'<text x="14" y="{height - 11}" font-size="8.3" fill="#FFFFFF">{caption}</text>'
        "</svg>"
    )
    return "".join(parts)


def render_simulation_footprint_map_html(
    hexes: list[dict],
    stations: list[dict],
    width: int = 674,
    height: int = 192,
    title: str = "",
    offline: bool = False,
    signal_waves: list[dict] | None = None,
) -> str:
    """Render an Esri/OSM street map cutout overlaid with terrain-warped RF waves, hexes & stations."""
    if offline or (not hexes and not stations):
        return _sim_offline_svg(hexes, stations, width, height, title, signal_waves=signal_waves)

    all_lats = [float(h["lat"]) for h in hexes] + [float(st["lat"]) for st in stations]
    all_lons = [float(h["lon"]) for h in hexes] + [float(st["lon"]) for st in stations]
    min_la, max_la = min(all_lats), max(all_lats)
    min_lo, max_lo = min(all_lons), max(all_lons)
    mid_la = 0.5 * (min_la + max_la)
    mid_lo = 0.5 * (min_lo + max_lo)

    # Pick highest zoom (between 6 and 13) where the entire footprint fits with comfortable padding
    zoom = 12
    for z in range(13, 5, -1):
        x0, y0 = _latlon_to_world_px(max_la, min_lo, z)
        x1, y1 = _latlon_to_world_px(min_la, max_lo, z)
        if abs(x1 - x0) <= width * 0.80 and abs(y1 - y0) <= height * 0.78:
            zoom = z
            break
    else:
        zoom = 6

    cx, cy = _latlon_to_world_px(mid_la, mid_lo, zoom)
    left_px = cx - width / 2.0
    top_px = cy - height / 2.0

    tx0 = int(math.floor(left_px / TILE_PX))
    ty0 = int(math.floor(top_px / TILE_PX))
    tx1 = int(math.floor((left_px + width) / TILE_PX))
    ty1 = int(math.floor((top_px + height) / TILE_PX))
    coords = [(tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(coords)))) as pool:
        tiles_raw = list(pool.map(lambda xy: _fetch_tile_bytes(zoom, xy[0], xy[1]), coords))

    if not any(tiles_raw):
        return _sim_offline_svg(hexes, stations, width, height, title, signal_waves=signal_waves)

    canvas = Image.new("RGBA", (width, height), (236, 241, 247, 255))
    for (tx, ty), raw in zip(coords, tiles_raw):
        if not raw:
            continue
        try:
            tile_img = Image.open(io.BytesIO(raw)).convert("RGBA")
        except Exception:
            continue
        canvas.alpha_composite(tile_img, dest=(int(round(tx * TILE_PX - left_px)), int(round(ty * TILE_PX - top_px))))

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    def _to_canvas(la: float, lo: float) -> tuple[float, float]:
        wx, wy = _latlon_to_world_px(la, lo, zoom)
        return (wx - left_px, wy - top_px)

    # Draw terrain-warped RF signal wave contours (Weak -> Strong) underneath hexagons
    wave_rgba = {
        "weak": ((251, 146, 60, 28), (234, 88, 12, 145)),
        "moderate": ((245, 158, 11, 36), (217, 119, 6, 175)),
        "good": ((20, 184, 166, 44), (13, 148, 136, 195)),
        "strong": ((16, 185, 129, 54), (5, 150, 105, 215)),
    }
    for w in signal_waves or []:
        ring = w.get("polygon") or []
        if len(ring) < 3:
            continue
        pts = [_to_canvas(float(p[1]), float(p[0])) for p in ring]
        wfill, wout = wave_rgba.get(str(w.get("tier", "weak")), ((56, 189, 248, 35), (2, 132, 199, 170)))
        draw.polygon(pts, fill=wfill, outline=wout, width=2)

    # Draw translucent color-coded footprint hexagons
    for h in hexes:
        cls = str(h.get("impact_class", "unchanged"))
        if cls == "unchanged" and not h.get("is_target"):
            continue
        try:
            pts = [_to_canvas(la, lo) for la, lo in h3.cell_to_boundary(str(h["h3"]))]
        except Exception:
            continue
        fill = _IMPACT_RGBA.get(cls, _IMPACT_RGBA["unchanged"])
        outline = (79, 70, 229, 245) if h.get("is_target") else (255, 255, 255, 175)
        draw.polygon(pts, fill=fill, outline=outline, width=2 if h.get("is_target") else 1)

    # On wide multi-station portfolio maps (zoom <= 9), 400 m Res-9 polygons become sub-pixel:
    # draw crisp ~4 km coverage halos so EVERY station's impacted zone stays unmistakably visible!
    meters_per_px = 156543.03392 * math.cos(math.radians(mid_la)) / (2.0 ** zoom)
    multi_station = len(stations) > 1
    if multi_station and zoom <= 9:
        halo_r = max(14, min(32, int(round(4000.0 / max(meters_per_px, 1.0)))))
        for st in stations:
            sx, sy = _to_canvas(float(st["lat"]), float(st["lon"]))
            draw.ellipse(
                (sx - halo_r, sy - halo_r, sx + halo_r, sy + halo_r),
                fill=(22, 163, 74, 72),
                outline=(22, 163, 74, 215),
                width=2,
            )

    # Draw LoS beams and purple station beacons (numbered #1..#N on multi-station portfolio maps)
    for idx_s, st in enumerate(stations, start=1):
        sx, sy = _to_canvas(float(st["lat"]), float(st["lon"]))
        if st.get("target_lat") is not None and st.get("target_lon") is not None:
            tx, ty = _to_canvas(float(st["target_lat"]), float(st["target_lon"]))
            if math.hypot(tx - sx, ty - sy) >= 6.0:
                lcol = (22, 163, 74, 235) if st.get("los_clear", True) else (220, 38, 38, 235)
                draw.line((sx, sy, tx, ty), fill=lcol, width=3)
        if multi_station:
            draw.ellipse((sx - 10, sy - 10, sx + 10, sy + 10), fill=(255, 255, 255, 250))
            draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), fill=(79, 70, 229, 255))
            s_num = str(st.get("index", idx_s))
            dx_txt = -3 if len(s_num) == 1 else -6
            draw.text((sx + dx_txt, sy - 5), s_num, fill=(255, 255, 255, 255))
        else:
            draw.ellipse((sx - 7, sy - 7, sx + 7, sy + 7), fill=(255, 255, 255, 245))
            draw.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), fill=(79, 70, 229, 255))

    # Crisp metric scale bar
    target_km = 50.0 if zoom <= 7 else (20.0 if zoom <= 9 else (2.0 if zoom <= 11 else 1.0))
    bar_px = max(24, min(140, int(round((target_km * 1000.0) / meters_per_px))))
    scale_label = f"{target_km:g} km"
    draw.rectangle((10, height - 24, 18 + bar_px + 42, height - 8), fill=(15, 23, 42, 195))
    draw.rectangle((14, height - 15, 14 + bar_px, height - 12), fill=(255, 255, 255, 255))
    draw.text((18 + bar_px, height - 21), scale_label, fill=(255, 255, 255, 255))

    draw.rectangle((width - 154, height - 20, width - 6, height - 6), fill=(255, 255, 255, 215))
    draw.text((width - 148, height - 18), "© Esri · OpenStreetMap", fill=(51, 65, 85, 255))

    merged = Image.alpha_composite(canvas, overlay).convert("RGB")
    buf = io.BytesIO()
    merged.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    alt = html.escape(title or "Simulation Coverage Footprint Map", quote=True)
    return (
        f'<img src="data:image/png;base64,{b64}" alt="{alt}" '
        f'style="width:100%; height:auto; display:block; border-radius:6px; border:1px solid #CBD5E1;"/>'
    )
