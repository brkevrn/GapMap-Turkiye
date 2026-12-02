"""Download Priority 4 open geospatial layers for Turkey (100% local HTTPS, zero GEE):
  1) Meta Relative Wealth Index (RWI, Chi et al. PNAS 2022) via HDX Turkey CSV (~2.4 km grid)
  2) EU JRC GHSL GHS-BUILT-H R2023A Average Net Building Height (100 m, Mollweide R4..R5 x C21..C23)

Usage:  python scripts/download_wealth_ghsl.py
"""
from __future__ import annotations

import re
import urllib.request
import zipfile
from pathlib import Path

from gapmap.config import load_config

RWI_URL = (
    "https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/"
    "resource/bcc0e3ee-f03a-409b-9a53-5e68540b1ba8/download/turkey_relative_wealth_index.csv"
)

GHSL_TILES_BASE = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/"
    "GHS_BUILT_H_GLOBE_R2023A/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/"
)

# Mollweide (ESRI:54009) 1000 km tiles covering Turkey bbox [25.5, 35.7, 45.0, 42.2]
TURKEY_GHSL_TILES = [
    (4, 21), (4, 22), (4, 23),
    (5, 21), (5, 22), (5, 23),
]


def _download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "GapMap-Turkiye/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dst.open("wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    return dst


def download_rwi(raw_dir: Path) -> Path:
    dst = raw_dir / "rwi" / "turkey_relative_wealth_index.csv"
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"[RWI] Cached: {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return dst
    print(f"[RWI] Downloading Turkey Meta Relative Wealth Index -> {dst.name}...", flush=True)
    _download_file(RWI_URL, dst)
    print(f"[RWI] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dst


def download_ghsl_tiles(raw_dir: Path) -> list[Path]:
    ghsl_dir = raw_dir / "ghsl"
    ghsl_dir.mkdir(parents=True, exist_ok=True)

    # Probe exact filenames from JRC directory index (guards against minor V1_0/V1-0 naming diffs)
    req = urllib.request.Request(GHSL_TILES_BASE, headers={"User-Agent": "GapMap-Turkiye/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    available = set(re.findall(r'href="(GHS_BUILT_H_[^"]+\.zip)"', html))
    print(f"[GHSL] Found {len(available)} global tiles on JRC repository", flush=True)

    tifs: list[Path] = []
    for r, c in TURKEY_GHSL_TILES:
        tag = f"_R{r}_C{c}.zip"
        matches = [fname for fname in available if fname.endswith(tag)]
        if not matches:
            # Direct canonical fallback name
            fname = f"GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R{r}_C{c}.zip"
        else:
            fname = matches[0]
        zip_path = ghsl_dir / fname
        tif_name = fname.replace(".zip", ".tif")
        tif_path = ghsl_dir / tif_name

        if tif_path.exists() and tif_path.stat().st_size > 50_000:
            print(f"[GHSL] Cached: {tif_name} ({tif_path.stat().st_size / 1e6:.2f} MB)", flush=True)
            tifs.append(tif_path)
            continue

        print(f"[GHSL] Downloading {fname}...", flush=True)
        _download_file(GHSL_TILES_BASE + fname, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            tif_members = [m for m in zf.namelist() if m.lower().endswith(".tif")]
            for m in tif_members:
                zf.extract(m, ghsl_dir)
                extracted = ghsl_dir / m
                if extracted != tif_path and extracted.exists():
                    extracted.replace(tif_path)
        zip_path.unlink(missing_ok=True)
        print(f"[GHSL] Extracted {tif_path.name} ({tif_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        tifs.append(tif_path)
    return tifs


def main() -> None:
    cfg = load_config()
    raw_dir = cfg["paths"]["raw"]
    download_rwi(raw_dir)
    tifs = download_ghsl_tiles(raw_dir)
    print(f"[Done] Ready: Turkey RWI CSV + {len(tifs)} GHSL 100m 3D Building Height GeoTIFFs", flush=True)


if __name__ == "__main__":
    main()
