<div align="center">

# GapMap Türkiye 🇹🇷📶

### Explainable AI Broadband Expansion Planner & RF Deployment Simulator

*SIC 20 AI Capstone · Group 1 · Samsung Innovation Campus*  
*Authors: Yağız Sedat Metin · Burak Evren*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MapLibre + deck.gl](https://img.shields.io/badge/WebGL-MapLibre%20%2B%20deck.gl-396CB2?style=flat-square)](https://maplibre.org/)
[![H3 Resolution 9](https://img.shields.io/badge/H3%20Grid-Res--9%20(~0.11%20km%C2%B2)-1E3A8A?style=flat-square)](https://h3geo.org/)
[![UN SDG 9.c](https://img.shields.io/badge/UN%20SDG-9.c%20(10%20Mb%2Fs)-FD6925?style=flat-square)](https://sdgs.un.org/goals/goal9)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

**GapMap Türkiye** maps fixed broadband gaps across all 81 provinces of Türkiye at **H3 Resolution 9** (`~0.105 km²` / `~400 m` micro-blocks), predicts speeds in unmeasured rural communities using a hybrid spatial AI ensemble, explains every local bottleneck in plain language with **SHAP**, ranks priority expansion zones, and lets planners simulate new 4.5G/5G towers or legacy tower upgrades with real **30 m Copernicus DEM Fresnel Line-of-Sight (LoS)**, **microwave backhaul chaining**, **RF signal waves**, and **USD CAPEX/OPEX economics**.

---

## Showcase

### 1. National H3 Res-9 Broadband Coverage & Topographic Terrain View
Full-country interactive map spanning **1,037,990 inhabited Res-9 micro-blocks** (`23,620` underserved `<10 Mb/s`, `4,097` potential improvement `10–25 Mb/s`, `1,010,273` served `≥10 Mb/s`) with smooth GPU shaded terrain relief, province focus, address search, and greedy maximal-coverage priority site recommendations.

![GapMap Türkiye National Coverage Map with Terrain Relief](docs/screenshots/01_map_overview.png)

### 2. Priority Expansion Zone Inspector & Explainable AI Briefing
Selecting any recommended priority site or micro-block zooms directly to street-level Res-9 blocks, pins mapped local schools/hospitals/civic anchors inside the hexagon, and opens an executive inspector banner displaying speed gap vs. the **10 Mb/s ITU SDG 9.c goal**, plain-language **SHAP local conditions**, nearest operator towers, Street View access, and one-click **PDF report export**.

![Priority Expansion Site Inspector Banner](docs/screenshots/02_priority_zone_banner.png)

### 3. Interactive Deployment, RF Wave & Backhaul LoS Simulator Studio
Clicking **Simulate New Station / Tower Upgrade** launches an interactive RF propagation studio featuring:
- **72-ray terrain-warped COST-231 Hata RF Signal Waves** (`Strong → Weak` contours) over switchable `2D | Terrain | Earth` basemaps
- **30 m Copernicus DEM 1st Fresnel LoS** elevation profile (`Green` Access LoS to the target village + `Cyan` 7 GHz Microwave Backhaul LoS to a connected network donor or multi-hop simulated relay)
- **AI Placement & Upgrade Advisor** (`★1 / ★2 / ★3` backhaul-verified greenfield sites vs. existing 4G/3G/2G tower upgrade cost savings)
- **Exact `$1`-reconciled CAPEX/OPEX allocation** across every affected micro-block and cumulative single-station or multi-station **Portfolio Simulation PDF reports**

![Interactive Deployment & RF Wave Simulator](docs/screenshots/03_deployment_simulator.png)

### 4. Satellite Earth, NASA VIIRS Nightlights & Telecom Backbone Layer
Toggle **Satellite Earth** with **NASA VIIRS Nighttime Lights** and overlay Türkiye's **567 telecom backbone infrastructure nodes** (Internet Exchange Points, submarine cable landings, data centers, telecom exchanges, fiber nodes, and backbone relay towers) alongside **643,512 operator cell sites** (Turkcell, Vodafone, Türk Telekom, Shared / ULAK, plus legacy 3G/2G upgrade candidates).

![Satellite Earth with NASA VIIRS Nightlights and Telecom Backbone Infrastructure](docs/screenshots/04_nightlights_telecom_infra.png)

---

## Core Capabilities

| Capability | Summary |
|---|---|
| **Pure H3 Res-9 Micro-Block Grid** | `1,719,553` total Res-9 cells (`1,037,990` inhabited) across all 81 provinces — dynamic raster PNG tiles at national zoom seamlessly transitioning to interactive WebGL vector polygons at street zoom. |
| **Hybrid Spatial AI & Explainability** | Predicts download speed, latency, 80% uncertainty bounds (`P10–P90`), and underserved probability across unmeasured rural areas with per-block SHAP explanations. |
| **Two-Tier Siting Optimizer** | Greedy maximal-coverage siting (`≥ 63%` optimality guarantee) for both **Underserved (`<10 Mb/s`)** and **Potential Improvement (`10–25 Mb/s`)** tiers with optional terrain & USD build-cost balancing. |
| **RF Propagation & Backhaul Simulator** | Simulates new 4.5G/5G stations or existing tower upgrades using 30 m DEM Fresnel clearance, mandatory clear-LoS backhaul verification, and **multi-hop simulated relay chaining** across multiple zones. |
| **Executive PDF Reporting** | Generates 4 tailored PDF templates via WeasyPrint: *Region Statistics*, *Priority Region Stats*, *Hexagon Simulation Effect & Cost*, and *General / Multi-Station Portfolio Simulation Reports*. |
| **Automatic Workspace Persistence** | Automatically saves all active simulations (locations, backhaul links, relay chains, improvements), map viewport, theme, and filter switches to both backend disk and `localStorage` so sessions resume seamlessly across reloads and restarts. |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, DuckDB, Jinja2, WeasyPrint |
| **Machine Learning & Geospatial** | LightGBM, CatBoost, XGBoost, PyTorch + PyTorch Geometric (Terrain PE-GNN), Scikit-Learn, SciPy (Ordinary Kriging), SHAP, Uber H3 (`h3-py`), GeoPandas, Shapely, Rasterio, Pillow |
| **Frontend & Visualization** | Vanilla ES6+ JavaScript, MapLibre GL JS v4.7, deck.gl v9 (`H3HexagonLayer`, `IconLayer`, `LineLayer`, `PolygonLayer`), `h3-js`, Custom SVG Charts |
| **Testing & Quality** | `pytest`, FastAPI `TestClient` (`httpx`), `ruff` |

---

## Implementation Overview

```mermaid
flowchart LR
    subgraph Data["Open Geospatial & Telecom Inputs"]
        D1["Ookla Speedtest®<br/>8-Quarter Fixed & Mobile"]
        D2["WorldPop 100m +<br/>Overture 20.6M Buildings"]
        D3["OpenCelliD / MLS +<br/>OSM Telecom Backbone"]
        D4["Copernicus 30m DEM +<br/>GHSL 3D + VIIRS + RWI + SatCLIP"]
    end

    subgraph Engine["Spatial ML & RF Physics Engine (src/gapmap/)"]
        F["60-Feature Res-9 Table<br/>(1.72M Micro-Blocks)"]
        M["Stack3 (LGB+Cat+XGB)<br/>+ Terrain PE-GNN + Kriging"]
        E["SHAP Reasons &<br/>Greedy Siting Optimizer"]
        RF["COST-231 Hata RF Waves<br/>+ 30m DEM Backhaul LoS<br/>+ Placement Advisor AI"]
    end

    subgraph App["Interactive Planner & Reports"]
        API["FastAPI REST & Tile Server<br/>(app/backend/main.py)"]
        UI["MapLibre + deck.gl Studio<br/>(app/frontend/)"]
        PDF["WeasyPrint Executive PDFs<br/>(reports/templates/)"]
    end

    D1 & D2 & D3 & D4 --> F --> M --> E --> API
    F --> RF --> API
    API --> UI
    API --> PDF
```

- **Spatial Validation & Anti-Leakage**: Models are evaluated under strict **H3 Res-4 Spatial Block Cross-Validation** (`R²(log) = 0.407`, Underserved `ROC-AUC = 0.874`) and **Res-5 Spatial CV** (`R²(log) = 0.419`) with Inverse-Propensity Weighting (`IPW`) to correct urban speed-test sampling bias.
- **Isolated Simulator AI**: The Station-Placement & Upgrade Advisor (`src/gapmap/placement_ai.py`) runs completely isolated from the national broadband speed/risk models, evaluating terrain-cleared greenfield sites against existing 4G/3G/2G tower upgrades on coverage gain, USD CAPEX efficiency, and strict 7 GHz microwave/fiber backhaul LoS connectivity.
- **Proportional Cost Accounting**: Station CAPEX/OPEX models (`src/gapmap/economics.py`) combine radio equipment, rugged terrain civil works, road access, and backhaul distance, reconciling distributed per-hexagon cost shares to the exact dollar across every impacted block and applying overlap synergies in multi-station portfolios.

---

## Repository Structure

```text
GapMap/
├── app/
│   ├── backend/main.py          # FastAPI REST API, PNG tile servers, simulator & workspace persistence
│   └── frontend/                # MapLibre + deck.gl interactive map, simulator studio & CSS themes
├── configs/config.yaml          # Central grid, threshold, modeling, and siting configuration
├── docs/
│   ├── deliverables/            # Capstone proposal, literature/data review & presentation slides
│   └── screenshots/             # Live webapp showcase screenshots
├── reports/templates/           # Jinja2 HTML/CSS templates for WeasyPrint PDF reports
├── scripts/                     # Resumable data ingestion, Res-9 feature pipeline & model trainers
├── src/gapmap/                  # Core Python package (ML, RF physics, siting, economics, geocoder, tiles)
├── tests/                       # Unit, pipeline, simulator, and API contract test suite
├── .env.example                 # Environment variable template (OpenCelliD token, optional API keys)
├── LICENSE                      # MIT License (source code)
├── pyproject.toml               # Package metadata, Ruff & Pytest configuration
└── requirements.txt             # Python dependencies
```

---

## Installation & Local Setup

### Prerequisites
- **Python 3.10 – 3.12**
- **Git** (optional: **MSYS2 UCRT64 Pango/Cairo** on Windows or `libpango` on Linux/macOS for WeasyPrint PDF generation)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/brkevrn/GapMap-Turkiye.git
cd GapMap-T-rkiye

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install core dependencies and editable package
pip install -r requirements.txt
pip install -e .
```

> **Optional extras**: For full model retraining with GPBoost or PyTorch Geometric / SatCLIP embeddings, also install:
> ```bash
> pip install -e ".[ensemble,deep,osm]"
> ```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` if you plan to re-download OpenCelliD towers (`OPENCELLID_TOKEN`), enable embedded Google Street View (`GOOGLE_MAPS_EMBED_KEY`), or point WeasyPrint to Windows Pango DLLs (`WEASYPRINT_DLL_DIRECTORIES=C:\msys64\ucrt64\bin`).

> **PDF Export on Windows**: Install [MSYS2](https://www.msys2.org/) and run `pacman -S mingw-w64-ucrt-x86_64-pango`. GapMap automatically detects `C:\msys64\ucrt64\bin` at runtime.

### 3. Build Data & Train Models *(Skip if using prebuilt `data/` and `models/`)*

Raw/processed datasets (`data/`) and model weights (`models/`) are excluded from Git via `.gitignore` due to size and third-party dataset licenses. To build the Res-9 artifacts from scratch:

1. Download Türkiye's country outline (`ADM0`) from [geoBoundaries](https://www.geoboundaries.org/api/current/gbOpen/TUR/ADM0/) to `data/external/turkey_adm0.geojson`, and place the WorldPop 2025 constrained 100 m GeoTIFF in `data/raw/worldpop/`.
2. Run the resumable pipeline scripts:

```bash
# 1) Core pure H3 Res-9 grid, Ookla speed tiles, WorldPop, 30m DEM, VIIRS & OSM layers
python scripts/build_res9_pipeline.py --year 2025 --step all

# 2) Overture satellite buildings, cell towers, telecom backbone & enrichment layers
python scripts/build_overture_buildings.py
python scripts/build_towers_turkey.py
python scripts/build_telecom_infra.py
python scripts/download_ookla_panel.py && python scripts/build_checkpoint_a_features.py
python scripts/download_wealth_ghsl.py && python scripts/build_wealth_ghsl.py
python scripts/download_satclip.py && python scripts/build_satclip_embeddings.py

# 3) Train the hybrid spatial ensemble & isolated simulator placement advisor
python scripts/train_model.py
python scripts/train_placement_model.py
```

### 4. Run the Web Application

```bash
uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser (interactive OpenAPI docs available at `/docs`).

### 5. Run Tests & Linter

```bash
ruff check src scripts app tests
pytest -q
```

---

## Data Sources, Attribution & License Obligations

### Repository Code License
The **GapMap Türkiye source code** in this repository is licensed under the **[MIT License](LICENSE)**.  
No raw or derived third-party datasets are distributed inside this Git repository.

### Third-Party Data & Map Tile Obligations
If you download, process, display, or redistribute datasets or map outputs using this project, you **must comply** with the licenses of the underlying data providers below — most notably **non-commercial restrictions** on Ookla & Meta RWI and **attribution / share-alike obligations** on OpenStreetMap, OpenCelliD, and Copernicus DEM:

| Source | Usage in GapMap | License | Key Obligations |
|---|---|---|---|
| **[Speedtest® by Ookla® Open Data](https://github.com/teamookla/ookla-open-data)** | Quarterly fixed & mobile broadband performance tiles | **CC BY-NC-SA 4.0** | **Non-commercial only**, Share-Alike on derived data, mandatory attribution & trademark notice. |
| **[OpenCelliD](https://opencellid.org)** | Cellular tower locations (MCC 286) | **CC BY-SA 4.0** | Attribution required; redistributed derived tower datasets must stay CC BY-SA 4.0. |
| **[Mozilla Location Service (MLS)](https://location.services.mozilla.com/)** | Historical cellular tower export | **CC0 1.0 (Public Domain)** | No legal restrictions; attribution appreciated. |
| **[OpenStreetMap](https://www.openstreetmap.org)** *(via [Geofabrik](https://download.geofabrik.de/europe/turkey.html))* | Roads, settlements, schools, hospitals, civic sites, telecom infra | **ODbL 1.0** | Must credit `© OpenStreetMap contributors`; publicly shared derived databases require ODbL. |
| **[Overture Maps Foundation](https://overturemaps.org/)** | 20.6M satellite building footprints | **CDLA-Permissive-2.0** *(OSM parts: ODbL 1.0)* | Attribution to Overture Maps Foundation & OSM contributors. |
| **[Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/)** | 30 m elevation, slope, roughness & Fresnel LoS profiles | **Copernicus DEM License** | Free worldwide; mandatory DLR / Airbus / EU / ESA copyright credit. |
| **[WorldPop](https://www.worldpop.org)** | 100 m constrained population counts (2025) | **CC BY 4.0** | Attribution to WorldPop (University of Southampton). |
| **[EU JRC GHSL](https://human-settlement.emergency.copernicus.eu/)** | 3D built-up height & volume metrics | **CC BY 4.0** | Attribution to European Commission, Joint Research Centre (JRC). |
| **[Meta Data for Good — RWI](https://dataforgood.facebook.com/)** | Relative Wealth Index | **CC BY-NC 4.0** | **Non-commercial only**; attribution to Meta Data for Good / Chi et al. |
| **[Microsoft SatCLIP](https://github.com/microsoft/satclip)** | Offline pretrained geospatial location embeddings (`ViT16-L40`) | **MIT License** | Preserve MIT copyright notice (Klemmer et al., Microsoft Research). |
| **[NASA / NOAA VIIRS](https://eogdata.mines.edu/products/vnl/)** | Nighttime lights radiance & Nightlights tile overlay | **Public Domain** | Credit NASA / NOAA Earth Observation Group / WorldPop. |
| **[geoBoundaries](https://www.geoboundaries.org)** | Türkiye ADM0 / ADM1 administrative polygons | **CC BY 4.0** | Attribution to geoBoundaries (Runfola et al.). |
| **[OpenFreeMap](https://openfreemap.org/) / [Esri World Imagery](https://www.arcgis.com/) / [AWS Elevation](https://registry.opendata.aws/terrain-tiles/)** | Runtime web basemaps, satellite imagery & terrain hillshade tiles | **ODbL / Esri MLA / Mixed Open** | Keep on-map attributions intact; Esri World Imagery is free for academic/non-commercial display (commercial production requires an ArcGIS subscription). |
| **[BTK](https://www.btk.gov.tr) & [TÜİK](https://data.tuik.gov.tr)** | Macro demographic & broadband validation benchmarks | **Public Statistics** | Cite BTK / TÜİK when referencing official national benchmarks. |

### Required Attribution Notice
> Speedtest® by Ookla® Global Fixed and Mobile Network Performance Maps. Ookla trademarks used under license and reprinted with permission. Map data © OpenStreetMap contributors. Building footprints © Overture Maps Foundation. Cell tower data © OpenCelliD. Elevation data © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Population data © WorldPop. Built-up height data © European Commission, JRC (GHSL). Relative Wealth Index © Meta Data for Good. Satellite imagery © Esri, Maxar, Earthstar Geographics. Because Ookla Open Data (`CC BY-NC-SA 4.0`) and Meta RWI (`CC BY-NC 4.0`) restrict commercial use, **this project and its outputs are strictly for academic and non-commercial use.**
