/* GapMap Türkiye — Pure H3 Res-9 Broadband Planner (Turkey-Only 2D Terrain Relief, USD Economics & Multi-Simulation) */
(() => {
  const API = location.origin.startsWith("http") ? location.origin : "http://127.0.0.1:8000";
  const BUDGET_TIERS = [100, 250, 500, 1000];
  // Pure Res-9 everywhere: rasterized Res-9 PNG tiles at national zoom (< 9.0), interactive vector Res-9 polygons >= 9.0
  const VECTOR_ZOOM_THRESHOLD = 9.0;
  const SAT_VECTOR_ZOOM_THRESHOLD = 11.2; // Crisp terrain-draped transparent Res-9 polygons when zoomed in on Earth view
  const TURKEY_BOUNDS = [25.6, 35.8, 44.9, 42.2]; // Strict static Turkey bbox (shared by Terrain, Earth & Nightlights)
  const BASEMAPS = {
    light: "https://tiles.openfreemap.org/styles/positron",
    dark: "https://tiles.openfreemap.org/styles/dark",
  };
  // Turkey-only elevation DEM for fast native 2D GPU hillshade (transparent flats, zero white-wash, zero 3D mesh lag)
  const AWS_TERRARIUM_DEM =
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
  const ESRI_SAT_TILES =
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
  const ESRI_LABELS_TILES =
    "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}";

  // Static SVG icons for on-demand public institution logo markers & terrain toggle
  const CATEGORY_SVG = {
    school:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M22 10L12 5 2 10l10 5 10-5z"/><path d="M6 12v5c0 1.7 2.7 3 6 3s6-1.3 6-3v-5"/>' +
      "</svg>",
    university:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M22 9L12 4 2 9l10 5 10-5z"/><path d="M6 11.5v5.5c0 1.5 2.7 3 6 3s6-1.5 6-3v-5.5"/><path d="M22 9v6"/>' +
      "</svg>",
    library:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M2 5h6a4 4 0 0 1 4 4v11a3 3 0 0 0-3-3H2z"/><path d="M22 5h-6a4 4 0 0 0-4 4v11a3 3 0 0 1 3-3h7z"/>' +
      "</svg>",
    health:
      '<svg viewBox="0 0 24 24" fill="currentColor">' +
      '<path d="M9 3h6v6h6v6h-6v6H9v-6H3V9h6V3z"/>' +
      "</svg>",
    civic:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M3 10h18L12 4 3 10z"/><path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8M3 18h18"/>' +
      "</svg>",
    bank:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<rect x="3" y="6" width="18" height="12" rx="2"/><circle cx="12" cy="12" r="2.8"/><path d="M7 9.5v5M17 9.5v5"/>' +
      "</svg>",
    commercial:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M6 8h12l1 12H5L6 8z"/><path d="M9 8V6a3 3 0 0 1 6 0v2"/>' +
      "</svg>",
  };

  function getPoiVisualKey(poi) {
    const am = String((poi && poi.amenity) || "").toLowerCase();
    if (am === "university" || am === "college" || am === "research_institute") return "university";
    if (am === "library") return "library";
    if (am === "bank") return "bank";
    if (am === "mall" || am === "marketplace" || am === "department_store" || (poi && poi.category === "commercial")) {
      return "commercial";
    }
    if (poi && poi.category === "health") return "health";
    if (poi && poi.category === "school") return "school";
    return "civic";
  }

  const TERRAIN_ICON_SVG =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M3 18l5.8-11 4.2 7.2 2.8-4.4L21 18H3z"/><path d="M8.8 7l2.1 2.4 1.9-1.4"/>' +
    "</svg>";

  const SATELLITE_ICON_SVG =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    '<circle cx="12" cy="12" r="9"/><path d="M3.6 9h16.8M3.6 15h16.8"/><path d="M12 3a13.5 13.5 0 0 1 0 18M12 3a13.5 13.5 0 0 0 0 18"/>' +
    "</svg>";

  function makeInfraIconUrl(fillHex, glyphSvg) {
    const svg =
      `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">` +
      `<rect x="3" y="3" width="26" height="26" rx="7" fill="${fillHex}" stroke="#FFFFFF" stroke-width="2.2"/>` +
      glyphSvg +
      `</svg>`;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  }

  const INFRA_STYLE = {
    ixp: {
      label: "Internet Exchange (IXP)",
      rgb: [124, 58, 237, 245],
      iconUrl: makeInfraIconUrl(
        "#7C3AED",
        '<path d="M10 12h12M10 20h12M13 9l-3 3 3 3M19 17l3 3-3 3" stroke="#FFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
      ),
    },
    submarine: {
      label: "Submarine Cable Landing",
      rgb: [2, 132, 199, 245],
      iconUrl: makeInfraIconUrl(
        "#0284C7",
        '<path d="M8 18c2-2 4 2 6 0s4 2 6 0s2 1 4 0M16 9v7M12 13h8" stroke="#FFF" stroke-width="2" stroke-linecap="round" fill="none"/>'
      ),
    },
    data_center: {
      label: "Data Center / Carrier Hub",
      rgb: [8, 145, 178, 245],
      iconUrl: makeInfraIconUrl(
        "#0891B2",
        '<rect x="9" y="9" width="14" height="5" rx="1.2" stroke="#FFF" stroke-width="1.8" fill="none"/><rect x="9" y="17" width="14" height="5" rx="1.2" stroke="#FFF" stroke-width="1.8" fill="none"/><circle cx="12" cy="11.5" r="1" fill="#FFF"/><circle cx="12" cy="19.5" r="1" fill="#FFF"/>'
      ),
    },
    exchange: {
      label: "Telecom Exchange (Santral)",
      rgb: [5, 150, 105, 245],
      iconUrl: makeInfraIconUrl(
        "#059669",
        '<path d="M10 22V12l6-3 6 3v10M13 22v-5h6v5M13 13h6" stroke="#FFF" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
      ),
    },
    fiber_node: {
      label: "Fiber Cabinet / Node",
      rgb: [217, 119, 6, 240],
      iconUrl: makeInfraIconUrl(
        "#D97706",
        '<circle cx="16" cy="16" r="3" fill="#FFF"/><path d="M16 8v5M16 19v5M8 16h5M19 16h5" stroke="#FFF" stroke-width="2" stroke-linecap="round"/>'
      ),
    },
    relay_tower: {
      label: "Backbone Relay Tower",
      rgb: [67, 56, 202, 240],
      iconUrl: makeInfraIconUrl(
        "#4338CA",
        '<path d="M16 9v14M12 23h8M13.5 18l2.5-9 2.5 9" stroke="#FFF" stroke-width="1.9" stroke-linecap="round" fill="none"/>'
      ),
    },
  };

  const RF_WAVE_STYLE = {
    weak: { fill: [249, 115, 22, 16], line: [234, 88, 12, 135] },
    moderate: { fill: [245, 158, 11, 22], line: [217, 119, 6, 160] },
    good: { fill: [20, 184, 166, 28], line: [13, 148, 136, 180] },
    strong: { fill: [16, 185, 129, 36], line: [5, 150, 105, 205] },
  };

  function makeTowerIconUrl(fillHex, strokeHex) {
    const svg =
      `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">` +
      `<circle cx="16" cy="16" r="14" fill="${fillHex}" stroke="${strokeHex}" stroke-width="2.4"/>` +
      `<path d="M16 11v12M12.5 23h7M14 19l2-8 2 8" stroke="${strokeHex}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/>` +
      `<path d="M11 11.5a7 7 0 0 1 10 0M13 13.8a4.2 4.2 0 0 1 6 0" stroke="${strokeHex}" stroke-width="1.8" stroke-linecap="round" fill="none"/>` +
      `</svg>`;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  }

  const OPERATOR_STYLE = {
    Turkcell: {
      rgb: [234, 179, 8, 240],
      lineRgb: [15, 23, 42, 230],
      badgeCls: "op-turkcell",
      dotCls: "op-tc",
      iconUrl: makeTowerIconUrl("#EAB308", "#0F172A"),
    },
    Vodafone: {
      rgb: [225, 29, 72, 240],
      lineRgb: [255, 255, 255, 245],
      badgeCls: "op-vodafone",
      dotCls: "op-vf",
      iconUrl: makeTowerIconUrl("#E11D48", "#FFFFFF"),
    },
    "Türk Telekom": {
      rgb: [6, 182, 212, 240],
      lineRgb: [15, 23, 42, 230],
      badgeCls: "op-turk_telekom",
      dotCls: "op-tt",
      iconUrl: makeTowerIconUrl("#06B6D4", "#0F172A"),
    },
    "Shared / ULAK": {
      rgb: [99, 102, 241, 235],
      lineRgb: [255, 255, 255, 245],
      badgeCls: "op-ulak",
      dotCls: "op-ulak",
      iconUrl: makeTowerIconUrl("#6366F1", "#FFFFFF"),
    },
  };

  const BASE_COVERAGE_LAYERS = ["underserved", "improvement", "served"];
  const WORKSPACE_STORAGE_KEY = "gapmap_workspace_v1";

  function readLocalWorkspace() {
    try {
      const raw = localStorage.getItem(WORKSPACE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch {
      return null;
    }
  }

  function validMapView(mv) {
    if (!mv || typeof mv !== "object") return null;
    const lng = Number(mv.lng);
    const lat = Number(mv.lat);
    const zoom = Number(mv.zoom);
    if (!Number.isFinite(lng) || !Number.isFinite(lat) || !Number.isFinite(zoom)) return null;
    if (lng < 20 || lng > 50 || lat < 32 || lat > 46 || zoom < 4 || zoom > 18.5) return null;
    return { lng, lat, zoom };
  }

  const _bootLocalWs = readLocalWorkspace();
  const _bootSettings = (_bootLocalWs && _bootLocalWs.settings && typeof _bootLocalWs.settings === "object")
    ? _bootLocalWs.settings
    : {};
  const _bootTheme =
    _bootSettings.theme === "dark" || _bootSettings.theme === "light"
      ? _bootSettings.theme
      : localStorage.getItem("gapmap_theme") === "dark"
      ? "dark"
      : "light";
  const _bootView = validMapView(_bootSettings.mapView);

  const state = {
    theme: _bootTheme,
    isRestoringWorkspace: true,
    workspaceSaveTimer: null,
    controlsCollapsed: false,
    allLayersActive: true, // When true, ONLY "All" is active and every layer is shown
    activeLayers: new Set(), // Active subset of {"underserved", "improvement", "served", "simulated"} when allLayersActive=false
    sitingTier: "underserved", // underserved | improvement
    province: "",
    showSites: true,
    showTowers: false,
    includeLegacyTowers: false,
    operatorFilter: "all", // all | Turkcell | Vodafone | Türk Telekom | Shared / ULAK
    towerData: [],
    towersLoaded: false,
    towersLoadedLegacy: false,
    nearestTowers: [],
    activeTowerPopup: null,
    showTelecomInfra: false,
    infraFilter: "all",
    infraData: [],
    infraLoaded: false,
    activeInfraPopup: null,
    budget: 100,
    useCost: false,
    sitingK: 0,
    simRadiusK: 10,
    googleMapsEmbedKey: "",
    terrainMode: false,
    satelliteMode: false,
    nightlightsMode: false,
    satShowHexes: true,
    siteSearch: "",
    searchMarker: null,
    searchSnapLine: null,
    addressTimer: null,
    addressAbort: null,
    vectorMode: false,
    tileLayerUrl: "",
    lastDeckClickTs: 0,
    nationalCounts: { underserved: 0, improvement: 0, served: 0, total: 0 },
    detailHexes: [],
    filteredHexes: [],
    filterVersion: 0,
    satGeoVersion: -1,
    siteData: [],
    selectedH3: null,
    selectedKind: null, // "zone" | "site"
    detailAbort: null,
    moveTimer: null,
    facilityMarkers: [],
    facilitiesLoadedFor: null,
    activeFacilityPopup: null,
    svMiniMap: null,
    svMarker: null,
    terrainBtn: null,
    satelliteBtn: null,
    activeSimulations: [],
    mergedSimHexById: {},
    mergedSimHexList: [],
    simVersion: 0,
    simModal: {
      open: false,
      editingSimId: null,
      mode: "new_site",
      stationProfile: null,
      targetH3: null,
      targetKind: "zone",
      viewMode: "after",
      basemap: "2d", // "2d" | "terrain" | "earth"
      showWaves: true,
      showNearbyLos: true,
      previewTowerIdx: null,
      data: null,
      aiRec: null,
      aiAbort: null,
      selectedH3: null,
      stationLat: null,
      stationLon: null,
      operator: null,
      abort: null,
      map: null,
      overlay: null,
      stationMarker: null,
      towerMarkers: [],
      aiMarkers: [],
      hasFitBounds: false,
    },
  };

  const mapContainer = document.getElementById("map");
  const map = new maplibregl.Map({
    container: "map",
    style: BASEMAPS[state.theme],
    center: _bootView ? [_bootView.lng, _bootView.lat] : [35.2, 39.0],
    zoom: _bootView ? _bootView.zoom : 5.3,
    maxPitch: 65,
    dragRotate: false, // Unified right-click-drag handler below works identically over deck.gl hexes & basemap
    attributionControl: false,
    fadeDuration: 150,
  });

  // Expose map handle for clean diagnostics / accessibility
  window.__gapmap = map;

  // Independent WebGL overlay keeps deck.gl hex layers smooth across basemap & terrain switches
  const overlay = new deck.MapboxOverlay({ interleaved: false, layers: [] });
  map.addControl(overlay);

  // Bottom-Right Stack (MapLibre prepends bottom-right controls, so last added appears on top):
  // Top-to-bottom visual order: (+ / - / Compass) -> (Terrain Toggle) -> Attribution
  map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");

  class TerrainToggleControl {
    onAdd() {
      const container = document.createElement("div");
      container.className = "maplibregl-ctrl maplibregl-ctrl-group map-tools-group";

      const terrainBtn = document.createElement("button");
      terrainBtn.type = "button";
      terrainBtn.id = "terrainToggleBtn";
      terrainBtn.className = "map-tool-btn";
      terrainBtn.title = "Toggle Topographic Terrain & Shaded Relief";
      terrainBtn.setAttribute("aria-label", "Toggle Terrain View");
      terrainBtn.setAttribute("aria-pressed", "false");
      terrainBtn.innerHTML = TERRAIN_ICON_SVG;
      terrainBtn.addEventListener("click", () => toggleTerrainMode());

      const satBtn = document.createElement("button");
      satBtn.type = "button";
      satBtn.id = "satelliteToggleBtn";
      satBtn.className = "map-tool-btn";
      satBtn.title = "Toggle Satellite Earth View & Nightlights Mode";
      satBtn.setAttribute("aria-label", "Toggle Satellite Earth View");
      satBtn.setAttribute("aria-pressed", "false");
      satBtn.innerHTML = SATELLITE_ICON_SVG;
      satBtn.addEventListener("click", () => toggleSatelliteMode());

      container.appendChild(terrainBtn);
      container.appendChild(satBtn);
      state.terrainBtn = terrainBtn;
      state.satelliteBtn = satBtn;
      return container;
    }

    onRemove() {
      state.terrainBtn = null;
      state.satelliteBtn = null;
    }
  }

  map.addControl(new TerrainToggleControl(), "bottom-right");
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");

  // ---------- Unified Right-Click + Drag Left/Right Map Rotation (Works Over Hexagons & Basemap!) ----------

  const rotDrag = { active: false, startX: 0, startY: 0, startBearing: 0, startPitch: 0 };

  mapContainer.addEventListener("contextmenu", (e) => {
    e.preventDefault();
  });

  mapContainer.addEventListener(
    "mousedown",
    (e) => {
      if (e.button !== 2) return;
      e.preventDefault();
      rotDrag.active = true;
      rotDrag.startX = e.clientX;
      rotDrag.startY = e.clientY;
      rotDrag.startBearing = map.getBearing();
      rotDrag.startPitch = map.getPitch();
      mapContainer.classList.add("is-rotating");
    },
    true
  );

  window.addEventListener("mousemove", (e) => {
    if (!rotDrag.active) return;
    const dx = e.clientX - rotDrag.startX;
    const dy = e.clientY - rotDrag.startY;
    const nextBearing = rotDrag.startBearing + dx * 0.45;
    const nextPitch = Math.max(0, Math.min(60, rotDrag.startPitch - dy * 0.25));
    map.jumpTo({ bearing: nextBearing, pitch: nextPitch });
  });

  window.addEventListener("mouseup", (e) => {
    if (!rotDrag.active) return;
    if (e.button === 2 || e.buttons === 0) {
      rotDrag.active = false;
      mapContainer.classList.remove("is-rotating");
    }
  });

  // Ensure smooth re-clip & canvas resize when moving browser between 1080p and 1440p monitors
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      map.resize();
      if (state.svMiniMap) state.svMiniMap.resize();
      if (state.simModal.map) state.simModal.map.resize();
    }, 80);
  });

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  // ---------- Fast 60fps Turkey-Only 2D GPU Hillshade Terrain Mode (Zero White-Wash) ----------

  function findFirstSymbolLayerId() {
    const style = map.getStyle();
    if (!style || !Array.isArray(style.layers)) return undefined;
    const sym = style.layers.find((l) => l.type === "symbol");
    return sym ? sym.id : undefined;
  }

  function syncTerrainLayers() {
    const style = map.getStyle();
    if (!style || !Array.isArray(style.layers)) {
      if (state.terrainMode) map.once("styledata", () => syncTerrainLayers());
      return;
    }

    const demSrcId = "gapmap-dem-src";
    const hillLayerId = "gapmap-hillshade-layer";

    // Unconditionally remove BOTH layer and DEM source on toggle-off (never gate behind isStyleLoaded(),
    // which stays false while AWS Terrarium tiles are streaming/pending and previously left terrain stuck ON!)
    if (!state.terrainMode) {
      if (map.getLayer(hillLayerId)) map.removeLayer(hillLayerId);
      if (map.getSource(demSrcId)) map.removeSource(demSrcId);
      map.triggerRepaint();
      return;
    }

    const beforeId = findFirstSymbolLayerId();

    // Global 2D native GPU hillshade (maxzoom: 10 overzooms smoothly with zero 3D mesh lag):
    // flat plains stay transparent, only mountain slopes shade while keeping crisp vector roads/labels.
    if (!map.getSource(demSrcId)) {
      map.addSource(demSrcId, {
        type: "raster-dem",
        tiles: [AWS_TERRARIUM_DEM],
        encoding: "terrarium",
        tileSize: 256,
        minzoom: 3,
        maxzoom: 10,
        attribution: "Terrain © AWS Elevation",
      });
    }
    if (map.getLayer(hillLayerId)) map.removeLayer(hillLayerId);
    map.addLayer(
      {
        id: hillLayerId,
        type: "hillshade",
        source: demSrcId,
        paint:
          state.theme === "dark"
            ? {
                "hillshade-exaggeration": 0.65,
                "hillshade-shadow-color": "#020617",
                "hillshade-highlight-color": "rgba(96, 165, 250, 0.26)",
                "hillshade-accent-color": "#1e3a8a",
                "hillshade-illumination-direction": 315,
              }
            : {
                "hillshade-exaggeration": 0.68,
                "hillshade-shadow-color": "#334155",
                "hillshade-highlight-color": "rgba(255, 255, 255, 0.28)",
                "hillshade-accent-color": "#475569",
                "hillshade-illumination-direction": 315,
              },
      },
      beforeId
    );
    map.triggerRepaint();
  }

  function isLayerVisible(layerName) {
    if (state.allLayersActive) return true;
    return state.activeLayers.has(layerName);
  }

  function activeBaseLayers() {
    if (state.allLayersActive) return BASE_COVERAGE_LAYERS;
    return BASE_COVERAGE_LAYERS.filter((l) => state.activeLayers.has(l));
  }

  function tileStatusFilterParam() {
    if (state.allLayersActive) return "all";
    const base = activeBaseLayers();
    if (base.length === 0) return "simulated";
    if (base.length === BASE_COVERAGE_LAYERS.length) return "all";
    return base.join(",");
  }

  function syncCoverageFilterButtons() {
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const f = btn.dataset.filter;
      const on = f === "all" ? state.allLayersActive : !state.allLayersActive && state.activeLayers.has(f);
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-pressed", String(on));
    });
  }

  function buildRes9TileUrl() {
    const p = new URLSearchParams({
      status: tileStatusFilterParam(),
      theme: state.theme || "dark",
      terrain: state.terrainMode ? "1" : "0",
    });
    if (state.province) p.set("province", state.province);
    return `${API}/api/tiles/{z}/{x}/{y}.png?${p.toString()}`;
  }

  function syncRes9TileLayer() {
    const style = map && map.getStyle();
    if (!style || !Array.isArray(style.layers)) return;
    const srcId = "gapmap-res9-tiles";
    const layerId = "gapmap-res9-tiles-layer";
    const hideForSat = state.satelliteMode && !state.satShowHexes;
    const needTiles =
      !hideForSat &&
      !state.vectorMode &&
      activeBaseLayers().length > 0;

    if (!needTiles) {
      if (map.getLayer(layerId)) map.setLayoutProperty(layerId, "visibility", "none");
      return;
    }

    const desiredUrl = buildRes9TileUrl();
    const desiredMaxZoom = 10;
    const desiredKey = `${desiredUrl}|s${state.satelliteMode ? 1 : 0}`;
    const existingSrc = map.getSource(srcId);
    if (existingSrc && state.tileLayerUrl === desiredKey && map.getLayer(layerId)) {
      map.setLayoutProperty(layerId, "visibility", "visible");
      map.setPaintProperty(
        layerId,
        "raster-opacity",
        state.satelliteMode ? (state.nightlightsMode ? 0.56 : 0.78) : 1.0
      );
      return;
    }

    if (map.getLayer(layerId)) map.removeLayer(layerId);
    if (map.getSource(srcId)) map.removeSource(srcId);
    state.tileLayerUrl = desiredKey;

    map.addSource(srcId, {
      type: "raster",
      tiles: [desiredUrl],
      tileSize: 256,
      bounds: TURKEY_BOUNDS,
      minzoom: 4,
      maxzoom: desiredMaxZoom,
    });
    const beforeId = state.satelliteMode
      ? map.getLayer("sat-3d-labels")
        ? "sat-3d-labels"
        : undefined
      : findFirstSymbolLayerId();
    map.addLayer(
      {
        id: layerId,
        type: "raster",
        source: srcId,
        paint: {
          "raster-opacity": state.satelliteMode ? (state.nightlightsMode ? 0.56 : 0.78) : 1.0,
          "raster-resampling": "nearest",
          "raster-fade-duration": 80,
        },
      },
      beforeId
    );
  }

  function removeSatelliteLayers() {
    const layerIds = [
      "gapmap-sat3d-hexes-line",
      "gapmap-sat3d-hexes-fill",
      "sat-3d-labels",
      "gapmap-nightlights-layer",
      "sat-3d-hillshade",
      "sat-3d-base",
    ];
    layerIds.forEach((id) => {
      if (map.getLayer(id)) map.removeLayer(id);
    });
    const srcIds = [
      "gapmap-sat3d-hexes",
      "esri-lbl-3d",
      "gapmap-viirs-nl",
      "gapmap-3d-dem",
      "esri-sat-3d",
    ];
    srcIds.forEach((id) => {
      if (map.getSource(id)) map.removeSource(id);
    });
    state.satGeoVersion = -1;
  }

  function syncSatelliteLayers() {
    const style = map && map.getStyle();
    if (!style || !Array.isArray(style.layers)) {
      if (state.satelliteMode) map.once("styledata", () => syncSatelliteLayers());
      return;
    }

    if (!state.satelliteMode) {
      removeSatelliteLayers();
      state.tileLayerUrl = "";
      syncRes9TileLayer();
      map.triggerRepaint();
      return;
    }

    const night = state.nightlightsMode;
    // Seamless 2D Google-Earth-style Esri satellite base (no rectangular cutoff, no heavy 3D terrain mesh lag);
    // Hillshade DEM & NASA VIIRS Nightlights remain strictly scoped to TURKEY_BOUNDS for fast 60 FPS performance.
    if (!map.getSource("esri-sat-3d")) {
      map.addSource("esri-sat-3d", {
        type: "raster",
        tiles: [ESRI_SAT_TILES],
        tileSize: 256,
        maxzoom: 16,
        attribution: "Imagery © Esri",
      });
    }
    if (!map.getSource("esri-lbl-3d")) {
      map.addSource("esri-lbl-3d", {
        type: "raster",
        tiles: [ESRI_LABELS_TILES],
        tileSize: 256,
        maxzoom: 16,
      });
    }
    if (!map.getSource("gapmap-3d-dem")) {
      map.addSource("gapmap-3d-dem", {
        type: "raster-dem",
        tiles: [AWS_TERRARIUM_DEM],
        encoding: "terrarium",
        tileSize: 256,
        minzoom: 3,
        maxzoom: 10,
        attribution: "Relief © AWS Elevation",
      });
    }
    if (!map.getSource("gapmap-viirs-nl")) {
      map.addSource("gapmap-viirs-nl", {
        type: "raster",
        tiles: [`${API}/api/tiles/nightlights/{z}/{x}/{y}.png`],
        tileSize: 256,
        bounds: TURKEY_BOUNDS,
        minzoom: 4,
        maxzoom: 11,
        attribution: "Nightlights © NASA VIIRS / WorldPop",
      });
    }

    if (!map.getLayer("sat-3d-base")) {
      map.addLayer({
        id: "sat-3d-base",
        type: "raster",
        source: "esri-sat-3d",
        paint: {
          "raster-brightness-max": night
            ? ["interpolate", ["linear"], ["zoom"], 5, 0.24, 10, 0.38, 13, 0.62]
            : 1.0,
          "raster-saturation": night ? -0.78 : 0.05,
          "raster-contrast": night ? 0.24 : 0.04,
          "raster-fade-duration": 140,
        },
      });
    }
    if (!map.getLayer("sat-3d-hillshade")) {
      map.addLayer({
        id: "sat-3d-hillshade",
        type: "hillshade",
        source: "gapmap-3d-dem",
        paint: {
          "hillshade-exaggeration": night ? 0.28 : 0.42,
          "hillshade-shadow-color": "#020617",
          "hillshade-highlight-color": night ? "rgba(56,189,248,0.10)" : "rgba(255,255,255,0.16)",
        },
      });
    }
    if (!map.getLayer("gapmap-nightlights-layer")) {
      map.addLayer({
        id: "gapmap-nightlights-layer",
        type: "raster",
        source: "gapmap-viirs-nl",
        layout: { visibility: night ? "visible" : "none" },
        paint: {
          // Smoothly fade coarse 100 m VIIRS glow as you zoom into streets (Google Earth Night look)
          "raster-opacity": ["interpolate", ["linear"], ["zoom"], 5, 0.90, 8.5, 0.70, 10.5, 0.30, 12.5, 0.08],
          "raster-fade-duration": 120,
        },
      });
    }
    if (!map.getLayer("sat-3d-labels")) {
      map.addLayer({
        id: "sat-3d-labels",
        type: "raster",
        source: "esri-lbl-3d",
        paint: {
          "raster-opacity": night ? 0.76 : 0.86,
          "raster-fade-duration": 120,
        },
      });
    }

    // Re-stack Res-9 coverage tiles right underneath sat-3d-labels so they sit cleanly over Earth imagery
    state.tileLayerUrl = "";
    syncRes9TileLayer();
    syncSatelliteNightlightsPaint();
    map.triggerRepaint();
  }

  function syncSatelliteTopControls() {
    const bar = document.getElementById("satelliteTopControls");
    const nlBtn = document.getElementById("nightlightsToggleBtn");
    const hexBtn = document.getElementById("satHexToggleBtn");
    if (bar) bar.classList.toggle("hidden", !state.satelliteMode);
    if (nlBtn) {
      nlBtn.classList.toggle("night-active", state.nightlightsMode);
      nlBtn.setAttribute("aria-pressed", String(state.nightlightsMode));
      nlBtn.textContent = state.nightlightsMode ? "🌙 Nightlights: ON" : "🌙 Nightlights Mode";
    }
    if (hexBtn) {
      hexBtn.classList.toggle("active", state.satShowHexes);
      hexBtn.setAttribute("aria-pressed", String(state.satShowHexes));
      hexBtn.textContent = state.satShowHexes ? "Hexes: ON" : "Hexes: OFF";
    }
    if (state.satelliteBtn) {
      state.satelliteBtn.classList.toggle("active", state.satelliteMode);
      state.satelliteBtn.setAttribute("aria-pressed", String(state.satelliteMode));
    }
  }

  function syncSatelliteNightlightsPaint() {
    if (!state.satelliteMode || !map) return;
    const night = state.nightlightsMode;
    const selH3 = state.selectedH3 || "";
    try {
      if (map.getLayer("sat-3d-base")) {
        map.setPaintProperty(
          "sat-3d-base",
          "raster-brightness-max",
          night ? ["interpolate", ["linear"], ["zoom"], 5, 0.24, 10, 0.38, 13, 0.62] : 1.0
        );
        map.setPaintProperty("sat-3d-base", "raster-saturation", night ? -0.78 : 0.05);
        map.setPaintProperty("sat-3d-base", "raster-contrast", night ? 0.24 : 0.04);
      }
      if (map.getLayer("gapmap-nightlights-layer")) {
        map.setLayoutProperty("gapmap-nightlights-layer", "visibility", night ? "visible" : "none");
      }
      if (map.getLayer("sat-3d-labels")) {
        map.setPaintProperty("sat-3d-labels", "raster-opacity", night ? 0.76 : 0.86);
      }
      if (map.getLayer("gapmap-res9-tiles-layer")) {
        map.setPaintProperty("gapmap-res9-tiles-layer", "raster-opacity", night ? 0.56 : 0.78);
      }
      if (map.getLayer("gapmap-sat3d-hexes-fill")) {
        map.setPaintProperty("gapmap-sat3d-hexes-fill", "fill-opacity", [
          "case",
          ["==", ["get", "h3"], selH3],
          0.0,
          night ? 0.24 : 0.34,
        ]);
      }
    } catch {
      // ignore during transitions
    }
  }

  // Terrain-draped full-size semi-transparent Res-9 polygons in zoomed-in Earth/Satellite mode.
  // Caches GeoJSON by `filterVersion` and uses O(1) GPU paint expressions for instant 0.2ms click transparency!
  function syncSatellite3dHexLayer() {
    const style = map && map.getStyle();
    if (!style || !Array.isArray(style.layers)) return;
    const srcId = "gapmap-sat3d-hexes";
    const fillId = "gapmap-sat3d-hexes-fill";
    const lineId = "gapmap-sat3d-hexes-line";
    const want =
      state.satelliteMode &&
      state.satShowHexes &&
      state.vectorMode &&
      state.filteredHexes.length > 0;
    if (!want) {
      if (map.getLayer(fillId)) map.setLayoutProperty(fillId, "visibility", "none");
      if (map.getLayer(lineId)) map.setLayoutProperty(lineId, "visibility", "none");
      return;
    }

    const baseOpacity = state.nightlightsMode ? 0.24 : 0.34;
    const selH3 = state.selectedH3 || "";
    const existing = map.getSource(srcId);

    // O(1) fast path: if viewport hexes did NOT change (e.g. clicking a hex), update ONLY GPU paint properties!
    if (existing && state.satGeoVersion === state.filterVersion && map.getLayer(fillId)) {
      map.setLayoutProperty(fillId, "visibility", "visible");
      map.setPaintProperty(fillId, "fill-opacity", [
        "case",
        ["==", ["get", "h3"], selH3],
        0.0,
        baseOpacity,
      ]);
      if (map.getLayer(lineId)) {
        map.setLayoutProperty(lineId, "visibility", "visible");
        map.setPaintProperty(lineId, "line-color", [
          "case",
          ["==", ["get", "h3"], selH3],
          "#facc15",
          "rgba(255,255,255,0.44)",
        ]);
        map.setPaintProperty(lineId, "line-width", [
          "case",
          ["==", ["get", "h3"], selH3],
          2.8,
          0.7,
        ]);
      }
      return;
    }

    const cap = Math.min(state.filteredHexes.length, 2500);
    const features = new Array(cap);
    let nFeat = 0;
    for (let i = 0; i < cap; i++) {
      const d = state.filteredHexes[i];
      const bnd = h3.cellToBoundary(d.h3, true); // [lon, lat] GeoJSON order
      if (!bnd || bnd.length < 3) continue;
      bnd.push(bnd[0]);
      features[nFeat++] = {
        type: "Feature",
        properties: { h3: d.h3, status: d.status },
        geometry: { type: "Polygon", coordinates: [bnd] },
      };
    }
    features.length = nFeat;
    const fc = { type: "FeatureCollection", features };
    state.satGeoVersion = state.filterVersion;

    if (existing) {
      existing.setData(fc);
      if (map.getLayer(fillId)) {
        map.setLayoutProperty(fillId, "visibility", "visible");
        map.setPaintProperty(fillId, "fill-opacity", [
          "case",
          ["==", ["get", "h3"], selH3],
          0.0,
          baseOpacity,
        ]);
      }
      if (map.getLayer(lineId)) {
        map.setLayoutProperty(lineId, "visibility", "visible");
        map.setPaintProperty(lineId, "line-color", [
          "case",
          ["==", ["get", "h3"], selH3],
          "#facc15",
          "rgba(255,255,255,0.44)",
        ]);
        map.setPaintProperty(lineId, "line-width", [
          "case",
          ["==", ["get", "h3"], selH3],
          2.8,
          0.7,
        ]);
      }
      return;
    }

    map.addSource(srcId, { type: "geojson", data: fc });
    const beforeId = map.getLayer("sat-3d-labels") ? "sat-3d-labels" : undefined;
    map.addLayer(
      {
        id: fillId,
        type: "fill",
        source: srcId,
        paint: {
          "fill-color": [
            "match",
            ["get", "status"],
            "underserved", "#dc2626",
            "improvement", "#d97706",
            "served", "#16a34a",
            "#94a3b8",
          ],
          "fill-opacity": [
            "case",
            ["==", ["get", "h3"], selH3],
            0.0,
            baseOpacity,
          ],
        },
      },
      beforeId
    );
    map.addLayer(
      {
        id: lineId,
        type: "line",
        source: srcId,
        paint: {
          "line-color": [
            "case",
            ["==", ["get", "h3"], selH3], "#facc15",
            "rgba(255,255,255,0.44)",
          ],
          "line-width": ["case", ["==", ["get", "h3"], selH3], 2.8, 0.7],
        },
      },
      beforeId
    );
  }

  function toggleSatelliteMode() {
    state.satelliteMode = !state.satelliteMode;
    if (state.satelliteMode) {
      state.terrainMode = false;
      if (state.terrainBtn) {
        state.terrainBtn.classList.remove("active");
        state.terrainBtn.setAttribute("aria-pressed", "false");
      }
      syncTerrainLayers();
      syncSatelliteLayers();
      refreshViewportHexes();
    } else {
      state.nightlightsMode = false;
      syncSatelliteLayers();
      refreshViewportHexes();
    }
    syncSatelliteTopControls();
    updateResolutionPill(false);
    renderLayers(true);
    scheduleWorkspaceSave(150);
  }

  function toggleNightlightsMode() {
    if (!state.satelliteMode) return;
    state.nightlightsMode = !state.nightlightsMode;
    syncSatelliteTopControls();
    syncSatelliteNightlightsPaint();
    updateResolutionPill(false);
    map.triggerRepaint();
    scheduleWorkspaceSave(150);
  }

  function toggleSatHexes() {
    if (!state.satelliteMode) return;
    state.satShowHexes = !state.satShowHexes;
    syncSatelliteTopControls();
    syncRes9TileLayer();
    syncSatellite3dHexLayer();
    map.triggerRepaint();
    scheduleWorkspaceSave(150);
  }

  function toggleTerrainMode() {
    if (state.satelliteMode) {
      state.satelliteMode = false;
      state.nightlightsMode = false;
      syncSatelliteTopControls();
      syncSatelliteLayers();
    }
    state.terrainMode = !state.terrainMode;
    if (state.terrainBtn) {
      state.terrainBtn.classList.toggle("active", state.terrainMode);
      state.terrainBtn.setAttribute("aria-pressed", String(state.terrainMode));
    }
    syncTerrainLayers();
    syncRes9TileLayer();
    renderLayers(false);
    scheduleWorkspaceSave(150);
  }

  map.on("style.load", () => {
    state.tileLayerUrl = "";
    if (state.satelliteMode) {
      syncSatelliteLayers();
      syncSatellite3dHexLayer();
    } else {
      if (state.terrainMode) syncTerrainLayers();
      syncRes9TileLayer();
    }
    renderLayers(false);
  });

  // Clicking a zoomed-in Earth-mode hexagon selects it (making its fill 100% transparent) and restores the previous one
  map.on("click", "gapmap-sat3d-hexes-fill", (e) => {
    if (!state.satelliteMode) return;
    const feat = e.features && e.features[0];
    if (feat && feat.properties && feat.properties.h3) {
      state.lastDeckClickTs = Date.now();
      openZonePopup(String(feat.properties.h3));
    }
  });

  // ---------- Dedicated Street View Modal (Triggered from Hexagon / Site Popup) ----------

  function closeStreetViewModal() {
    document.getElementById("streetViewModal").classList.add("hidden");
    const frame = document.getElementById("svEmbedFrame");
    frame.src = "about:blank";
  }

  function openStreetViewAt(lat, lon, label = "") {
    const modal = document.getElementById("streetViewModal");
    modal.classList.remove("hidden");

    const title = label ? `Street View · ${label}` : "Street View Inspector";
    document.getElementById("svTitle").textContent = title;
    document.getElementById("svCoords").textContent = `${lat.toFixed(5)}°N, ${lon.toFixed(5)}°E`;

    const panoUrl = `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${lat.toFixed(6)},${lon.toFixed(6)}`;
    const satUrl = `https://www.google.com/maps/@${lat.toFixed(6)},${lon.toFixed(6)},18z/data=!3m1!1e3`;
    document.getElementById("svGooglePanoLink").href = panoUrl;
    document.getElementById("svGoogleSatLink").href = satUrl;

    const miniEl = document.getElementById("svMiniMap");
    const frame = document.getElementById("svEmbedFrame");

    if (state.googleMapsEmbedKey) {
      miniEl.classList.add("hidden");
      frame.classList.remove("hidden");
      frame.src =
        `https://www.google.com/maps/embed/v1/streetview?key=${encodeURIComponent(state.googleMapsEmbedKey)}` +
        `&location=${lat.toFixed(6)},${lon.toFixed(6)}&heading=0&pitch=0&fov=90`;
      return;
    }

    frame.classList.add("hidden");
    miniEl.classList.remove("hidden");

    if (!state.svMiniMap) {
      state.svMiniMap = new maplibregl.Map({
        container: "svMiniMap",
        style: {
          version: 8,
          sources: {
            "esri-sat": {
              type: "raster",
              tiles: [ESRI_SAT_TILES],
              tileSize: 256,
              maxzoom: 19,
              attribution: "Imagery © Esri",
            },
            "esri-lbl": {
              type: "raster",
              tiles: [ESRI_LABELS_TILES],
              tileSize: 256,
              maxzoom: 19,
            },
          },
          layers: [
            { id: "sat", type: "raster", source: "esri-sat" },
            { id: "lbl", type: "raster", source: "esri-lbl" },
          ],
        },
        center: [lon, lat],
        zoom: 17.2,
        pitch: 30,
      });
      state.svMiniMap.addControl(new maplibregl.NavigationControl(), "bottom-right");
      state.svMarker = new maplibregl.Marker({ color: "#1d4ed8" }).setLngLat([lon, lat]).addTo(state.svMiniMap);
    } else {
      state.svMiniMap.jumpTo({ center: [lon, lat], zoom: 17.2, pitch: 30 });
      if (state.svMarker) state.svMarker.setLngLat([lon, lat]);
    }
    requestAnimationFrame(() => state.svMiniMap && state.svMiniMap.resize());
  }

  // ---------- Theme & Resolution Controls ----------

  function applyTheme(theme, updateMap = true) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("gapmap_theme", theme);
    document.getElementById("themeIcon").textContent = theme === "dark" ? "☀️" : "🌙";
    document.getElementById("themeLabel").textContent = theme === "dark" ? "Light" : "Dark";

    if (updateMap && map) {
      if (!state.satelliteMode) {
        map.setStyle(BASEMAPS[theme], { diff: false });
      }
      requestAnimationFrame(() => renderLayers(false));
      if (state.simModal.map) {
        state.simModal.map.setStyle(BASEMAPS[theme], { diff: false });
        requestAnimationFrame(() => renderSimMapLayers());
      }
    } else {
      renderLayers(false);
    }
    scheduleWorkspaceSave(150);
  }

  applyTheme(state.theme, false);

  function updateResolutionPill(isLoading = false) {
    const pill = document.getElementById("resolutionPill");
    const lbl = document.getElementById("resolutionLabel");
    pill.classList.add("detail-mode");
    if (isLoading) {
      lbl.textContent = "Loading Res-9 Micro-Blocks (~0.11 km²)…";
      return;
    }
    const modeSuffix = state.satelliteMode
      ? state.nightlightsMode
        ? " · Nightlights"
        : " · Satellite Earth"
      : state.terrainMode
      ? " · Terrain"
      : "";
    lbl.textContent = `H3 Res-9 · ~0.11 km² Micro-Blocks${modeSuffix}`;
  }

  // Selected hexagons switch to clean translucent tints (~20-24% alpha) so underlying streets stay visible!
  function hexFillColor(d) {
    const dark = state.theme === "dark";
    const isSel = d.h3 === state.selectedH3;
    const terrainScale = state.terrainMode ? 0.88 : 1.0;

    if (d.status === "underserved") {
      if (isSel) return [220, 38, 38, dark ? 64 : 52];
      const base = dark ? 165 : 150;
      return [197, 48, 48, Math.round(base * terrainScale)];
    }
    if (d.status === "improvement") {
      if (isSel) return [245, 158, 11, dark ? 72 : 58];
      const base = dark ? 172 : 156;
      return [217, 119, 6, Math.round(base * terrainScale)];
    }
    if (d.status === "served") {
      if (isSel) return [22, 163, 74, dark ? 58 : 46];
      const base = dark ? 105 : 92;
      return [21, 128, 61, Math.round(base * terrainScale)];
    }
    return [148, 163, 184, isSel ? 40 : 65];
  }

  function rebuildMergedSimulations() {
    const byId = {};
    for (let i = 0; i < state.activeSimulations.length; i++) {
      const sim = state.activeSimulations[i];
      const hexes = sim.hexes || [];
      for (let j = 0; j < hexes.length; j++) {
        const h = hexes[j];
        const prev = byId[h.h3];
        if (!prev) {
          byId[h.h3] = {
            ...h,
            simId: sim.id,
            sim,
            coveringCount: 1,
          };
        } else {
          const better =
            h.after_mbps > prev.after_mbps ||
            (h.after_mbps === prev.after_mbps && h.dist_km < prev.dist_km);
          const nextCount = prev.coveringCount + 1;
          const anyTarget = Boolean(prev.is_target || h.is_target);
          if (better) {
            byId[h.h3] = {
              ...h,
              is_target: anyTarget,
              simId: sim.id,
              sim,
              coveringCount: nextCount,
            };
          } else {
            prev.is_target = anyTarget;
            prev.coveringCount = nextCount;
          }
        }
      }
    }
    state.mergedSimHexById = byId;
    state.mergedSimHexList = Object.values(byId).filter(
      (h) => h.impact_class !== "unchanged" || h.is_target
    );
    state.simVersion += 1;
  }

  function getVisibleSimulatedHexes() {
    const provLower = state.province.trim().toLowerCase();
    if (!provLower) return state.mergedSimHexList;
    return state.mergedSimHexList.filter(
      (h) => String(h.province || "").toLowerCase() === provLower
    );
  }

  function updateLegendCounts() {
    let under = 0;
    let imp = 0;
    let served = 0;
    if (!state.vectorMode) {
      under = state.nationalCounts.underserved || 0;
      imp = state.nationalCounts.improvement || 0;
      served = state.nationalCounts.served || 0;
    } else {
      const provLower = state.province.trim().toLowerCase();
      const src = state.detailHexes;
      for (let i = 0; i < src.length; i++) {
        const d = src[i];
        if (provLower && String(d.province || "").toLowerCase() !== provLower) continue;
        if (d.status === "underserved") under++;
        else if (d.status === "improvement") imp++;
        else if (d.status === "served") served++;
      }
    }
    document.getElementById("cntUnderserved").textContent = under.toLocaleString();
    document.getElementById("cntImprovement").textContent = imp.toLocaleString();
    document.getElementById("cntServed").textContent = served.toLocaleString();
    document.getElementById("cntSites").textContent = state.siteData.length.toLocaleString();
    document.getElementById("cntSimulated").textContent = getVisibleSimulatedHexes().length.toLocaleString();
  }

  function recomputeFilteredHexes() {
    const provLower = state.province.trim().toLowerCase();
    const baseLayers = activeBaseLayers();
    const showSim = isLayerVisible("simulated");

    if (baseLayers.length === 0) {
      state.filteredHexes = [];
      state.filterVersion += 1;
      const simCount = showSim ? getVisibleSimulatedHexes().length : 0;
      document.getElementById("hexCountBadge").textContent = `${simCount.toLocaleString()} Sim`;
      updateLegendCounts();
      return;
    }

    if (!state.vectorMode) {
      state.filteredHexes = [];
      state.filterVersion += 1;
      let tot = 0;
      if (state.allLayersActive) {
        tot = state.nationalCounts.total || 0;
      } else {
        if (isLayerVisible("underserved")) tot += state.nationalCounts.underserved || 0;
        if (isLayerVisible("improvement")) tot += state.nationalCounts.improvement || 0;
        if (isLayerVisible("served")) tot += state.nationalCounts.served || 0;
      }
      document.getElementById("hexCountBadge").textContent = `${tot.toLocaleString()} Res-9`;
      updateLegendCounts();
      return;
    }

    const src = state.detailHexes;
    const simById = showSim && state.mergedSimHexList.length > 0 ? state.mergedSimHexById : null;
    const out = [];
    for (let i = 0; i < src.length; i++) {
      const d = src[i];
      if (d.status === "uninhabited") continue;
      if (provLower && String(d.province || "").toLowerCase() !== provLower) continue;
      if (!isLayerVisible(d.status)) continue;
      // Avoid muddy double-stacking opacity underneath translucent active simulation hexes
      if (simById && simById[d.h3] && (simById[d.h3].impact_class !== "unchanged" || simById[d.h3].is_target)) {
        continue;
      }
      out.push(d);
    }
    state.filteredHexes = out;
    state.filterVersion += 1;
    document.getElementById("hexCountBadge").textContent = `${out.length.toLocaleString()} Res-9`;
    updateLegendCounts();
  }

  function renderLayers(refilter = true) {
    if (!overlay) return;
    if (refilter) recomputeFilteredHexes();
    updateResolutionPill(false);
    syncRes9TileLayer();
    if (state.satelliteMode) {
      syncSatellite3dHexLayer();
    }

    const detail = state.vectorMode;
    const layers = [];
    // In 3D Satellite mode, vector Res-9 hexes are natively draped via MapLibre GeoJSON (zero 3D mountain clipping!)
    if (!state.satelliteMode && detail && state.filteredHexes.length > 0) {
      layers.push(
        new deck.H3HexagonLayer({
          id: "hexes-r9",
          data: state.filteredHexes,
          pickable: true,
          extruded: false,
          getHexagon: (d) => d.h3,
          getFillColor: hexFillColor,
          getLineColor: state.theme === "dark" ? [15, 23, 42, 75] : [255, 255, 255, 65],
          lineWidthMinPixels: 0.5,
          updateTriggers: {
            getFillColor: [state.theme, state.terrainMode, state.selectedH3, state.filterVersion],
            getLineColor: [state.theme],
          },
          onClick: (info) => {
            if (!info.object) return false;
            state.lastDeckClickTs = Date.now();
            openZonePopup(info.object.h3);
            return true;
          },
        })
      );
    }

    if (state.showSites && activeBaseLayers().length > 0 && state.siteData.length > 0) {
      const provLower = state.province.trim().toLowerCase();
      const visibleSites = provLower
        ? state.siteData.filter((s) => String(s.province || "").toLowerCase() === provLower)
        : state.siteData;

      const isImpTier = state.sitingTier === "improvement";
      layers.push(
        new deck.H3HexagonLayer({
          id: "recommended-sites-hex",
          data: visibleSites,
          pickable: true,
          extruded: false,
          getHexagon: (d) => d.h3,
          // When selected, switch hex to a clean ~22% translucent tint so map streets & pins are crystal-clear!
          getFillColor: (d) =>
            d.h3 === state.selectedH3
              ? isImpTier
                ? [245, 158, 11, 62]
                : [37, 99, 235, 56]
              : isImpTier
              ? [180, 83, 9, detail ? 140 : 185]
              : [15, 61, 110, detail ? 140 : 185],
          getLineColor: (d) =>
            d.h3 === state.selectedH3
              ? isImpTier
                ? [245, 158, 11, 255]
                : [37, 99, 235, 255]
              : [255, 255, 255, 235],
          lineWidthMinPixels: 1.6,
          updateTriggers: {
            getFillColor: [state.selectedH3, state.vectorMode, state.sitingTier],
            getLineColor: [state.selectedH3, state.sitingTier],
          },
          onClick: (info) => {
            if (!info.object) return false;
            state.lastDeckClickTs = Date.now();
            map.flyTo({
              center: [info.object.lon, info.object.lat],
              zoom: Math.max(map.getZoom(), 12.8),
              duration: 750,
            });
            openSitePopup(info.object.h3);
            return true;
          },
        }),
        new deck.ScatterplotLayer({
          id: "recommended-sites-beacons",
          data: visibleSites,
          pickable: true,
          stroked: true,
          filled: true,
          radiusUnits: "pixels",
          getPosition: (d) => [d.lon, d.lat],
          // Hide center dot on the currently selected site at detail zoom so streets & schools underneath aren't blocked
          getRadius: (d) => (d.h3 === state.selectedH3 ? (detail ? 0 : 7.5) : 5.2),
          radiusMinPixels: 0,
          radiusMaxPixels: 9,
          getFillColor: (d) =>
            d.h3 === state.selectedH3
              ? [250, 204, 21, 255]
              : isImpTier
              ? [217, 119, 6, 235]
              : [29, 78, 216, 230],
          getLineColor: [255, 255, 255, 240],
          lineWidthMinPixels: 1.4,
          updateTriggers: {
            getFillColor: [state.selectedH3],
            getRadius: [state.selectedH3, state.vectorMode],
          },
          onClick: (info) => {
            if (!info.object) return false;
            state.lastDeckClickTs = Date.now();
            map.flyTo({
              center: [info.object.lon, info.object.lat],
              zoom: Math.max(map.getZoom(), 12.8),
              duration: 750,
            });
            openSitePopup(info.object.h3);
            return true;
          },
        })
      );
    }

    // Operator Estimated Cell Towers (Turkcell, Vodafone, Türk Telekom from OpenCelliD)
    if (state.showTowers && state.towerData.length > 0) {
      const opFilter = state.operatorFilter;
      const visibleTowers =
        opFilter === "all"
          ? state.towerData
          : state.towerData.filter((t) => t.operator === opFilter);

      if (detail) {
        layers.push(
          new deck.IconLayer({
            id: "operator-towers-icons",
            data: visibleTowers,
            pickable: true,
            getPosition: (d) => [d.lon, d.lat],
            getIcon: (d) => {
              const st = OPERATOR_STYLE[d.operator] || OPERATOR_STYLE["Türk Telekom"];
              return { url: st.iconUrl, width: 32, height: 32, anchorY: 16 };
            },
            sizeUnits: "pixels",
            getSize: 22,
            sizeMinPixels: 16,
            sizeMaxPixels: 28,
            updateTriggers: { data: [state.operatorFilter] },
            onClick: (info) => {
              if (!info.object) return false;
              openTowerPopover(info.object);
              return true;
            },
          })
        );
      } else {
        layers.push(
          new deck.ScatterplotLayer({
            id: "operator-towers-dots",
            data: visibleTowers,
            pickable: true,
            stroked: true,
            filled: true,
            radiusUnits: "pixels",
            getPosition: (d) => [d.lon, d.lat],
            getRadius: 2.3,
            radiusMinPixels: 1.8,
            radiusMaxPixels: 4.5,
            getFillColor: (d) => (OPERATOR_STYLE[d.operator] || OPERATOR_STYLE["Türk Telekom"]).rgb,
            getLineColor: (d) => (OPERATOR_STYLE[d.operator] || OPERATOR_STYLE["Türk Telekom"]).lineRgb,
            lineWidthMinPixels: 0.6,
            updateTriggers: { data: [state.operatorFilter] },
            onClick: (info) => {
              if (!info.object) return false;
              openTowerPopover(info.object);
              return true;
            },
          })
        );
      }

      // Subtle highlight ring on the selected hexagon's nearest tower per operator
      if (state.selectedH3 && state.nearestTowers.length > 0) {
        const hlTowers =
          opFilter === "all"
            ? state.nearestTowers
            : state.nearestTowers.filter((t) => t.operator === opFilter);
        if (hlTowers.length > 0) {
          layers.push(
            new deck.ScatterplotLayer({
              id: "nearest-operator-towers-ring",
              data: hlTowers,
              pickable: false,
              filled: false,
              stroked: true,
              radiusUnits: "pixels",
              getPosition: (d) => [d.lon, d.lat],
              getRadius: detail ? 17 : 9,
              getLineColor: [255, 255, 255, 245],
              lineWidthMinPixels: 2.4,
            })
          );
        }
      }
    }

    // Broadband Backbone & Telecom Infrastructure (IXPs, Submarine Landings, Data Centers, Exchanges, Fiber Nodes, Relays)
    if (state.showTelecomInfra && state.infraData.length > 0) {
      const catF = state.infraFilter;
      const curZoom = map ? map.getZoom() : 6;
      const visibleInfra = state.infraData.filter((item) => {
        if (catF !== "all" && item.category !== catF) return false;
        // Keep street fiber cabinets decluttered until zoomed in (>= 10.5) unless explicitly filtered
        if (item.category === "fiber_node" && catF === "all" && curZoom < 10.5) return false;
        return true;
      });
      if (visibleInfra.length > 0) {
        layers.push(
          new deck.IconLayer({
            id: "telecom-infra-icons",
            data: visibleInfra,
            pickable: true,
            getPosition: (d) => [d.lon, d.lat],
            getIcon: (d) => {
              const st = INFRA_STYLE[d.category] || INFRA_STYLE.exchange;
              return { url: st.iconUrl, width: 32, height: 32, anchorY: 16 };
            },
            sizeUnits: "pixels",
            getSize: (d) => (d.category === "ixp" || d.category === "submarine" ? 28 : d.category === "data_center" ? 24 : 20),
            sizeMinPixels: 16,
            sizeMaxPixels: 30,
            updateTriggers: { data: [state.infraFilter, detail, curZoom >= 10.5] },
            onClick: (info) => {
              if (!info.object) return false;
              state.lastDeckClickTs = Date.now();
              openInfraPopover(info.object);
              return true;
            },
          })
        );
      }
    }

    // Dashed snap connector line when a searched address falls slightly outside its nearest inhabited Res-9 hexagon
    if (state.searchSnapLine) {
      layers.push(
        new deck.LineLayer({
          id: "search-snap-line",
          data: [state.searchSnapLine],
          pickable: false,
          getSourcePosition: (d) => d.src,
          getTargetPosition: (d) => d.dst,
          getColor: [29, 78, 216, 220],
          getWidth: 2.5,
          widthUnits: "pixels",
        })
      );
    }

    // Active Simulations Multi-Station Footprint Overlay (supports unlimited simultaneous simulations!)
    if (state.activeSimulations.length > 0 && isLayerVisible("simulated")) {
      const visibleSimHexes = getVisibleSimulatedHexes();
      if (visibleSimHexes.length > 0) {
        layers.push(
          new deck.H3HexagonLayer({
            id: "active-sim-footprint",
            data: visibleSimHexes,
            pickable: true,
            extruded: false,
            getHexagon: (d) => d.h3,
            getFillColor: (d) => simHexColor(d, "after", state.selectedH3),
            getLineColor: (d) =>
              d.is_target ? [79, 70, 229, 240] : [255, 255, 255, 165],
            lineWidthMinPixels: 1.2,
            updateTriggers: {
              getFillColor: [state.theme, state.terrainMode, state.selectedH3, state.simVersion],
              getLineColor: [state.simVersion],
            },
            onClick: (info) => {
              if (!info.object) return false;
              state.lastDeckClickTs = Date.now();
              openZonePopup(info.object.h3);
              return true;
            },
          })
        );
      }

      const provLower = state.province.trim().toLowerCase();
      const visibleSims = provLower
        ? state.activeSimulations.filter((sim) =>
            (sim.hexes || []).some((h) => String(h.province || "").toLowerCase() === provLower)
          )
        : state.activeSimulations;

      const losLines = [];
      const backhaulLines = [];
      const stationBeacons = [];
      for (let i = 0; i < visibleSims.length; i++) {
        const sim = visibleSims[i];
        if (sim.summary && sim.summary.target_dist_km >= 0.15) {
          losLines.push({
            src: [sim.station.lon, sim.station.lat],
            dst: [sim.targetLon, sim.targetLat],
            clear: Boolean(sim.summary.target_los_clear),
          });
        }
        if (
          sim.mode === "new_site" &&
          sim.station &&
          sim.station.best_backhaul_lat != null &&
          sim.station.best_backhaul_lon != null &&
          (sim.station.best_backhaul_dist_km || 0) >= 0.05
        ) {
          backhaulLines.push({
            src: [sim.station.lon, sim.station.lat],
            dst: [sim.station.best_backhaul_lon, sim.station.best_backhaul_lat],
            clear: Boolean(sim.station.backhaul_los_clear),
          });
        }
        stationBeacons.push({
          ...sim.station,
          simId: sim.id,
          targetH3: sim.targetH3,
          targetKind: sim.targetKind,
        });
      }

      if (backhaulLines.length > 0) {
        layers.push(
          new deck.LineLayer({
            id: "active-sim-backhaul-line",
            data: backhaulLines,
            pickable: false,
            getSourcePosition: (d) => d.src,
            getTargetPosition: (d) => d.dst,
            getColor: (d) => (d.clear ? [6, 182, 212, 235] : [239, 68, 68, 220]),
            getWidth: 2.8,
            widthUnits: "pixels",
          })
        );
      }

      if (losLines.length > 0) {
        layers.push(
          new deck.LineLayer({
            id: "active-sim-los-line",
            data: losLines,
            pickable: false,
            getSourcePosition: (d) => d.src,
            getTargetPosition: (d) => d.dst,
            getColor: (d) => (d.clear ? [22, 163, 74, 220] : [220, 38, 38, 220]),
            getWidth: 3.2,
            widthUnits: "pixels",
          })
        );
      }

      if (stationBeacons.length > 0) {
        layers.push(
          new deck.ScatterplotLayer({
            id: "active-sim-station",
            data: stationBeacons,
            pickable: true,
            stroked: true,
            filled: true,
            radiusUnits: "pixels",
            getPosition: (d) => [d.lon, d.lat],
            getRadius: 8.5,
            radiusMinPixels: 6.5,
            radiusMaxPixels: 11,
            getFillColor: [79, 70, 229, 245],
            getLineColor: [255, 255, 255, 255],
            lineWidthMinPixels: 2.3,
            onClick: (info) => {
              if (!info.object) return false;
              state.lastDeckClickTs = Date.now();
              openSimulatorModal(info.object.targetH3, info.object.targetKind, info.object.simId);
              return true;
            },
          })
        );
      }
    }

    // Crisp outer selection border around the translucent selected hexagon
    if (state.selectedH3) {
      layers.push(
        new deck.H3HexagonLayer({
          id: "selection-highlight",
          data: [{ h3: state.selectedH3 }],
          pickable: false,
          extruded: false,
          filled: false,
          stroked: true,
          getHexagon: (d) => d.h3,
          getLineColor: state.selectedKind === "site" ? [37, 99, 235, 255] : [250, 204, 21, 255],
          lineWidthMinPixels: 3,
          updateTriggers: { getLineColor: [state.selectedKind] },
        })
      );
    }

    overlay.setProps({ layers });
  }

  async function refreshViewportHexes() {
    const z = map.getZoom();
    const minVecZoom = state.satelliteMode ? SAT_VECTOR_ZOOM_THRESHOLD : VECTOR_ZOOM_THRESHOLD;
    if (z < minVecZoom) {
      if (state.detailAbort) {
        state.detailAbort.abort();
        state.detailAbort = null;
      }
      if (state.vectorMode) {
        state.vectorMode = false;
        state.detailHexes = [];
        renderLayers(true);
      } else {
        syncRes9TileLayer();
        if (state.satelliteMode) syncSatellite3dHexLayer();
      }
      return;
    }

    const bounds = map.getBounds();
    const padLon = Math.min(0.14, (bounds.getEast() - bounds.getWest()) * 0.1);
    const padLat = Math.min(0.1, (bounds.getNorth() - bounds.getSouth()) * 0.1);
    const bbox = [
      (bounds.getWest() - padLon).toFixed(4),
      (bounds.getSouth() - padLat).toFixed(4),
      (bounds.getEast() + padLon).toFixed(4),
      (bounds.getNorth() + padLat).toFixed(4),
    ].join(",");

    if (state.detailAbort) state.detailAbort.abort();
    const ctrl = new AbortController();
    state.detailAbort = ctrl;
    updateResolutionPill(true);

    const params = new URLSearchParams({
      bbox,
      include_uninhabited: "false",
      limit: state.satelliteMode ? "2500" : "20000",
    });
    if (state.province) params.set("province", state.province);

    try {
      const r = await fetch(`${API}/api/hexes?${params.toString()}`, { signal: ctrl.signal });
      if (!r.ok) return;
      const rows = await r.json();
      if (ctrl.signal.aborted) return;
      state.detailHexes = rows;
      state.vectorMode = true;
      renderLayers(true);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      updateResolutionPill(false);
    }
  }

  function scheduleViewportRefresh() {
    clearTimeout(state.moveTimer);
    state.moveTimer = setTimeout(refreshViewportHexes, state.satelliteMode ? 260 : 160);
    scheduleWorkspaceSave(500);
  }

  map.on("moveend", scheduleViewportRefresh);

  // Clicking anywhere on the map: in vector mode clicking empty space clears selection (restoring hex color);
  // in national tile mode snaps to the closest Res-9 micro-block.
  map.on("click", async (e) => {
    if (Date.now() - state.lastDeckClickTs < 180) return;
    if (state.vectorMode) {
      if (state.selectedH3) closePopup();
      return;
    }
    const { lat, lng } = e.lngLat;
    try {
      const r = await fetch(
        `${API}/api/hex/nearest?lat=${lat.toFixed(5)}&lon=${lng.toFixed(5)}&max_km=15`
      );
      if (!r.ok) return;
      const hit = await r.json();
      if (hit && hit.found && hit.h3) {
        map.flyTo({ center: [hit.lon, hit.lat], zoom: 11.4, duration: 750 });
        openZonePopup(hit.h3);
      }
    } catch {
      // Ignore outside Turkey clicks
    }
  });

  // ---------- On-Demand Clickable Public Institution Logo Markers (Strict k=0, Zero White Square) ----------

  function clearFacilityMarkers() {
    if (state.activeFacilityPopup) {
      state.activeFacilityPopup.remove();
      state.activeFacilityPopup = null;
    }
    state.facilityMarkers.forEach((m) => m.remove());
    state.facilityMarkers = [];
    state.facilitiesLoadedFor = null;
  }

  function buildTowerPopoverNode(t) {
    const st = OPERATOR_STYLE[t.operator] || OPERATOR_STYLE["Shared / ULAK"];
    const wrap = el("div", "fac-pop-card");
    const badges = el("div", "");
    badges.appendChild(el("span", `fac-pop-badge ${st.badgeCls}`, t.operator));
    const radioNames = { LTE: "4G LTE", NR: "5G NR", UMTS: "3G UMTS", GSM: "2G GSM" };
    badges.appendChild(el("span", "fac-pop-badge radio-tag", radioNames[t.radio] || t.radio || "Mobile"));
    wrap.appendChild(badges);

    const stType = t.station_type || (String(t.source || "").toLowerCase().includes("osm") ? "Surveyed Telecom Mast" : "4.5G LTE Base Station");
    wrap.appendChild(el("div", "fac-pop-name", `${t.operator} · ${stType}`));
    wrap.appendChild(
      el("span", `tower-type-pill${t.is_legacy ? " is-legacy" : ""}`, t.is_legacy ? `Legacy ${t.radio} · Upgrade Candidate` : stType)
    );

    const specGrid = el("div", "tower-spec-grid");
    const rangeTxt = t.range_m > 0 ? `${(t.range_m / 1000).toFixed(1)} km` : `~${Number(t.typical_reach_km || 5.5).toFixed(1)} km`;
    specGrid.appendChild(el("div", "", `Sectors: ${Number(t.sectors || 1)}`));
    specGrid.appendChild(el("div", "", `Est. Height: ~${Math.round(Number(t.est_height_m || 30))} m`));
    specGrid.appendChild(el("div", "", `Est. Reach: ${rangeTxt}`));
    specGrid.appendChild(el("div", "", `Samples: ${Number(t.samples || 1).toLocaleString()}`));
    wrap.appendChild(specGrid);

    const meta = el("div", "fac-pop-meta");
    if (t.band_hint) meta.appendChild(el("div", "", `Band: ${t.band_hint}`));
    if (t.upgrade_hint) meta.appendChild(el("div", "", `Role: ${t.upgrade_hint}`));
    meta.appendChild(el("div", "", `📍 ${Number(t.lat).toFixed(4)}°N, ${Number(t.lon).toFixed(4)}°E · ${t.source || "MLS + OpenCelliD"}`));
    wrap.appendChild(meta);

    const simBtn = el("button", "tower-pop-sim-btn", "📡 Inspect Reach & Simulate Upgrade");
    simBtn.type = "button";
    simBtn.addEventListener("click", async () => {
      if (state.activeTowerPopup) state.activeTowerPopup.remove();
      let targetHex = state.selectedH3;
      if (!targetHex) {
        try {
          const r = await fetch(`${API}/api/hex/nearest?lat=${Number(t.lat).toFixed(5)}&lon=${Number(t.lon).toFixed(5)}&max_km=12`);
          if (r.ok) {
            const hit = await r.json();
            if (hit && hit.found && hit.h3) targetHex = hit.h3;
          }
        } catch {
          // ignore
        }
      }
      if (!targetHex) return;
      openSimulatorModal(targetHex, "zone", null, {
        mode: "upgrade_tower",
        stationLat: t.lat,
        stationLon: t.lon,
        operator: t.operator,
        stationProfile: t.is_legacy ? "upgrade_3g_to_45g" : "upgrade_4g_ca_5g",
      });
    });
    wrap.appendChild(simBtn);
    return wrap;
  }

  function openTowerPopover(tower) {
    if (state.activeTowerPopup) state.activeTowerPopup.remove();
    const pop = new maplibregl.Popup({
      className: "facility-popover",
      offset: 14,
      closeOnClick: true,
    })
      .setLngLat([tower.lon, tower.lat])
      .setDOMContent(buildTowerPopoverNode(tower))
      .addTo(map);
    state.activeTowerPopup = pop;
  }

  async function loadTowers(forceReload = false) {
    if (!forceReload && state.towersLoaded && state.towersLoadedLegacy === state.includeLegacyTowers) {
      renderLayers(false);
      return;
    }
    try {
      const qs = state.includeLegacyTowers ? "?include_legacy=true&limit=250000" : "";
      const r = await fetch(`${API}/api/towers${qs}`);
      if (!r.ok) return;
      state.towerData = await r.json();
      state.towersLoaded = true;
      state.towersLoadedLegacy = state.includeLegacyTowers;
      renderLayers(false);
    } catch {
      // Optional overlay
    }
  }

  function buildInfraPopoverNode(item) {
    const wrap = el("div", "fac-pop-card");
    wrap.appendChild(el("span", "fac-pop-badge civic", item.category_label || item.category));
    wrap.appendChild(el("div", "fac-pop-name", item.name || "Telecom Infrastructure"));
    if (item.operator) {
      wrap.appendChild(el("div", "fac-pop-addr", `🏢 Operator: ${item.operator}`));
    }
    if (item.role) {
      wrap.appendChild(el("div", "fac-pop-addr", `⚡ ${item.role}`));
    }
    const meta = el("div", "fac-pop-meta");
    const loc = [item.province, `${Number(item.lat).toFixed(4)}°N, ${Number(item.lon).toFixed(4)}°E`].filter(Boolean).join(" · ");
    meta.appendChild(el("div", "", `📍 ${loc}`));
    meta.appendChild(el("div", "", `Source: ${item.source || "OpenStreetMap"}`));
    wrap.appendChild(meta);
    return wrap;
  }

  function openInfraPopover(item) {
    if (state.activeInfraPopup) state.activeInfraPopup.remove();
    const pop = new maplibregl.Popup({
      className: "facility-popover",
      offset: 16,
      closeOnClick: true,
    })
      .setLngLat([item.lon, item.lat])
      .setDOMContent(buildInfraPopoverNode(item))
      .addTo(map);
    state.activeInfraPopup = pop;
  }

  async function loadTelecomInfra() {
    if (state.infraLoaded) {
      renderLayers(false);
      return;
    }
    try {
      const r = await fetch(`${API}/api/telecom-infra`);
      if (!r.ok) return;
      state.infraData = await r.json();
      state.infraLoaded = true;
      renderLayers(false);
    } catch {
      // Optional overlay
    }
  }

  // ---------- Address Search (Below City Selection) -> Snap to Closest Inhabited Res-9 Hexagon ----------

  function clearSearchPin() {
    if (state.searchMarker) {
      state.searchMarker.remove();
      state.searchMarker = null;
    }
    state.searchSnapLine = null;
  }

  function hideAddressDropdown() {
    const dd = document.getElementById("addressDropdown");
    if (dd) dd.classList.add("hidden");
  }

  function selectGeocodedAddress(hit) {
    if (!hit || !hit.h3) return;
    hideAddressDropdown();
    const inp = document.getElementById("addressSearchInput");
    if (inp) inp.value = hit.display_name || hit.h3;

    clearSearchPin();
    const marker = new maplibregl.Marker({ color: "#1d4ed8" })
      .setLngLat([hit.lon, hit.lat])
      .setPopup(
        new maplibregl.Popup({ offset: 22 }).setText(
          `${hit.display_name}${hit.snap_dist_km > 0.08 ? ` (snapped ${hit.snap_dist_km.toFixed(2)} km to nearest inhabited block)` : ""}`
        )
      )
      .addTo(map);
    state.searchMarker = marker;

    if (hit.snap_dist_km > 0.08) {
      state.searchSnapLine = { src: [hit.lon, hit.lat], dst: [hit.hex_lon, hit.hex_lat] };
    } else {
      state.searchSnapLine = null;
    }

    map.flyTo({
      center: [hit.hex_lon, hit.hex_lat],
      zoom: Math.max(map.getZoom(), 13.6),
      duration: 850,
    });
    openZonePopup(hit.h3);
    renderLayers(false);
  }

  async function runAddressSearch(rawQuery, autoJump = false) {
    const q = String(rawQuery || "").trim();
    const dd = document.getElementById("addressDropdown");
    if (q.length < 2) {
      hideAddressDropdown();
      return;
    }
    if (state.addressAbort) state.addressAbort.abort();
    const ctrl = new AbortController();
    state.addressAbort = ctrl;

    const p = new URLSearchParams({ q, limit: "6" });
    if (state.province) p.set("province", state.province);

    try {
      const r = await fetch(`${API}/api/geocode?${p.toString()}`, { signal: ctrl.signal });
      if (!r.ok) return;
      const hits = await r.json();
      if (ctrl.signal.aborted) return;

      if (autoJump && hits.length > 0) {
        selectGeocodedAddress(hits[0]);
        return;
      }
      if (!dd) return;
      dd.replaceChildren();
      if (!hits.length) {
        dd.appendChild(el("div", "address-opt-meta", "No matching address or place found in Turkey."));
        dd.classList.remove("hidden");
        return;
      }
      hits.forEach((h) => {
        const btn = el("button", "address-option");
        btn.type = "button";
        btn.setAttribute("role", "option");
        btn.appendChild(el("div", "address-opt-name", h.display_name));
        const snapTxt = h.snap_dist_km > 0.08 ? ` · ${h.snap_dist_km.toFixed(2)} km to nearest hex` : " · Exact Res-9 hex";
        btn.appendChild(el("div", "address-opt-meta", `${h.kind} · ${h.source}${snapTxt}`));
        btn.addEventListener("click", () => selectGeocodedAddress(h));
        dd.appendChild(btn);
      });
      dd.classList.remove("hidden");
    } catch (err) {
      if (err && err.name === "AbortError") return;
    }
  }

  function buildFacilityPopoverNode(poi) {
    const vKey = getPoiVisualKey(poi);
    const wrap = el("div", "fac-pop-card");
    wrap.appendChild(el("span", `fac-pop-badge ${vKey}`, poi.amenity_label || poi.category));
    wrap.appendChild(el("div", "fac-pop-name", poi.name));
    if (poi.address) {
      wrap.appendChild(el("div", "fac-pop-addr", `📍 ${poi.address}`));
    }
    return wrap;
  }

  function openFacilityPopover(poi) {
    if (state.activeFacilityPopup) state.activeFacilityPopup.remove();
    const pop = new maplibregl.Popup({
      className: "facility-popover",
      offset: 18,
      closeOnClick: true,
    })
      .setLngLat([poi.lon, poi.lat])
      .setDOMContent(buildFacilityPopoverNode(poi))
      .addTo(map);
    state.activeFacilityPopup = pop;
  }

  async function loadFacilityMarkers(h3Id) {
    clearFacilityMarkers();
    try {
      const r = await fetch(
        `${API}/api/facilities?h3=${encodeURIComponent(h3Id)}&k_ring=0&limit=60`
      );
      if (!r.ok) return 0;
      const pois = await r.json();
      if (state.selectedH3 !== h3Id) return 0;

      pois.forEach((poi) => {
        const vKey = getPoiVisualKey(poi);
        // Outer wrapper is positioned by MapLibre; inner button handles hover/click without transform collision or focus box
        const wrap = document.createElement("div");
        wrap.className = "poi-marker-wrap";

        const pin = document.createElement("button");
        pin.type = "button";
        pin.className = `poi-marker poi-marker-${vKey}`;
        pin.title = `${poi.name} (${poi.amenity_label})`;
        pin.setAttribute("aria-label", `${poi.name}, ${poi.amenity_label}`);
        pin.innerHTML = CATEGORY_SVG[vKey] || CATEGORY_SVG.civic;

        pin.addEventListener("mousedown", (ev) => {
          if (ev.button === 0) ev.preventDefault(); // Prevent native white focus rectangle on mouse click
        });

        pin.addEventListener("click", (ev) => {
          ev.stopPropagation();
          pin.blur();
          openFacilityPopover(poi);
        });

        wrap.appendChild(pin);
        const marker = new maplibregl.Marker({ element: wrap, anchor: "center" })
          .setLngLat([poi.lon, poi.lat])
          .addTo(map);
        state.facilityMarkers.push(marker);
      });

      state.facilitiesLoadedFor = h3Id;
      return pois.length;
    } catch {
      state.facilitiesLoadedFor = h3Id;
      return 0;
    }
  }

  // ---------- Priority Sites List ----------

  function renderTopSitesList() {
    const list = document.getElementById("topSitesList");
    const q = state.siteSearch.trim().toLowerCase();
    const provFilter = state.province.trim().toLowerCase();

    const visible = state.siteData.filter((s) => {
      if (provFilter && String(s.province || "").toLowerCase() !== provFilter) return false;
      if (!q) return true;
      const hay = `#${s.rank} ${s.place_name || ""} ${s.place_label || ""} ${s.province || ""} ${s.h3}`.toLowerCase();
      return hay.includes(q);
    });

    const listPrefix = state.sitingTier === "improvement" ? "Improvement Sites" : "Priority Sites";
    document.getElementById("sitesListTitle").textContent =
      visible.length === state.siteData.length
        ? `${listPrefix} (${state.siteData.length})`
        : `${listPrefix} (${visible.length} of ${state.siteData.length})`;

    const frag = document.createDocumentFragment();
    const isDirectHex = q.length >= 15 && typeof h3 !== "undefined" && h3.isValidCell(q);
    if (isDirectHex) {
      const [hLat, hLon] = h3.cellToLatLng(q);
      const jumpBtn = el("button", `site-row${q === state.selectedH3 ? " selected" : ""}`);
      jumpBtn.type = "button";
      jumpBtn.appendChild(el("span", "site-rank", "HEX"));
      const meta = el("div", "site-meta");
      meta.appendChild(el("div", "site-meta-title", `Locate H3 Micro-Block ${q}`));
      meta.appendChild(
        el("div", "site-meta-sub", `Press Enter or click to jump to ${hLat.toFixed(4)}°N, ${hLon.toFixed(4)}°E`)
      );
      jumpBtn.appendChild(meta);
      jumpBtn.addEventListener("click", () => {
        map.flyTo({ center: [hLon, hLat], zoom: 13.5, duration: 850 });
        openZonePopup(q);
      });
      frag.appendChild(jumpBtn);
    }

    if (!visible.length) {
      if (!isDirectHex) {
        frag.appendChild(el("div", "site-meta-sub", "No matching sites or H3 hex code."));
      }
      list.replaceChildren(frag);
      return;
    }

    for (let i = 0; i < visible.length; i++) {
      const s = visible[i];
      const btn = el("button", `site-row${s.h3 === state.selectedH3 ? " selected" : ""}`);
      btn.type = "button";
      btn.appendChild(el("span", "site-rank", `#${s.rank}`));
      const meta = el("div", "site-meta");
      const locTitle = s.place_name
        ? `${s.place_name}${s.province ? ` · ${s.province}` : ""}`
        : s.province || s.h3;
      meta.appendChild(el("div", "site-meta-title", locTitle));
      const schoolTag =
        s.schools_count > 0
          ? `${s.schools_count} ${s.schools_count === 1 ? "school" : "schools"}`
          : `${s.public_institutions_count || 0} inst.`;
      const isImpRow = s.tier === "improvement";
      const popTag = isImpRow
        ? `${Math.round(s.population).toLocaleString()} res${s.improvement_score != null ? ` · ROI ${Math.round(s.improvement_score * 100)}` : ""}`
        : `${Math.round(s.underserved_pop).toLocaleString()} underserved`;
      const terrainTag = s.terrain_cost_tier ? ` · ${s.terrain_cost_tier}` : "";
      meta.appendChild(
        el(
          "div",
          "site-meta-sub",
          `${popTag} · ${schoolTag}${terrainTag}`
        )
      );
      btn.appendChild(meta);
      btn.addEventListener("click", () => {
        map.flyTo({ center: [s.lon, s.lat], zoom: 12.8, duration: 850 });
        openSitePopup(s.h3);
      });
      frag.appendChild(btn);
    }
    list.replaceChildren(frag);
  }

  // ---------- Decoupled Right Inspection Popup ----------

  function showPopupShell(title, subtitle, badges) {
    if (window.innerWidth < 900) {
      document.getElementById("controlsDrawer").classList.add("hidden");
      document.getElementById("expandControlsBtn").classList.remove("hidden");
    }
    const popup = document.getElementById("inspectorPopup");
    popup.classList.remove("hidden");
    const bWrap = document.getElementById("popupBadges");
    bWrap.replaceChildren();
    badges.forEach(({ text, cls }) => bWrap.appendChild(el("span", `badge-pill ${cls}`, text)));
    document.getElementById("popupTitle").textContent = title;
    document.getElementById("popupSubtitle").textContent = subtitle;
    document.getElementById("popupContent").replaceChildren(
      el("div", "kpi-note", "Loading single-hexagon metrics & local institutions…")
    );
    document.getElementById("popupFooter").replaceChildren();
  }

  function closePopup() {
    document.getElementById("inspectorPopup").classList.add("hidden");
    state.selectedH3 = null;
    state.selectedKind = null;
    state.nearestTowers = [];
    if (state.activeTowerPopup) {
      state.activeTowerPopup.remove();
      state.activeTowerPopup = null;
    }
    clearFacilityMarkers();
    renderLayers(false);
    renderTopSitesList();
    scheduleWorkspaceSave(200);
  }

  function buildKpiCard(label, value, note) {
    const card = el("div", "kpi-card");
    card.appendChild(el("div", "kpi-label", label));
    card.appendChild(el("div", "kpi-value", value));
    card.appendChild(el("div", "kpi-note", note));
    return card;
  }

  function simHexColor(d, viewMode, selectedH3) {
    const dark = state.theme === "dark";
    const isSel = d.h3 === selectedH3;
    const terrainScale = state.terrainMode ? 0.88 : 1.0;
    const a = (lightVal, darkVal, selLight = 50, selDark = 62) =>
      isSel ? (dark ? selDark : selLight) : Math.round((dark ? darkVal : lightVal) * terrainScale);

    if (viewMode === "before") {
      if (d.before_status === "underserved") return [197, 48, 48, a(102, 118, 52, 64)];
      if (d.before_status === "served") return [21, 128, 61, a(74, 88, 46, 58)];
      return [148, 163, 184, isSel ? 40 : 48];
    }
    if (d.impact_class === "newly_served") return [22, 163, 74, a(96, 114, 52, 64)];
    if (d.impact_class === "improved_underserved") return [217, 119, 6, a(100, 116, 54, 66)];
    if (d.impact_class === "served_boosted") return [2, 132, 199, a(80, 96, 48, 60)];
    if (d.impact_class === "ridge_blocked") return [100, 116, 139, a(86, 104, 48, 60)];
    return d.before_status === "served"
      ? [21, 128, 61, isSel ? 44 : 46]
      : [148, 163, 184, isSel ? 36 : 38];
  }

  function impactClassLabel(cls) {
    if (cls === "newly_served") return "Newly ≥10 Mb/s";
    if (cls === "improved_underserved") return "Improved <10 Mb/s";
    if (cls === "served_boosted") return "Served & Boosted";
    if (cls === "ridge_blocked") return "Ridge Blocked";
    return "Unchanged";
  }

  function buildSimQueryParams(h3Id, simOverride = null) {
    const merged = state.mergedSimHexById[h3Id];
    const sim = simOverride || (merged ? merged.sim : null);
    if (!sim || !sim.station) return "";
    const p = new URLSearchParams({
      sim_mode: sim.mode,
      sim_lat: String(sim.station.lat),
      sim_lon: String(sim.station.lon),
      sim_target_h3: sim.targetH3 || sim.target_h3 || h3Id,
    });
    if (sim.station.operator) p.set("sim_operator", sim.station.operator);
    if (sim.station.station_profile) p.set("sim_profile", sim.station.station_profile);
    return p.toString();
  }

  function buildReportPdfUrl(h3Id, kind, simOverride = null) {
    const simQs = buildSimQueryParams(h3Id, simOverride);
    if (kind === "site") {
      const baseQs = `budget=${state.budget}&k_ring=${state.sitingK}&use_cost=${state.useCost}&tier=${encodeURIComponent(state.sitingTier)}`;
      return `${API}/api/sites/${encodeURIComponent(h3Id)}/report.pdf?${baseQs}${simQs ? `&${simQs}` : ""}`;
    }
    return `${API}/api/zones/${encodeURIComponent(h3Id)}/report.pdf${simQs ? `?${simQs}` : ""}`;
  }

  function buildDeploymentImpactCard({
    h3Id,
    isUnderserved,
    status = "",
    currentMbps,
    measured,
    fixedTests,
    kind,
    p10Mbps = null,
    p90Mbps = null,
    underservedProb = null,
    improvementScore = null,
    improvementTier = null,
    fastGapProb = null,
  }) {
    const cur = Number.isFinite(Number(currentMbps)) ? Math.max(0, Number(currentMbps)) : 0;
    const simHex = state.mergedSimHexById[h3Id] || null;
    const sim = simHex ? simHex.sim : null;
    const isImprovement = status === "improvement";

    // Regular well-served (or uninhabited) areas NEVER get the simulator trigger button,
    // while Potential Improvement Zones (10-25 Mb/s high-ROI) get a dedicated Amber upgrade card + simulator button!
    if (!isUnderserved && !isImprovement) {
      const hasSimBoost = Boolean(simHex && sim && simHex.uplift_mbps >= 0.5);
      if (status && status !== "served" && !hasSimBoost) return null;
      const card = el("div", "served-status-card");
      const baseSpeed = hasSimBoost ? Number(simHex.before_mbps || cur) : cur;
      const srcLbl = measured ? `Measured (${fixedTests || 0} tests)` : "AI Estimated";

      const head = el("div", "uplift-head");
      head.appendChild(el("span", "", "Current Regional Internet Speed"));
      head.appendChild(el("span", "served-goal-pill", "✓ Above 10 Mb/s ITU Goal"));
      card.appendChild(head);

      const speedRow = el("div", "served-speed-row");
      speedRow.appendChild(el("span", "served-speed-val", `${baseSpeed.toFixed(1)} Mb/s`));
      const aboveTxt =
        baseSpeed >= 20
          ? `${(baseSpeed / 10.0).toFixed(1)}× ITU minimum`
          : `+${Math.max(baseSpeed - 10.0, 0).toFixed(1)} Mb/s above goal`;
      speedRow.appendChild(el("span", "served-speed-meta", `${srcLbl} · ${aboveTxt}`));
      card.appendChild(speedRow);

      const maxScale = Math.max(40, (hasSimBoost ? simHex.after_mbps : baseSpeed) * 1.15);
      const track = el("div", "bar-track");
      if (hasSimBoost) {
        const afterBar = el("div", "bar-fill-after");
        afterBar.style.width = `${Math.min(100, (simHex.after_mbps / maxScale) * 100).toFixed(1)}%`;
        track.appendChild(afterBar);
      }
      const servedBar = el("div", "bar-fill-served");
      servedBar.style.width = `${Math.min(100, (baseSpeed / maxScale) * 100).toFixed(1)}%`;
      track.appendChild(servedBar);

      const goalTick = el("div", "bar-goal-tick");
      goalTick.style.left = `${Math.min(96, (10.0 / maxScale) * 100).toFixed(1)}%`;
      goalTick.title = "ITU 10 Mb/s Universal Broadband Goal";
      track.appendChild(goalTick);
      card.appendChild(track);

      const nums = el("div", "uplift-nums");
      nums.appendChild(el("span", "", "ITU Goal: 10.0 Mb/s ✓"));
      nums.appendChild(
        el(
          "span",
          "",
          hasSimBoost
            ? `Simulated Boost: ${simHex.after_mbps.toFixed(1)} Mb/s (+${simHex.uplift_mbps.toFixed(1)})`
            : `Regional Speed: ${baseSpeed.toFixed(1)} Mb/s`
        )
      );
      card.appendChild(nums);

      if (!measured && p10Mbps != null && p90Mbps != null && p10Mbps < 10.0 && baseSpeed < 20.0) {
        const riskTxt =
          underservedProb != null && Number.isFinite(Number(underservedProb))
            ? ` · ${Math.round(Number(underservedProb) * 100)}% slow-pocket risk`
            : "";
        card.appendChild(
          el(
            "div",
            "kpi-note",
            `Unmeasured estimate · 80% range: ${p10Mbps.toFixed(1)}–${p90Mbps.toFixed(1)} Mb/s${riskTxt}`
          )
        );
      }

      if (hasSimBoost) {
        const losTxt = simHex.los_clear ? "Clear LoS" : `${Math.round(simHex.los_obstruction_m)} m ridge`;
        const multiTxt = simHex.coveringCount > 1 ? ` · ${simHex.coveringCount} active stations overlap` : "";
        card.appendChild(
          el(
            "div",
            "kpi-note",
            `Boosted by ${sim.station.label} · ${simHex.dist_km.toFixed(1)} km (${losTxt})${multiTxt} · Reflected in Report PDF`
          )
        );
        const simPdfBtn = el("a", "btn-secondary", "📄 General Simulation Report PDF");
        simPdfBtn.href = buildSimImpactReportUrl(sim);
        simPdfBtn.target = "_blank";
        simPdfBtn.rel = "noopener";
        simPdfBtn.title = "Open cumulative General Simulation Report PDF for this station across all affected hexagons";
        simPdfBtn.style.display = "block";
        simPdfBtn.style.textAlign = "center";
        simPdfBtn.style.width = "100%";
        simPdfBtn.style.marginTop = "4px";
        simPdfBtn.style.padding = "6px 10px";
        simPdfBtn.style.fontSize = "11.5px";
        card.appendChild(simPdfBtn);

        const rmServedBtn = el("button", "sim-remove-btn", "✕ Remove Covering Simulation");
        rmServedBtn.type = "button";
        rmServedBtn.style.width = "100%";
        rmServedBtn.style.marginTop = "4px";
        rmServedBtn.addEventListener("click", () => removeSimulationById(sim.id));
        card.appendChild(rmServedBtn);
      }
      return card;
    }

    const card = el("div", "uplift-card");
    if (simHex && sim) {
      const head = el("div", "uplift-head");
      head.appendChild(el("span", "", "Active Simulation Impact"));
      head.appendChild(el("span", "sim-active-pill", `+${simHex.uplift_mbps.toFixed(1)} Mb/s`));
      card.appendChild(head);

      const maxScale = Math.max(30, simHex.after_mbps * 1.15, 10);
      const track = el("div", "bar-track");
      const afterBar = el("div", "bar-fill-after");
      afterBar.style.width = `${Math.min(100, (simHex.after_mbps / maxScale) * 100).toFixed(1)}%`;
      const beforeBar = el("div", "bar-fill-before");
      beforeBar.style.width = `${Math.min(100, (simHex.before_mbps / maxScale) * 100).toFixed(1)}%`;
      track.appendChild(afterBar);
      track.appendChild(beforeBar);
      card.appendChild(track);

      const nums = el("div", "uplift-nums");
      nums.appendChild(el("span", "", `Before: ${simHex.before_mbps.toFixed(1)} Mb/s`));
      nums.appendChild(el("span", "", `Simulated: ${simHex.after_mbps.toFixed(1)} Mb/s`));
      card.appendChild(nums);

      const sigTxt =
        simHex.rsrp_dbm != null
          ? ` · RF ${Math.round(simHex.rsrp_dbm)} dBm (${String(simHex.signal_tier || "good").toUpperCase()})`
          : "";
      const losTxt = simHex.los_clear ? "Clear LoS" : `${Math.round(simHex.los_obstruction_m)} m ridge`;
      const goalTxt = simHex.impact_class === "newly_served" ? " · Meets 10 Mb/s goal" : "";
      const multiTxt = simHex.coveringCount > 1 ? ` · ${simHex.coveringCount} stations in range` : "";
      card.appendChild(
        el("div", "kpi-note", `${sim.station.label} · ${simHex.dist_km.toFixed(1)} km (${losTxt})${sigTxt}${goalTxt}${multiTxt}`)
      );

      const actRow = el("div", "sim-card-actions");
      const editBtn = el("button", "sim-trigger-btn", "⚙️ Edit Station");
      editBtn.type = "button";
      editBtn.addEventListener("click", () => openSimulatorModal(sim.targetH3, sim.targetKind, sim.id));
      const removeBtn = el("button", "sim-remove-btn", "✕ Remove");
      removeBtn.type = "button";
      removeBtn.title = "Remove this simulation while keeping any others";
      removeBtn.addEventListener("click", () => removeSimulationById(sim.id));
      actRow.appendChild(editBtn);
      actRow.appendChild(removeBtn);
      card.appendChild(actRow);

      const simPdfBtn = el("a", "btn-secondary", "📄 General Simulation Report PDF");
      simPdfBtn.href = buildSimImpactReportUrl(sim);
      simPdfBtn.target = "_blank";
      simPdfBtn.rel = "noopener";
      simPdfBtn.title = "Open cumulative General Simulation Report PDF for this station across all affected hexagons";
      simPdfBtn.style.display = "block";
      simPdfBtn.style.textAlign = "center";
      simPdfBtn.style.width = "100%";
      simPdfBtn.style.marginTop = "4px";
      simPdfBtn.style.padding = "6px 10px";
      simPdfBtn.style.fontSize = "11.5px";
      card.appendChild(simPdfBtn);

      const addAnotherBtn = el("button", "btn-secondary", "+ Add Another Station Here");
      addAnotherBtn.type = "button";
      addAnotherBtn.style.width = "100%";
      addAnotherBtn.style.marginTop = "4px";
      addAnotherBtn.style.padding = "6px 10px";
      addAnotherBtn.style.fontSize = "11.5px";
      addAnotherBtn.addEventListener("click", () => openSimulatorModal(h3Id, kind, null));
      card.appendChild(addAnotherBtn);
      return card;
    }

    if (isImprovement) {
      const impCard = el("div", "improvement-status-card");
      const srcLbl = measured ? `Measured (${fixedTests || 0} tests)` : "AI Estimated";
      const scorePct =
        improvementScore != null && Number.isFinite(Number(improvementScore))
          ? Math.round(Number(improvementScore) * 100)
          : null;

      const head = el("div", "uplift-head");
      head.appendChild(el("span", "", "Potential Improvement Zone"));
      head.appendChild(
        el(
          "span",
          "improvement-goal-pill",
          scorePct != null ? `ROI ${scorePct}/100 · Upgrade` : "✓ ≥10 Mb/s · Upgrade ROI"
        )
      );
      impCard.appendChild(head);

      const speedRow = el("div", "served-speed-row");
      speedRow.appendChild(el("span", "served-speed-val", `${cur.toFixed(1)} Mb/s`));
      speedRow.appendChild(el("span", "served-speed-meta", `${srcLbl} · Meets 10 Mb/s ITU · Below 25 Mb/s`));
      impCard.appendChild(speedRow);

      const maxScale = 25.0;
      const track = el("div", "bar-track");
      const impBar = el("div", "bar-fill-imp");
      impBar.style.width = `${Math.max(8, Math.min(100, (cur / maxScale) * 100)).toFixed(1)}%`;
      track.appendChild(impBar);
      const goalTick = el("div", "bar-goal-tick");
      goalTick.style.left = `${((10.0 / maxScale) * 100).toFixed(1)}%`;
      goalTick.title = "ITU 10 Mb/s Universal Broadband Goal (Met)";
      track.appendChild(goalTick);
      impCard.appendChild(track);

      const nums = el("div", "uplift-nums");
      nums.appendChild(el("span", "", "ITU Floor: 10 Mb/s ✓"));
      nums.appendChild(el("span", "", "Fast Broadband Target: 25 Mb/s"));
      impCard.appendChild(nums);

      const metaParts = [];
      if (improvementTier) metaParts.push(improvementTier);
      if (!measured && fastGapProb != null && Number.isFinite(Number(fastGapProb))) {
        metaParts.push(`ML <25 Mb/s confidence: ${Math.round(Number(fastGapProb) * 100)}%`);
      }
      if (metaParts.length > 0) {
        impCard.appendChild(el("div", "kpi-note", metaParts.join(" · ")));
      }

      const simBtn = el(
        "button",
        "sim-trigger-btn",
        state.activeSimulations.length > 0
          ? "+ Simulate Capacity Upgrade / New Station"
          : "▶ Simulate Capacity Upgrade / New Station"
      );
      simBtn.type = "button";
      simBtn.style.marginTop = "6px";
      simBtn.addEventListener("click", () => openSimulatorModal(h3Id, kind, null));
      impCard.appendChild(simBtn);
      return impCard;
    }

    // Default underserved state: show current estimated/measured speed + interactive simulator trigger button
    const head = el("div", "uplift-head");
    head.appendChild(el("span", "", "Modeled Deployment Impact"));
    head.appendChild(el("span", "uplift-delta", `${cur.toFixed(1)} / 10 Mb/s`));
    card.appendChild(head);

    const track = el("div", "bar-track");
    const curBar = el("div", "bar-fill-before");
    curBar.style.width = `${Math.max(4, Math.min(100, (cur / 10.0) * 100)).toFixed(1)}%`;
    track.appendChild(curBar);
    card.appendChild(track);

    const nums = el("div", "uplift-nums");
    const srcLbl = measured ? `Measured (${fixedTests || 0} tests)` : "Estimated";
    nums.appendChild(el("span", "", `Current ${srcLbl}: ${cur.toFixed(1)} Mb/s`));
    nums.appendChild(el("span", "", "ITU Goal: 10.0 Mb/s"));
    card.appendChild(nums);

    const simBtn = el(
      "button",
      "sim-trigger-btn",
      state.activeSimulations.length > 0
        ? "+ Simulate Another Station / Tower Upgrade"
        : "▶ Simulate New Station / Tower Upgrade"
    );
    simBtn.type = "button";
    simBtn.addEventListener("click", () => openSimulatorModal(h3Id, kind, null));
    card.appendChild(simBtn);
    return card;
  }

  function buildEconomicsCard(econ, isCatchment = false, simHex = null) {
    if (!econ || !econ.total_capex_display) return null;
    const card = el("div", "econ-card");

    const head = el("div", "econ-head");
    const hasAlloc = Boolean(simHex && simHex.allocated_capex_display);
    head.appendChild(
      el(
        "span",
        "",
        hasAlloc
          ? `Hexagon Cost Share (${Number(simHex.allocated_cost_share_pct || 0).toFixed(1)}% of Station)`
          : isCatchment
          ? "Full Station Footprint Budget (USD)"
          : "Deployment Cost Estimate (USD)"
      )
    );
    head.appendChild(el("span", "econ-tier", econ.effectiveness_tier || "Planning Estimate"));
    card.appendChild(head);

    const headline = el("div", "econ-headline");
    headline.appendChild(
      el("span", "econ-capex", hasAlloc ? simHex.allocated_capex_display : econ.total_capex_display)
    );
    headline.appendChild(
      el(
        "span",
        "econ-range",
        hasAlloc ? `Station Total: ${econ.total_capex_display}` : `±20%: ${econ.capex_range_display}`
      )
    );
    card.appendChild(headline);

    const metrics = el("div", "econ-metrics");
    const addMetric = (lbl, val) => {
      const m = el("div", "econ-metric");
      m.appendChild(el("div", "econ-metric-lbl", lbl));
      m.appendChild(el("div", "econ-metric-val", val));
      metrics.appendChild(m);
    };
    if (isCatchment) {
      addMetric("Aligned / HH", econ.cost_per_household_display);
      addMetric("Aligned / Res", econ.cost_per_resident_display);
      addMetric("Station Payback", econ.payback_display || econ.three_year_tco_display);
    } else {
      addMetric("Per Resident", econ.cost_per_resident_display);
      addMetric("Per Household", econ.cost_per_household_display);
      addMetric("3-Yr Total", econ.three_year_tco_display);
    }
    card.appendChild(metrics);

    card.appendChild(
      el(
        "div",
        "econ-meta",
        `${econ.deployment_type} · ${econ.backhaul_mode} · Funding: ${econ.funding_model}`
      )
    );
    return card;
  }

  function conditionFillPct(feature, value) {
    const v = Number(value);
    if (!Number.isFinite(v) || v < 0) return 5;
    let pct;
    if (feature === "viirs_ntl_mean") {
      pct = (Math.log1p(v) / Math.log1p(60)) * 100;
    } else if (feature === "dist_town_km") {
      pct = (v / 35) * 100;
    } else if (feature === "roughness_m") {
      pct = (v / 120) * 100;
    } else if (
      feature === "network_latency_ms" ||
      feature === "mobile_latency_ms" ||
      feature === "fixed_latency_ms"
    ) {
      pct = (v / 160) * 100;
    } else if (feature === "osm_building_count") {
      pct = (Math.log1p(v) / Math.log1p(180)) * 100;
    } else if (feature === "population" || feature === "population_k1") {
      pct = (Math.log1p(v) / Math.log1p(2000)) * 100;
    } else if (String(feature || "").endsWith("_km")) {
      pct = (v / 25) * 100;
    } else {
      pct = (Math.log1p(v) / Math.log1p(100)) * 100;
    }
    return Math.max(5, Math.min(100, pct));
  }

  function buildAreaFactorsSection(reasons, headingText) {
    const wrap = el("div", "");
    wrap.appendChild(el("div", "section-heading", headingText));
    const list = el("div", "factor-list");
    if (!reasons || !reasons.length) {
      list.appendChild(el("div", "kpi-note", "No local area factors available."));
      wrap.appendChild(list);
      return wrap;
    }
    reasons.slice(0, 5).forEach((r) => {
      const item = el("div", "factor-item");
      const top = el("div", "factor-top");
      top.appendChild(el("span", "factor-lbl", r.label));
      top.appendChild(el("span", "factor-val", r.display_value || `${Number(r.value).toFixed(1)}`));
      item.appendChild(top);
      const bg = el("div", "factor-bar-bg");
      const fill = el("div", "factor-bar-fill pos");
      fill.style.width = `${conditionFillPct(r.feature, r.value).toFixed(1)}%`;
      bg.appendChild(fill);
      item.appendChild(bg);
      list.appendChild(item);
    });
    wrap.appendChild(list);
    return wrap;
  }

  function buildOperatorStrip(tc, vf, tt, ulak, nearestTowers = []) {
    const wrap = el("div", "");
    wrap.appendChild(el("div", "section-heading", "Nearest Operator Towers"));
    const grid = el("div", "operator-strip");
    const byOp = {};
    (nearestTowers || []).forEach((t) => {
      if (t && t.operator) byOp[t.operator] = t;
    });
    const addOp = (keyName, displayName, km) => {
      const tower = byOp[keyName];
      // Always prefer exact distance to the clickable 4G/5G/ULAK tower so displayed km matches the map pin
      const distKm = tower && tower.dist_km != null ? tower.dist_km : km;
      const st = OPERATOR_STYLE[keyName] || OPERATOR_STYLE["Shared / ULAK"];
      const box = el("button", `op-pill${tower ? " clickable" : ""}`);
      box.type = "button";
      const head = el("div", "op-pill-head");
      head.appendChild(el("span", `op-dot ${st.dotCls}`));
      head.appendChild(el("span", "op-name", displayName));
      box.appendChild(head);
      box.appendChild(el("div", "op-dist", distKm != null ? `${distKm.toFixed(1)} km` : "–"));
      if (tower) {
        box.title = `Locate nearest ${displayName} tower on map`;
        box.addEventListener("click", async () => {
          const chk = document.getElementById("showTowers");
          if (chk && !chk.checked) {
            chk.checked = true;
            state.showTowers = true;
            document.getElementById("towerFilterRow").classList.remove("hidden");
          }
          await loadTowers();
          map.flyTo({
            center: [tower.lon, tower.lat],
            zoom: Math.max(map.getZoom(), 12.2),
            padding: { right: window.innerWidth >= 900 ? 420 : 0 },
            duration: 750,
          });
          openTowerPopover(tower);
        });
      }
      grid.appendChild(box);
    };
    addOp("Turkcell", "Turkcell", tc);
    addOp("Vodafone", "Vodafone", vf);
    addOp("Türk Telekom", "Türk Telekom", tt);
    addOp("Shared / ULAK", "ULAK", ulak);
    wrap.appendChild(grid);
    return wrap;
  }

  async function openSitePopup(h3Site) {
    state.selectedH3 = h3Site;
    state.selectedKind = "site";
    state.nearestTowers = [];
    renderLayers(false);
    renderTopSitesList();
    scheduleWorkspaceSave(200);

    showPopupShell("Recommended Expansion Site", `H3 Res-9: ${h3Site}`, [
      { text: "Loading Site Briefing", cls: "pill-navy" },
    ]);

    loadFacilityMarkers(h3Site);

    const qs = `budget=${state.budget}&k_ring=${state.sitingK}&use_cost=${state.useCost}&tier=${encodeURIComponent(state.sitingTier)}`;
    try {
      const r = await fetch(`${API}/api/sites/${encodeURIComponent(h3Site)}?${qs}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const s = await r.json();
      state.nearestTowers = s.nearest_operator_towers || [];
      if (state.showTowers) renderLayers(false);

      const isImpSite = s.tier === "improvement";
      const badges = [];
      if (s.rank) badges.push({ text: `Priority #${s.rank} of ${s.budget}`, cls: "pill-navy" });
      if (isImpSite) {
        const scTxt = s.improvement_score != null ? ` · ROI ${Math.round(s.improvement_score * 100)}/100` : "";
        badges.push({ text: `Improvement Tier${scTxt}`, cls: "pill-amber" });
      }
      badges.push({ text: s.suggested_action, cls: "pill-green" });

      const titleText = s.place_label
        ? `Near ${s.place_label}${s.province ? ` · ${s.province}` : ""}`
        : s.province
        ? `${s.province} · Expansion Site`
        : `Expansion Site ${s.h3}`;

      showPopupShell(
        titleText,
        `H3 Res-${s.resolution || 9}: ${s.h3} · ${s.lat.toFixed(3)}°N, ${s.lon.toFixed(3)}°E`,
        badges
      );

      const body = document.getElementById("popupContent");
      body.replaceChildren();

      const kpis = el("div", "kpi-grid");
      kpis.appendChild(
        buildKpiCard(
          "Nearest 4G/LTE Cell",
          s.nearest_lte_km != null ? `${s.nearest_lte_km.toFixed(1)} km` : "N/A",
          `${s.sites_5km} cell towers within 5 km`
        )
      );
      kpis.appendChild(
        buildKpiCard(
          "People Affected",
          Math.round(s.catchment_population).toLocaleString(),
          isImpSite
            ? "Upgrade target · own micro-block (0.11 km²)"
            : `${Math.round(s.catchment_underserved_pop).toLocaleString()} underserved · own micro-block (0.11 km²)`
        )
      );
      const sitePubCount = s.public_institutions_count || 0;
      const siteCommCount =
        s.commercial_hubs_count ??
        (s.nearby_facilities || []).filter((p) => p.category === "commercial").length;
      const siteTotalAnchors = Math.max(sitePubCount + siteCommCount, (s.nearby_facilities || []).length);
      const siteCivic = Math.max(sitePubCount - (s.schools_count || 0) - (s.health_facilities_count || 0), 0);
      const siteCommSub = siteCommCount > 0 ? ` · ${siteCommCount} banks/malls` : "";
      kpis.appendChild(
        buildKpiCard(
          siteCommCount > 0 ? "Public & Key Sites" : "Public Sites",
          `${siteTotalAnchors}`,
          `${s.schools_count} edu · ${s.health_facilities_count} health · ${siteCivic} civic${siteCommSub}`
        )
      );
      kpis.appendChild(
        buildKpiCard(
          "Rugged Terrain Cost",
          `${s.terrain_cost_weight.toFixed(2)}x`,
          `${s.terrain_cost_tier} · ${Math.round(s.elevation_m)} m, ${s.slope_deg.toFixed(1)}° slope`
        )
      );
      body.appendChild(kpis);

      const baseMbps =
        s.measured_download_kbps != null
          ? s.measured_download_kbps / 1000.0
          : s.mean_pred_download_kbps / 1000.0;
      const uplift = buildDeploymentImpactCard({
        h3Id: s.h3,
        isUnderserved: !isImpSite,
        status: isImpSite ? "improvement" : "underserved",
        currentMbps: baseMbps,
        measured: s.measured_download_kbps != null,
        fixedTests: s.fixed_tests || 0,
        kind: "site",
        improvementScore: s.improvement_score,
        improvementTier: s.improvement_tier,
      });
      if (uplift) body.appendChild(uplift);

      // Show distributed station cost analysis ONLY when an active simulation covers this priority hexagon
      const mergedSiteSim = state.mergedSimHexById[s.h3];
      if (mergedSiteSim && mergedSiteSim.sim && mergedSiteSim.sim.economics) {
        const econCard = buildEconomicsCard(mergedSiteSim.sim.economics, true, mergedSiteSim);
        if (econCard) body.appendChild(econCard);
      }

      body.appendChild(buildAreaFactorsSection(s.reasons, "Main Local Conditions"));
      body.appendChild(
        buildOperatorStrip(
          s.dist_turkcell_km,
          s.dist_vodafone_km,
          s.dist_turk_telekom_km,
          s.dist_ulak_km,
          s.nearest_operator_towers
        )
      );

      const footer = document.getElementById("popupFooter");
      const actionsRow = el("div", "popup-actions-row");
      const simCoversSite = Boolean(mergedSiteSim);
      const pdfLink = el(
        "a",
        "btn-primary",
        simCoversSite ? "📄 Hexagon Sim Effect & Cost PDF" : "📄 Priority Region Stats PDF"
      );
      pdfLink.href = buildReportPdfUrl(s.h3, "site");
      pdfLink.target = "_blank";
      pdfLink.rel = "noopener";

      const svBtn = el("button", "btn-secondary", "🧍 Street View");
      svBtn.type = "button";
      svBtn.addEventListener("click", () =>
        openStreetViewAt(s.lat, s.lon, s.place_name ? `${s.place_name}, ${s.province || ""}`.replace(/,\s*$/, "") : s.h3)
      );

      actionsRow.appendChild(pdfLink);
      actionsRow.appendChild(svBtn);
      footer.replaceChildren(actionsRow);
    } catch (err) {
      document.getElementById("popupContent").replaceChildren(
        el("div", "kpi-note", `Failed to load site details: ${err.message}`)
      );
    }
  }

  async function openZonePopup(h3Id) {
    state.selectedH3 = h3Id;
    state.selectedKind = "zone";
    state.nearestTowers = [];
    renderLayers(false);
    renderTopSitesList();
    scheduleWorkspaceSave(200);

    const cellRes = h3.getResolution(h3Id);
    showPopupShell("Hexagon Assessment", `H3 Res-${cellRes}: ${h3Id}`, [
      { text: "Loading Briefing", cls: "pill-navy" },
    ]);

    loadFacilityMarkers(h3Id);

    try {
      const r = await fetch(`${API}/api/zones/${encodeURIComponent(h3Id)}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const z = await r.json();
      state.nearestTowers = z.nearest_operator_towers || [];
      if (state.showTowers) renderLayers(false);

      const statusCls =
        z.status === "underserved"
          ? "pill-red"
          : z.status === "improvement"
          ? "pill-amber"
          : z.status === "served"
          ? "pill-green"
          : "pill-gray";

      const statusText = z.status === "improvement" ? "Potential Improvement" : z.status;
      const badges = [{ text: statusText, cls: statusCls }];

      const titleText = z.place_label
        ? `Near ${z.place_label}${z.province ? ` · ${z.province}` : ""}`
        : z.province
        ? `${z.province} · Area ${z.h3.slice(-6)}`
        : `Area ${z.h3}`;

      const sourceNote = z.measured ? `Direct Speedtest (${z.fixed_tests} tests)` : "Hybrid Spatial AI Estimate";
      const dispMbps =
        z.measured && z.fixed_download_kbps != null
          ? z.fixed_download_kbps / 1000.0
          : (z.pred_download_kbps || 0) / 1000.0;
      if (z.status === "served") {
        badges.push({ text: `${dispMbps.toFixed(1)} Mb/s · Above 10 Mb/s ITU Goal`, cls: "pill-green" });
      } else if (z.status === "improvement") {
        badges.push({ text: `${dispMbps.toFixed(1)} Mb/s · ≥10 Mb/s ITU · Upgrade ROI`, cls: "pill-amber" });
      }
      showPopupShell(
        titleText,
        `H3 Res-${z.resolution || cellRes}: ${z.h3} · ${dispMbps.toFixed(1)} Mb/s${z.measured ? " (Measured)" : " (Est.)"}`,
        badges
      );

      const body = document.getElementById("popupContent");
      body.replaceChildren();

      const isUnder = z.status === "underserved";
      const isImp = z.status === "improvement";
      const uplift = buildDeploymentImpactCard({
        h3Id: z.h3,
        isUnderserved: isUnder,
        status: z.status,
        currentMbps: dispMbps,
        measured: Boolean(z.measured),
        fixedTests: z.fixed_tests || 0,
        kind: "zone",
        p10Mbps: z.pred_p10_kbps != null ? z.pred_p10_kbps / 1000.0 : null,
        p90Mbps: z.pred_p90_kbps != null ? z.pred_p90_kbps / 1000.0 : null,
        underservedProb: z.underserved_prob != null ? Number(z.underserved_prob) : null,
        improvementScore: z.improvement_score != null ? Number(z.improvement_score) : null,
        improvementTier: z.improvement_tier || null,
        fastGapProb: z.fast_broadband_gap_prob != null ? Number(z.fast_broadband_gap_prob) : null,
      });

      const kpis = el("div", "kpi-grid");
      kpis.appendChild(
        buildKpiCard(
          "Nearest 4G/LTE Cell",
          z.dist_lte_km != null ? `${z.dist_lte_km.toFixed(1)} km` : "N/A",
          `${z.sites_5km ?? 0} cell towers within 5 km`
        )
      );
      const zRes = z.resolution || cellRes;
      const bldgSub = z.building_count != null ? ` · ${Number(z.building_count).toLocaleString()} buildings` : "";
      kpis.appendChild(
        buildKpiCard(
          "People Affected",
          Math.round(z.population || 0).toLocaleString(),
          `${zRes === 9 ? "Micro-Block (0.11 km²)" : `Res-${zRes} hex`}${bldgSub}`
        )
      );
      const zPubCount = z.public_institutions_count ?? 0;
      const zCommCount =
        z.commercial_hubs_count ??
        (z.nearby_facilities || []).filter((p) => p.category === "commercial").length;
      const zTotalAnchors = Math.max(zPubCount + zCommCount, (z.nearby_facilities || []).length);
      const zCivic = Math.max(zPubCount - (z.schools_count ?? 0) - (z.health_facilities_count ?? 0), 0);
      const zCommSub = zCommCount > 0 ? ` · ${zCommCount} banks/malls` : "";
      kpis.appendChild(
        buildKpiCard(
          zCommCount > 0 ? "Public & Key Sites" : "Public Sites",
          z.public_institutions_count != null || zCommCount > 0 || (z.nearby_facilities || []).length > 0
            ? `${zTotalAnchors}`
            : "0",
          `${z.schools_count ?? 0} edu · ${z.health_facilities_count ?? 0} health · ${zCivic} civic${zCommSub}`
        )
      );
      kpis.appendChild(
        buildKpiCard(
          "Rugged Terrain Cost",
          z.terrain_cost_weight != null ? `${z.terrain_cost_weight.toFixed(2)}x` : "1.00x",
          `${z.terrain_cost_tier || "Standard"}` +
            (z.slope_deg != null ? ` · ${z.slope_deg.toFixed(1)}° slope` : "")
        )
      );
      body.appendChild(kpis);

      // Unified vertical hierarchy: Current Regional Speed / Deployment Impact sits directly above Economics & Main Local Conditions
      if (uplift) body.appendChild(uplift);

      // Show distributed station cost share ONLY when an active simulation covers this hexagon
      const mergedZoneSim = state.mergedSimHexById[z.h3];
      if (mergedZoneSim && mergedZoneSim.sim && mergedZoneSim.sim.economics) {
        const econCard = buildEconomicsCard(mergedZoneSim.sim.economics, true, mergedZoneSim);
        if (econCard) body.appendChild(econCard);
      }

      body.appendChild(buildAreaFactorsSection(z.reasons, "Main Local Conditions"));
      body.appendChild(
        buildOperatorStrip(
          z.dist_turkcell_km,
          z.dist_vodafone_km,
          z.dist_turk_telekom_km,
          z.dist_ulak_km,
          z.nearest_operator_towers
        )
      );

      const [zLat, zLon] = h3.cellToLatLng(z.h3);
      const footer = document.getElementById("popupFooter");
      const actionsRow = el("div", "popup-actions-row");
      const simCoversZone = Boolean(mergedZoneSim);
      const pdfLink = el(
        "a",
        "btn-primary",
        simCoversZone ? "📄 Hexagon Sim Effect & Cost PDF" : "📄 Region Statistics PDF"
      );
      pdfLink.href = buildReportPdfUrl(z.h3, "zone");
      pdfLink.target = "_blank";
      pdfLink.rel = "noopener";

      const svBtn = el("button", "btn-secondary", "🧍 Street View");
      svBtn.type = "button";
      svBtn.addEventListener("click", () =>
        openStreetViewAt(zLat, zLon, z.place_name ? `${z.place_name}, ${z.province || ""}`.replace(/,\s*$/, "") : z.h3)
      );

      actionsRow.appendChild(pdfLink);
      actionsRow.appendChild(svBtn);
      const areaSizeTxt = (z.resolution || cellRes) === 9 ? "0.11 km² micro-block" : "0.74 km² hexagon";
      footer.replaceChildren(
        actionsRow,
        el("div", "popup-footnote", `Source: ${sourceNote} · Single-${areaSizeTxt} metrics`)
      );
    } catch (err) {
      document.getElementById("popupContent").replaceChildren(
        el("div", "kpi-note", `Failed to load area details: ${err.message}`)
      );
    }
  }

  // ---------- Interactive Deployment & Tower-Upgrade Simulator Studio ----------

  let simDeckClickTs = 0;

  function clearSimMarkers() {
    if (state.simModal.stationMarker) {
      state.simModal.stationMarker.remove();
      state.simModal.stationMarker = null;
    }
    state.simModal.towerMarkers.forEach((m) => m.remove());
    state.simModal.towerMarkers = [];
    (state.simModal.aiMarkers || []).forEach((m) => m.remove());
    state.simModal.aiMarkers = [];
  }

  function updateSimModeTabs() {
    const mode = state.simModal.mode;
    const view = state.simModal.viewMode;
    document.getElementById("simModeNewBtn").classList.toggle("active", mode === "new_site");
    document.getElementById("simModeUpgBtn").classList.toggle("active", mode === "upgrade_tower");
    document.getElementById("simViewAfterBtn").classList.toggle("active", view === "after");
    document.getElementById("simViewBeforeBtn").classList.toggle("active", view === "before");
    const waveBtn = document.getElementById("simWaveToggleBtn");
    if (waveBtn) waveBtn.classList.toggle("active", state.simModal.showWaves);
    const losBtn = document.getElementById("simNearbyLosToggleBtn");
    if (losBtn) losBtn.classList.toggle("active", state.simModal.showNearbyLos);
    document.getElementById("simMapHint").textContent =
      mode === "upgrade_tower"
        ? "Select an existing operator tower (4G/5G/3G/2G) or click 'Wave' to preview reach & LoS"
        : "Click map, drag purple pin, or click an AI ★ star to test terrain RF waves & reach";
  }

  function buildSimImpactReportUrl(simData) {
    if (!simData || !simData.station) return "#";
    const p = new URLSearchParams({
      target_h3: simData.target_h3 || simData.targetH3,
      mode: simData.mode,
      station_lat: String(simData.station.lat),
      station_lon: String(simData.station.lon),
      radius_k: String(state.simRadiusK || 10),
    });
    if (simData.station.operator) p.set("operator", simData.station.operator);
    if (simData.station.station_profile) p.set("station_profile", simData.station.station_profile);
    return `${API}/api/simulate/report.pdf?${p.toString()}`;
  }

  function buildLosProfileSvg(profilePts, losClear) {
    if (!Array.isArray(profilePts) || profilePts.length < 3) return null;
    const w = 360;
    const h = 76;
    const padL = 28;
    const padR = 8;
    const padT = 8;
    const padB = 16;
    const maxD = Math.max(profilePts[profilePts.length - 1].dist_km || 0.1, 0.1);
    const allZ = [];
    profilePts.forEach((p) => {
      allZ.push(p.terrain_m, p.beam_m, p.fresnel_low_m);
    });
    const minZ = Math.min(...allZ) - 12;
    const maxZ = Math.max(...allZ) + 12;
    const spanZ = Math.max(maxZ - minZ, 20);
    const xOf = (d) => padL + (d / maxD) * (w - padL - padR);
    const yOf = (z) => padT + (1 - (z - minZ) / spanZ) * (h - padT - padB);

    const terrainCoords = profilePts.map((p) => `${xOf(p.dist_km).toFixed(1)},${yOf(p.terrain_m).toFixed(1)}`).join(" ");
    const polyCoords = `${xOf(0).toFixed(1)},${(h - padB).toFixed(1)} ${terrainCoords} ${xOf(maxD).toFixed(1)},${(h - padB).toFixed(1)}`;
    const beamCoords = profilePts.map((p) => `${xOf(p.dist_km).toFixed(1)},${yOf(p.beam_m).toFixed(1)}`).join(" ");
    const fresCoords = profilePts.map((p) => `${xOf(p.dist_km).toFixed(1)},${yOf(p.fresnel_low_m).toFixed(1)}`).join(" ");
    const beamCol = losClear ? "#16a34a" : "#dc2626";

    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.style.width = "100%";
    svg.style.height = "74px";
    svg.style.display = "block";
    svg.innerHTML =
      `<polygon points="${polyCoords}" fill="rgba(100,116,139,0.28)" stroke="#64748b" stroke-width="1.3"/>` +
      `<polyline points="${fresCoords}" fill="none" stroke="#0284c7" stroke-width="1" stroke-dasharray="3,2"/>` +
      `<polyline points="${beamCoords}" fill="none" stroke="${beamCol}" stroke-width="1.8"/>` +
      `<text x="2" y="${padT + 8}" font-size="8" fill="#64748b">${Math.round(maxZ)}m</text>` +
      `<text x="2" y="${h - padB}" font-size="8" fill="#64748b">${Math.round(minZ)}m</text>` +
      `<text x="${padL}" y="${h - 3}" font-size="8" fill="#64748b">Station (0 km)</text>` +
      `<text x="${w - padR}" y="${h - 3}" text-anchor="end" font-size="8" fill="#64748b">Target (${maxD.toFixed(1)} km)</text>`;
    return svg;
  }

  function findFirstSymbolLayerIdFor(targetMap) {
    const style = targetMap && targetMap.getStyle();
    if (!style || !Array.isArray(style.layers)) return undefined;
    for (let i = 0; i < style.layers.length; i++) {
      if (style.layers[i].type === "symbol") return style.layers[i].id;
    }
    return undefined;
  }

  function syncSimBasemapButtons() {
    document.querySelectorAll(".sim-base-btn[data-basemap]").forEach((btn) => {
      const on = btn.dataset.basemap === state.simModal.basemap;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-pressed", String(on));
    });
  }

  function syncSimBasemap() {
    const sMap = state.simModal.map;
    if (!sMap) return;
    const style = sMap.getStyle();
    if (!style || !Array.isArray(style.layers)) {
      sMap.once("styledata", () => syncSimBasemap());
      return;
    }

    const mode = state.simModal.basemap || "2d";
    const clearLayers = ["sim-sat-labels", "sim-hillshade", "sim-sat-base"];
    clearLayers.forEach((id) => {
      if (sMap.getLayer(id)) sMap.removeLayer(id);
    });
    const clearSrcs = ["sim-esri-lbl", "sim-esri-sat", "sim-dem"];
    clearSrcs.forEach((id) => {
      if (sMap.getSource(id)) sMap.removeSource(id);
    });

    if (mode === "2d") {
      sMap.triggerRepaint();
      return;
    }

    if (mode === "terrain") {
      sMap.addSource("sim-dem", {
        type: "raster-dem",
        tiles: [AWS_TERRARIUM_DEM],
        encoding: "terrarium",
        tileSize: 256,
        minzoom: 3,
        maxzoom: 10,
      });
      const beforeId = findFirstSymbolLayerIdFor(sMap);
      sMap.addLayer(
        {
          id: "sim-hillshade",
          type: "hillshade",
          source: "sim-dem",
          paint:
            state.theme === "dark"
              ? {
                  "hillshade-exaggeration": 0.65,
                  "hillshade-shadow-color": "#020617",
                  "hillshade-highlight-color": "rgba(96, 165, 250, 0.24)",
                  "hillshade-accent-color": "#1e3a8a",
                  "hillshade-illumination-direction": 315,
                }
              : {
                  "hillshade-exaggeration": 0.68,
                  "hillshade-shadow-color": "#334155",
                  "hillshade-highlight-color": "rgba(255, 255, 255, 0.28)",
                  "hillshade-accent-color": "#475569",
                  "hillshade-illumination-direction": 315,
                },
        },
        beforeId
      );
      sMap.triggerRepaint();
      return;
    }

    // "earth": fast 2D Esri Satellite imagery + GPU hillshade relief + Esri place labels (no nightlights/hexes)
    sMap.addSource("sim-esri-sat", {
      type: "raster",
      tiles: [ESRI_SAT_TILES],
      tileSize: 256,
      maxzoom: 16,
    });
    sMap.addSource("sim-dem", {
      type: "raster-dem",
      tiles: [AWS_TERRARIUM_DEM],
      encoding: "terrarium",
      tileSize: 256,
      minzoom: 3,
      maxzoom: 10,
    });
    sMap.addSource("sim-esri-lbl", {
      type: "raster",
      tiles: [ESRI_LABELS_TILES],
      tileSize: 256,
      maxzoom: 16,
    });
    sMap.addLayer({
      id: "sim-sat-base",
      type: "raster",
      source: "sim-esri-sat",
      paint: { "raster-fade-duration": 120 },
    });
    sMap.addLayer({
      id: "sim-hillshade",
      type: "hillshade",
      source: "sim-dem",
      paint: {
        "hillshade-exaggeration": 0.38,
        "hillshade-shadow-color": "#020617",
        "hillshade-highlight-color": "rgba(255,255,255,0.16)",
      },
    });
    sMap.addLayer({
      id: "sim-sat-labels",
      type: "raster",
      source: "sim-esri-lbl",
      paint: { "raster-opacity": 0.88, "raster-fade-duration": 120 },
    });
    sMap.triggerRepaint();
  }

  function ensureSimMap(centerLon, centerLat) {
    if (state.simModal.map) {
      syncSimBasemapButtons();
      return;
    }
    const sMap = new maplibregl.Map({
      container: "simMap",
      style: BASEMAPS[state.theme],
      center: [centerLon, centerLat],
      zoom: 11.6,
      attributionControl: false,
      fadeDuration: 120,
    });
    sMap.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    const sOverlay = new deck.MapboxOverlay({ interleaved: false, layers: [] });
    sMap.addControl(sOverlay);

    sMap.on("style.load", () => {
      syncSimBasemap();
    });

    sMap.on("click", (e) => {
      if (Date.now() - simDeckClickTs < 140) return;
      if (!state.simModal.open || state.simModal.mode !== "new_site") return;
      state.simModal.stationLat = e.lngLat.lat;
      state.simModal.stationLon = e.lngLat.lng;
      state.simModal.operator = null;
      fetchAndRenderSimulation();
    });

    state.simModal.map = sMap;
    state.simModal.overlay = sOverlay;
    syncSimBasemapButtons();
  }

  function renderSimMapLayers() {
    const data = state.simModal.data;
    const sMap = state.simModal.map;
    const sOverlay = state.simModal.overlay;
    if (!data || !sMap || !sOverlay) return;

    const layers = [];

    // 1) Terrain-warped RF Signal Wave Contours (Weak -> Moderate -> Good -> Strong)
    const previewIdx = state.simModal.previewTowerIdx;
    const previewTower =
      previewIdx != null && data.candidate_towers && data.candidate_towers[previewIdx]
        ? data.candidate_towers[previewIdx]
        : null;
    const activeWaves =
      previewTower && previewTower.signal_waves && previewTower.signal_waves.contours
        ? previewTower.signal_waves.contours
        : data.signal_waves && data.signal_waves.contours
        ? data.signal_waves.contours
        : [];

    if (state.simModal.showWaves && activeWaves.length > 0) {
      layers.push(
        new deck.PolygonLayer({
          id: "sim-rf-waves",
          data: activeWaves,
          pickable: false,
          stroked: true,
          filled: true,
          getPolygon: (d) => d.polygon,
          getFillColor: (d) => (RF_WAVE_STYLE[d.tier] || RF_WAVE_STYLE.weak).fill,
          getLineColor: (d) => (RF_WAVE_STYLE[d.tier] || RF_WAVE_STYLE.weak).line,
          lineWidthMinPixels: 1.6,
          updateTriggers: {
            data: [data.station.lat, data.station.lon, data.station.station_profile, previewIdx, state.simModal.showWaves],
          },
        })
      );
    }

    // 2) Simulated Footprint Hexagons
    layers.push(
      new deck.H3HexagonLayer({
        id: "sim-footprint-hexes",
        data: data.hexes || [],
        pickable: true,
        extruded: false,
        getHexagon: (d) => d.h3,
        getFillColor: (d) => simHexColor(d, state.simModal.viewMode, state.simModal.selectedH3),
        getLineColor: (d) =>
          d.h3 === state.simModal.selectedH3
            ? [250, 204, 21, 255]
            : d.is_target
            ? [79, 70, 229, 255]
            : [255, 255, 255, 195],
        lineWidthMinPixels: 1.2,
        updateTriggers: {
          getFillColor: [state.theme, state.terrainMode, state.simModal.viewMode, state.simModal.selectedH3, data.station.lat, data.station.lon, data.mode, data.station.station_profile],
          getLineColor: [state.simModal.selectedH3, data.target_h3],
        },
        onClick: (info) => {
          if (!info.object) return false;
          simDeckClickTs = Date.now();
          state.simModal.selectedH3 = info.object.h3;
          if (state.simModal.mode === "new_site" && Array.isArray(info.coordinate)) {
            state.simModal.stationLat = info.coordinate[1];
            state.simModal.stationLon = info.coordinate[0];
            state.simModal.operator = null;
            state.simModal.previewTowerIdx = null;
            fetchAndRenderSimulation();
          } else {
            renderSimMapLayers();
            renderSimSidebar(data);
          }
          return true;
        },
      })
    );

    // 3) All Nearby Related Stations LoS Sightlines
    //    - In Build New Station mode: direct Station ↔ Proposed New Station Backhaul LoS
    //    - In Upgrade Existing Tower mode: Existing Tower → Target Hexagon Access LoS
    if (state.simModal.showNearbyLos && Array.isArray(data.candidate_towers) && data.candidate_towers.length > 0) {
      const isNewMode = data.mode === "new_site";
      const nearBeams = [];
      data.candidate_towers.forEach((t, idx) => {
        if (!isNewMode && t.is_simulated_relay) return;
        const hasBhField = t.backhaul_los_clear !== undefined && t.backhaul_los_clear !== null;
        const dst = isNewMode
          ? [data.station.lon, data.station.lat]
          : [data.target_lon, data.target_lat];
        const isClear = isNewMode
          ? (hasBhField ? Boolean(t.backhaul_los_clear) : Boolean(t.los_clear))
          : Boolean(t.los_clear);
        const color =
          idx === previewIdx
            ? [250, 204, 21, 245]
            : isNewMode && !hasBhField
            ? [148, 163, 184, 150]
            : isClear
            ? [34, 197, 94, 170]
            : !isNewMode && t.fresnel_clearance_pct > 20
            ? [245, 158, 11, 145]
            : [239, 68, 68, 130];
        nearBeams.push({
          src: [t.lon, t.lat],
          dst,
          color,
          width: idx === previewIdx ? 3.4 : isClear ? 2.1 : 1.5,
        });
      });
      if (nearBeams.length > 0) {
        layers.push(
          new deck.LineLayer({
            id: "sim-nearby-los-beams",
            data: nearBeams,
            pickable: false,
            getSourcePosition: (d) => d.src,
            getTargetPosition: (d) => d.dst,
            getColor: (d) => d.color,
            getWidth: (d) => d.width,
            widthUnits: "pixels",
          })
        );
      }
    }

    // 4) Primary Radio Line-of-Sight beam from active simulated station to target, selected neighbor & Backhaul Donor Station
    const beams = [];
    if (
      data.mode === "new_site" &&
      data.station.best_backhaul_lat != null &&
      data.station.best_backhaul_lon != null &&
      (data.station.best_backhaul_dist_km || 0) >= 0.03
    ) {
      beams.push({
        src: [data.station.lon, data.station.lat],
        dst: [data.station.best_backhaul_lon, data.station.best_backhaul_lat],
        color: data.station.backhaul_los_clear ? [6, 182, 212, 255] : [239, 68, 68, 240],
        width: 3.8,
      });
    }
    if (data.summary && data.summary.target_dist_km >= 0.12) {
      beams.push({
        src: [data.station.lon, data.station.lat],
        dst: [data.target_lon, data.target_lat],
        color: data.summary.target_los_clear ? [22, 163, 74, 245] : [220, 38, 38, 245],
        width: 3.8,
      });
    }
    const selObj = (data.hexes || []).find((h) => h.h3 === state.simModal.selectedH3);
    if (selObj && !selObj.is_target && selObj.dist_km >= 0.15) {
      beams.push({
        src: [data.station.lon, data.station.lat],
        dst: [selObj.lon, selObj.lat],
        color: selObj.los_clear ? [56, 189, 248, 220] : [248, 113, 113, 220],
        width: 2.2,
      });
    }
    if (beams.length > 0) {
      layers.push(
        new deck.LineLayer({
          id: "sim-los-beams",
          data: beams,
          pickable: false,
          getSourcePosition: (d) => d.src,
          getTargetPosition: (d) => d.dst,
          getColor: (d) => d.color,
          getWidth: (d) => d.width,
          widthUnits: "pixels",
        })
      );
    }

    // 5) Crisp outline around currently selected hex
    if (state.simModal.selectedH3) {
      layers.push(
        new deck.H3HexagonLayer({
          id: "sim-selected-outline",
          data: [{ h3: state.simModal.selectedH3 }],
          pickable: false,
          extruded: false,
          filled: false,
          stroked: true,
          getHexagon: (d) => d.h3,
          getLineColor: [250, 204, 21, 255],
          lineWidthMinPixels: 3,
        })
      );
    }

    sOverlay.setProps({ layers });

    // Rebuild candidate existing operator tower markers + active simulated relay markers + AI star markers + active station marker
    clearSimMarkers();
    const isUpg = data.mode === "upgrade_tower";
    (data.candidate_towers || []).forEach((t, idx) => {
      if (isUpg && t.is_simulated_relay) return;
      const isRelay = Boolean(t.is_simulated_relay);
      const isDonor =
        !isUpg &&
        Boolean(data.station.backhaul_los_clear) &&
        data.station.best_backhaul_lat != null &&
        data.station.best_backhaul_lon != null &&
        Math.abs(t.lat - data.station.best_backhaul_lat) < 0.0008 &&
        Math.abs(t.lon - data.station.best_backhaul_lon) < 0.0008;
      const isActiveTower =
        isUpg &&
        Math.abs(t.lat - data.station.lat) < 0.0006 &&
        Math.abs(t.lon - data.station.lon) < 0.0006 &&
        t.operator === data.station.operator;
      const isPreviewed = idx === state.simModal.previewTowerIdx;

      const wrap = document.createElement("div");
      wrap.style.width = isUpg ? "28px" : "24px";
      wrap.style.height = isUpg ? "28px" : "24px";
      wrap.style.display = "flex";
      wrap.style.alignItems = "center";
      wrap.style.justifyContent = "center";

      const st = OPERATOR_STYLE[t.operator] || OPERATOR_STYLE["Shared / ULAK"];
      const btn = document.createElement("button");
      btn.type = "button";
      const hasBhField = t.backhaul_los_clear !== undefined && t.backhaul_los_clear !== null;
      const bhDistTxt = Number(t.backhaul_dist_km || t.dist_km).toFixed(1);
      const bhStatusTxt = !hasBhField
        ? "Restart backend API for live BH LoS"
        : t.backhaul_los_clear
        ? "Clear BH LoS"
        : (t.backhaul_dist_km || 0) > 25.0
        ? "Out of 25 km BH range"
        : `${Math.round(t.backhaul_los_obstruction_m || 0)} m ridge`;
      const losTitle = isUpg
        ? `${t.dist_km.toFixed(1)} km · ${t.los_clear ? "Clear LoS" : `${Math.round(t.los_obstruction_m)} m ridge`} · ${Math.round(t.rsrp_dbm || -95)} dBm`
        : `Backhaul ${bhDistTxt} km to New Site · ${bhStatusTxt}${isDonor ? " [Connected Donor]" : ""}`;
      btn.title = `${isRelay ? "Active Simulated Relay" : t.operator} · ${t.station_type || t.radio} · ${losTitle}`;
      btn.style.width = isActiveTower || isPreviewed || isDonor ? "26px" : isUpg || isRelay ? "22px" : "18px";
      btn.style.height = isActiveTower || isPreviewed || isDonor ? "26px" : isUpg || isRelay ? "22px" : "18px";
      btn.style.borderRadius = "50%";
      btn.style.border = isPreviewed
        ? "3px solid #facc15"
        : isActiveTower
        ? "3px solid #4f46e5"
        : isDonor
        ? "3px solid #06b6d4"
        : isRelay
        ? "2px solid #67e8f9"
        : t.is_legacy
        ? "2px dashed #f59e0b"
        : "2px solid #ffffff";
      if (isRelay) {
        btn.textContent = "R";
        btn.style.background = "#0e7490";
        btn.style.color = "#ffffff";
        btn.style.fontSize = "11px";
        btn.style.fontWeight = "800";
        btn.style.lineHeight = "1";
      } else {
        btn.style.backgroundImage = `url("${st.iconUrl}")`;
        btn.style.backgroundSize = "cover";
      }
      btn.style.cursor = "pointer";
      btn.style.padding = "0";
      btn.style.boxShadow = isActiveTower || isPreviewed
        ? "0 0 0 4px rgba(79,70,229,0.4), 0 3px 10px rgba(0,0,0,0.45)"
        : "0 2px 6px rgba(0,0,0,0.35)";
      btn.style.opacity = isUpg || isPreviewed || isRelay ? "1" : "0.86";

      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        simDeckClickTs = Date.now();
        if (isRelay) {
          state.simModal.previewTowerIdx = isPreviewed ? null : idx;
          renderSimMapLayers();
          renderSimSidebar(data);
          return;
        }
        state.simModal.mode = "upgrade_tower";
        state.simModal.stationLat = t.lat;
        state.simModal.stationLon = t.lon;
        state.simModal.operator = t.operator;
        state.simModal.stationProfile = t.is_legacy ? "upgrade_3g_to_45g" : "upgrade_4g_ca_5g";
        state.simModal.previewTowerIdx = null;
        state.simModal.hasFitBounds = false;
        const impactPdfEl = document.getElementById("simImpactPdfLink");
        if (impactPdfEl) impactPdfEl.href = "#";
        updateSimModeTabs();
        fetchAndRenderSimulation();
      });

      wrap.appendChild(btn);
      const m = new maplibregl.Marker({ element: wrap, anchor: "center" })
        .setLngLat([t.lon, t.lat])
        .addTo(sMap);
      state.simModal.towerMarkers.push(m);
    });

    // Plot AI-Recommended Greenfield Star Pins (AI #1, #2, #3)
    const aiRec = state.simModal.aiRec;
    if (aiRec && Array.isArray(aiRec.recommended_new_sites)) {
      aiRec.recommended_new_sites.forEach((opt) => {
        const star = document.createElement("button");
        star.type = "button";
        star.textContent = `★${opt.rank}`;
        star.title = `AI Recommended Site #${opt.rank}: ${opt.label} (${opt.total_capex_display} · ${opt.newly_served_hexes} underserved + ${opt.improvement_upgraded_hexes} improvement)`;
        star.style.border = "2px solid #ffffff";
        star.style.background = opt.rank === 1 ? "#eab308" : "#0284c7";
        star.style.color = opt.rank === 1 ? "#0f172a" : "#ffffff";
        star.style.borderRadius = "999px";
        star.style.padding = "2px 6px";
        star.style.fontSize = "10px";
        star.style.fontWeight = "800";
        star.style.cursor = "pointer";
        star.style.boxShadow = "0 2px 8px rgba(0,0,0,0.45)";
        star.addEventListener("click", (ev) => {
          ev.stopPropagation();
          simDeckClickTs = Date.now();
          state.simModal.mode = "new_site";
          state.simModal.stationLat = opt.lat;
          state.simModal.stationLon = opt.lon;
          state.simModal.operator = null;
          state.simModal.stationProfile = opt.station_profile;
          state.simModal.previewTowerIdx = null;
          updateSimModeTabs();
          fetchAndRenderSimulation();
        });
        const am = new maplibregl.Marker({ element: star, anchor: "center" })
          .setLngLat([opt.lon, opt.lat])
          .addTo(sMap);
        state.simModal.aiMarkers.push(am);
      });
    }

    // Active station pin (draggable in Build New Station mode; fixed indicator in Upgrade mode)
    const pinMarker = new maplibregl.Marker({
      color: "#4f46e5",
      draggable: !isUpg,
    })
      .setLngLat([data.station.lon, data.station.lat])
      .addTo(sMap);
    if (!isUpg) {
      pinMarker.on("dragend", () => {
        const ll = pinMarker.getLngLat();
        state.simModal.stationLat = ll.lat;
        state.simModal.stationLon = ll.lng;
        state.simModal.operator = null;
        state.simModal.previewTowerIdx = null;
        fetchAndRenderSimulation();
      });
    }
    state.simModal.stationMarker = pinMarker;

    if (!state.simModal.hasFitBounds) {
      const lons = [data.station.lon, data.target_lon];
      const lats = [data.station.lat, data.target_lat];
      (data.hexes || []).forEach((h) => {
        lons.push(h.lon);
        lats.push(h.lat);
      });
      const minLon = Math.min(...lons);
      const maxLon = Math.max(...lons);
      const minLat = Math.min(...lats);
      const maxLat = Math.max(...lats);
      if (Number.isFinite(minLon) && maxLon > minLon && maxLat > minLat) {
        sMap.fitBounds(
          [
            [minLon, minLat],
            [maxLon, maxLat],
          ],
          { padding: 48, maxZoom: 12.6, duration: 350 }
        );
      } else {
        sMap.jumpTo({ center: [data.target_lon, data.target_lat], zoom: 12.0 });
      }
      state.simModal.hasFitBounds = true;
    }
  }

  function signalTierLabel(tier) {
    const mapLbl = {
      strong: "Strong",
      good: "Good",
      moderate: "Moderate",
      weak: "Weak",
      blocked: "Blocked",
    };
    return mapLbl[tier] || tier || "Good";
  }

  function renderSimSidebar(data) {
    const container = document.getElementById("simSideContent");
    container.replaceChildren();
    if (!data) return;

    const sum = data.summary;
    const st = data.station;
    const simPreviewObj = {
      mode: data.mode,
      targetH3: data.target_h3,
      station: data.station,
    };

    // 1. Separate AI Station-Placement & Upgrade Advisor Card
    const aiCard = el("div", "sim-ai-card");
    const aiRec = state.simModal.aiRec;
    if (!aiRec) {
      const head = el("div", "sim-ai-head");
      head.appendChild(el("span", "", "🤖 AI Placement & Upgrade Advisor"));
      head.appendChild(el("span", "sim-ai-conf", "Analyzing…"));
      aiCard.appendChild(head);
      aiCard.appendChild(
        el(
          "div",
          "sim-ai-rationale",
          "Evaluating surrounding underserved, improvement & priority micro-blocks plus nearby 4G/5G/3G/2G masts…"
        )
      );
    } else {
      const head = el("div", "sim-ai-head");
      head.appendChild(
        el("span", "", `🤖 AI Advisor · ${aiRec.short_badge || aiRec.recommended_action}`)
      );
      head.appendChild(
        el(
          "span",
          "sim-ai-conf",
          `${Math.round(aiRec.confidence_pct || 80)}% conf`
        )
      );
      aiCard.appendChild(head);
      aiCard.appendChild(el("div", "sim-ai-rationale", aiRec.headline || ""));
      if (aiRec.rationale) {
        aiCard.appendChild(el("div", "kpi-note", aiRec.rationale));
      }
      const ctx = aiRec.cluster_context || {};
      const ctxParts = [];
      if (ctx.underserved_hexes != null) ctxParts.push(`${ctx.underserved_hexes} underserved`);
      if (ctx.improvement_hexes != null) ctxParts.push(`${ctx.improvement_hexes} improvement`);
      if (ctx.priority_sites_nearby != null) ctxParts.push(`${ctx.priority_sites_nearby} priority sites`);
      if (aiRec.capex_savings_vs_alt_usd > 0) {
        ctxParts.push(`Est. savings ${aiRec.capex_savings_display} vs alt`);
      }
      if (ctxParts.length) {
        aiCard.appendChild(el("div", "kpi-note", `Cluster context: ${ctxParts.join(" · ")}`));
      }

      const picks = el("div", "sim-ai-picks");
      (aiRec.recommended_new_sites || []).forEach((opt) => {
        const bhTag = opt.backhaul_los_clear ? "✓ BH LoS" : "⚠ No BH";
        const b = el(
          "button",
          "sim-ai-pick-btn",
          `★ AI #${opt.rank} New (${opt.total_capex_display} · ${bhTag})`
        );
        b.type = "button";
        const bhDetail = opt.backhaul_los_clear
          ? `${opt.backhaul_link_type || "Backhaul Clear LoS"} -> ${opt.best_backhaul_label || "Existing Station"} (${Number(opt.best_backhaul_dist_km || 0).toFixed(1)} km · ${opt.backhaul_connected_count || 1} linked)`
          : `No single-hop Backhaul LoS (${Math.round(opt.best_backhaul_obstruction_m || 0)} m ridge)`;
        b.title = `${opt.label} · ${opt.station_profile_label} · ${opt.dist_to_target_km.toFixed(1)} km · ${bhDetail} · ${opt.newly_served_hexes} underserved + ${opt.improvement_upgraded_hexes} improvement`;
        b.addEventListener("click", () => {
          state.simModal.mode = "new_site";
          state.simModal.stationLat = opt.lat;
          state.simModal.stationLon = opt.lon;
          state.simModal.operator = null;
          state.simModal.stationProfile = opt.station_profile;
          state.simModal.previewTowerIdx = null;
          state.simModal.hasFitBounds = false;
          updateSimModeTabs();
          fetchAndRenderSimulation();
        });
        picks.appendChild(b);
      });
      if (aiRec.best_upgrade_option) {
        const u = aiRec.best_upgrade_option;
        const ub = el(
          "button",
          "sim-ai-pick-btn best-upg",
          `⚡ Best Upgrade: ${u.operator || "Tower"} (${u.total_capex_display})`
        );
        ub.type = "button";
        ub.title = `${u.label} · ${u.station_type || u.radio || ""} · ${u.dist_to_target_km.toFixed(1)} km · ${u.target_los_clear ? "Clear LoS" : `${Math.round(u.target_los_obstruction_m)} m ridge`}`;
        ub.addEventListener("click", () => {
          state.simModal.mode = "upgrade_tower";
          state.simModal.stationLat = u.lat;
          state.simModal.stationLon = u.lon;
          state.simModal.operator = u.operator;
          state.simModal.stationProfile = u.station_profile;
          state.simModal.previewTowerIdx = null;
          state.simModal.hasFitBounds = false;
          updateSimModeTabs();
          fetchAndRenderSimulation();
        });
        picks.appendChild(ub);
      }
      if (picks.childElementCount > 0) aiCard.appendChild(picks);
    }
    container.appendChild(aiCard);

    // 2. Station Type & Communication Profile Selector
    const profiles = (data.station_profiles || []).filter((p) =>
      data.mode === "upgrade_tower" ? p.is_upgrade : !p.is_upgrade
    );
    if (profiles.length > 0) {
      const pWrap = el("div", "sim-profile-bar");
      pWrap.appendChild(el("div", "section-heading", "Station Type & Radio Profile"));
      const selEl = document.createElement("select");
      selEl.id = "simProfileSelect";
      selEl.className = "sim-profile-select";
      profiles.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.key;
        opt.textContent = `${p.label} · ${Math.round(p.freq_mhz)} MHz · ${Math.round(p.mast_height_m)}m · ≤${p.max_radius_km.toFixed(1)} km`;
        if (p.key === st.station_profile) opt.selected = true;
        selEl.appendChild(opt);
      });
      selEl.addEventListener("change", (ev) => {
        state.simModal.stationProfile = ev.target.value;
        state.simModal.previewTowerIdx = null;
        fetchAndRenderSimulation();
      });
      pWrap.appendChild(selEl);
      container.appendChild(pWrap);
    }

    // 3. Target Village Speed, RF Signal & LoS Hero
    const hero = el("div", "sim-hero");
    const heroTop = el("div", "sim-hero-top");
    heroTop.appendChild(el("span", "", `Target: ${data.target_label}`));
    const pillsWrap = el("div", "");
    pillsWrap.style.display = "inline-flex";
    pillsWrap.style.gap = "5px";
    pillsWrap.appendChild(
      el(
        "span",
        `sim-signal-pill ${sum.target_signal_tier || "good"}`,
        `${signalTierLabel(sum.target_signal_tier)} (${Math.round(sum.target_rsrp_dbm || -85)} dBm)`
      )
    );
    pillsWrap.appendChild(
      el(
        "span",
        `sim-los-pill ${sum.target_los_clear ? "sim-los-ok" : "sim-los-blk"}`,
        sum.target_los_clear ? "Clear LoS" : `${Math.round(sum.target_los_obstruction_m)} m Ridge`
      )
    );
    heroTop.appendChild(pillsWrap);
    hero.appendChild(heroTop);
    hero.appendChild(
      el(
        "div",
        "sim-hero-speeds",
        `${sum.target_before_mbps.toFixed(1)} → ${sum.target_after_mbps.toFixed(1)} Mb/s (+${sum.target_uplift_mbps.toFixed(1)})`
      )
    );
    const elevSign = sum.target_elev_diff_m >= 0 ? "+" : "";
    const exchTxt = st.nearest_exchange_km != null ? ` · Exchange ${st.nearest_exchange_km.toFixed(1)} km` : "";
    hero.appendChild(
      el(
        "div",
        "kpi-note",
        `${st.label} · ${sum.target_dist_km.toFixed(2)} km · ΔElev ${elevSign}${Math.round(sum.target_elev_diff_m || 0)} m · Fresnel ${Math.round(sum.target_fresnel_clearance_pct || 100)}%${exchTxt}`
      )
    );
    if (data.mode === "new_site") {
      const bhRow = el("div", "sim-hero-top");
      bhRow.style.marginTop = "2px";
      const hasStationBh = st.backhaul_los_clear !== undefined && st.backhaul_los_clear !== null && st.backhaul_link_type != null;
      if (!hasStationBh) {
        bhRow.appendChild(
          el("span", "", "⚠ Backend server needs restart (stop & re-run uvicorn) to compute live 30 m DEM Backhaul LoS.")
        );
        bhRow.appendChild(el("span", "sim-los-pill sim-los-blk", "Restart API"));
      } else {
        const bhOk = Boolean(st.backhaul_los_clear);
        const bhPrefix = st.best_backhaul_is_simulated ? "🔗 Relay Backhaul" : "Network Backhaul";
        const bhMsg = bhOk
          ? `${bhPrefix}: ${st.backhaul_link_type || "Clear LoS"} → ${st.best_backhaul_label || "Existing Station"} (${Number(st.best_backhaul_dist_km || 0).toFixed(1)} km)`
          : `⚠ No Backhaul LoS to Existing Network (${Math.round(st.best_backhaul_obstruction_m || 0)} m ridge to ${st.best_backhaul_label || "nearest station"})`;
        bhRow.appendChild(el("span", "", bhMsg));
        bhRow.appendChild(
          el(
            "span",
            `sim-los-pill ${bhOk ? "sim-los-ok" : "sim-los-blk"}`,
            bhOk ? `✓ ${st.backhaul_connected_count || 1} Linked` : "Unconnected"
          )
        );
      }
      hero.appendChild(bhRow);
    }
    container.appendChild(hero);

    // 4. RF Signal Wave Reach Strip + 30 m DEM LoS Elevation Cross-Section
    const sigStrip = el("div", "sim-signal-strip");
    const addSigBox = (val, lbl) => {
      const box = el("div", "sim-sig-box");
      box.appendChild(el("b", "", val));
      box.appendChild(el("span", "", lbl));
      sigStrip.appendChild(box);
    };
    addSigBox(String(sum.signal_strong_hexes || 0), "Strong");
    addSigBox(String(sum.signal_good_hexes || 0), "Good");
    addSigBox(String(sum.signal_moderate_hexes || 0), "Moderate");
    addSigBox(`${Number(st.max_reach_km || 0).toFixed(1)} km`, `Reach (${Math.round(st.ridge_shadow_pct || 0)}% shd)`);
    container.appendChild(sigStrip);

    const losSvg = buildLosProfileSvg(data.los_profile, sum.target_los_clear);
    if (losSvg) {
      const chartWrap = el("div", "sim-los-chart-wrap");
      const chartTitle = el("div", "sim-los-chart-title");
      chartTitle.appendChild(el("span", "", "30 m Copernicus DEM Terrain & 1st Fresnel LoS Profile"));
      chartTitle.appendChild(
        el("span", "", `${Math.round(st.freq_mhz || 800)} MHz · ${Math.round(st.mast_height_m || 35)}m mast`)
      );
      chartWrap.appendChild(chartTitle);
      chartWrap.appendChild(losSvg);
      container.appendChild(chartWrap);
    }

    // 5. Nearby Related Stations — Backhaul LoS to Proposed New Site (new_site) or Access LoS to Target (upgrade_tower)
    const isNewMode = data.mode === "new_site";
    const allCands = data.candidate_towers || [];
    const visibleCands = allCands
      .map((t, idx) => ({ t, idx }))
      .filter(({ t }) => isNewMode || !t.is_simulated_relay);
    container.appendChild(
      el(
        "div",
        "section-heading",
        isNewMode
          ? `Nearby Stations — Backhaul LoS to New Site (${visibleCands.length})`
          : `Nearby Related Stations — LoS & Reach (${visibleCands.length})`
      )
    );
    const tList = el("div", "sim-tower-list");
    if (!visibleCands.length) {
      tList.appendChild(
        el("div", "kpi-note", "No nearby operator towers or active simulated relays found within range.")
      );
    } else {
      visibleCands.forEach(({ t, idx }) => {
        const isRelay = Boolean(t.is_simulated_relay);
        const isAct =
          data.mode === "upgrade_tower" &&
          Math.abs(t.lat - st.lat) < 0.0006 &&
          Math.abs(t.lon - st.lon) < 0.0006 &&
          t.operator === st.operator;
        const isPrev = state.simModal.previewTowerIdx === idx;

        const card = el("div", `sim-station-card${isAct || isPrev ? " active" : ""}`);
        const top = el("div", "sim-station-top");
        const left = el("div", "");
        if (isRelay) {
          const rDot = el("span", "");
          rDot.style.display = "inline-block";
          rDot.style.width = "8px";
          rDot.style.height = "8px";
          rDot.style.borderRadius = "50%";
          rDot.style.background = "#06b6d4";
          rDot.style.marginRight = "5px";
          left.appendChild(rDot);
          left.appendChild(el("strong", "", "🔗 Active Sim Relay"));
          left.appendChild(el("span", "", ` · ${t.station_type || "Simulated Station"}`));
        } else {
          const opSt = OPERATOR_STYLE[t.operator] || OPERATOR_STYLE["Shared / ULAK"];
          const dot = el("span", `op-dot ${opSt.dotCls}`);
          dot.style.marginRight = "5px";
          left.appendChild(dot);
          left.appendChild(el("strong", "", t.operator));
          left.appendChild(el("span", "", ` · ${t.station_type || t.radio}${t.is_legacy ? " [Legacy]" : ""}`));
        }
        top.appendChild(left);

        const rightPills = el("div", "");
        rightPills.style.display = "inline-flex";
        rightPills.style.gap = "4px";
        if (isNewMode) {
          const hasBhField = t.backhaul_los_clear !== undefined && t.backhaul_los_clear !== null;
          const isDonor =
            Boolean(st.backhaul_los_clear) &&
            st.best_backhaul_lat != null &&
            st.best_backhaul_lon != null &&
            Math.abs(t.lat - st.best_backhaul_lat) < 0.0008 &&
            Math.abs(t.lon - st.best_backhaul_lon) < 0.0008;
          if (!hasBhField) {
            rightPills.appendChild(el("span", "sim-los-pill", "Restart API"));
          } else if (t.backhaul_los_clear) {
            rightPills.appendChild(
              el(
                "span",
                "sim-los-pill sim-los-ok",
                `${isDonor ? "★ " : "✓ "}BH LoS (${Number(t.backhaul_dist_km || t.dist_km).toFixed(1)} km)`
              )
            );
          } else {
            const obsM = Math.round(t.backhaul_los_obstruction_m || 0);
            const blkTxt =
              (t.backhaul_dist_km || 0) > 25.0
                ? `BH >25 km`
                : obsM > 0
                ? `BH ${obsM}m ridge`
                : `BH Blocked`;
            rightPills.appendChild(el("span", "sim-los-pill sim-los-blk", blkTxt));
          }
        } else {
          rightPills.appendChild(
            el("span", `sim-signal-pill ${t.signal_tier || "good"}`, `${Math.round(t.rsrp_dbm || -95)} dBm`)
          );
          rightPills.appendChild(
            el(
              "span",
              `sim-los-pill ${t.los_clear ? "sim-los-ok" : "sim-los-blk"}`,
              t.los_clear ? "Clear LoS" : `${Math.round(t.los_obstruction_m)}m ridge`
            )
          );
        }
        top.appendChild(rightPills);
        card.appendChild(top);

        const dElevSign = (t.elev_diff_m || 0) >= 0 ? "+" : "";
        const metaText = isNewMode
          ? `To New Site: ${Number(t.backhaul_dist_km || t.dist_km).toFixed(1)} km · Mast ~${Math.round(t.est_height_m || 32)} m · To Hex: ${t.dist_km.toFixed(1)} km · Reach ~${Number(t.max_reach_km || 5.5).toFixed(1)} km`
          : `${t.dist_km.toFixed(1)} km · Reach ~${Number(t.max_reach_km || 5.5).toFixed(1)} km · Mast ~${Math.round(t.est_height_m || 30)} m · ΔElev ${dElevSign}${Math.round(t.elev_diff_m || 0)} m · Fresnel ${Math.round(t.fresnel_clearance_pct || 100)}%`;
        card.appendChild(el("div", "sim-station-meta", metaText));

        const actions = el("div", "sim-station-actions");
        if (t.signal_waves && Array.isArray(t.signal_waves.contours) && t.signal_waves.contours.length > 0) {
          const waveBtn = el(
            "button",
            `sim-mini-btn${isPrev ? " active" : ""}`,
            isPrev ? "🌊 Showing Wave" : "🌊 Preview Wave"
          );
          waveBtn.type = "button";
          waveBtn.addEventListener("click", () => {
            state.simModal.previewTowerIdx = isPrev ? null : idx;
            state.simModal.showWaves = true;
            updateSimModeTabs();
            renderSimMapLayers();
            renderSimSidebar(data);
          });
          actions.appendChild(waveBtn);
        }

        if (!isRelay) {
          const upgBtn = el(
            "button",
            `sim-mini-btn${isAct ? " active" : ""}`,
            isAct ? "✓ Active Upgrade" : t.is_legacy ? "⚡ Upgrade Legacy Mast" : "⚡ Simulate Upgrade"
          );
          upgBtn.type = "button";
          upgBtn.addEventListener("click", () => {
            state.simModal.mode = "upgrade_tower";
            state.simModal.stationLat = t.lat;
            state.simModal.stationLon = t.lon;
            state.simModal.operator = t.operator;
            state.simModal.stationProfile = t.is_legacy ? "upgrade_3g_to_45g" : "upgrade_4g_ca_5g";
            state.simModal.previewTowerIdx = null;
            state.simModal.hasFitBounds = false;
            updateSimModeTabs();
            fetchAndRenderSimulation();
          });
          actions.appendChild(upgBtn);
        }
        if (actions.childNodes.length > 0) card.appendChild(actions);
        tList.appendChild(card);
      });
    }
    container.appendChild(tList);

    // Update cumulative General Simulation Report PDF link next to Apply button
    const impactPdfEl = document.getElementById("simImpactPdfLink");
    if (impactPdfEl) impactPdfEl.href = buildSimImpactReportUrl(data);

    // 6. Footprint Impact KPI Grid (covers underserved + improvement + priority sites + total CAPEX)
    const unitWord = (sum.resolution || 9) === 9 ? "blocks" : "hexes";
    const kpiGrid = el("div", "sim-kpi-grid");
    kpiGrid.appendChild(
      buildKpiCard(
        "Lifted ≥10 Mb/s",
        `${sum.newly_served_hexes} ${unitWord}`,
        `of ${sum.underserved_before} under · +${sum.improvement_upgraded_hexes || 0} improve · ITU ${Math.round(sum.itu_compliance_before_pct || 0)}%→${Math.round(sum.itu_compliance_after_pct || 0)}%`
      )
    );
    kpiGrid.appendChild(
      buildKpiCard(
        "Residents & Buildings",
        Math.round(sum.residents_newly_above_10mbps).toLocaleString(),
        `${(sum.total_buildings_impacted || 0).toLocaleString()} bldgs · ${Math.round(sum.total_population_impacted).toLocaleString()} boosted`
      )
    );
    kpiGrid.appendChild(
      buildKpiCard(
        "Priority & Served",
        `${sum.served_boosted_hexes} boosted`,
        `${sum.priority_sites_covered || 0} priority · ${sum.improved_underserved_hexes} partial · ${sum.ridge_blocked_hexes} blocked`
      )
    );
    kpiGrid.appendChild(
      buildKpiCard(
        data.mode === "upgrade_tower" ? "Total Upgrade CAPEX" : "Total Station CAPEX",
        data.economics ? data.economics.total_capex_display : "N/A",
        data.economics
          ? `Distributed across ${sum.affected_hexes} ${unitWord} · ${data.economics.cost_per_household_display}/hh`
          : "Planning estimate"
      )
    );
    container.appendChild(kpiGrid);

    // 7. Inspected Footprint Hexagon Card (with Proportional Distributed Cost Share & Hexagon Simulation Effect PDF!)
    const hexes = data.hexes || [];
    const sel =
      hexes.find((h) => h.h3 === state.simModal.selectedH3) ||
      hexes.find((h) => h.is_target) ||
      hexes[0];
    if (sel) {
      const selCard = el("div", "sim-selected-hex-card");
      const top = el("div", "sim-hero-top");
      top.appendChild(
        el(
          "strong",
          "",
          `${sel.is_target ? "★ Target: " : "Neighbor: "}${sel.place_name || sel.h3}`
        )
      );
      top.appendChild(el("span", `sim-hex-badge ${sel.impact_class}`, impactClassLabel(sel.impact_class)));
      selCard.appendChild(top);

      selCard.appendChild(
        el(
          "div",
          "",
          `Speed: ${sel.before_mbps.toFixed(1)} → ${sel.after_mbps.toFixed(1)} Mb/s (+${sel.uplift_mbps.toFixed(1)} Mb/s) · ${Math.round(sel.rsrp_dbm || -85)} dBm (${signalTierLabel(sel.signal_tier)}) · ${sel.dist_km.toFixed(2)} km`
        )
      );
      selCard.appendChild(
        el(
          "div",
          "kpi-note",
          `Hexagon Cost Share: ${sel.allocated_capex_display || "$0"} (${Number(sel.allocated_cost_share_pct || 0).toFixed(1)}% of total) · ${Math.round(sel.population).toLocaleString()} res · ${(sel.building_count || 0).toLocaleString()} bldgs`
        )
      );

      const selPdf = el("a", "btn-secondary", "📄 Hexagon Simulation Effect & Cost PDF");
      const selKind = sel.is_target && state.simModal.targetKind === "site" ? "site" : "zone";
      selPdf.href = buildReportPdfUrl(sel.h3, selKind, simPreviewObj);
      selPdf.target = "_blank";
      selPdf.rel = "noopener";
      selCard.appendChild(selPdf);
      container.appendChild(selCard);
    }

    // 8. Affected Footprint Hexagons List (Target + Underserved + Boosted Served Neighbors)
    container.appendChild(
      el("div", "section-heading", `Affected Footprint (${hexes.length} inhabited blocks)`)
    );
    const rankOrder = {
      newly_served: 0,
      improved_underserved: 1,
      served_boosted: 2,
      ridge_blocked: 3,
      unchanged: 4,
    };
    const sorted = [...hexes].sort((a, b) => {
      if (a.is_target !== b.is_target) return a.is_target ? -1 : 1;
      const ra = rankOrder[a.impact_class] ?? 5;
      const rb = rankOrder[b.impact_class] ?? 5;
      if (ra !== rb) return ra - rb;
      return b.uplift_mbps - a.uplift_mbps;
    });

    const hList = el("div", "sim-hex-list");
    sorted.slice(0, 28).forEach((h) => {
      const row = el("button", `sim-hex-row${h.h3 === state.simModal.selectedH3 ? " active" : ""}`);
      row.type = "button";
      const lbl = `${h.is_target ? "★ " : ""}${h.place_name || h.h3.slice(-6)} · ${h.dist_km.toFixed(1)} km · ${h.allocated_capex_display || "$0"}`;
      row.appendChild(el("span", "", lbl));
      const right = el("div", "");
      right.style.display = "inline-flex";
      right.style.alignItems = "center";
      right.style.gap = "6px";
      right.appendChild(el("span", "", `${h.before_mbps.toFixed(1)}→${h.after_mbps.toFixed(1)}`));
      right.appendChild(el("span", `sim-hex-badge ${h.impact_class}`, impactClassLabel(h.impact_class)));
      row.appendChild(right);
      row.addEventListener("click", () => {
        state.simModal.selectedH3 = h.h3;
        renderSimMapLayers();
        renderSimSidebar(data);
      });
      hList.appendChild(row);
    });
    container.appendChild(hList);
  }

  function buildActiveRelayStationsParam() {
    const relays = (state.activeSimulations || [])
      .filter((sim) => sim && sim.station && sim.id !== state.simModal.editingSimId)
      .slice(0, 32)
      .map((sim) => ({
        lat: Number(sim.station.lat),
        lon: Number(sim.station.lon),
        label: String(sim.targetLabel || sim.station.label || "Simulated Station").slice(0, 48),
        mode: sim.mode || "new_site",
        backhaul_los_clear: sim.mode === "upgrade_tower" ? true : sim.station.backhaul_los_clear !== false,
      }));
    return relays.length > 0 ? JSON.stringify(relays) : null;
  }

  async function fetchPlacementRecommendation(targetH3) {
    if (!targetH3) return;
    if (state.simModal.aiAbort) state.simModal.aiAbort.abort();
    const ctrl = new AbortController();
    state.simModal.aiAbort = ctrl;
    try {
      const recParams = new URLSearchParams({
        target_h3: targetH3,
        radius_k: String(state.simRadiusK || 10),
      });
      const activeRelays = buildActiveRelayStationsParam();
      if (activeRelays) recParams.set("active_stations", activeRelays);
      const r = await fetch(`${API}/api/simulate/recommend?${recParams.toString()}`, {
        signal: ctrl.signal,
      });
      if (!r.ok) return;
      const rec = await r.json();
      if (ctrl.signal.aborted || state.simModal.targetH3 !== targetH3) return;
      state.simModal.aiRec = rec;
      if (state.simModal.data) {
        renderSimMapLayers();
        renderSimSidebar(state.simModal.data);
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
    }
  }

  async function fetchAndRenderSimulation() {
    if (!state.simModal.targetH3) return;
    if (state.simModal.abort) state.simModal.abort.abort();
    const ctrl = new AbortController();
    state.simModal.abort = ctrl;

    const params = new URLSearchParams({
      target_h3: state.simModal.targetH3,
      mode: state.simModal.mode,
      radius_k: String(state.simRadiusK || 10),
    });
    if (state.simModal.stationLat != null && state.simModal.stationLon != null) {
      params.set("station_lat", Number(state.simModal.stationLat).toFixed(6));
      params.set("station_lon", Number(state.simModal.stationLon).toFixed(6));
    }
    if (state.simModal.operator) {
      params.set("operator", state.simModal.operator);
    }
    if (state.simModal.stationProfile) {
      params.set("station_profile", state.simModal.stationProfile);
    }
    const activeRelays = buildActiveRelayStationsParam();
    if (activeRelays) {
      params.set("active_stations", activeRelays);
    }

    document.getElementById("simSubtitle").textContent = "Computing RF wave propagation & Copernicus DEM Line-of-Sight…";
    try {
      const r = await fetch(`${API}/api/simulate?${params.toString()}`, { signal: ctrl.signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      if (ctrl.signal.aborted) return;

      state.simModal.data = data;
      state.simModal.stationLat = data.station.lat;
      state.simModal.stationLon = data.station.lon;
      state.simModal.operator = data.station.operator || null;
      state.simModal.stationProfile = data.station.station_profile || null;
      if (!state.simModal.selectedH3 || !(data.hexes || []).some((h) => h.h3 === state.simModal.selectedH3)) {
        state.simModal.selectedH3 = data.target_h3;
      }

      document.getElementById("simTitle").textContent =
        data.mode === "upgrade_tower"
          ? `Tower Upgrade Simulator · ${data.target_label}`
          : `New Station Simulator · ${data.target_label}`;
      document.getElementById("simSubtitle").textContent =
        `${data.station.label} · ${data.summary.affected_hexes} blocks modeled · ${data.summary.newly_served_hexes} lifted ≥10 Mb/s · Max Reach ${Number(data.station.max_reach_km || 0).toFixed(1)} km`;

      ensureSimMap(data.target_lon, data.target_lat);
      requestAnimationFrame(() => {
        if (state.simModal.map) state.simModal.map.resize();
        renderSimMapLayers();
      });
      renderSimSidebar(data);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      document.getElementById("simSideContent").replaceChildren(
        el("div", "kpi-note", `Simulation error: ${err.message}`)
      );
    }
  }

  function openSimulatorModal(targetH3, targetKind = "zone", editSimId = null, initialOpts = null) {
    state.simModal.open = true;
    state.simModal.editingSimId = null;
    state.simModal.data = null;
    state.simModal.aiRec = null;
    state.simModal.previewTowerIdx = null;
    state.simModal.targetH3 = targetH3;
    state.simModal.targetKind = targetKind;
    state.simModal.selectedH3 = targetH3;
    state.simModal.viewMode = "after";
    state.simModal.hasFitBounds = false;

    const existing = editSimId
      ? state.activeSimulations.find((s) => s.id === editSimId)
      : null;

    if (existing) {
      state.simModal.editingSimId = existing.id;
      state.simModal.mode = existing.mode;
      state.simModal.stationLat = existing.station.lat;
      state.simModal.stationLon = existing.station.lon;
      state.simModal.operator = existing.station.operator || null;
      state.simModal.stationProfile = existing.station.station_profile || null;
    } else if (initialOpts && typeof initialOpts === "object") {
      state.simModal.mode = initialOpts.mode || "new_site";
      state.simModal.stationLat = initialOpts.stationLat ?? null;
      state.simModal.stationLon = initialOpts.stationLon ?? null;
      state.simModal.operator = initialOpts.operator || null;
      state.simModal.stationProfile = initialOpts.stationProfile || null;
    } else {
      state.simModal.mode = "new_site";
      state.simModal.stationLat = null;
      state.simModal.stationLon = null;
      state.simModal.operator = null;
      state.simModal.stationProfile = null;
    }

    const applyBtn = document.getElementById("applySimBtn");
    const deapplyBtn = document.getElementById("deapplySimBtn");
    if (existing) {
      applyBtn.textContent = "Update Simulation on Map & Reports";
      deapplyBtn.textContent = "✕ Remove This Simulation";
      deapplyBtn.classList.remove("hidden");
    } else if (state.activeSimulations.length > 0) {
      applyBtn.textContent = "+ Add Simulation to Map & Reports";
      deapplyBtn.textContent = `✕ Clear All (${state.activeSimulations.length})`;
      deapplyBtn.classList.remove("hidden");
    } else {
      applyBtn.textContent = "Apply to Map & Reports";
      deapplyBtn.textContent = "✕ Remove Simulation";
      deapplyBtn.classList.add("hidden");
    }

    const impactPdfEl = document.getElementById("simImpactPdfLink");
    if (impactPdfEl) impactPdfEl.href = "#";
    updateSimModeTabs();
    document.getElementById("simSideContent").replaceChildren(
      el("div", "kpi-note", "Computing RF signal waves, Copernicus DEM Line-of-Sight & AI Placement Advisor…")
    );
    document.getElementById("simulatorModal").classList.remove("hidden");
    fetchAndRenderSimulation();
    fetchPlacementRecommendation(targetH3);
  }

  function closeSimulatorModal() {
    state.simModal.open = false;
    state.simModal.editingSimId = null;
    if (state.simModal.abort) {
      state.simModal.abort.abort();
      state.simModal.abort = null;
    }
    if (state.simModal.aiAbort) {
      state.simModal.aiAbort.abort();
      state.simModal.aiAbort = null;
    }
    document.getElementById("simulatorModal").classList.add("hidden");
  }

  function focusAllSimulations() {
    if (!state.activeSimulations.length) return;
    if (state.activeSimulations.length === 1) {
      const s = state.activeSimulations[0];
      map.flyTo({ center: [s.station.lon, s.station.lat], zoom: Math.max(map.getZoom(), 11.4), duration: 750 });
      return;
    }
    const lons = [];
    const lats = [];
    state.mergedSimHexList.forEach((h) => {
      lons.push(h.lon);
      lats.push(h.lat);
    });
    state.activeSimulations.forEach((s) => {
      lons.push(s.station.lon);
      lats.push(s.station.lat);
    });
    const minLon = Math.min(...lons);
    const maxLon = Math.max(...lons);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    if (Number.isFinite(minLon) && maxLon > minLon && maxLat > minLat) {
      map.fitBounds(
        [
          [minLon, minLat],
          [maxLon, maxLat],
        ],
        { padding: { top: 90, bottom: 60, left: 370, right: 80 }, maxZoom: 12.2, duration: 750 }
      );
    }
  }

  function updateActiveSimBanner() {
    const banner = document.getElementById("activeSimBanner");
    const txt = document.getElementById("activeSimText");
    const editBtn = document.getElementById("editActiveSimBtn");
    const clearBtn = document.getElementById("clearActiveSimBtn");
    const count = state.activeSimulations.length;
    if (count === 0) {
      banner.classList.add("hidden");
      return;
    }

    let newlyServed = 0;
    let resNewlyServed = 0;
    for (let i = 0; i < state.mergedSimHexList.length; i++) {
      const h = state.mergedSimHexList[i];
      if (h.impact_class === "newly_served") {
        newlyServed += 1;
        resNewlyServed += Number(h.population || 0);
      }
    }

    const pdfBtn = document.getElementById("portfolioPdfBtn");
    if (count === 1) {
      const sim = state.activeSimulations[0];
      const modeLbl =
        sim.mode === "upgrade_tower"
          ? `Upgrade ${sim.station.operator || "Tower"}`
          : sim.station.station_type || "New 4.5G/5G Station";
      txt.textContent =
        `1 Simulation Active · ${modeLbl} (${sim.targetLabel}) · ` +
        `${newlyServed} lifted ≥10 Mb/s · ${Math.round(resNewlyServed).toLocaleString()} res.`;
      if (pdfBtn) pdfBtn.textContent = "📄 General Simulation PDF";
      editBtn.textContent = "Edit Simulator";
      clearBtn.textContent = "✕ Remove";
    } else {
      txt.textContent =
        `${count} Simulations Active · ${state.mergedSimHexList.length.toLocaleString()} sim areas · ` +
        `${newlyServed} ≥10 Mb/s (${Math.round(resNewlyServed).toLocaleString()} res.)`;
      if (pdfBtn) pdfBtn.textContent = `📄 Portfolio Simulation PDF (${count})`;
      editBtn.textContent = "Focus All";
      clearBtn.textContent = `✕ Clear All (${count})`;
    }
    banner.classList.remove("hidden");
  }

  function refreshCurrentPopup() {
    if (!state.selectedH3) return;
    if (state.selectedKind === "site") openSitePopup(state.selectedH3);
    else openZonePopup(state.selectedH3);
  }

  function applyActiveSimulation() {
    const data = state.simModal.data;
    if (!data) return;
    const hexById = {};
    (data.hexes || []).forEach((h) => {
      hexById[h.h3] = h;
    });
    const simId =
      state.simModal.editingSimId ||
      `sim-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const record = {
      id: simId,
      mode: data.mode,
      targetH3: data.target_h3,
      targetLat: data.target_lat,
      targetLon: data.target_lon,
      targetKind: state.simModal.targetKind,
      targetLabel: data.target_label,
      radiusK: state.simRadiusK || 10,
      station: data.station,
      summary: data.summary,
      economics: data.economics,
      hexes: data.hexes || [],
      hexById,
    };
    const idx = state.activeSimulations.findIndex((s) => s.id === simId);
    if (idx >= 0) {
      state.activeSimulations[idx] = record;
    } else {
      state.activeSimulations.push(record);
    }
    rebuildMergedSimulations();
    closeSimulatorModal();
    updateActiveSimBanner();
    renderLayers(true);
    refreshCurrentPopup();
    scheduleWorkspaceSave(0);
  }

  function removeSimulationById(simId) {
    state.activeSimulations = state.activeSimulations.filter((s) => s.id !== simId);
    rebuildMergedSimulations();
    updateActiveSimBanner();
    renderLayers(true);
    refreshCurrentPopup();
    scheduleWorkspaceSave(0);
  }

  async function openPortfolioImpactPdf() {
    if (!state.activeSimulations.length) return;
    if (state.activeSimulations.length === 1) {
      window.open(buildSimImpactReportUrl(state.activeSimulations[0]), "_blank", "noopener");
      return;
    }
    const btn = document.getElementById("portfolioPdfBtn");
    const prevTxt = btn.textContent;
    btn.textContent = "Generating PDF…";
    btn.disabled = true;
    try {
      const payload = {
        stations: state.activeSimulations.map((s) => ({
          target_h3: s.targetH3,
          mode: s.mode,
          station_lat: s.station.lat,
          station_lon: s.station.lon,
          operator: s.station.operator || null,
          station_profile: s.station.station_profile || null,
          radius_k: state.simRadiusK || 10,
        })),
      };
      const r = await fetch(`${API}/api/simulate/portfolio-report.pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      window.open(url, "_blank", "noopener");
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (err) {
      alert(`Could not generate Portfolio Impact PDF: ${err.message}`);
    } finally {
      btn.textContent = prevTxt;
      btn.disabled = false;
    }
  }

  function clearAllSimulations() {
    state.activeSimulations = [];
    rebuildMergedSimulations();
    updateActiveSimBanner();
    renderLayers(true);
    refreshCurrentPopup();
    scheduleWorkspaceSave(0);
  }

  // ---------- Persistent Workspace Auto-Save & Boot Restoration ----------

  function buildWorkspaceSnapshot(includeHexes = true) {
    const center = map ? map.getCenter() : null;
    const zoom = map ? map.getZoom() : null;
    const mapView =
      center && Number.isFinite(center.lng) && Number.isFinite(center.lat) && Number.isFinite(zoom)
        ? {
            lng: Number(center.lng.toFixed(5)),
            lat: Number(center.lat.toFixed(5)),
            zoom: Number(zoom.toFixed(2)),
          }
        : null;

    return {
      version: 1,
      updated_at: Date.now(),
      settings: {
        theme: state.theme,
        terrainMode: Boolean(state.terrainMode),
        satelliteMode: Boolean(state.satelliteMode),
        nightlightsMode: Boolean(state.nightlightsMode),
        satShowHexes: Boolean(state.satShowHexes),
        allLayersActive: Boolean(state.allLayersActive),
        activeLayers: Array.from(state.activeLayers),
        sitingTier: state.sitingTier,
        province: state.province,
        showSites: Boolean(state.showSites),
        showTowers: Boolean(state.showTowers),
        includeLegacyTowers: Boolean(state.includeLegacyTowers),
        operatorFilter: state.operatorFilter,
        showTelecomInfra: Boolean(state.showTelecomInfra),
        infraFilter: state.infraFilter,
        budget: state.budget,
        useCost: Boolean(state.useCost),
        siteSearch: state.siteSearch,
        controlsCollapsed: Boolean(state.controlsCollapsed),
        selectedH3: state.selectedH3 || null,
        selectedKind: state.selectedKind || null,
        mapView,
        simModal: {
          basemap: state.simModal.basemap || "2d",
          showWaves: Boolean(state.simModal.showWaves),
          showNearbyLos: Boolean(state.simModal.showNearbyLos),
        },
      },
      active_simulations: (state.activeSimulations || []).map((s) => ({
        id: s.id,
        mode: s.mode,
        targetH3: s.targetH3,
        targetLat: s.targetLat,
        targetLon: s.targetLon,
        targetKind: s.targetKind || "zone",
        targetLabel: s.targetLabel || "",
        radiusK: s.radiusK || state.simRadiusK || 10,
        station: s.station,
        summary: s.summary,
        economics: s.economics,
        hexes: includeHexes ? s.hexes || [] : [],
      })),
    };
  }

  function persistWorkspaceNow(useBeacon = false) {
    if (state.isRestoringWorkspace) return;
    if (state.workspaceSaveTimer) {
      clearTimeout(state.workspaceSaveTimer);
      state.workspaceSaveTimer = null;
    }

    const fullSnap = buildWorkspaceSnapshot(true);
    const fullJson = JSON.stringify(fullSnap);

    // 1) Mirror into browser localStorage (gracefully trim hexes only if >5 MB browser quota is hit)
    try {
      localStorage.setItem("gapmap_theme", state.theme);
      localStorage.setItem(WORKSPACE_STORAGE_KEY, fullJson);
    } catch {
      try {
        const compactSnap = buildWorkspaceSnapshot(false);
        localStorage.setItem(WORKSPACE_STORAGE_KEY, JSON.stringify(compactSnap));
      } catch {
        // Ignore storage quota errors in private browsing
      }
    }

    // 2) Persist full snapshot atomically on the backend disk so it survives browser clears & app relaunches
    try {
      const url = `${API}/api/workspace-state`;
      if (useBeacon && typeof navigator !== "undefined" && typeof navigator.sendBeacon === "function") {
        navigator.sendBeacon(url, new Blob([fullJson], { type: "application/json" }));
      } else {
        fetch(url, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: fullJson,
          keepalive: fullJson.length < 60_000,
        }).catch(() => {});
      }
    } catch {
      // Ignore transient offline save errors
    }
  }

  function scheduleWorkspaceSave(delayMs = 250) {
    if (state.isRestoringWorkspace) return;
    if (state.workspaceSaveTimer) {
      clearTimeout(state.workspaceSaveTimer);
      state.workspaceSaveTimer = null;
    }
    if (delayMs <= 0) {
      persistWorkspaceNow(false);
      return;
    }
    state.workspaceSaveTimer = setTimeout(() => {
      state.workspaceSaveTimer = null;
      persistWorkspaceNow(false);
    }, delayMs);
  }

  async function rehydrateSavedSimulations(rawSims) {
    if (!Array.isArray(rawSims) || rawSims.length === 0) return [];
    const restored = [];
    for (let i = 0; i < rawSims.length; i++) {
      const rec = rawSims[i];
      if (!rec || !rec.targetH3 || !rec.station) continue;
      if (Array.isArray(rec.hexes) && rec.hexes.length > 0 && rec.summary && rec.economics) {
        const hexById = {};
        for (let j = 0; j < rec.hexes.length; j++) {
          hexById[rec.hexes[j].h3] = rec.hexes[j];
        }
        restored.push({
          id: rec.id || `sim-${Date.now()}-${i}`,
          mode: rec.mode || "new_site",
          targetH3: rec.targetH3,
          targetLat: rec.targetLat,
          targetLon: rec.targetLon,
          targetKind: rec.targetKind || "zone",
          targetLabel: rec.targetLabel || "",
          radiusK: rec.radiusK || state.simRadiusK || 10,
          station: rec.station,
          summary: rec.summary,
          economics: rec.economics,
          hexes: rec.hexes,
          hexById,
        });
      } else {
        // Fallback: sequentially re-simulate compact entries so multi-hop relay chains stay intact
        try {
          const p = new URLSearchParams({
            target_h3: rec.targetH3,
            mode: rec.mode || "new_site",
            radius_k: String(rec.radiusK || state.simRadiusK || 10),
          });
          if (rec.station.lat != null && rec.station.lon != null) {
            p.set("station_lat", Number(rec.station.lat).toFixed(6));
            p.set("station_lon", Number(rec.station.lon).toFixed(6));
          }
          if (rec.station.operator) p.set("operator", rec.station.operator);
          if (rec.station.station_profile) p.set("station_profile", rec.station.station_profile);
          if (restored.length > 0) {
            p.set(
              "active_stations",
              JSON.stringify(
                restored.map((prev) => ({
                  lat: Number(prev.station.lat),
                  lon: Number(prev.station.lon),
                  label: String(prev.targetLabel || prev.station.label || "Simulated Station").slice(0, 48),
                  mode: prev.mode || "new_site",
                  backhaul_los_clear:
                    prev.mode === "upgrade_tower" ? true : prev.station.backhaul_los_clear !== false,
                }))
              )
            );
          }
          const r = await fetch(`${API}/api/simulate?${p.toString()}`);
          if (!r.ok) continue;
          const d = await r.json();
          const hexById = {};
          (d.hexes || []).forEach((h) => {
            hexById[h.h3] = h;
          });
          restored.push({
            id: rec.id || `sim-${Date.now()}-${i}`,
            mode: d.mode,
            targetH3: d.target_h3,
            targetLat: d.target_lat,
            targetLon: d.target_lon,
            targetKind: rec.targetKind || "zone",
            targetLabel: d.target_label,
            radiusK: rec.radiusK || state.simRadiusK || 10,
            station: d.station,
            summary: d.summary,
            economics: d.economics,
            hexes: d.hexes || [],
            hexById,
          });
        } catch {
          // Skip invalid or unreachable simulation record
        }
      }
    }
    return restored;
  }

  async function restoreWorkspaceState() {
    let serverWs = null;
    try {
      const r = await fetch(`${API}/api/workspace-state`);
      if (r.ok) {
        const body = await r.json();
        if (body && body.exists) serverWs = body;
      }
    } catch {
      // Fall back cleanly to localStorage if backend endpoint unavailable
    }

    const localWs = readLocalWorkspace();
    const serverTs = serverWs ? Number(serverWs.updated_at || 0) : -1;
    const localTs = localWs ? Number(localWs.updated_at || 0) : -1;
    const chosen = serverWs && serverTs >= localTs ? serverWs : localWs;
    const needsServerBackfill = Boolean(localWs && (!serverWs || localTs > serverTs));

    if (!chosen || typeof chosen !== "object") {
      return { restoredSelection: null, needsServerBackfill: false };
    }

    const s = chosen.settings && typeof chosen.settings === "object" ? chosen.settings : {};

    // 1) Map & visual modes (set BEFORE applyTheme so style.load mounts the right overlays)
    state.satelliteMode = Boolean(s.satelliteMode);
    state.terrainMode = state.satelliteMode ? false : Boolean(s.terrainMode);
    state.nightlightsMode = state.satelliteMode ? Boolean(s.nightlightsMode) : false;
    state.satShowHexes = s.satShowHexes !== false;

    const desiredTheme = s.theme === "dark" || s.theme === "light" ? s.theme : state.theme;
    if (desiredTheme !== state.theme) {
      applyTheme(desiredTheme, true);
    } else {
      applyTheme(desiredTheme, false);
    }

    if (state.terrainBtn) {
      state.terrainBtn.classList.toggle("active", state.terrainMode);
      state.terrainBtn.setAttribute("aria-pressed", String(state.terrainMode));
    }
    syncSatelliteTopControls();
    updateResolutionPill(false);

    // 2) Coverage layer filters
    if (typeof s.allLayersActive === "boolean") {
      state.allLayersActive = s.allLayersActive;
    }
    if (Array.isArray(s.activeLayers)) {
      state.activeLayers = new Set(s.activeLayers.filter((k) => typeof k === "string"));
      if (!state.allLayersActive && state.activeLayers.size === 0) {
        state.allLayersActive = true;
      }
    }
    syncCoverageFilterButtons();

    // 3) Siting tier, budget, cost toggle, site search, province
    if (s.sitingTier === "improvement" || s.sitingTier === "underserved") {
      state.sitingTier = s.sitingTier;
      document.querySelectorAll(".tier-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.tier === state.sitingTier);
      });
    }

    if (typeof s.budget === "number") {
      const bIdx = BUDGET_TIERS.indexOf(s.budget);
      const safeIdx = bIdx >= 0 ? bIdx : 0;
      state.budget = BUDGET_TIERS[safeIdx];
      document.getElementById("budgetSlider").value = String(safeIdx);
      document.getElementById("budgetBadge").textContent = `${state.budget} sites`;
      updateSliderTicks(safeIdx);
    }

    if (typeof s.useCost === "boolean") {
      state.useCost = s.useCost;
      const costEl = document.getElementById("useCostToggle");
      if (costEl) costEl.checked = state.useCost;
    }

    if (typeof s.siteSearch === "string") {
      state.siteSearch = s.siteSearch;
      const searchEl = document.getElementById("siteSearchInput");
      if (searchEl) searchEl.value = state.siteSearch;
    }

    if (typeof s.province === "string") {
      state.province = s.province;
    }

    // 4) Overlay switches & chips (Sites, Towers, Legacy 3G/2G, Telecom Infra)
    if (typeof s.showSites === "boolean") {
      state.showSites = s.showSites;
      const chk = document.getElementById("showSites");
      if (chk) chk.checked = state.showSites;
    }
    if (typeof s.operatorFilter === "string") {
      state.operatorFilter = s.operatorFilter;
      document.querySelectorAll(".op-chip[data-op]").forEach((b) => {
        b.classList.toggle("active", b.dataset.op === state.operatorFilter);
      });
    }
    if (typeof s.includeLegacyTowers === "boolean") {
      state.includeLegacyTowers = s.includeLegacyTowers;
      const leg = document.getElementById("legacyTowersChip");
      if (leg) {
        leg.classList.toggle("active", state.includeLegacyTowers);
        leg.setAttribute("aria-pressed", String(state.includeLegacyTowers));
      }
    }
    if (typeof s.showTowers === "boolean") {
      state.showTowers = s.showTowers;
      const chk = document.getElementById("showTowers");
      if (chk) chk.checked = state.showTowers;
      document.getElementById("towerFilterRow").classList.toggle("hidden", !state.showTowers);
    }
    if (typeof s.infraFilter === "string") {
      state.infraFilter = s.infraFilter;
      document.querySelectorAll(".infra-chip[data-cat]").forEach((b) => {
        b.classList.toggle("active", b.dataset.cat === state.infraFilter);
      });
    }
    if (typeof s.showTelecomInfra === "boolean") {
      state.showTelecomInfra = s.showTelecomInfra;
      const chk = document.getElementById("showTelecomInfra");
      if (chk) chk.checked = state.showTelecomInfra;
      document.getElementById("infraFilterRow").classList.toggle("hidden", !state.showTelecomInfra);
    }

    // 5) Controls drawer state & simulator preferences
    if (typeof s.controlsCollapsed === "boolean") {
      state.controlsCollapsed = s.controlsCollapsed;
      document.getElementById("controlsDrawer").classList.toggle("hidden", state.controlsCollapsed);
      document.getElementById("expandControlsBtn").classList.toggle("hidden", !state.controlsCollapsed);
    }
    if (s.simModal && typeof s.simModal === "object") {
      if (s.simModal.basemap === "2d" || s.simModal.basemap === "terrain" || s.simModal.basemap === "earth") {
        state.simModal.basemap = s.simModal.basemap;
      }
      if (typeof s.simModal.showWaves === "boolean") state.simModal.showWaves = s.simModal.showWaves;
      if (typeof s.simModal.showNearbyLos === "boolean") state.simModal.showNearbyLos = s.simModal.showNearbyLos;
      syncSimBasemapButtons();
    }

    // 6) Restore exact saved camera viewport if available
    const mv = validMapView(s.mapView);
    if (mv && map) {
      map.jumpTo({ center: [mv.lng, mv.lat], zoom: mv.zoom });
    }

    // 7) Mount Terrain / Satellite overlays immediately if style already loaded (otherwise style.load mounts them)
    if (map && map.isStyleLoaded()) {
      if (state.satelliteMode) {
        syncSatelliteLayers();
        syncSatellite3dHexLayer();
      } else {
        if (state.terrainMode) syncTerrainLayers();
        syncRes9TileLayer();
      }
    }

    // 8) Restore all applied simulations (exact location, backhaul link, relay chain & improvements)
    const rawSims = Array.isArray(chosen.active_simulations) ? chosen.active_simulations : [];
    state.activeSimulations = await rehydrateSavedSimulations(rawSims);
    rebuildMergedSimulations();
    updateActiveSimBanner();

    const restoredSelection =
      s.selectedH3 && typeof s.selectedH3 === "string"
        ? { h3: s.selectedH3, kind: s.selectedKind === "site" ? "site" : "zone" }
        : null;

    return { restoredSelection, needsServerBackfill };
  }

  // ---------- Slider-Only Budget Planner ----------

  function updateSliderTicks(idx) {
    document.querySelectorAll(".slider-labels span").forEach((sp) => {
      sp.classList.toggle("active-tier", Number(sp.dataset.tier) === idx);
    });
  }

  function setBudgetByIndex(idx) {
    const safeIdx = Math.max(0, Math.min(BUDGET_TIERS.length - 1, Number(idx) || 0));
    state.budget = BUDGET_TIERS[safeIdx];
    document.getElementById("budgetSlider").value = String(safeIdx);
    document.getElementById("budgetBadge").textContent = `${state.budget} sites`;
    updateSliderTicks(safeIdx);
    loadSites();
    scheduleWorkspaceSave(150);
  }

  async function loadSites() {
    const sumEl = document.getElementById("sitingSummary");
    const isImp = state.sitingTier === "improvement";
    sumEl.textContent = isImp
      ? `Computing top ${state.budget} Potential Improvement Zones…`
      : `Computing top ${state.budget} underserved priority areas…`;
    try {
      const r = await fetch(
        `${API}/api/sites?budget=${state.budget}&k_ring=${state.sitingK}&use_cost=${state.useCost}&tier=${encodeURIComponent(state.sitingTier)}`
      );
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const payload = await r.json();
      state.siteData = payload.sites || [];
      const schoolSites = state.siteData.filter((s) => (s.schools_count || 0) > 0).length;
      const totalSchools = state.siteData.reduce((acc, s) => acc + (s.schools_count || 0), 0);
      const tierLabel = isImp ? "improvement zones (10–25 Mb/s)" : "priority areas (<10 Mb/s)";
      sumEl.textContent =
        `${state.siteData.length} ${tierLabel} (${schoolSites} with schools · ${totalSchools} schools) capture ` +
        `${(payload.covered_share * 100).toFixed(1)}% of tier demand` +
        (state.useCost ? " (terrain & cost balanced)." : ".");
      document.getElementById("cntSites").textContent = state.siteData.length.toLocaleString();
      renderLayers(false);
      renderTopSitesList();
    } catch (err) {
      sumEl.textContent = `Siting unavailable: ${err.message}`;
    }
  }

  async function loadProvinces() {
    try {
      const r = await fetch(`${API}/api/provinces`);
      if (!r.ok) return;
      const provs = await r.json();
      const sel = document.getElementById("provinceSelect");
      provs.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = p;
        sel.appendChild(opt);
      });
    } catch {
      // Optional dropdown
    }
  }

  async function loadClientConfig() {
    try {
      const r = await fetch(`${API}/api/config`);
      if (!r.ok) return;
      const cfg = await r.json();
      if (typeof cfg.siting_coverage_k === "number") state.sitingK = cfg.siting_coverage_k;
      if (typeof cfg.default_sim_radius_k === "number") state.simRadiusK = cfg.default_sim_radius_k;
      if (cfg.google_maps_embed_key) state.googleMapsEmbedKey = cfg.google_maps_embed_key;
    } catch {
      // Fallback defaults
    }
  }

  async function loadNationalCounts() {
    try {
      const q = state.province ? `?province=${encodeURIComponent(state.province)}` : "";
      const r = await fetch(`${API}/api/counts${q}`);
      if (!r.ok) return;
      state.nationalCounts = await r.json();
      if (!state.vectorMode) recomputeFilteredHexes();
    } catch {
      // Optional counts refresh
    }
  }

  async function flyToProvince(provName) {
    if (!provName) {
      map.flyTo({ center: [35.2, 39.0], zoom: 5.3, duration: 750 });
      return;
    }
    try {
      const r = await fetch(
        `${API}/api/hexes?province=${encodeURIComponent(provName)}&include_uninhabited=false&limit=1000`
      );
      if (!r.ok) return;
      const matches = await r.json();
      if (!matches.length) return;
      let sumLat = 0;
      let sumLon = 0;
      const step = Math.max(1, Math.floor(matches.length / 80));
      let count = 0;
      for (let i = 0; i < matches.length; i += step) {
        const [la, lo] = h3.cellToLatLng(matches[i].h3);
        sumLat += la;
        sumLon += lo;
        count += 1;
      }
      map.flyTo({ center: [sumLon / count, sumLat / count], zoom: 9.4, duration: 850 });
    } catch {
      // Ignore transient province lookup errors
    }
  }

  async function init() {
    updateSliderTicks(0);
    updateResolutionPill(false);
    state.isRestoringWorkspace = true;
    try {
      await loadClientConfig();
      const { restoredSelection, needsServerBackfill } = await restoreWorkspaceState();
      await loadNationalCounts();
      if (state.satelliteMode) {
        if (map.isStyleLoaded()) syncSatelliteLayers();
      } else {
        if (state.terrainMode && map.isStyleLoaded()) syncTerrainLayers();
        syncRes9TileLayer();
      }
      renderLayers(true);
      const bootTasks = [loadProvinces(), loadSites()];
      if (state.showTowers) bootTasks.push(loadTowers(true));
      if (state.showTelecomInfra) bootTasks.push(loadTelecomInfra());
      await Promise.all(bootTasks);

      if (state.province) {
        const sel = document.getElementById("provinceSelect");
        if (sel) sel.value = state.province;
      }
      refreshViewportHexes();
      renderLayers(true);
      renderTopSitesList();

      if (restoredSelection && restoredSelection.h3) {
        if (restoredSelection.kind === "site") openSitePopup(restoredSelection.h3);
        else openZonePopup(restoredSelection.h3);
      }

      state.isRestoringWorkspace = false;
      if (needsServerBackfill) {
        persistWorkspaceNow(false);
      }
    } catch (err) {
      state.isRestoringWorkspace = false;
      document.getElementById("hexCountBadge").textContent = "API Error";
      document.getElementById("sitingSummary").textContent = `Could not reach API: ${err.message}`;
    }
  }

  window.addEventListener("beforeunload", () => {
    persistWorkspaceNow(true);
  });

  // Event bindings
  document.getElementById("themeToggle").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark", true);
  });

  document.getElementById("collapseControlsBtn").addEventListener("click", () => {
    state.controlsCollapsed = true;
    document.getElementById("controlsDrawer").classList.add("hidden");
    document.getElementById("expandControlsBtn").classList.remove("hidden");
    scheduleWorkspaceSave(150);
  });

  document.getElementById("expandControlsBtn").addEventListener("click", () => {
    state.controlsCollapsed = false;
    document.getElementById("controlsDrawer").classList.remove("hidden");
    document.getElementById("expandControlsBtn").classList.add("hidden");
    scheduleWorkspaceSave(150);
  });

  document.getElementById("closePopupBtn").addEventListener("click", closePopup);
  document.getElementById("popupLocateBtn").addEventListener("click", () => {
    if (!state.selectedH3 || typeof h3 === "undefined" || !h3.isValidCell(state.selectedH3)) return;
    const [lat, lon] = h3.cellToLatLng(state.selectedH3);
    map.flyTo({
      center: [lon, lat],
      zoom: Math.max(map.getZoom(), 13.0),
      duration: 700,
    });
  });
  document.getElementById("closeStreetModalBtn").addEventListener("click", closeStreetViewModal);
  document.getElementById("streetViewModal").addEventListener("click", (e) => {
    if (e.target.id === "streetViewModal") closeStreetViewModal();
  });

  document.getElementById("closeSimModalBtn").addEventListener("click", closeSimulatorModal);
  document.getElementById("simulatorModal").addEventListener("click", (e) => {
    if (e.target.id === "simulatorModal") closeSimulatorModal();
  });
  document.getElementById("simModeNewBtn").addEventListener("click", () => {
    if (state.simModal.mode === "new_site") return;
    state.simModal.mode = "new_site";
    state.simModal.data = null;
    state.simModal.stationLat = null;
    state.simModal.stationLon = null;
    state.simModal.operator = null;
    state.simModal.stationProfile = null;
    state.simModal.previewTowerIdx = null;
    state.simModal.hasFitBounds = false;
    const impactPdfEl = document.getElementById("simImpactPdfLink");
    if (impactPdfEl) impactPdfEl.href = "#";
    updateSimModeTabs();
    fetchAndRenderSimulation();
  });
  document.getElementById("simModeUpgBtn").addEventListener("click", () => {
    if (state.simModal.mode === "upgrade_tower") return;
    state.simModal.mode = "upgrade_tower";
    state.simModal.data = null;
    state.simModal.stationLat = null;
    state.simModal.stationLon = null;
    state.simModal.operator = null;
    state.simModal.stationProfile = null;
    state.simModal.previewTowerIdx = null;
    state.simModal.hasFitBounds = false;
    const impactPdfEl = document.getElementById("simImpactPdfLink");
    if (impactPdfEl) impactPdfEl.href = "#";
    updateSimModeTabs();
    fetchAndRenderSimulation();
  });
  document.getElementById("simViewAfterBtn").addEventListener("click", () => {
    state.simModal.viewMode = "after";
    updateSimModeTabs();
    renderSimMapLayers();
  });
  document.getElementById("simViewBeforeBtn").addEventListener("click", () => {
    state.simModal.viewMode = "before";
    updateSimModeTabs();
    renderSimMapLayers();
  });
  document.getElementById("simWaveToggleBtn").addEventListener("click", () => {
    state.simModal.showWaves = !state.simModal.showWaves;
    updateSimModeTabs();
    renderSimMapLayers();
    scheduleWorkspaceSave(150);
  });
  document.getElementById("simNearbyLosToggleBtn").addEventListener("click", () => {
    state.simModal.showNearbyLos = !state.simModal.showNearbyLos;
    updateSimModeTabs();
    renderSimMapLayers();
    scheduleWorkspaceSave(150);
  });
  document.querySelectorAll(".sim-base-btn[data-basemap]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const next = btn.dataset.basemap || "2d";
      if (state.simModal.basemap === next) return;
      state.simModal.basemap = next;
      syncSimBasemapButtons();
      syncSimBasemap();
      scheduleWorkspaceSave(150);
    });
  });
  document.getElementById("simImpactPdfLink").addEventListener("click", (e) => {
    if (!state.simModal.data) {
      e.preventDefault();
      return;
    }
    e.currentTarget.href = buildSimImpactReportUrl(state.simModal.data);
  });
  document.getElementById("applySimBtn").addEventListener("click", applyActiveSimulation);
  document.getElementById("portfolioPdfBtn").addEventListener("click", openPortfolioImpactPdf);
  document.getElementById("deapplySimBtn").addEventListener("click", () => {
    if (state.simModal.editingSimId) {
      removeSimulationById(state.simModal.editingSimId);
    } else {
      clearAllSimulations();
    }
    closeSimulatorModal();
  });
  document.getElementById("editActiveSimBtn").addEventListener("click", () => {
    if (!state.activeSimulations.length) return;
    if (state.activeSimulations.length === 1) {
      const only = state.activeSimulations[0];
      openSimulatorModal(only.targetH3, only.targetKind, only.id);
    } else {
      focusAllSimulations();
    }
  });
  document.getElementById("clearActiveSimBtn").addEventListener("click", clearAllSimulations);

  // Top-center Satellite / Nightlights / Hex overlay controls
  document.getElementById("nightlightsToggleBtn").addEventListener("click", toggleNightlightsMode);
  document.getElementById("satHexToggleBtn").addEventListener("click", toggleSatHexes);

  // Address / Place Search below Province Focus
  const addrInput = document.getElementById("addressSearchInput");
  const addrBtn = document.getElementById("addressSearchBtn");
  if (addrInput) {
    addrInput.addEventListener("input", (e) => {
      clearTimeout(state.addressTimer);
      const val = e.target.value;
      if (!val.trim()) {
        hideAddressDropdown();
        clearSearchPin();
        renderLayers(false);
        return;
      }
      state.addressTimer = setTimeout(() => runAddressSearch(val, false), 260);
    });
    addrInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        clearTimeout(state.addressTimer);
        runAddressSearch(addrInput.value, true);
      } else if (e.key === "Escape") {
        hideAddressDropdown();
      }
    });
  }
  if (addrBtn && addrInput) {
    addrBtn.addEventListener("click", () => {
      clearTimeout(state.addressTimer);
      runAddressSearch(addrInput.value, true);
    });
  }
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".address-search-wrap")) {
      hideAddressDropdown();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!document.getElementById("simulatorModal").classList.contains("hidden")) {
        closeSimulatorModal();
      } else if (!document.getElementById("streetViewModal").classList.contains("hidden")) {
        closeStreetViewModal();
      } else {
        closePopup();
      }
    }
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.filter;
      if (f === "all") {
        state.allLayersActive = true;
        state.activeLayers.clear();
      } else if (state.allLayersActive) {
        state.allLayersActive = false;
        state.activeLayers = new Set([f]);
      } else {
        if (state.activeLayers.has(f)) {
          state.activeLayers.delete(f);
          if (state.activeLayers.size === 0) {
            state.allLayersActive = true;
          }
        } else {
          state.activeLayers.add(f);
        }
      }
      syncCoverageFilterButtons();
      renderLayers(true);
      scheduleWorkspaceSave(150);
    });
  });

  document.querySelectorAll(".tier-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tier-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.sitingTier = btn.dataset.tier || "underserved";
      loadSites();
      scheduleWorkspaceSave(150);
    });
  });

  document.getElementById("provinceSelect").addEventListener("change", (e) => {
    state.province = e.target.value;
    loadNationalCounts();
    renderLayers(true);
    renderTopSitesList();
    flyToProvince(state.province);
    scheduleWorkspaceSave(200);
  });

  document.getElementById("showSites").addEventListener("change", (e) => {
    state.showSites = e.target.checked;
    renderLayers(false);
    scheduleWorkspaceSave(150);
  });

  document.getElementById("showTowers").addEventListener("change", (e) => {
    state.showTowers = e.target.checked;
    document.getElementById("towerFilterRow").classList.toggle("hidden", !state.showTowers);
    if (!state.showTowers && state.activeTowerPopup) {
      state.activeTowerPopup.remove();
      state.activeTowerPopup = null;
    }
    if (state.showTowers) {
      loadTowers();
    } else {
      renderLayers(false);
    }
    scheduleWorkspaceSave(150);
  });

  document.querySelectorAll(".op-chip[data-op]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".op-chip[data-op]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.operatorFilter = btn.dataset.op;
      renderLayers(false);
      scheduleWorkspaceSave(150);
    });
  });

  const legacyChip = document.getElementById("legacyTowersChip");
  if (legacyChip) {
    legacyChip.addEventListener("click", () => {
      state.includeLegacyTowers = !state.includeLegacyTowers;
      legacyChip.classList.toggle("active", state.includeLegacyTowers);
      legacyChip.setAttribute("aria-pressed", String(state.includeLegacyTowers));
      if (state.showTowers) {
        loadTowers(true);
      }
      scheduleWorkspaceSave(150);
    });
  }

  document.getElementById("showTelecomInfra").addEventListener("change", (e) => {
    state.showTelecomInfra = e.target.checked;
    document.getElementById("infraFilterRow").classList.toggle("hidden", !state.showTelecomInfra);
    if (!state.showTelecomInfra && state.activeInfraPopup) {
      state.activeInfraPopup.remove();
      state.activeInfraPopup = null;
    }
    if (state.showTelecomInfra) {
      loadTelecomInfra();
    } else {
      renderLayers(false);
    }
    scheduleWorkspaceSave(150);
  });

  document.querySelectorAll(".infra-chip[data-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".infra-chip[data-cat]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.infraFilter = btn.dataset.cat;
      renderLayers(false);
      scheduleWorkspaceSave(150);
    });
  });

  document.getElementById("budgetSlider").addEventListener("input", (e) => {
    const idx = Number(e.target.value);
    const b = BUDGET_TIERS[idx] || 100;
    document.getElementById("budgetBadge").textContent = `${b} sites`;
    updateSliderTicks(idx);
  });

  document.getElementById("budgetSlider").addEventListener("change", (e) => {
    setBudgetByIndex(Number(e.target.value));
  });

  document.querySelectorAll(".slider-labels span").forEach((sp) => {
    sp.style.cursor = "pointer";
    sp.addEventListener("click", () => setBudgetByIndex(Number(sp.dataset.tier)));
  });

  document.getElementById("useCostToggle").addEventListener("change", (e) => {
    state.useCost = e.target.checked;
    loadSites();
    scheduleWorkspaceSave(150);
  });

  document.getElementById("siteSearchInput").addEventListener("input", (e) => {
    state.siteSearch = e.target.value;
    renderTopSitesList();
    scheduleWorkspaceSave(350);
  });

  document.getElementById("siteSearchInput").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const q = state.siteSearch.trim().toLowerCase();
    if (q.length >= 15 && typeof h3 !== "undefined" && h3.isValidCell(q)) {
      e.preventDefault();
      const [hLat, hLon] = h3.cellToLatLng(q);
      map.flyTo({ center: [hLon, hLat], zoom: 13.5, duration: 850 });
      openZonePopup(q);
    }
  });

  init();
})();
