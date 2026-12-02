"""Unit tests for Priority 7 Terrain-Aware Residual PE-GNN (`src/gapmap/spatial_gnn.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from gapmap.spatial_gnn import (
    TerrainGraphConfig,
    TerrainResidualGNN,
    build_bipartite_terrain_edges,
    extract_terrain_node_features,
)


def test_bipartite_terrain_edges_exclude_self_and_compute_elevation_barrier():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [50.0, 50.0]], dtype=float)
    phys = np.array([
        [0.1, 0.2, 1.0, 0.5, 0.8],
        [0.1, 0.2, 1.0, 0.5, 0.8],
        [1.1, 1.5, 0.1, -0.5, 0.1],
        [0.1, 0.2, 1.0, 0.5, 0.8],
    ], dtype=np.float32)
    nbr, ef = build_bipartite_terrain_edges(xy, phys, xy, phys, k=2, exclude_self=True, max_dist_km=20.0)
    # Row 0 must NOT match itself (index 0); nearest is index 1 (1 km) and index 2 (1.41 km)
    assert nbr[0, 0] == 1 and nbr[0, 1] == 2
    # Row 3 is > 20 km from all others -> invalid (-1)
    assert np.all(nbr[3] == -1)
    # Edge 0->2 has 1.0 km elevation jump vs 0.0 km for 0->1
    assert ef[0, 1, 2] > ef[0, 0, 2] + 0.5


def test_terrain_residual_gnn_fit_predict_far_decay_and_save_load(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 160
    # Two clusters separated by elevation ridge: valley (+0.8 residual) vs mountain (-0.8 residual)
    lat = rng.uniform(39.0, 39.2, size=n)
    lon = rng.uniform(32.0, 32.2, size=n)
    is_mtn = rng.random(n) > 0.5
    df = pd.DataFrame({
        "elevation_m": np.where(is_mtn, 1800.0, 200.0),
        "slope_deg": np.where(is_mtn, 18.0, 2.0),
        "viirs_ntl_mean": np.where(is_mtn, 0.5, 15.0),
        "rwi_score": np.where(is_mtn, -0.4, 0.8),
        "osm_building_count": np.where(is_mtn, 5.0, 90.0),
    })
    phys = extract_terrain_node_features(df)
    res = np.where(is_mtn, -0.8, 0.8) + rng.normal(0.0, 0.1, size=n)

    gnn = TerrainResidualGNN(TerrainGraphConfig(k_neighbors=12, epochs=25, batch_size=64, random_state=42))
    gnn.fit(lat, lon, res, phys)

    # Query a valley point & a mountain point at the exact same location, plus a far-away point (500 km away)
    q_lat = np.array([39.10, 39.10, 36.00])
    q_lon = np.array([32.10, 32.10, 44.00])
    q_phys = np.array([
        [0.2, 2.0 / 15.0, np.log1p(15.0) / 3.0, 0.8, np.log1p(90.0) / 5.0],
        [1.8, 18.0 / 15.0, np.log1p(0.5) / 3.0, -0.4, np.log1p(5.0) / 5.0],
        [0.5, 0.2, 0.5, 0.0, 0.2],
    ], dtype=np.float32)
    preds = gnn.predict(q_lat, q_lon, q_phys)
    # Valley point must get positive residual, mountain point negative, far-away point exact 0.0!
    assert preds[0] > 0.2
    assert preds[1] < -0.2
    assert preds[2] == 0.0

    # Save & reload round-trip matches identically
    saved = gnn.save(tmp_path / "terrain_gnn.pt")
    loaded = TerrainResidualGNN.load(saved)
    preds2 = loaded.predict(q_lat, q_lon, q_phys)
    assert np.allclose(preds, preds2, atol=1e-5)
