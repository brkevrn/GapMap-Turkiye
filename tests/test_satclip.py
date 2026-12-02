"""Unit tests for local offline SatCLIP-ViT16-L40 spherical harmonics, encoder, and in-fold PCA."""
from __future__ import annotations

import math

import numpy as np
import pytest

from gapmap.satclip_features import (
    SatCLIPLocationEncoder,
    compute_satclip_spherical_harmonics,
    fit_transform_satclip_pca,
)


def test_satclip_spherical_harmonics_low_degrees_match_analytic():
    lon = np.array([28.9784, 32.8597, 43.3800], dtype=np.float64)
    lat = np.array([41.0082, 39.9334, 38.4942], dtype=np.float64)
    Y = compute_satclip_spherical_harmonics(lon, lat, L=4)
    assert Y.shape == (3, 16)
    assert np.all(np.isfinite(Y))
    # l=0, m=0 -> sqrt(pi)/2 = 0.886226925452758
    assert np.allclose(Y[:, 0], math.sqrt(math.pi) / 2.0, atol=1e-12)
    # l=1, m=0 -> sqrt(3*pi)/2 * cos(theta), theta = deg2rad(lat + 90)
    theta = np.deg2rad(lat + 90.0)
    assert np.allclose(Y[:, 2], math.sqrt(3.0 * math.pi) / 2.0 * np.cos(theta), atol=1e-12)


def test_satclip_encoder_synthetic_and_infold_pca():
    rng = np.random.default_rng(5)
    L = 6
    d_in = L * L
    enc = SatCLIPLocationEncoder(
        w0=rng.normal(0, 0.05, (32, d_in)),
        b0=np.zeros(32),
        w1=rng.normal(0, 0.05, (32, 32)),
        b1=np.zeros(32),
        w2=rng.normal(0, 0.05, (16, 32)),
        b2=np.zeros(16),
        L=L,
    )
    lon = rng.uniform(26.0, 44.0, size=60)
    lat = rng.uniform(36.0, 42.0, size=60)
    emb = enc.encode(lon, lat, batch_size=25, out_dtype=np.float32)
    assert emb.shape == (60, 16)
    assert np.all(np.isfinite(emb))

    P_tr, P_ev, scaler, pca = fit_transform_satclip_pca(emb[:40], emb[40:], n_components=6)
    assert P_tr.shape == (40, 6) and P_ev.shape == (20, 6)
    assert pca.explained_variance_ratio_.sum() > 0.5
    assert pytest.approx(float(P_tr[:, 0].mean()), abs=1e-4) == 0.0
