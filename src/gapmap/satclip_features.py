"""100% local offline Microsoft SatCLIP-ViT16-L40 geospatial location encoder (zero GEE, zero Lightning).

Implements the exact float64 real Spherical Harmonics (`L = 40`, 1,600 channels) + 2-hidden-layer
SIREN MLP (`w0_initial = 30.0`, `w0 = 1.0`, `dim_hidden = 512`, `embed_dim = 256`) matching
`microsoft/SatCLIP-ViT16-L40` (`satclip-vit16-l40.ckpt`) directly in NumPy + PyTorch.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def compute_satclip_spherical_harmonics(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    L: int = 40,
) -> np.ndarray:
    """Compute exact real spherical harmonics `(N, L*L)` matching Microsoft SatCLIP `spherical_harmonics_ylm.py`.

    Uses a numerically stable orthonormalized associated Legendre recurrence in float64 (zero
    monomial overflow at high degree `L = 40`), with exact `phi = deg2rad(lon + 180)`,
    `theta = deg2rad(lat + 90)`, and SatCLIP's exact `m = 0` normalization (`sqrt((2l+1)*pi) / 2`).
    """
    lon = np.asarray(lon_deg, dtype=np.float64)
    lat = np.asarray(lat_deg, dtype=np.float64)
    phi = np.deg2rad(lon + 180.0)
    theta = np.deg2rad(lat + 90.0)

    x = np.cos(theta)
    s = np.sqrt(np.clip(1.0 - x * x, 0.0, 1.0))
    n = len(x)
    Y = np.empty((n, L * L), dtype=np.float64)

    # Stable orthonormal recurrence for bar_P_l^m(x) = sqrt((2l+1)/(2*pi) * (l-m)!/(l+m)!) * P_l^m(x)
    P: dict[tuple[int, int], np.ndarray] = {}
    P[(0, 0)] = np.full(n, 1.0 / math.sqrt(2.0 * math.pi), dtype=np.float64)
    for m in range(1, L):
        P[(m, m)] = math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * P[(m - 1, m - 1)]
    for m in range(0, L - 1):
        P[(m + 1, m)] = math.sqrt(2.0 * m + 3.0) * x * P[(m, m)]
    for m in range(0, L):
        for ell in range(m + 2, L):
            a = math.sqrt((4.0 * ell * ell - 1.0) / (ell * ell - m * m))
            b = math.sqrt(
                ((2.0 * ell + 1.0) * ((ell - 1) ** 2 - m * m))
                / ((2.0 * ell - 3.0) * (ell * ell - m * m))
            )
            P[(ell, m)] = a * x * P[(ell - 1, m)] - b * P[(ell - 2, m)]

    m0_scale = math.pi / math.sqrt(2.0)
    cos_mphi = {m: np.cos(m * phi) for m in range(1, L)}
    sin_mphi = {m: np.sin(m * phi) for m in range(1, L)}

    col = 0
    for ell in range(L):
        for m in range(-ell, ell + 1):
            if m == 0:
                Y[:, col] = m0_scale * P[(ell, 0)]
            elif m > 0:
                Y[:, col] = P[(ell, m)] * cos_mphi[m]
            else:
                Y[:, col] = P[(ell, -m)] * sin_mphi[-m]
            col += 1
    return Y


class SatCLIPLocationEncoder:
    """Lightweight offline SatCLIP LocationEncoder loaded directly from `satclip-vit16-l40.ckpt`."""

    def __init__(
        self,
        w0: np.ndarray,
        b0: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        *,
        L: int = 40,
        omega0_initial: float = 30.0,
        omega0: float = 1.0,
    ) -> None:
        self.L = int(L)
        self.omega0_initial = float(omega0_initial)
        self.omega0 = float(omega0)
        self.w0 = np.asarray(w0, dtype=np.float64)
        self.b0 = np.asarray(b0, dtype=np.float64)
        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = np.asarray(b2, dtype=np.float64)
        self.embed_dim = int(self.w2.shape[0])

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path) -> SatCLIPLocationEncoder:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ckpt.get("hyper_parameters", {})
        sd = ckpt.get("state_dict", ckpt)
        L = int(hp.get("legendre_polys", 40))

        def _get(suffix: str) -> np.ndarray:
            for k, v in sd.items():
                if k.endswith(suffix):
                    return v.detach().cpu().to(torch.float64).numpy()
            raise KeyError(f"Missing SatCLIP weight ending with {suffix!r}")

        return cls(
            w0=_get("location.nnet.layers.0.weight"),
            b0=_get("location.nnet.layers.0.bias"),
            w1=_get("location.nnet.layers.1.weight"),
            b1=_get("location.nnet.layers.1.bias"),
            w2=_get("location.nnet.last_layer.weight"),
            b2=_get("location.nnet.last_layer.bias"),
            L=L,
        )

    def encode(
        self,
        lon_deg: np.ndarray,
        lat_deg: np.ndarray,
        *,
        batch_size: int = 16_384,
        out_dtype=np.float16,
    ) -> np.ndarray:
        """Encode `(lon, lat)` coordinates into 256-d SatCLIP embeddings in clean memory-bounded batches."""
        lon = np.asarray(lon_deg, dtype=np.float64)
        lat = np.asarray(lat_deg, dtype=np.float64)
        n = len(lon)
        out = np.empty((n, self.embed_dim), dtype=out_dtype)

        # Keep float64 torch tensors for fast multithreaded BLAS matmul
        w0_t = torch.from_numpy(self.w0)
        b0_t = torch.from_numpy(self.b0)
        w1_t = torch.from_numpy(self.w1)
        b1_t = torch.from_numpy(self.b1)
        w2_t = torch.from_numpy(self.w2)
        b2_t = torch.from_numpy(self.b2)

        with torch.no_grad():
            for start in range(0, n, int(batch_size)):
                end = min(start + int(batch_size), n)
                sh = compute_satclip_spherical_harmonics(lon[start:end], lat[start:end], L=self.L)
                x = torch.from_numpy(sh)
                h0 = torch.sin(self.omega0_initial * torch.nn.functional.linear(x, w0_t, b0_t))
                h1 = torch.sin(self.omega0 * torch.nn.functional.linear(h0, w1_t, b1_t))
                emb = torch.nn.functional.linear(h1, w2_t, b2_t)
                out[start:end] = emb.numpy().astype(out_dtype)
        return out


def fit_transform_satclip_pca(
    emb_train: np.ndarray,
    emb_eval: np.ndarray,
    *,
    n_components: int = 12,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, StandardScaler, PCA]:
    """Fit `StandardScaler + PCA` strictly on training embeddings and project both train & eval."""
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(np.asarray(emb_train, dtype=np.float32))
    Z_ev = scaler.transform(np.asarray(emb_eval, dtype=np.float32))
    k = min(int(n_components), Z_tr.shape[0], Z_tr.shape[1])
    pca = PCA(n_components=k, random_state=int(random_state))
    P_tr = pca.fit_transform(Z_tr)
    P_ev = pca.transform(Z_ev)
    return P_tr, P_ev, scaler, pca
