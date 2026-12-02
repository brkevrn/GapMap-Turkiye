"""Priority 7: Terrain-Aware Residual Graph Attention Network (PE-GNN) on H3 Res-9 Graph.

Implements a physics-grounded PyTorch Geometric (`MessagePassing`) residual spatial layer
inspired by PE-GNN (Klemmer et al., AISTATS 2023) that replaces isotropic Euclidean Kriging
with anisotropic terrain-, urban-edge-, and wealth-aware message passing over `k` nearest
measured Res-9 anchor blocks:
  - Edge attributes: geodesic distance (km), Copernicus DEM elevation difference (m),
    terrain slope barrier, VIIRS nighttime-light boundary contrast, Meta RWI wealth contrast,
    and Overture building-density similarity.
  - Zero-anchor prior node: smoothly shrinks predictions toward 0.0 far from measured anchors
    (matching Simple Kriging's conservative decay far from data).
  - Strict zero transductive leakage: validation/target nodes NEVER act as message sources.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch_geometric.nn import MessagePassing

from .kriging import project_latlon_km


@dataclass
class TerrainGraphConfig:
    k_neighbors: int = 16
    max_dist_km: float = 45.0
    hidden_dim: int = 32
    epochs: int = 45
    batch_size: int = 4096
    lr: float = 4e-3
    weight_decay: float = 2e-3
    huber_delta: float = 0.75
    moran_lambda: float = 0.05
    random_state: int = 42


def extract_terrain_node_features(df_like: dict[str, np.ndarray] | Any) -> np.ndarray:
    """Extract 4 standardized physical context signals `[elev_km, slope_n, log_viirs, rwi]` per cell."""
    def _col(name: str, default: float = 0.0) -> np.ndarray:
        if isinstance(df_like, dict):
            arr = df_like.get(name)
        else:
            arr = df_like[name].to_numpy(dtype=np.float64) if name in df_like.columns else None
        if arr is None:
            return np.full(n_ref, default, dtype=np.float64)
        return np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=default)

    first_v = next(iter(df_like.values())) if isinstance(df_like, dict) else df_like.iloc[:, 0]
    n_ref = len(first_v)
    elev = _col("elevation_m", 500.0) / 1000.0
    slope = np.clip(_col("slope_deg", 3.0), 0.0, 45.0) / 15.0
    viirs = np.log1p(np.clip(_col("viirs_ntl_mean", 0.0), 0.0, 200.0)) / 3.0
    rwi = np.clip(_col("rwi_score", 0.0), -2.0, 2.5)
    bldg = np.log1p(np.clip(_col("osm_building_count", 0.0), 0.0, 1000.0)) / 5.0
    return np.column_stack([elev, slope, viirs, rwi, bldg]).astype(np.float32)


def build_bipartite_terrain_edges(
    q_xy: np.ndarray,
    q_phys: np.ndarray,
    ref_xy: np.ndarray,
    ref_phys: np.ndarray,
    *,
    k: int = 16,
    exclude_self: bool = False,
    max_dist_km: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Query `k` nearest reference anchors per query node and compute 7-d physical/terrain edge features.

    Returns:
      - `nbr_idx`: shape `(n_q, k)` integer indices into reference arrays (`-1` where invalid)
      - `edge_feat`: shape `(n_q, k, 7)` float32 tensor:
          `[dist_km, log1p(dist_km), abs_elev_diff_km, mean_slope_barrier,
            abs_viirs_diff, abs_rwi_diff, abs_bldg_diff]`
    """
    n_q = len(q_xy)
    n_ref = len(ref_xy)
    k_eff = min(int(k), max(n_ref - (1 if exclude_self else 0), 1))
    k_query = min(k_eff + (1 if exclude_self else 0), n_ref)

    tree = cKDTree(ref_xy)
    dists, idxs = tree.query(q_xy, k=k_query)
    if k_query == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    if exclude_self and k_query > 1:
        # Drop exact self-match (first neighbor where dist < 1e-4 km) row-wise
        is_self = dists[:, 0] < 1e-4
        out_d = np.empty((n_q, k_eff), dtype=np.float64)
        out_i = np.empty((n_q, k_eff), dtype=np.int64)
        out_d[is_self] = dists[is_self, 1:k_eff + 1]
        out_i[is_self] = idxs[is_self, 1:k_eff + 1]
        out_d[~is_self] = dists[~is_self, :k_eff]
        out_i[~is_self] = idxs[~is_self, :k_eff]
        dists, idxs = out_d, out_i
    else:
        dists = dists[:, :k_eff]
        idxs = idxs[:, :k_eff]

    valid = np.isfinite(dists) & (dists <= float(max_dist_km))
    safe_idx = np.where(valid, idxs, 0)
    nbr_idx = np.where(valid, idxs, -1).astype(np.int64)

    ref_nb = ref_phys[safe_idx]  # (n_q, k_eff, 5)
    q_exp = q_phys[:, None, :]  # (n_q, 1, 5)

    d_clip = np.clip(np.where(valid, dists, float(max_dist_km)), 0.0, float(max_dist_km))
    abs_elev = np.abs(q_exp[:, :, 0] - ref_nb[:, :, 0])
    # Topographic ridge barrier proxy: steeper average slope over longer path impedes infrastructure
    slope_bar = 0.5 * (q_exp[:, :, 1] + ref_nb[:, :, 1]) * np.log1p(d_clip)
    abs_viirs = np.abs(q_exp[:, :, 2] - ref_nb[:, :, 2])
    abs_rwi = np.abs(q_exp[:, :, 3] - ref_nb[:, :, 3])
    abs_bldg = np.abs(q_exp[:, :, 4] - ref_nb[:, :, 4])

    edge_feat = np.stack(
        [
            d_clip / 10.0,
            np.log1p(d_clip) / 4.0,
            abs_elev,
            slope_bar,
            abs_viirs,
            abs_rwi,
            abs_bldg,
        ],
        axis=-1,
    ).astype(np.float32)
    return nbr_idx, edge_feat


class _TerrainAttentionConv(MessagePassing):
    """PyTorch Geometric `MessagePassing` layer computing anisotropic terrain-gated residual attention."""

    def __init__(self, edge_dim: int = 7, hidden_dim: int = 32) -> None:
        super().__init__(aggr="add", node_dim=0)
        # Learnable anisotropic physical decay rates (initialized near Matérn-3/2 range ~2 km)
        self.raw_decay = nn.Parameter(torch.tensor([1.2, 0.3, 0.25, 0.2, 0.15, 0.1], dtype=torch.float32))
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),  # [attn_delta, value_scale_delta]
        )
        # Initialize MLP output near zero so layer begins near stable anisotropic Matérn Kriging
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)
        self.zero_prior_logit = nn.Parameter(torch.tensor(-0.3, dtype=torch.float32))

    def forward(
        self,
        edge_index: torch.Tensor,
        src_res: torch.Tensor,
        edge_attr: torch.Tensor,
        num_targets: int,
    ) -> torch.Tensor:
        # edge_index: [2, E] where row 0 = src anchor idx, row 1 = dst target idx in [0, num_targets)
        dst = edge_index[1]
        src_r = src_res[edge_index[0]]  # [E]
        # Physical anisotropic log-kernel prior
        dec = F.softplus(self.raw_decay)
        phys_logit = -(
            dec[0] * edge_attr[:, 0]
            + dec[1] * edge_attr[:, 2]
            + dec[2] * edge_attr[:, 3]
            + dec[3] * edge_attr[:, 4]
            + dec[4] * edge_attr[:, 5]
            + dec[5] * edge_attr[:, 6]
        )
        mlp_in = torch.cat([edge_attr, src_r.unsqueeze(-1).clamp(-3.0, 3.0) * 0.2], dim=-1)
        mlp_out = self.edge_mlp(mlp_in)
        logits = phys_logit + 0.5 * torch.tanh(mlp_out[:, 0])
        val_scale = 1.0 + 0.25 * torch.tanh(mlp_out[:, 1])

        # Softmax with a learnable zero-residual prior anchor per target node (guarantees decay to 0 far away!)
        max_l = torch.full((num_targets,), -1e9, device=logits.device, dtype=logits.dtype)
        max_l = max_l.scatter_reduce(0, dst, logits.detach(), reduce="amax", include_self=True)
        max_with_prior = torch.maximum(max_l, self.zero_prior_logit.detach().expand(num_targets))
        num = torch.exp(logits - max_with_prior[dst])
        prior_w = torch.exp(self.zero_prior_logit - max_with_prior)
        denom = prior_w + torch.zeros(num_targets, device=logits.device, dtype=logits.dtype).scatter_add(0, dst, num)
        w = num / denom[dst].clamp(min=1e-9)
        msg = w * (src_r * val_scale)
        return torch.zeros(num_targets, device=logits.device, dtype=logits.dtype).scatter_add(0, dst, msg)


class TerrainResidualGNN:
    """Terrain-Aware Residual PE-GNN drop-in spatial layer competing head-to-head with Matérn-3/2 Kriging."""

    def __init__(self, config: TerrainGraphConfig | None = None) -> None:
        self.cfg = config or TerrainGraphConfig()
        self.ref_lat_deg_: float = 39.0
        self.ref_xy_: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self.ref_phys_: np.ndarray = np.zeros((0, 5), dtype=np.float32)
        self.ref_res_: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.net_: _TerrainAttentionConv | None = None

    def fit(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        residuals: np.ndarray,
        node_phys: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
    ) -> TerrainResidualGNN:
        torch.manual_seed(self.cfg.random_state)
        np.random.seed(self.cfg.random_state)

        la = np.asarray(lat, dtype=np.float64)
        lo = np.asarray(lon, dtype=np.float64)
        res = np.asarray(residuals, dtype=np.float32)
        phys = np.asarray(node_phys, dtype=np.float32)
        ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(res)
        la, lo, res, phys = la[ok], lo[ok], res[ok], phys[ok]
        sw = (
            np.ones(len(res), dtype=np.float32)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float32)[ok]
        )

        xy, ref_lat = project_latlon_km(la, lo)
        self.ref_lat_deg_ = float(ref_lat)
        self.ref_xy_ = xy
        self.ref_phys_ = phys
        self.ref_res_ = res

        # Build strict leave-one-out training graph (exclude_self=True -> zero self-leakage!)
        nbr_idx, edge_feat = build_bipartite_terrain_edges(
            xy, phys, xy, phys,
            k=self.cfg.k_neighbors, exclude_self=True, max_dist_km=self.cfg.max_dist_km,
        )

        net = _TerrainAttentionConv(edge_dim=edge_feat.shape[-1], hidden_dim=self.cfg.hidden_dim)
        opt = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.epochs)

        n = len(res)
        res_t = torch.from_numpy(res)
        sw_t = torch.from_numpy(sw / max(float(sw.mean()), 1e-6))
        bs = int(self.cfg.batch_size)
        rng = np.random.default_rng(self.cfg.random_state)

        net.train()
        for _ in range(self.cfg.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, bs):
                b_idx = perm[start:start + bs]
                b_nbr = nbr_idx[b_idx]  # (B, k)
                b_ef = edge_feat[b_idx]  # (B, k, 7)
                valid_m = b_nbr >= 0
                dst_local, k_pos = np.nonzero(valid_m)
                if len(dst_local) == 0:
                    continue
                src_global = b_nbr[dst_local, k_pos]
                e_idx = torch.tensor(np.vstack([src_global, dst_local]), dtype=torch.long)
                e_attr = torch.from_numpy(b_ef[dst_local, k_pos])
                y_b = res_t[b_idx]
                w_b = sw_t[b_idx]

                opt.zero_grad()
                pred_b = net(e_idx, res_t, e_attr, num_targets=len(b_idx))
                # Weighted Huber loss + tiny Moran smoothness alignment
                err = F.huber_loss(pred_b, y_b, reduction="none", delta=self.cfg.huber_delta)
                loss = torch.mean(w_b * err)
                if self.cfg.moran_lambda > 0.0:
                    # Encourage positive spatial autocorrelation alignment between pred and target residuals
                    yc = y_b - y_b.mean()
                    pc = pred_b - pred_b.mean()
                    corr = (yc * pc).sum() / (torch.norm(yc) * torch.norm(pc) + 1e-6)
                    loss = loss + self.cfg.moran_lambda * (1.0 - corr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        self.net_ = net
        return self

    def predict(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        node_phys: np.ndarray,
        *,
        batch_size: int = 32_768,
    ) -> np.ndarray:
        """Predict terrain-aware spatial residual adjustments for arbitrary Res-9 target cells."""
        if self.net_ is None or len(self.ref_xy_) == 0:
            return np.zeros(len(lat), dtype=np.float64)
        la = np.asarray(lat, dtype=np.float64)
        lo = np.asarray(lon, dtype=np.float64)
        phys = np.asarray(node_phys, dtype=np.float32)
        q_xy, _ = project_latlon_km(la, lo, ref_lat_deg=self.ref_lat_deg_)
        n = len(la)
        out = np.zeros(n, dtype=np.float64)
        res_t = torch.from_numpy(self.ref_res_)

        self.net_.eval()
        with torch.no_grad():
            for start in range(0, n, int(batch_size)):
                end = min(start + int(batch_size), n)
                b_nbr, b_ef = build_bipartite_terrain_edges(
                    q_xy[start:end], phys[start:end], self.ref_xy_, self.ref_phys_,
                    k=self.cfg.k_neighbors, exclude_self=False, max_dist_km=self.cfg.max_dist_km,
                )
                valid_m = b_nbr >= 0
                dst_local, k_pos = np.nonzero(valid_m)
                if len(dst_local) == 0:
                    continue
                src_global = b_nbr[dst_local, k_pos]
                e_idx = torch.tensor(np.vstack([src_global, dst_local]), dtype=torch.long)
                e_attr = torch.from_numpy(b_ef[dst_local, k_pos])
                pred_b = self.net_(e_idx, res_t, e_attr, num_targets=end - start)
                out[start:end] = pred_b.numpy().astype(np.float64)
        return out

    def learned_decay_summary(self) -> dict[str, float]:
        if self.net_ is None:
            return {}
        dec = F.softplus(self.net_.raw_decay).detach().cpu().numpy()
        prior = float(self.net_.zero_prior_logit.detach().cpu().item())
        names = ["dist_10km", "elev_diff_km", "slope_barrier", "viirs_contrast", "rwi_contrast", "bldg_contrast"]
        out = {k: round(float(v), 4) for k, v in zip(names, dec)}
        out["zero_prior_logit"] = round(prior, 4)
        return out

    def save(self, path: str | Path) -> Path:
        if self.net_ is None:
            raise RuntimeError("Cannot save unfitted TerrainResidualGNN")
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.__dict__,
                "ref_lat_deg": self.ref_lat_deg_,
                "ref_xy": self.ref_xy_,
                "ref_phys": self.ref_phys_,
                "ref_res": self.ref_res_,
                "state_dict": self.net_.state_dict(),
            },
            dst,
        )
        return dst

    @classmethod
    def load(cls, path: str | Path) -> TerrainResidualGNN:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        obj = cls(TerrainGraphConfig(**payload["config"]))
        obj.ref_lat_deg_ = float(payload["ref_lat_deg"])
        obj.ref_xy_ = np.asarray(payload["ref_xy"], dtype=np.float64)
        obj.ref_phys_ = np.asarray(payload["ref_phys"], dtype=np.float32)
        obj.ref_res_ = np.asarray(payload["ref_res"], dtype=np.float32)
        obj.net_ = _TerrainAttentionConv(edge_dim=7, hidden_dim=obj.cfg.hidden_dim)
        obj.net_.load_state_dict(payload["state_dict"])
        obj.net_.eval()
        return obj
