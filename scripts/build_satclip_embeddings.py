"""Run local offline Microsoft SatCLIP-ViT16-L40 inference across all 1.72M Turkey Res-9 centroids.

Usage:  python scripts/build_satclip_embeddings.py
Needs:
  - models/foundation/satclip-vit16-l40.ckpt
  - data/processed/features_r9.parquet
Writes:
  - data/interim/satclip_r9_f16.npy   (shape (1719553, 256) float16, row-aligned to features_r9.parquet)
  - data/interim/satclip_r9_h3.parquet (exact h3 order verification index)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from gapmap.config import load_config
from gapmap.satclip_features import SatCLIPLocationEncoder


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    ckpt_path = cfg["paths"]["models"] / "foundation" / "satclip-vit16-l40.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing SatCLIP checkpoint: {ckpt_path}. Run scripts/download_satclip.py first.")

    feat_df = pd.read_parquet(cfg["paths"]["processed"] / "features_r9.parquet", columns=["h3", "lat", "lon"])
    lon = feat_df["lon"].to_numpy(dtype=np.float64)
    lat = feat_df["lat"].to_numpy(dtype=np.float64)
    print(f"[SatCLIP] Encoding {len(feat_df):,} pure H3 Res-9 centroids locally on CPU...", flush=True)

    enc = SatCLIPLocationEncoder.from_checkpoint(ckpt_path)
    emb = enc.encode(lon, lat, batch_size=16_384, out_dtype=np.float16)

    # Sanity check: nearby Istanbul cells must be far more similar than Istanbul vs. Van
    probe = enc.encode(
        np.array([28.9784, 29.0200, 32.8597, 43.3800]),
        np.array([41.0082, 41.0150, 39.9334, 38.4942]),
        out_dtype=np.float32,
    )
    sim_ist_near = _cos_sim(probe[0], probe[1])
    sim_ist_ank = _cos_sim(probe[0], probe[2])
    sim_ist_van = _cos_sim(probe[0], probe[3])
    print(
        f"[SatCLIP] Semantic cosine sanity: Ist-Near={sim_ist_near:.4f} | "
        f"Ist-Ankara={sim_ist_ank:.4f} | Ist-Van={sim_ist_van:.4f}",
        flush=True,
    )
    assert np.all(np.isfinite(emb)), "Non-finite values in SatCLIP embeddings!"
    assert sim_ist_near > sim_ist_van + 0.05, "SatCLIP sanity check failed!"

    inter_dir = cfg["paths"]["interim"]
    npy_out = inter_dir / "satclip_r9_f16.npy"
    idx_out = inter_dir / "satclip_r9_h3.parquet"
    np.save(npy_out, emb)
    feat_df[["h3"]].to_parquet(idx_out, index=False)
    print(
        f"[Done] Saved {npy_out.name} {emb.shape} ({npy_out.stat().st_size / 1e6:.1f} MB) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
