"""Download local offline Microsoft SatCLIP-ViT16-L40 checkpoint (~120 MB) to models/foundation/."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from gapmap.config import load_config

REPO_ID = "microsoft/SatCLIP-ViT16-L40"
FILENAME = "satclip-vit16-l40.ckpt"


def main() -> None:
    cfg = load_config()
    dst_dir = cfg["paths"]["models"] / "foundation"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / FILENAME
    if not (dst.exists() and dst.stat().st_size > 1_000_000):
        print(f"[SatCLIP] Downloading {REPO_ID}/{FILENAME} -> {dst}...", flush=True)
        cached = Path(hf_hub_download(repo_id=REPO_ID, filename=FILENAME))
        shutil.copy2(cached, dst)
        print(f"[SatCLIP] Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"[SatCLIP] Cached: {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Inspect exact checkpoint structure for zero-dependency LocationEncoder loading
    ckpt = torch.load(dst, map_location="cpu", weights_only=False)
    print("Top keys:", list(ckpt.keys()))
    if "hyper_parameters" in ckpt:
        print("Hyperparameters:", ckpt["hyper_parameters"])
    sd = ckpt.get("state_dict", ckpt)
    loc_keys = [(k, tuple(v.shape), str(v.dtype)) for k, v in sd.items() if "location" in k]
    print(f"Location encoder params ({len(loc_keys)}):")
    for k, sh, dt in loc_keys:
        print(f"  {k}: {sh} ({dt})")


if __name__ == "__main__":
    main()
