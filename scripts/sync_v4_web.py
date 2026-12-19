"""Sync v4 adapter weights & re-project all 8,812 v4 Perch 2.0 embeddings into web/public/data/."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "web" / "public" / "data"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
    repo = "Prahalad2208/atlas-of-birdsong-data"

    # 1. Download v4 adapter_web.json and adapter_weights.pt
    web_local = Path(
        hf_hub_download(repo_id=repo, filename="v4_clean/adapter/adapter_web.json", repo_type="dataset", token=tok)
    )
    (OUT / "adapter_web.json").write_bytes(web_local.read_bytes())
    print(f"[sync-v4] adapter_web.json ({(OUT / 'adapter_web.json').stat().st_size / 1e6:.2f} MB)")

    pt_local = Path(
        hf_hub_download(repo_id=repo, filename="v4_clean/adapter/adapter_weights.pt", repo_type="dataset", token=tok)
    )
    ckpt = torch.load(pt_local, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    print(f"[sync-v4] Loaded v4 adapter_weights.pt (best_epoch={ckpt.get('best_epoch')}, metrics={ckpt.get('val_metrics')})")

    # 2. Save clean v4 8,812 x 1536 audio embeddings -> audio_embeddings_fp16.bin
    all_embs = np.load(DATA_DIR / "v4_all_embs_8812.npy").astype(np.float32)
    audio_bin = OUT / "audio_embeddings_fp16.bin"
    all_embs.astype("<f2").tofile(audio_bin)
    print(f"[sync-v4] audio_embeddings_fp16.bin: shape={all_embs.shape} ({audio_bin.stat().st_size / 1e6:.2f} MB)")

    # 3. Project all 8,812 v4 audio embeddings through v4 audio_proj -> aligned_audio_256_fp16.bin
    with torch.no_grad():
        x = torch.from_numpy(all_embs)
        x = F.linear(x, sd["audio_proj.net.0.weight"], sd["audio_proj.net.0.bias"])
        x = F.gelu(x)
        x = F.layer_norm(x, (x.shape[-1],), sd["audio_proj.net.2.weight"], sd["audio_proj.net.2.bias"])
        x = F.linear(x, sd["audio_proj.net.4.weight"], sd["audio_proj.net.4.bias"])
        x = F.normalize(x, p=2, dim=-1)
        aligned = x.numpy().astype("<f2")

    aligned_bin = OUT / "aligned_audio_256_fp16.bin"
    aligned.tofile(aligned_bin)
    print(f"[sync-v4] aligned_audio_256_fp16.bin: shape={aligned.shape} ({aligned_bin.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
