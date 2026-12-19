"""Re-project all 8,812 Perch 2.0 embeddings through the v2 adapter_weights.pt audio_proj head on CPU."""

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_WEB = ROOT / "web" / "public" / "data"

tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
pt_path = hf_hub_download(
    repo_id="Prahalad2208/atlas-of-birdsong-data",
    filename="v2/adapter/adapter_weights.pt",
    repo_type="dataset",
    token=tok,
)
ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
sd = ckpt["state_dict"]

atlas = json.loads((DATA_WEB / "atlas_points.json").read_text(encoding="utf-8"))
n = len(atlas["species"])
dim = atlas["meta"]["audioDim"]
audio = np.fromfile(DATA_WEB / "audio_embeddings_fp16.bin", dtype="<f2").reshape(n, dim).astype(np.float32)

with torch.no_grad():
    x = torch.from_numpy(audio)
    x = F.linear(x, sd["audio_proj.net.0.weight"], sd["audio_proj.net.0.bias"])
    x = F.gelu(x)
    x = F.layer_norm(x, (x.shape[-1],), sd["audio_proj.net.2.weight"], sd["audio_proj.net.2.bias"])
    x = F.linear(x, sd["audio_proj.net.4.weight"], sd["audio_proj.net.4.bias"])
    x = F.normalize(x, p=2, dim=-1)
    out = x.numpy().astype("<f2")

out_path = DATA_WEB / "aligned_audio_256_fp16.bin"
out.tofile(out_path)
print(f"[project] Wrote {out_path.name}: shape={out.shape} ({out_path.stat().st_size / 1e6:.2f} MB)")
