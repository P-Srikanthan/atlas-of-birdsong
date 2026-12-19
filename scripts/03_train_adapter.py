"""Train a lightweight multi-modal contrastive adapter aligning Perch 2.0 audio <-> BioCLIP-2 photo <-> BGE-small sound descriptions.

Runs on Colab GPU (or locally) on the frozen embeddings in aligned_dataset_<prefix>.parquet.
Exports:
  - adapter_weights.pt (PyTorch checkpoint)
  - adapter_web.json (lightweight text/photo projection weights for in-browser inference)
  - aligned_audio_256_fp16.bin (N x 256 float16 shared-space species audio embeddings)
  - Pushes dataset + adapter weights to Hugging Face Hub.

Usage:
  python 03_train_adapter.py --dataset /content/aligned_dataset_v1.parquet --out-dir /content/adapter_out --hf-repo Prahalad2208/atlas-of-birdsong-data
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


class TriModalAdapter(nn.Module):
    def __init__(self, audio_dim: int, photo_dim: int, text_dim: int, shared_dim: int = 256):
        super().__init__()
        self.audio_proj = ProjectionHead(audio_dim, 512, shared_dim)
        self.photo_proj = ProjectionHead(photo_dim, 512, shared_dim)
        self.text_proj = ProjectionHead(text_dim, 512, shared_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=50.0)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    logits = scale * (z1 @ z2.T)
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


@torch.no_grad()
def recall_at_k(query: torch.Tensor, target: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    sim = query @ target.T  # (M, M)
    ranks = sim.argsort(dim=-1, descending=True)
    gt = torch.arange(len(query), device=query.device).unsqueeze(1)
    out = {}
    for k in ks:
        kk = min(k, len(query))
        hit = (ranks[:, :kk] == gt).any(dim=-1).float().mean().item()
        out[f"R@{k}"] = round(hit * 100.0, 2)
    return out


def unpack_col(series: pd.Series) -> np.ndarray:
    arr = np.vstack([np.frombuffer(b, dtype=np.float16) for b in series.tolist()]).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), 0.0)


def serialize_head_for_web(head: ProjectionHead) -> dict:
    """Serialize Linear -> GELU -> LayerNorm -> Linear weights as base64 float32 for browser JS."""
    lin1: nn.Linear = head.net[0]
    ln: nn.LayerNorm = head.net[2]
    lin2: nn.Linear = head.net[4]

    def enc(t: torch.Tensor) -> dict:
        arr = t.detach().cpu().numpy().astype("<f4")
        return {"shape": list(arr.shape), "b64": base64.b64encode(arr.tobytes()).decode("ascii")}

    return {
        "w1": enc(lin1.weight),
        "b1": enc(lin1.bias),
        "ln_w": enc(ln.weight),
        "ln_b": enc(ln.bias),
        "w2": enc(lin2.weight),
        "b2": enc(lin2.bias),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tri-modal contrastive birdsong adapter")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/adapter"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--shared-dim", type=int, default=256)
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v1")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[adapter] Loading {args.dataset} on {device}...")

    df = pd.read_parquet(args.dataset)
    audio_np = unpack_col(df["audio_emb"])
    photo_np = unpack_col(df["photo_emb"])
    text_np = unpack_col(df["text_emb"])
    has_photo = df["has_photo"].values.astype(bool)
    has_text = df["has_text"].values.astype(bool)

    n = len(df)
    audio_dim, photo_dim, text_dim = audio_np.shape[1], photo_np.shape[1], text_np.shape[1]
    print(f"[adapter] N={n:,} | audio={audio_dim}-D | photo={photo_dim}-D ({has_photo.sum():,} valid) | text={text_dim}-D")

    # 90/10 train/val split
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    val_n = max(10, int(0.1 * n))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    audio_t = torch.from_numpy(audio_np).to(device)
    photo_t = torch.from_numpy(photo_np).to(device)
    text_t = torch.from_numpy(text_np).to(device)
    has_photo_t = torch.from_numpy(has_photo).to(device)
    has_text_t = torch.from_numpy(has_text).to(device)

    model = TriModalAdapter(audio_dim, photo_dim, text_dim, shared_dim=args.shared_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1.0
    best_state = None
    bs = min(args.batch_size, max(8, len(train_idx) // 2))

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        total_loss = 0.0
        steps = 0

        for i in range(0, len(order), bs):
            idx = torch.from_numpy(order[i : i + bs]).to(device)
            if len(idx) < 4:
                continue
            a = model.audio_proj(audio_t[idx])
            scale = model.scale()
            loss = torch.tensor(0.0, device=device)

            t_mask = has_text_t[idx]
            if t_mask.sum() >= 4:
                t_z = model.text_proj(text_t[idx[t_mask]])
                loss = loss + info_nce(a[t_mask], t_z, scale)

            p_mask = has_photo_t[idx]
            if p_mask.sum() >= 4:
                p_z = model.photo_proj(photo_t[idx[p_mask]])
                loss = loss + info_nce(a[p_mask], p_z, scale)

            pt_mask = t_mask & p_mask
            if pt_mask.sum() >= 4:
                loss = loss + 0.5 * info_nce(
                    model.photo_proj(photo_t[idx[pt_mask]]),
                    model.text_proj(text_t[idx[pt_mask]]),
                    scale,
                )

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        sched.step()

        if epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                vi = torch.from_numpy(val_idx).to(device)
                va = model.audio_proj(audio_t[vi])
                vt = model.text_proj(text_t[vi])
                t2a = recall_at_k(vt, va)
                p_mask = has_photo_t[vi]
                p2a = recall_at_k(model.photo_proj(photo_t[vi[p_mask]]), va[p_mask]) if p_mask.sum() >= 4 else {}
                score = t2a.get("R@10", 0.0) + p2a.get("R@10", 0.0)
                if score >= best_score:
                    best_score = score
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"[epoch {epoch:02d}/{args.epochs}] loss={total_loss / max(steps, 1):.4f} | "
                    f"val Text->Audio {t2a} | Photo->Audio {p2a}"
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Export PyTorch checkpoint
    pt_path = args.out_dir / "adapter_weights.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "audio_dim": audio_dim,
            "photo_dim": photo_dim,
            "text_dim": text_dim,
            "shared_dim": args.shared_dim,
        },
        pt_path,
    )

    # Export all species projected into shared 256-D space for instant browser search
    with torch.no_grad():
        aligned_audio = model.audio_proj(audio_t).cpu().numpy().astype("<f2")
    aligned_bin = args.out_dir / "aligned_audio_256_fp16.bin"
    aligned_audio.tofile(aligned_bin)

    # Export lightweight browser weights for TextProj & PhotoProj
    web_weights = {
        "sharedDim": args.shared_dim,
        "textDim": text_dim,
        "photoDim": photo_dim,
        "audioDim": audio_dim,
        "textProj": serialize_head_for_web(model.text_proj),
        "photoProj": serialize_head_for_web(model.photo_proj),
    }
    web_json = args.out_dir / "adapter_web.json"
    web_json.write_text(json.dumps(web_weights, separators=(",", ":")), encoding="utf-8")

    print(
        f"[done] Saved:\n"
        f"  {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  {aligned_bin} ({aligned_bin.stat().st_size / 1e6:.2f} MB)\n"
        f"  {web_json} ({web_json.stat().st_size / 1e6:.2f} MB)"
    )

    # Push to Hugging Face Hub if token is available
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and args.hf_repo:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True)
        for local_f, remote_f in [
            (pt_path, f"{args.hf_prefix}/adapter/adapter_weights.pt"),
            (aligned_bin, f"{args.hf_prefix}/adapter/aligned_audio_256_fp16.bin"),
            (web_json, f"{args.hf_prefix}/adapter/adapter_web.json"),
            (args.dataset, f"{args.hf_prefix}/aligned_dataset.parquet"),
        ]:
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=remote_f,
                repo_id=args.hf_repo,
                repo_type="dataset",
            )
            print(f"[hf] Uploaded {remote_f}")


if __name__ == "__main__":
    main()
