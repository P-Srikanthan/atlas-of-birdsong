"""Train v2 Multi-Clip Tri-Modal Contrastive Adapter on Colab GPU.

Improvements over v1:
  1. Re-embeds enriched vocalization text (Wikipedia + Xeno-Canto call types & recordist remarks)
     using BAAI/bge-small-en-v1.5 (both full & acoustic-only views for augmentation).
  2. Multi-clip acoustic sampling across ALL 17,170 Perch 2.0 recordings (samples a random clip
     per species each epoch + slight embedding noise to eliminate overfitting).
  3. Stronger regularization: dropout=0.35, weight_decay=5e-2, label_smoothing=0.08,
     cosine LR with warmup, capped temperature, and per-epoch validation checkpointing.
  4. Evaluates on the EXACT same 810 held-out unseen species split as v1 for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 256, dropout: float = 0.35):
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
        self.audio_proj = ProjectionHead(audio_dim, 512, shared_dim, dropout=0.35)
        self.photo_proj = ProjectionHead(photo_dim, 512, shared_dim, dropout=0.35)
        self.text_proj = ProjectionHead(text_dim, 512, shared_dim, dropout=0.35)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.08)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=22.0)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, scale: torch.Tensor, label_smoothing: float = 0.08) -> torch.Tensor:
    logits = scale * (z1 @ z2.T)
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (
        F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        + F.cross_entropy(logits.T, labels, label_smoothing=label_smoothing)
    )


@torch.no_grad()
def recall_at_k(query: torch.Tensor, target: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    sim = query @ target.T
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


def embed_texts_bge(texts: list[str], device: torch.device) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    model_id = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModel.from_pretrained(model_id).to(device).eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            enc = tok(texts[i : i + 256], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = mod(**enc).last_hidden_state[:, 0]
                out = F.normalize(out, p=2, dim=-1)
            chunks.append(out.cpu().numpy().astype(np.float32))
    del mod, tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0)


def serialize_head_for_web(head: ProjectionHead) -> dict:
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
    parser = argparse.ArgumentParser(description="Train v2 multi-clip tri-modal contrastive adapter")
    parser.add_argument("--species-parquet", type=Path, required=True)
    parser.add_argument("--clips-parquet", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/adapter_v2"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--shared-dim", type=int, default=256)
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v2")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v2] Loading species & multi-clip datasets on {device}...", flush=True)

    sp_df = pd.read_parquet(args.species_parquet)
    cl_df = pd.read_parquet(args.clips_parquet)

    n = len(sp_df)
    medoid_audio_np = unpack_col(sp_df["audio_emb"])
    centroid_audio_np = unpack_col(sp_df["centroid_audio_emb"])
    photo_np = unpack_col(sp_df["photo_emb"])
    has_photo = sp_df["has_photo"].values.astype(bool)

    # Re-embed enriched rich_text + acoustic_text using BGE-small on GPU (~10s)
    print(f"[v2] Re-embedding {n:,} enriched Wikipedia+Xeno-Canto descriptions with BGE-small...", flush=True)
    rich_text_np = embed_texts_bge(sp_df["rich_text"].fillna("").tolist(), device)
    ac_text_np = embed_texts_bge(sp_df["acoustic_text"].fillna("").tolist(), device)

    # Unpack all 17,170 clips and index by species_idx
    all_clips_np = unpack_col(cl_df["embedding"])
    clip_sp_idx = cl_df["species_idx"].values
    sp_to_clip_indices: dict[int, list[int]] = defaultdict(list)
    for ci, si in enumerate(clip_sp_idx):
        sp_to_clip_indices[int(si)].append(ci)

    audio_dim, photo_dim, text_dim = medoid_audio_np.shape[1], photo_np.shape[1], rich_text_np.shape[1]
    print(
        f"[v2] N={n:,} species | {len(all_clips_np):,} total clips | "
        f"audio={audio_dim}-D | photo={photo_dim}-D ({has_photo.sum():,} valid) | text={text_dim}-D",
        flush=True,
    )

    # EXACT same 90/10 held-out unseen species split as v1 (seed 42)!
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    val_n = max(10, int(0.1 * n))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    all_clips_t = torch.from_numpy(all_clips_np).to(device)
    centroid_t = torch.from_numpy(centroid_audio_np).to(device)
    medoid_t = torch.from_numpy(medoid_audio_np).to(device)
    photo_t = torch.from_numpy(photo_np).to(device)
    rich_text_t = torch.from_numpy(rich_text_np).to(device)
    ac_text_t = torch.from_numpy(ac_text_np).to(device)
    has_photo_t = torch.from_numpy(has_photo).to(device)

    model = TriModalAdapter(audio_dim, photo_dim, text_dim, shared_dim=args.shared_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-2)

    def lr_lambda(ep: int) -> float:
        warmup = 4
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        progress = (ep - warmup) / max(1, args.epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_metrics = {}
    best_state = None
    bs = args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        total_loss = 0.0
        steps = 0

        for i in range(0, len(order), bs):
            sp_batch = order[i : i + bs]
            if len(sp_batch) < 16:
                continue

            # Sample a RANDOM clip per species (or centroid 25% of the time) for acoustic augmentation!
            sampled_clip_ids = [
                sp_to_clip_indices[int(si)][int(rng.integers(0, len(sp_to_clip_indices[int(si)])))]
                for si in sp_batch
            ]
            idx = torch.from_numpy(sp_batch).to(device)
            c_idx = torch.tensor(sampled_clip_ids, dtype=torch.long, device=device)

            a_in = all_clips_t[c_idx]
            # Mix with centroid 25% of the time + light Gaussian noise augmentation
            use_cent = (torch.rand(len(idx), 1, device=device) < 0.25)
            a_in = torch.where(use_cent, centroid_t[idx], a_in)
            a_in = F.normalize(a_in + 0.03 * torch.randn_like(a_in), p=2, dim=-1)

            # Randomly alternate between full rich_text and pure acoustic_text (50/50)
            use_ac_only = (torch.rand(len(idx), 1, device=device) < 0.5)
            t_in = torch.where(use_ac_only, ac_text_t[idx], rich_text_t[idx])
            t_in = F.normalize(t_in + 0.02 * torch.randn_like(t_in), p=2, dim=-1)

            a = model.audio_proj(a_in)
            t_z = model.text_proj(t_in)
            scale = model.scale()

            loss = info_nce(a, t_z, scale, label_smoothing=0.08)

            p_mask = has_photo_t[idx]
            if p_mask.sum() >= 8:
                p_in = F.normalize(photo_t[idx[p_mask]] + 0.02 * torch.randn_like(photo_t[idx[p_mask]]), p=2, dim=-1)
                p_z = model.photo_proj(p_in)
                loss = loss + info_nce(a[p_mask], p_z, scale, label_smoothing=0.08)
                loss = loss + 0.5 * info_nce(p_z, t_z[p_mask], scale, label_smoothing=0.08)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        sched.step()

        # Evaluate EVERY epoch on the 810 held-out unseen species
        model.eval()
        with torch.no_grad():
            vi = torch.from_numpy(val_idx).to(device)
            va = model.audio_proj(centroid_t[vi])
            vt = model.text_proj(rich_text_t[vi])
            t2a = recall_at_k(vt, va)
            p_mask = has_photo_t[vi]
            p2a = recall_at_k(model.photo_proj(photo_t[vi[p_mask]]), va[p_mask])
            score = t2a["R@10"] + p2a["R@10"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_metrics = {"Text->Audio": t2a, "Photo->Audio": p2a}
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
                print(
                    f"[v2 ep {epoch:02d}/{args.epochs}] loss={total_loss / max(steps, 1):.4f} | "
                    f"val Text->Audio {t2a} | Photo->Audio {p2a}",
                    flush=True,
                )

    print(f"\n[v2] BEST epoch {best_epoch}: {best_metrics}", flush=True)
    assert best_state is not None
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
            "best_epoch": best_epoch,
            "val_metrics": best_metrics,
        },
        pt_path,
    )

    # Export centroid-projected 256-D aligned audio embeddings for instant browser search
    with torch.no_grad():
        aligned_audio = model.audio_proj(centroid_t).cpu().numpy().astype("<f2")
    aligned_bin = args.out_dir / "aligned_audio_256_fp16.bin"
    aligned_audio.tofile(aligned_bin)

    # Also export enriched BGE-small text embeddings (float16)
    text_bin = args.out_dir / "text_embeddings_fp16.bin"
    rich_text_np.astype("<f2").tofile(text_bin)

    web_weights = {
        "sharedDim": args.shared_dim,
        "textDim": text_dim,
        "photoDim": photo_dim,
        "audioDim": audio_dim,
        "version": "v2-multiclip-xc",
        "valMetrics": best_metrics,
        "textProj": serialize_head_for_web(model.text_proj),
        "photoProj": serialize_head_for_web(model.photo_proj),
    }
    web_json = args.out_dir / "adapter_web.json"
    web_json.write_text(json.dumps(web_weights, separators=(",", ":")), encoding="utf-8")

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and args.hf_repo:
        api = HfApi(token=hf_token)
        for local_f, remote_f in [
            (pt_path, f"{args.hf_prefix}/adapter/adapter_weights.pt"),
            (aligned_bin, f"{args.hf_prefix}/adapter/aligned_audio_256_fp16.bin"),
            (web_json, f"{args.hf_prefix}/adapter/adapter_web.json"),
            (text_bin, f"{args.hf_prefix}/adapter/text_embeddings_fp16.bin"),
        ]:
            api.upload_file(
                path_or_fileobj=str(local_f),
                path_in_repo=remote_f,
                repo_id=args.hf_repo,
                repo_type="dataset",
            )
            print(f"[hf] Uploaded {remote_f}", flush=True)


if __name__ == "__main__":
    main()
