"""Colab GPU Embedding Extraction Pipeline for Atlas of Birdsong.

Extracts:
  1. Text embeddings: BAAI/bge-small-en-v1.5 (384-D, float16) on vocalization descriptions
  2. Photo embeddings: BioCLIP-2 (hf-hub:imageomics/bioclip-2, 768-D, float16) on top iNat photo
  3. Audio embeddings: Perch 2.0 (google/bird-vocalization-classifier/tensorFlow2/perch_v2, 1536-D, float16)
     streaming Xeno-Canto audio in RAM, picking highest bird-band energy 5s window (32 kHz).

Checkpoints every --shard-size species to Hugging Face Hub so disconnects never lose work.

Usage on Colab:
  python 01_extract_embeddings.py --data-dir /content/data --out-dir /content/out_smoke --limit 50 --hf-repo Prahalad2208/atlas-of-birdsong-data --hf-prefix smoke
  python 01_extract_embeddings.py --data-dir /content/data --out-dir /content/out --shard-size 500 --hf-repo Prahalad2208/atlas-of-birdsong-data
"""

from __future__ import annotations

import argparse
import gc
import io
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Must be set before importing TensorFlow so PyTorch and TF can share GPU memory cleanly.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import httpx
import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from PIL import Image

SAMPLE_RATE = 32_000
WINDOW_SECS = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECS  # 160,000
MAX_DECODE_SECS = 60  # Cap decode length to avoid huge 10-min files blowing RAM


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def ensure_hf_repo(api: HfApi | None, repo_id: str | None) -> set[str]:
    if not api or not repo_id:
        return set()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    try:
        return set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except Exception:
        return set()


def upload_shard(api: HfApi | None, repo_id: str | None, local_path: Path, path_in_repo: str) -> None:
    if not api or not repo_id:
        return
    for attempt in range(3):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
            )
            return
        except Exception as e:
            print(f"[hf] Upload retry {attempt + 1}/3 failed for {path_in_repo}: {e}")
            time.sleep(2 * (attempt + 1))


# ---------------------------------------------------------------------------
# Phase 1: Text Embeddings (BAAI/bge-small-en-v1.5)
# ---------------------------------------------------------------------------
def run_text_embeddings(
    species_df: pd.DataFrame,
    out_dir: Path,
    api: HfApi | None,
    hf_repo: str | None,
    hf_prefix: str,
    existing_remote: set[str],
) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    remote_path = f"{hf_prefix}/text_embeddings.parquet"
    local_path = out_dir / "text_embeddings.parquet"
    if local_path.exists() or remote_path in existing_remote:
        print(f"[text] Already exists ({remote_path}), skipping.")
        return

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "BAAI/bge-small-en-v1.5"
    print(f"[text] Loading {model_id} on {device} for {len(species_df):,} species...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    texts = species_df["vocalization_text"].fillna("").astype(str).tolist()
    all_embs: list[np.ndarray] = []
    batch_size = 256

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                out = model(**enc)
                # CLS pooling for BGE
                emb = out.last_hidden_state[:, 0]
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            all_embs.append(emb.cpu().numpy().astype(np.float16))

    embs = np.concatenate(all_embs, axis=0)
    df_out = pd.DataFrame(
        {
            "species_id": species_df["species_id"].values,
            "ebird_species_code": species_df["ebird_species_code"].values,
            "embedding": [e.tobytes() for e in embs],
            "dim": embs.shape[1],
        }
    )
    df_out.to_parquet(local_path, index=False)
    upload_shard(api, hf_repo, local_path, remote_path)
    print(f"[text] Done: {embs.shape} in {time.time() - t0:.1f}s -> {local_path.name}")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Phase 2: Photo Embeddings (BioCLIP-2)
# ---------------------------------------------------------------------------
def fetch_photo_bytes(url: str, client: httpx.Client) -> bytes | None:
    if not url:
        return None
    for attempt in range(2):
        try:
            r = client.get(url, timeout=15.0)
            if r.status_code == 200 and len(r.content) > 500:
                return r.content
            if r.status_code in (404, 410):
                return None
        except Exception:
            if attempt == 1:
                return None
            time.sleep(0.5)
    return None


def run_photo_embeddings(
    species_df: pd.DataFrame,
    out_dir: Path,
    shard_size: int,
    api: HfApi | None,
    hf_repo: str | None,
    hf_prefix: str,
    existing_remote: set[str],
    workers: int = 24,
) -> None:
    import open_clip
    import torch

    photo_df = species_df[species_df["photo_url"].notna() & (species_df["photo_url"] != "")].reset_index(drop=True)
    if len(photo_df) == 0:
        print("[photo] No species with photo_url, skipping.")
        return

    # Check if all shards already done before loading model
    num_shards = (len(photo_df) + shard_size - 1) // shard_size
    pending_shards = []
    for s_idx in range(num_shards):
        remote_p = f"{hf_prefix}/shards/photo_shard_{s_idx:04d}.parquet"
        local_p = out_dir / "shards" / f"photo_shard_{s_idx:04d}.parquet"
        if not local_p.exists() and remote_p not in existing_remote:
            pending_shards.append(s_idx)

    if not pending_shards:
        print(f"[photo] All {num_shards} shards already exist, skipping.")
        return

    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[photo] Loading BioCLIP-2 (hf-hub:imageomics/bioclip-2) on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    model = model.to(device).eval()

    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (open-source bioacoustics)"}
    limits = httpx.Limits(max_connections=workers + 8, max_keepalive_connections=workers)
    with httpx.Client(headers=headers, follow_redirects=True, limits=limits) as client:
        for s_idx in pending_shards:
            t0 = time.time()
            start = s_idx * shard_size
            end = min(start + shard_size, len(photo_df))
            sub = photo_df.iloc[start:end]

            # Download images in parallel into RAM
            images_ok: list[tuple[str, str, str, Any]] = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(fetch_photo_bytes, row.photo_url, client): row
                    for row in sub.itertuples(index=False)
                }
                for fut in as_completed(fut_map):
                    row = fut_map[fut]
                    raw = fut.result()
                    if raw is None:
                        continue
                    try:
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                        tensor = preprocess(img)
                        images_ok.append((row.species_id, row.ebird_species_code, row.photo_url, tensor))
                    except Exception:
                        continue

            if not images_ok:
                print(f"[photo] Shard {s_idx:04d}: 0 valid images, skipping.")
                continue

            # Batch inference on GPU
            embs_list: list[np.ndarray] = []
            batch_size = 64
            with torch.no_grad():
                for i in range(0, len(images_ok), batch_size):
                    bt = torch.stack([x[3] for x in images_ok[i : i + batch_size]]).to(device)
                    with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                        feat = model.encode_image(bt)
                        feat = feat / feat.norm(dim=-1, keepdim=True)
                    embs_list.append(feat.cpu().numpy().astype(np.float16))

            embs = np.concatenate(embs_list, axis=0)
            shard_df = pd.DataFrame(
                {
                    "species_id": [x[0] for x in images_ok],
                    "ebird_species_code": [x[1] for x in images_ok],
                    "photo_url": [x[2] for x in images_ok],
                    "embedding": [e.tobytes() for e in embs],
                    "dim": embs.shape[1],
                }
            )
            local_p = out_dir / "shards" / f"photo_shard_{s_idx:04d}.parquet"
            remote_p = f"{hf_prefix}/shards/photo_shard_{s_idx:04d}.parquet"
            shard_df.to_parquet(local_p, index=False)
            upload_shard(api, hf_repo, local_p, remote_p)
            print(
                f"[photo] Shard {s_idx + 1}/{num_shards}: {len(shard_df)}/{len(sub)} ok "
                f"({embs.shape}) in {time.time() - t0:.1f}s"
            )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Phase 3: Audio Embeddings (Perch 2.0)
# ---------------------------------------------------------------------------
def decode_audio_to_32k_mono(raw_bytes: bytes) -> np.ndarray | None:
    """Decode arbitrary audio bytes (MP3/WAV/OGG/M4A) in RAM via ffmpeg pipe -> float32 @ 32kHz."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-t",
                str(MAX_DECODE_SECS),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=25,
        )
        if proc.returncode != 0 or len(proc.stdout) < 4000:
            return None
        audio = np.frombuffer(proc.stdout, dtype=np.float32)
        if not np.isfinite(audio).all():
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        return audio
    except Exception:
        return None


def select_best_5s_window(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Select the highest bird-band (1-10 kHz) energy 5-second window from 32kHz mono audio."""
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        if n == 0:
            return np.zeros(WINDOW_SAMPLES, dtype=np.float32), 0.0
        # Tile short clips cleanly or zero-pad
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        padded[:n] = audio
        return padded, 0.0

    # Compute 1-second frame energies in the 1-10 kHz bird vocalization band
    hop = SAMPLE_RATE  # 1s stride
    n_secs = n // hop
    if n_secs <= WINDOW_SECS:
        return audio[:WINDOW_SAMPLES].copy(), 0.0

    sec_energy = np.zeros(n_secs, dtype=np.float32)
    # 1-second FFT bins: freq = k Hz, so 1000..10000 Hz = bins 1000..10000
    for s in range(n_secs):
        chunk = audio[s * hop : (s + 1) * hop]
        spec = np.abs(np.fft.rfft(chunk))
        sec_energy[s] = float(np.mean(spec[1000:10000] ** 2))

    # Moving sum over 5 consecutive seconds
    win_scores = np.convolve(sec_energy, np.ones(WINDOW_SECS, dtype=np.float32), mode="valid")
    best_sec = int(np.argmax(win_scores))
    start_idx = best_sec * hop
    window = audio[start_idx : start_idx + WINDOW_SAMPLES]
    if len(window) < WINDOW_SAMPLES:
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        padded[: len(window)] = window
        window = padded
    return window.copy(), float(best_sec)


def fetch_and_window_audio(url: str, client: httpx.Client) -> tuple[np.ndarray, float] | None:
    if not url:
        return None
    for attempt in range(3):
        try:
            r = client.get(url, timeout=25.0)
            if r.status_code == 200 and len(r.content) > 1000:
                audio = decode_audio_to_32k_mono(r.content)
                if audio is None:
                    return None
                return select_best_5s_window(audio)
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code in (404, 410):
                return None
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None


def load_perch_v2():
    """Download and load Google Perch 2.0 SavedModel via kagglehub."""
    import kagglehub
    import tensorflow as tf

    print("[audio] Downloading/loading Perch 2.0 from Kaggle Models...")
    model_dir = kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/perch_v2")
    print(f"[audio] Perch 2.0 path: {model_dir}")
    loaded = tf.saved_model.load(model_dir)
    infer = loaded.signatures["serving_default"]
    print("[audio] Perch 2.0 input signature:", infer.structured_input_signature)
    print("[audio] Perch 2.0 output signature:", infer.structured_outputs)

    # Identify input key and embedding output key
    _, kwargs_spec = infer.structured_input_signature
    input_key = next(iter(kwargs_spec.keys()))

    out_keys = list(infer.structured_outputs.keys())
    emb_key = None
    if "embedding" in out_keys:
        emb_key = "embedding"
    else:
        for k, spec in infer.structured_outputs.items():
            if len(spec.shape) == 2 and spec.shape[-1] in (1536, 1280):
                emb_key = k
                break
    if emb_key is None:
        raise RuntimeError(f"Could not find 2D embedding output key in {infer.structured_outputs}")

    print(f"[audio] Using input_key='{input_key}', emb_key='{emb_key}'")
    return tf, infer, input_key, emb_key


def run_audio_embeddings(
    species_df: pd.DataFrame,
    audio_df: pd.DataFrame,
    out_dir: Path,
    shard_size: int,
    max_clips_per_species: int,
    api: HfApi | None,
    hf_repo: str | None,
    hf_prefix: str,
    existing_remote: set[str],
    workers: int = 16,
) -> None:
    # Filter audio_df to target species and cap clips per species
    target_ids = set(species_df["species_id"].tolist())
    sub_audio = audio_df[audio_df["species_id"].isin(target_ids)].copy()
    sub_audio = (
        sub_audio.sort_values(["species_id", "quality_score", "duration_ms"], ascending=[True, False, False])
        .groupby("species_id", sort=False)
        .head(max_clips_per_species)
        .reset_index(drop=True)
    )

    species_with_audio = sub_audio["species_id"].drop_duplicates().tolist()
    if not species_with_audio:
        print("[audio] No audio clips to process, skipping.")
        return

    num_shards = (len(species_with_audio) + shard_size - 1) // shard_size
    pending_shards = []
    for s_idx in range(num_shards):
        remote_p = f"{hf_prefix}/shards/audio_shard_{s_idx:04d}.parquet"
        local_p = out_dir / "shards" / f"audio_shard_{s_idx:04d}.parquet"
        if not local_p.exists() and remote_p not in existing_remote:
            pending_shards.append(s_idx)

    if not pending_shards:
        print(f"[audio] All {num_shards} shards already exist, skipping.")
        return

    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    tf, infer, input_key, emb_key = load_perch_v2()

    # Warmup call
    dummy = tf.zeros((1, WINDOW_SAMPLES), dtype=tf.float32)
    warm = infer(**{input_key: dummy})[emb_key].numpy()
    print(f"[audio] Perch 2.0 warmup ok -> embedding shape {warm.shape}")

    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (open-source bioacoustics research)"}
    limits = httpx.Limits(max_connections=workers + 8, max_keepalive_connections=workers)

    with httpx.Client(headers=headers, follow_redirects=True, limits=limits) as client:
        for s_idx in pending_shards:
            t0 = time.time()
            s_start = s_idx * shard_size
            s_end = min(s_start + shard_size, len(species_with_audio))
            shard_sp_ids = set(species_with_audio[s_start:s_end])
            shard_clips = sub_audio[sub_audio["species_id"].isin(shard_sp_ids)]

            rows_meta: list[tuple[str, str, str, str, float]] = []
            windows_buf: list[np.ndarray] = []
            embs_chunks: list[np.ndarray] = []
            batch_size = 32

            def flush_batch() -> None:
                if not windows_buf:
                    return
                arr = np.stack(windows_buf, axis=0).astype(np.float32)
                out = infer(**{input_key: tf.constant(arr)})[emb_key].numpy()
                out = l2_normalize(out).astype(np.float16)
                embs_chunks.append(out)
                windows_buf.clear()

            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(fetch_and_window_audio, row.url, client): row
                    for row in shard_clips.itertuples(index=False)
                }
                done_clips = 0
                for fut in as_completed(fut_map):
                    row = fut_map[fut]
                    done_clips += 1
                    res = fut.result()
                    if res is None:
                        continue
                    win, start_s = res
                    rows_meta.append(
                        (row.media_id, row.species_id, row.ebird_species_code, row.url, start_s)
                    )
                    windows_buf.append(win)
                    if len(windows_buf) >= batch_size:
                        flush_batch()
                    if done_clips % 250 == 0:
                        print(
                            f"  [audio] shard {s_idx + 1}/{num_shards}: "
                            f"{done_clips}/{len(shard_clips)} clips fetched ({len(rows_meta)} ok, {time.time() - t0:.0f}s)"
                        )

            flush_batch()

            if not rows_meta:
                print(f"[audio] Shard {s_idx:04d}: 0 valid clips, skipping.")
                continue

            embs = np.concatenate(embs_chunks, axis=0)
            shard_df = pd.DataFrame(
                {
                    "media_id": [x[0] for x in rows_meta],
                    "species_id": [x[1] for x in rows_meta],
                    "ebird_species_code": [x[2] for x in rows_meta],
                    "url": [x[3] for x in rows_meta],
                    "window_start_s": [x[4] for x in rows_meta],
                    "embedding": [e.tobytes() for e in embs],
                    "dim": embs.shape[1],
                }
            )
            local_p = out_dir / "shards" / f"audio_shard_{s_idx:04d}.parquet"
            remote_p = f"{hf_prefix}/shards/audio_shard_{s_idx:04d}.parquet"
            shard_df.to_parquet(local_p, index=False)
            upload_shard(api, hf_repo, local_p, remote_p)
            print(
                f"[audio] Shard {s_idx + 1}/{num_shards}: {len(shard_df)}/{len(shard_clips)} clips ok "
                f"across {shard_df['species_id'].nunique()} species ({embs.shape}) in {time.time() - t0:.1f}s"
            )


def select_smoke_species(species_df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Pick a taxonomically diverse subset of species that have both audio and photo."""
    both = species_df[(species_df["audio_count"] > 0) & species_df["photo_url"].notna()].copy()
    if len(both) <= limit:
        return both.reset_index(drop=True)
    # Take 1 per family first for maximum acoustic & taxonomic diversity
    by_fam = both.groupby("family", sort=True).head(1)
    if len(by_fam) >= limit:
        return by_fam.sample(n=limit, random_state=42).reset_index(drop=True)
    rem = both[~both["species_id"].isin(by_fam["species_id"])].sample(
        n=limit - len(by_fam), random_state=42
    )
    return pd.concat([by_fam, rem], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Perch 2.0, BioCLIP-2, and text embeddings on Colab GPU")
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/out"))
    parser.add_argument("--limit", type=int, default=0, help="Limit to N diverse species (for smoke testing)")
    parser.add_argument("--shard-size", type=int, default=500, help="Species per checkpoint shard")
    parser.add_argument("--max-clips-per-species", type=int, default=3, help="Max Xeno-Canto clips per species")
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v1")
    parser.add_argument("--audio-workers", type=int, default=16)
    parser.add_argument("--photo-workers", type=int, default=24)
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--skip-photo", action="store_true")
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token) if hf_token else None
    existing_remote = ensure_hf_repo(api, args.hf_repo)
    print(f"[init] HF repo={args.hf_repo} (prefix={args.hf_prefix}), existing remote files={len(existing_remote)}")

    species_df = pd.read_parquet(args.data_dir / "manifest_species.parquet")
    audio_df = pd.read_parquet(args.data_dir / "manifest_audio.parquet")

    if args.limit > 0:
        species_df = select_smoke_species(species_df, args.limit)
        print(f"[init] Smoke-test mode: selected {len(species_df)} diverse species across {species_df['family'].nunique()} families.")
    else:
        # Keep all species that have at least audio or photo
        species_df = species_df[species_df["audio_count"] > 0].reset_index(drop=True)
        print(f"[init] Full mode: {len(species_df):,} species with audio.")

    if not args.skip_text:
        run_text_embeddings(species_df, args.out_dir, api, args.hf_repo, args.hf_prefix, existing_remote)
    if not args.skip_photo:
        run_photo_embeddings(
            species_df, args.out_dir, args.shard_size, api, args.hf_repo, args.hf_prefix, existing_remote, args.photo_workers
        )
    if not args.skip_audio:
        run_audio_embeddings(
            species_df,
            audio_df,
            args.out_dir,
            args.shard_size,
            args.max_clips_per_species,
            api,
            args.hf_repo,
            args.hf_prefix,
            existing_remote,
            args.audio_workers,
        )

    print("[done] All requested embedding phases complete!")


if __name__ == "__main__":
    main()
