"""Extract Perch 2.0 (1536-D, float16) embeddings on Colab GPU for new Song & Call clips
not already covered by v1 embeddings. Checkpoints every 500 clips to HF Hub.

Usage on Colab:
  python3 -u /content/05_extract_song_call.py --manifest /content/manifest_songs_calls.parquet --out-dir /content/out_sc --hf-repo Prahalad2208/atlas-of-birdsong-data --hf-prefix v2_song_call
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import httpx
import numpy as np
import pandas as pd
from huggingface_hub import HfApi

SAMPLE_RATE = 32_000
WINDOW_SECS = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECS
MAX_DECODE_SECS = 60


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def decode_audio_to_32k_mono(raw_bytes: bytes) -> np.ndarray | None:
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0", "-t", str(MAX_DECODE_SECS),
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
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
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        if n > 0:
            padded[:n] = audio
        return padded, 0.0
    hop = SAMPLE_RATE
    n_secs = n // hop
    if n_secs <= WINDOW_SECS:
        return audio[:WINDOW_SAMPLES].copy(), 0.0
    sec_energy = np.zeros(n_secs, dtype=np.float32)
    for s in range(n_secs):
        chunk = audio[s * hop : (s + 1) * hop]
        spec = np.abs(np.fft.rfft(chunk))
        sec_energy[s] = float(np.mean(spec[1000:10000] ** 2))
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
                time.sleep(2.5 * (attempt + 1))
                continue
            if r.status_code in (404, 410):
                return None
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None


def load_perch_v2():
    import kagglehub
    import tensorflow as tf

    model_dir = kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/perch_v2")
    loaded = tf.saved_model.load(model_dir)
    infer = loaded.signatures["serving_default"]
    _, kwargs_spec = infer.structured_input_signature
    input_key = next(iter(kwargs_spec.keys()))
    emb_key = "embedding"
    return tf, infer, input_key, emb_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/out_sc"))
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v2_song_call")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shards").mkdir(parents=True, exist_ok=True)

    tok = os.environ.get("HF_TOKEN")
    api = HfApi(token=tok) if tok else None
    existing_remote = set(api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset")) if api else set()

    df = pd.read_parquet(args.manifest)
    todo = df[~df["already_embedded"]].reset_index(drop=True)
    print(f"[sc-gpu] Total manifest={len(df):,} | Reused={len(df)-len(todo):,} | New to embed={len(todo):,}", flush=True)
    if len(todo) == 0:
        print("[sc-gpu] Nothing new to embed!", flush=True)
        return

    num_shards = (len(todo) + args.shard_size - 1) // args.shard_size
    pending = [
        s for s in range(num_shards)
        if not (args.out_dir / "shards" / f"sc_shard_{s:04d}.parquet").exists()
        and f"{args.hf_prefix}/shards/sc_shard_{s:04d}.parquet" not in existing_remote
    ]
    if not pending:
        print(f"[sc-gpu] All {num_shards} shards already exist!", flush=True)
        return

    tf, infer, input_key, emb_key = load_perch_v2()
    warm = infer(**{input_key: tf.zeros((1, WINDOW_SAMPLES), dtype=tf.float32)})[emb_key].numpy()
    print(f"[sc-gpu] Perch 2.0 ready -> {warm.shape}", flush=True)

    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}
    limits = httpx.Limits(max_connections=args.workers + 6, max_keepalive_connections=args.workers)

    with httpx.Client(headers=headers, follow_redirects=True, limits=limits) as client:
        for s_idx in pending:
            t0 = time.time()
            sub = todo.iloc[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
            meta_rows = []
            win_buf = []
            emb_chunks = []

            def flush():
                if not win_buf:
                    return
                arr = np.stack(win_buf, axis=0).astype(np.float32)
                out = infer(**{input_key: tf.constant(arr)})[emb_key].numpy()
                emb_chunks.append(l2_normalize(out).astype(np.float16))
                win_buf.clear()

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(fetch_and_window_audio, row.url, client): row for row in sub.itertuples(index=False)}
                done = 0
                for fut in as_completed(fut_map):
                    row = fut_map[fut]
                    done += 1
                    res = fut.result()
                    if res is None:
                        continue
                    win, start_s = res
                    meta_rows.append((row.xc_id, row.species_id, row.ebird_species_code, row.vocal_type, row.url, start_s))
                    win_buf.append(win)
                    if len(win_buf) >= 32:
                        flush()
                    if done % 125 == 0:
                        print(f"  [sc-gpu] shard {s_idx+1}/{num_shards}: {done}/{len(sub)} ({len(meta_rows)} ok, {time.time()-t0:.0f}s)", flush=True)
            flush()

            if not meta_rows:
                continue
            embs = np.concatenate(emb_chunks, axis=0)
            shard_df = pd.DataFrame({
                "xc_id": [x[0] for x in meta_rows],
                "species_id": [x[1] for x in meta_rows],
                "ebird_species_code": [x[2] for x in meta_rows],
                "vocal_type": [x[3] for x in meta_rows],
                "url": [x[4] for x in meta_rows],
                "window_start_s": [x[5] for x in meta_rows],
                "embedding": [e.tobytes() for e in embs],
                "dim": embs.shape[1],
            })
            local_p = args.out_dir / "shards" / f"sc_shard_{s_idx:04d}.parquet"
            remote_p = f"{args.hf_prefix}/shards/sc_shard_{s_idx:04d}.parquet"
            shard_df.to_parquet(local_p, index=False)
            if api:
                api.upload_file(path_or_fileobj=str(local_p), path_in_repo=remote_p, repo_id=args.hf_repo, repo_type="dataset")
            print(f"[sc-gpu] Shard {s_idx+1}/{num_shards}: {len(shard_df)}/{len(sub)} ok in {time.time()-t0:.1f}s", flush=True)

    print("[sc-gpu] All song/call shards complete!", flush=True)


if __name__ == "__main__":
    main()
