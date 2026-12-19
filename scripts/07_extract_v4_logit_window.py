"""Extract v4 Perch 2.0 (1536-D, float16) embeddings on Colab GPU using
Target-Species Logit Sliding-Window Selection.

For each clip:
  1. Decode up to 45s of 32 kHz mono audio via ffmpeg.
  2. Slice into 5s windows with 2.5s stride (up to 17 windows per clip).
  3. Run batched Perch 2.0 inference to get BOTH `embedding` (1536-D) and `label` (14,795-class logits).
  4. Map each species' ebird_species_code / scientific_name to Perch 2.0's label CSV index:
       - If mapped: pick the 5s window with the HIGHEST target-species logit.
       - If unmapped: fall back to full-band 50 Hz-12 kHz spectral energy (never 1-10 kHz!).
  5. Record full provenance per clip:
       window_start_s, used_logit_window, target_logit, top1_pred_label,
       top1_pred_logit, top1_pred_matches_target, audio_duration_s, num_windows.
  6. Optional `--compare-v3-window` (for 50-species smoke test): also records the old v3
     1-10 kHz loudest-window embedding, logit, top-1 label, and v3-vs-v4 cosine similarity.

Checkpoints shards every `--shard-size` (default 500) clips to HF Hub (`v4_clean/shards/`).
Supports `--shard-start` / `--shard-end` for multi-GPU parallelization.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_FORCE_GPU_ALLOWTH", "true")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import httpx
import numpy as np
import pandas as pd
from huggingface_hub import HfApi

SAMPLE_RATE = 32_000
WINDOW_SECS = 5.0
STRIDE_SECS = 2.5
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECS)   # 160,000
STRIDE_SAMPLES = int(SAMPLE_RATE * STRIDE_SECS)   # 80,000
MAX_DECODE_SECS = 45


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


def slice_sliding_windows(audio: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Slice 32 kHz mono audio into 5s windows with 2.5s stride."""
    n = len(audio)
    if n <= WINDOW_SAMPLES:
        padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        if n > 0:
            padded[:n] = audio
        return padded[None, :], [0.0]

    starts = list(range(0, n - WINDOW_SAMPLES + 1, STRIDE_SAMPLES))
    # Include final tail window if >= 1.0s beyond last start
    last_end = starts[-1] + WINDOW_SAMPLES
    if n - last_end >= SAMPLE_RATE:
        tail_start = max(0, n - WINDOW_SAMPLES)
        if tail_start != starts[-1]:
            starts.append(tail_start)

    windows = np.stack([audio[s : s + WINDOW_SAMPLES] for s in starts], axis=0).astype(np.float32)
    start_secs = [round(s / SAMPLE_RATE, 2) for s in starts]
    return windows, start_secs


def band_energy_score(window: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Compute spectral energy in [low_hz, high_hz] for a 5s 32kHz window."""
    # rfft on 5s -> bin spacing is 1/5 = 0.2 Hz
    spec = np.abs(np.fft.rfft(window))
    lo_bin = max(1, int(low_hz * WINDOW_SECS))
    hi_bin = min(len(spec) - 1, int(high_hz * WINDOW_SECS))
    return float(np.mean(spec[lo_bin:hi_bin] ** 2))


def old_v3_window_index(windows: np.ndarray) -> int:
    """Replicate the old v3 1-10 kHz loudest-window heuristic across candidate windows."""
    scores = [band_energy_score(w, 1000.0, 10000.0) for w in windows]
    return int(np.argmax(scores))


def fullband_window_index(windows: np.ndarray) -> int:
    """Full-band 50 Hz-12 kHz spectral energy fallback for unmapped species."""
    scores = [band_energy_score(w, 50.0, 12000.0) for w in windows]
    return int(np.argmax(scores))


def fetch_and_slice_audio(url: str, client: httpx.Client) -> tuple[np.ndarray, list[float], float] | None:
    if not url:
        return None
    for attempt in range(4):
        try:
            r = client.get(url, timeout=30.0)
            if r.status_code == 200 and len(r.content) > 1000:
                audio = decode_audio_to_32k_mono(r.content)
                if audio is None or len(audio) < 4000:
                    return None
                dur_s = round(len(audio) / SAMPLE_RATE, 2)
                windows, start_secs = slice_sliding_windows(audio)
                return windows, start_secs, dur_s
            if r.status_code in (429, 502, 503, 504):
                time.sleep(2.5 * (attempt + 1) + float(np.random.uniform(0.2, 1.0)))
                continue
            if r.status_code in (404, 410):
                return None
        except Exception:
            if attempt == 3:
                return None
            time.sleep(1.2 * (attempt + 1))
    return None


def load_perch_v2_and_labels():
    import kagglehub
    import tensorflow as tf

    model_dir = Path(kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/perch_v2"))
    loaded = tf.saved_model.load(str(model_dir))
    infer = loaded.signatures["serving_default"]
    _, kwargs_spec = infer.structured_input_signature
    input_key = next(iter(kwargs_spec.keys()))

    out_keys = list(infer.structured_outputs.keys())
    emb_key = "embedding" if "embedding" in out_keys else next(k for k in out_keys if "emb" in k.lower())
    label_key = "label" if "label" in out_keys else next(k for k in out_keys if "label" in k.lower() or "logit" in k.lower())
    print(f"[v4-gpu] Perch 2.0 keys: input={input_key}, emb={emb_key}, label={label_key} (all={out_keys})", flush=True)

    # Locate label CSV inside model_dir
    csv_files = sorted(model_dir.rglob("*.csv"))
    print(f"[v4-gpu] Found model CSVs: {[str(p.relative_to(model_dir)) for p in csv_files]}", flush=True)

    # Load ALL label CSVs (both labels.csv scientific names AND perch_v2_ebird_classes.csv eBird codes)
    labels_list: list[str] = []
    code_to_idx: dict[str, int] = {}
    sci_to_idx: dict[str, int] = {}

    primary_csv = next((p for p in csv_files if p.name.lower() == "labels.csv"), None)
    ebird_csv = next((p for p in csv_files if "ebird" in p.name.lower()), None)
    if primary_csv is None and csv_files:
        primary_csv = csv_files[0]

    for csv_path in [p for p in (primary_csv, ebird_csv) if p is not None]:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = [c.strip() for c in (reader.fieldnames or [])]
            print(f"[v4-gpu] Reading {csv_path.name} columns={fieldnames}", flush=True)
            for idx, row in enumerate(reader):
                vals = [str(row.get(c, "")).strip() for c in fieldnames]
                primary = vals[0] if vals else ""
                if csv_path == primary_csv:
                    labels_list.append(primary)
                for col, val in zip(fieldnames, vals):
                    vl = val.lower()
                    if not vl:
                        continue
                    cl = col.lower()
                    if "ebird" in cl or "code" in cl or ("ebird" in csv_path.name.lower()):
                        code_to_idx.setdefault(vl, idx)
                    if "sci" in cl or "species" in cl or "inat" in cl or " " in val:
                        sci_to_idx.setdefault(vl, idx)

    print(
        f"[v4-gpu] Loaded {len(labels_list):,} Perch 2.0 labels "
        f"(code_map={len(code_to_idx):,}, sci_map={len(sci_to_idx):,})",
        flush=True,
    )
    return tf, infer, input_key, emb_key, label_key, labels_list, code_to_idx, sci_to_idx


def resolve_target_idx(
    ebird_code: str,
    sci_name: str,
    code_to_idx: dict[str, int],
    sci_to_idx: dict[str, int],
) -> int:
    c = (ebird_code or "").strip().lower()
    if c and c in code_to_idx:
        return code_to_idx[c]
    s = (sci_name or "").strip().lower()
    if s and s in sci_to_idx:
        return sci_to_idx[s]
    if s and s in code_to_idx:
        return code_to_idx[s]
    return -1


def run_batched_inference(
    tf,
    infer,
    input_key: str,
    emb_key: str,
    label_key: str,
    windows: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Perch 2.0 on (N_windows, 160000) in fixed-size GPU batches (padded tail avoids cuDNN re-tuning)."""
    n = len(windows)
    emb_parts = []
    logit_parts = []
    for i in range(0, n, batch_size):
        batch = windows[i : i + batch_size]
        real_len = len(batch)
        if real_len < batch_size:
            pad = np.zeros((batch_size - real_len, batch.shape[1]), dtype=np.float32)
            batch_in = np.concatenate([batch, pad], axis=0)
        else:
            batch_in = batch
        out = infer(**{input_key: tf.constant(batch_in, dtype=tf.float32)})
        emb_parts.append(out[emb_key].numpy()[:real_len].astype(np.float32))
        logit_parts.append(out[label_key].numpy()[:real_len].astype(np.float32))
    return np.concatenate(emb_parts, axis=0), np.concatenate(logit_parts, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/out_v4"))
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v4_clean")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=-1)
    parser.add_argument("--compare-v3-window", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shards").mkdir(parents=True, exist_ok=True)

    tok = os.environ.get("HF_TOKEN")
    api = HfApi(token=tok) if tok else None
    existing_remote = set(api.list_repo_files(repo_id=args.hf_repo, repo_type="dataset")) if api else set()

    df = pd.read_parquet(args.manifest).reset_index(drop=True)
    num_shards = (len(df) + args.shard_size - 1) // args.shard_size
    s_end = num_shards if args.shard_end < 0 else min(num_shards, args.shard_end)

    pending = [
        s for s in range(args.shard_start, s_end)
        if not (args.out_dir / "shards" / f"v4_shard_{s:04d}.parquet").exists()
        and f"{args.hf_prefix}/shards/v4_shard_{s:04d}.parquet" not in existing_remote
    ]
    print(
        f"[v4-gpu] Manifest={len(df):,} clips | shards={num_shards} "
        f"| range=[{args.shard_start}, {s_end}) | pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("[v4-gpu] All requested shards already exist!", flush=True)
        return

    tf, infer, input_key, emb_key, label_key, labels_list, code_to_idx, sci_to_idx = load_perch_v2_and_labels()

    # Warm up graph at the exact fixed batch_size so cuDNN tunes only once
    warm_out = infer(**{input_key: tf.zeros((args.batch_size, WINDOW_SAMPLES), dtype=tf.float32)})
    print(
        f"[v4-gpu] Warmup ok (batch={args.batch_size}) -> emb={warm_out[emb_key].shape}, label={warm_out[label_key].shape}",
        flush=True,
    )

    # Pre-check species mapping coverage
    sp_unique = df[["ebird_species_code", "scientific_name"]].drop_duplicates()
    mapped_sp = sum(
        1 for r in sp_unique.itertuples(index=False)
        if resolve_target_idx(r.ebird_species_code, r.scientific_name, code_to_idx, sci_to_idx) >= 0
    )
    print(
        f"[v4-gpu] Species label mapping: {mapped_sp:,}/{len(sp_unique):,} "
        f"({100.0 * mapped_sp / max(len(sp_unique), 1):.1f}%) mapped to Perch 2.0 logits.",
        flush=True,
    )

    headers = {"User-Agent": "AtlasOfBirdsong/4.0 (bioacoustics research)"}
    limits = httpx.Limits(max_connections=args.workers + 12, max_keepalive_connections=args.workers)
    failed_rows_all: list[Any] = []

    with httpx.Client(headers=headers, follow_redirects=True, limits=limits) as client:
        for s_idx in pending:
            t0 = time.time()
            sub = df.iloc[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]

            # 1. Parallel download + ffmpeg decode + window slicing for the shard
            decoded_items: list[tuple[Any, np.ndarray, list[float], float]] = []
            failed_count = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                fut_map = {ex.submit(fetch_and_slice_audio, row.url, client): row for row in sub.itertuples(index=False)}
                for fut in as_completed(fut_map):
                    row = fut_map[fut]
                    res = fut.result()
                    if res is None:
                        failed_count += 1
                        failed_rows_all.append(row)
                        continue
                    windows, start_secs, dur_s = res
                    decoded_items.append((row, windows, start_secs, dur_s))

            if not decoded_items:
                print(f"[v4-gpu] Shard {s_idx:04d}: 0 decoded clips (failed={failed_count}), skipping.", flush=True)
                continue

            # 2. Concatenate all windows across clips in chunks and run batched Perch 2.0 GPU inference
            t_dl = time.time() - t0
            out_rows: list[dict[str, Any]] = []

            # Process in groups of ~32 clips (~350 windows) to keep RAM bounded
            clip_group_size = 32
            for g_start in range(0, len(decoded_items), clip_group_size):
                group = decoded_items[g_start : g_start + clip_group_size]
                win_counts = [len(item[1]) for item in group]
                all_wins = np.concatenate([item[1] for item in group], axis=0)
                all_embs, all_logits = run_batched_inference(
                    tf, infer, input_key, emb_key, label_key, all_wins, args.batch_size
                )

                offset = 0
                for (row, windows, start_secs, dur_s), nw in zip(group, win_counts):
                    embs = all_embs[offset : offset + nw]
                    logits = all_logits[offset : offset + nw]
                    offset += nw

                    target_idx = resolve_target_idx(
                        row.ebird_species_code, row.scientific_name, code_to_idx, sci_to_idx
                    )
                    if target_idx >= 0 and target_idx < logits.shape[1]:
                        used_logit = True
                        target_scores = logits[:, target_idx]
                        best_w = int(np.argmax(target_scores))
                        target_logit = float(target_scores[best_w])
                    else:
                        used_logit = False
                        best_w = fullband_window_index(windows)
                        target_logit = float("nan")

                    best_emb = l2_normalize(embs[best_w]).astype(np.float16)
                    top1_idx = int(np.argmax(logits[best_w]))
                    top1_logit = float(logits[best_w, top1_idx])
                    top1_label = labels_list[top1_idx] if top1_idx < len(labels_list) else str(top1_idx)
                    top1_matches = bool(used_logit and top1_idx == target_idx)

                    rec_out: dict[str, Any] = {
                        "xc_id": str(row.xc_id),
                        "species_id": str(row.species_id),
                        "ebird_species_code": str(row.ebird_species_code),
                        "scientific_name": str(row.scientific_name),
                        "common_name": str(row.common_name),
                        "vocal_type": str(row.vocal_type),
                        "quality": str(row.quality),
                        "is_solo": bool(row.is_solo),
                        "tier": int(row.tier),
                        "url": str(row.url),
                        "attribution": str(row.attribution),
                        "license": str(row.license),
                        "window_start_s": float(start_secs[best_w]),
                        "audio_duration_s": float(dur_s),
                        "num_windows": int(nw),
                        "used_logit_window": bool(used_logit),
                        "target_idx": int(target_idx),
                        "target_logit": float(target_logit),
                        "top1_pred_label": str(top1_label),
                        "top1_pred_logit": float(top1_logit),
                        "top1_pred_matches_target": bool(top1_matches),
                        "embedding": best_emb.tobytes(),
                        "dim": int(best_emb.shape[0]),
                    }

                    if args.compare_v3_window:
                        v3_w = old_v3_window_index(windows)
                        v3_emb = l2_normalize(embs[v3_w]).astype(np.float16)
                        v3_top1_idx = int(np.argmax(logits[v3_w]))
                        v3_top1_label = labels_list[v3_top1_idx] if v3_top1_idx < len(labels_list) else str(v3_top1_idx)
                        v3_tlogit = float(logits[v3_w, target_idx]) if used_logit else float("nan")
                        cos_v3_v4 = float(np.dot(best_emb.astype(np.float32), v3_emb.astype(np.float32)))
                        rec_out.update({
                            "v3_window_start_s": float(start_secs[v3_w]),
                            "v3_target_logit": float(v3_tlogit),
                            "v3_top1_pred_label": str(v3_top1_label),
                            "v3_top1_matches_target": bool(used_logit and v3_top1_idx == target_idx),
                            "v3_v4_cosine_sim": round(cos_v3_v4, 4),
                            "v3_embedding": v3_emb.tobytes(),
                        })

                    out_rows.append(rec_out)

            shard_df = pd.DataFrame(out_rows)
            shard_path = args.out_dir / "shards" / f"v4_shard_{s_idx:04d}.parquet"
            shard_df.to_parquet(shard_path, index=False)

            if api is not None:
                api.upload_file(
                    path_or_fileobj=str(shard_path),
                    path_in_repo=f"{args.hf_prefix}/shards/{shard_path.name}",
                    repo_id=args.hf_repo,
                    repo_type="dataset",
                )

            elapsed = time.time() - t0
            total_wins = int(shard_df["num_windows"].sum())
            match_pct = 100.0 * float(shard_df["top1_pred_matches_target"].mean())
            print(
                f"[v4-gpu] Shard {s_idx:04d}/{num_shards-1:04d} | clips={len(shard_df)} (fail={failed_count}) "
                f"| wins={total_wins:,} | top1_match={match_pct:.1f}% "
                f"| dl={t_dl:.1f}s total={elapsed:.1f}s",
                flush=True,
            )

        # Final gentle retry pass for any clips that failed transiently (e.g. 429/timeout)
        if failed_rows_all:
            print(f"\n[v4-gpu] Retrying {len(failed_rows_all):,} failed clips gently (4 workers)...", flush=True)
            retry_decoded: list[tuple[Any, np.ndarray, list[float], float]] = []
            still_failed = 0
            with ThreadPoolExecutor(max_workers=4) as ex:
                fut_map = {ex.submit(fetch_and_slice_audio, row.url, client): row for row in failed_rows_all}
                for fut in as_completed(fut_map):
                    row = fut_map[fut]
                    res = fut.result()
                    if res is None:
                        still_failed += 1
                        continue
                    windows, start_secs, dur_s = res
                    retry_decoded.append((row, windows, start_secs, dur_s))
            if retry_decoded:
                retry_out: list[dict[str, Any]] = []
                for g_start in range(0, len(retry_decoded), 32):
                    group = retry_decoded[g_start : g_start + 32]
                    win_counts = [len(item[1]) for item in group]
                    all_wins = np.concatenate([item[1] for item in group], axis=0)
                    all_embs, all_logits = run_batched_inference(
                        tf, infer, input_key, emb_key, label_key, all_wins, args.batch_size
                    )
                    offset = 0
                    for (row, windows, start_secs, dur_s), nw in zip(group, win_counts):
                        embs = all_embs[offset : offset + nw]
                        logits = all_logits[offset : offset + nw]
                        offset += nw
                        target_idx = resolve_target_idx(
                            row.ebird_species_code, row.scientific_name, code_to_idx, sci_to_idx
                        )
                        if target_idx >= 0 and target_idx < logits.shape[1]:
                            used_logit = True
                            best_w = int(np.argmax(logits[:, target_idx]))
                            target_logit = float(logits[best_w, target_idx])
                        else:
                            used_logit = False
                            best_w = fullband_window_index(windows)
                            target_logit = float("nan")
                        best_emb = l2_normalize(embs[best_w]).astype(np.float16)
                        top1_idx = int(np.argmax(logits[best_w]))
                        top1_logit = float(logits[best_w, top1_idx])
                        top1_label = labels_list[top1_idx] if top1_idx < len(labels_list) else str(top1_idx)
                        retry_out.append({
                            "xc_id": str(row.xc_id),
                            "species_id": str(row.species_id),
                            "ebird_species_code": str(row.ebird_species_code),
                            "scientific_name": str(row.scientific_name),
                            "common_name": str(row.common_name),
                            "vocal_type": str(row.vocal_type),
                            "quality": str(row.quality),
                            "is_solo": bool(row.is_solo),
                            "tier": int(row.tier),
                            "url": str(row.url),
                            "attribution": str(row.attribution),
                            "license": str(row.license),
                            "window_start_s": float(start_secs[best_w]),
                            "audio_duration_s": float(dur_s),
                            "num_windows": int(nw),
                            "used_logit_window": bool(used_logit),
                            "target_idx": int(target_idx),
                            "target_logit": float(target_logit),
                            "top1_pred_label": str(top1_label),
                            "top1_pred_logit": float(top1_logit),
                            "top1_pred_matches_target": bool(used_logit and top1_idx == target_idx),
                            "embedding": best_emb.tobytes(),
                            "dim": int(best_emb.shape[0]),
                        })
                retry_df = pd.DataFrame(retry_out)
                retry_path = args.out_dir / "shards" / "v4_shard_9999.parquet"
                retry_df.to_parquet(retry_path, index=False)
                if api is not None:
                    api.upload_file(
                        path_or_fileobj=str(retry_path),
                        path_in_repo=f"{args.hf_prefix}/shards/{retry_path.name}",
                        repo_id=args.hf_repo,
                        repo_type="dataset",
                    )
                print(
                    f"[v4-gpu] Retry pass recovered {len(retry_df):,}/{len(failed_rows_all):,} clips "
                    f"(permanent fail={still_failed}) -> uploaded v4_shard_9999.parquet",
                    flush=True,
                )


if __name__ == "__main__":
    main()
