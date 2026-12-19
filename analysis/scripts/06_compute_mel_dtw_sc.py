"""Session 6 Step 3 (_sc, Python): Frame-level Mel-Spectrogram DTW & Timbre/Pitch Audit
strictly separated into Songs-Only and Calls-Only layers.

Computes for each layer (Songs, Calls) across 4 pair types:
  - 50 Allopatric Cross-Family (>3,000 km)
  - 50 Sympatric Cross-Family (<1,000 km)
  - 50 Sister-Species (Same-Genus)
  - 50 Random Unrelated Pairs (Null, different families, drawn strictly within the same layer)

Metrics:
  1. timbre_cosine_dist : Cosine distance between time-averaged 64-band log-mel spectra
  2. centroid_diff_hz   : |Spectral centroid A - Spectral centroid B| in Hz
  3. peak_freq_diff_hz  : |Peak frequency A - Peak frequency B| in Hz
  4. dtw_ordered_dist   : Normalized frame-level mel-spectrogram cosine DTW distance
  5. dtw_shuffled_dist  : Mean DTW distance across 3 random time-frame shuffles of clip B
  6. syntax_gain        : dtw_shuffled_dist - dtw_ordered_dist
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "analysis" / "cache"
AUDIO_DIR = CACHE_DIR / "audio_sc"
TABLES_DIR = ROOT / "analysis" / "tables"


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 64,
    fmin: float = 500.0,
    fmax: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(
        hz_to_mel(np.array([fmin]))[0],
        hz_to_mel(np.array([fmax]))[0],
        n_mels + 2,
    )
    hz_pts = mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-6)
        down = (f_r - freqs) / max(f_r - f_c, 1e-6)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb, hz_pts[1:-1]


def extract_features(
    wav_path: Path, fb: np.ndarray, mel_centers_hz: np.ndarray
) -> dict | None:
    if not wav_path.exists():
        return None
    try:
        sr, data = wavfile.read(str(wav_path))
        if data.ndim > 1:
            data = data.mean(axis=1)
        x = data.astype(np.float32)
        if np.max(np.abs(x)) < 1e-6 or len(x) < sr * 0.5:
            return None
        x = x / (np.max(np.abs(x)) + 1e-8)

        _, _, Zxx = stft(x, fs=sr, nperseg=1024, noverlap=512)
        power = (np.abs(Zxx) ** 2).astype(np.float32)
        mel = fb @ power  # (64, T)
        log_mel = np.log1p(mel * 100.0)

        # Active-energy frame selection (keep frames >= 25th percentile)
        frame_energy = log_mel.mean(axis=0)
        thr = np.percentile(frame_energy, 25)
        active = log_mel[:, frame_energy >= thr]
        if active.shape[1] < 10:
            active = log_mel

        # Downsample time frames to max 100 frames for fast exact DTW
        if active.shape[1] > 100:
            idx = np.linspace(0, active.shape[1] - 1, 100).astype(int)
            frames = active[:, idx].T  # (100, 64)
        else:
            frames = active.T  # (T, 64)

        fnorms = np.linalg.norm(frames, axis=1, keepdims=True)
        frames_norm = frames / np.maximum(fnorms, 1e-8)

        mean_spec = frames.mean(axis=0)
        mean_spec_norm = mean_spec / max(float(np.linalg.norm(mean_spec)), 1e-8)

        spec_w = np.maximum(mean_spec - mean_spec.min(), 0.0)
        centroid_hz = float(np.sum(spec_w * mel_centers_hz) / max(float(np.sum(spec_w)), 1e-8))
        peak_hz = float(mel_centers_hz[int(np.argmax(mean_spec))])

        return {
            "frames_norm": frames_norm.astype(np.float32),
            "mean_spec_norm": mean_spec_norm.astype(np.float32),
            "centroid_hz": centroid_hz,
            "peak_hz": peak_hz,
        }
    except Exception:
        return None


def cosine_dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Exact normalized cosine DTW distance between frame sequences a (Ta, D) and b (Tb, D)."""
    cost = 1.0 - np.clip(a @ b.T, -1.0, 1.0)
    ta, tb = cost.shape
    dp = np.full((ta + 1, tb + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, ta + 1):
        ci = cost[i - 1]
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for j in range(1, tb + 1):
            curr_row[j] = ci[j - 1] + min(prev_row[j], curr_row[j - 1], prev_row[j - 1])
    return float(dp[ta, tb] / (ta + tb))


def compute_pair_metrics(
    fa: dict, fb_feat: dict, rng: np.random.Generator, n_shuffles: int = 3
) -> dict[str, float]:
    timbre_dist = float(
        1.0 - np.clip(np.dot(fa["mean_spec_norm"], fb_feat["mean_spec_norm"]), -1.0, 1.0)
    )
    centroid_diff = abs(fa["centroid_hz"] - fb_feat["centroid_hz"])
    peak_freq_diff = abs(fa["peak_hz"] - fb_feat["peak_hz"])

    dtw_ord = cosine_dtw(fa["frames_norm"], fb_feat["frames_norm"])
    shuf_vals = []
    n_frames_b = fb_feat["frames_norm"].shape[0]
    for _ in range(n_shuffles):
        perm = rng.permutation(n_frames_b)
        shuf_vals.append(cosine_dtw(fa["frames_norm"], fb_feat["frames_norm"][perm]))
    dtw_shuf = float(np.mean(shuf_vals))
    syntax_gain = dtw_shuf - dtw_ord
    return {
        "timbre_cosine_dist": timbre_dist,
        "centroid_diff_hz": centroid_diff,
        "peak_freq_diff_hz": peak_freq_diff,
        "dtw_ordered_dist": dtw_ord,
        "dtw_shuffled_dist": dtw_shuf,
        "syntax_gain": syntax_gain,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    pairs = pd.read_csv(
        CACHE_DIR / "session6_dtw_pairs_sc.csv",
        dtype={"xc_a": str, "xc_b": str},
    )
    fb, mel_centers = build_mel_filterbank()

    rows: list[dict] = []

    for layer in ("Songs", "Calls"):
        sub = pairs[pairs["layer"] == layer]
        unique_clips: dict[int, str] = {}
        meta_map: dict[int, tuple[str, str, str]] = {}
        for r in sub.itertuples(index=False):
            unique_clips[int(r.idx_a)] = str(r.xc_a)
            unique_clips[int(r.idx_b)] = str(r.xc_b)
            meta_map[int(r.idx_a)] = (str(r.name_a), str(r.fam_a), str(r.ord_a))
            meta_map[int(r.idx_b)] = (str(r.name_b), str(r.fam_b), str(r.ord_b))

        feats: dict[int, dict] = {}
        for sid, xc_id in unique_clips.items():
            wav_path = AUDIO_DIR / f"{layer}_{sid}_{xc_id}.wav"
            f = extract_features(wav_path, fb, mel_centers)
            if f is not None:
                feats[sid] = f
        print(f"[{layer}] Extracted mel-spectrogram features for {len(feats)}/{len(unique_clips)} clips.")

        for r in sub.itertuples(index=False):
            fa = feats.get(int(r.idx_a))
            fb_feat = feats.get(int(r.idx_b))
            if fa is None or fb_feat is None:
                continue
            m = compute_pair_metrics(fa, fb_feat, rng, n_shuffles=3)
            rows.append({
                "layer": layer,
                "pair_type": r.pair_type,
                "idx_a": int(r.idx_a),
                "idx_b": int(r.idx_b),
                "xc_a": str(r.xc_a),
                "xc_b": str(r.xc_b),
                "name_a": r.name_a,
                "name_b": r.name_b,
                "fam_a": r.fam_a,
                "fam_b": r.fam_b,
                "ord_a": r.ord_a,
                "ord_b": r.ord_b,
                "perch_cosine": float(r.perch_cosine),
                "geo_dist_km": float(r.geo_dist_km) if pd.notna(r.geo_dist_km) else np.nan,
                "both_solo": bool(r.both_solo),
                **m,
            })

        # Add 50 Random Unrelated Pairs (Null) strictly within this layer (different families)
        pool_ids = sorted(feats.keys())
        seen_rand: set[tuple[int, int]] = set()
        rand_added = 0
        while rand_added < 50:
            a, b = rng.choice(pool_ids, size=2, replace=False)
            ia, ib = int(a), int(b)
            key = (min(ia, ib), max(ia, ib))
            if key in seen_rand:
                continue
            name_a, fam_a, ord_a = meta_map[ia]
            name_b, fam_b, ord_b = meta_map[ib]
            if fam_a == fam_b:
                continue
            seen_rand.add(key)
            m = compute_pair_metrics(feats[ia], feats[ib], rng, n_shuffles=3)
            rows.append({
                "layer": layer,
                "pair_type": "Random Unrelated Pairs (Null)",
                "idx_a": ia,
                "idx_b": ib,
                "xc_a": unique_clips[ia],
                "xc_b": unique_clips[ib],
                "name_a": name_a,
                "name_b": name_b,
                "fam_a": fam_a,
                "fam_b": fam_b,
                "ord_a": ord_a,
                "ord_b": ord_b,
                "perch_cosine": np.nan,
                "geo_dist_km": np.nan,
                "both_solo": False,
                **m,
            })
            rand_added += 1

    out_df = pd.DataFrame(rows)
    out_path = TABLES_DIR / "session6_dtw_pair_results_sc.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} DTW audit rows to {out_path}")
    print(
        out_df.groupby(["layer", "pair_type"])[
            ["timbre_cosine_dist", "dtw_ordered_dist", "syntax_gain", "centroid_diff_hz", "peak_freq_diff_hz"]
        ].median()
    )


if __name__ == "__main__":
    main()
