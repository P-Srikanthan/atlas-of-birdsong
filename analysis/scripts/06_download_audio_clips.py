"""Session 6 Step 2: Download & extract exact 5-second WAV windows for the 200 DTW audit pairs.

Caches 5.0-second 22,050 Hz mono WAV files in analysis/cache/audio/{species_idx}.wav.
"""

from __future__ import annotations

import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "analysis" / "cache"
AUDIO_DIR = CACHE_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def fetch_and_trim(species_idx: int, url: str, start_sec: float) -> tuple[int, str]:
    wav_path = AUDIO_DIR / f"{species_idx}.wav"
    if wav_path.exists() and wav_path.stat().st_size > 10000:
        return species_idx, "cached"

    tmp_mp3 = AUDIO_DIR / f"{species_idx}.tmp.mp3"
    time.sleep(0.35)
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AtlasOfBirdsong-ResearchAudit/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        if len(data) < 2000:
            return species_idx, "too_small"
        tmp_mp3.write_bytes(data)

        ss = max(0.0, float(start_sec))
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{ss:.2f}",
            "-t", "5.0",
            "-i", str(tmp_mp3),
            "-ac", "1", "-ar", "22050",
            str(wav_path),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=20)
        if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 4000:
            # Fallback: start at 0s if clip is shorter than aud_start
            cmd[5] = "0.00"
            subprocess.run(cmd, capture_output=True, timeout=20)

        if wav_path.exists() and wav_path.stat().st_size >= 4000:
            return species_idx, "ok"
        return species_idx, "ffmpeg_fail"
    except Exception as e:
        return species_idx, f"err:{type(e).__name__}"
    finally:
        if tmp_mp3.exists():
            try:
                tmp_mp3.unlink()
            except OSError:
                pass


def main() -> None:
    pairs = pd.read_csv(CACHE_DIR / "session6_dtw_pairs.csv")
    clips: dict[int, tuple[str, float]] = {}
    for row in pairs.itertuples(index=False):
        clips[int(row.idx_a)] = (str(row.aud_a), float(row.start_a) if pd.notna(row.start_a) else 0.0)
        clips[int(row.idx_b)] = (str(row.aud_b), float(row.start_b) if pd.notna(row.start_b) else 0.0)

    print(f"Fetching/verifying {len(clips)} unique 5-second Xeno-Canto clips...")
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(fetch_and_trim, idx, url, ss) for idx, (url, ss) in clips.items()]
        done = 0
        for fut in as_completed(futs):
            _, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            done += 1
            if done % 60 == 0 or done == len(clips):
                print(f"  Progress: {done}/{len(clips)} | {counts}")
    print("Final download summary:", counts)


if __name__ == "__main__":
    main()
