"""Session 6 Step 2 (_sc): Download & extract 5-second WAV clips for Songs-Only and Calls-Only DTW audit.

Caches 5.0-second 22,050 Hz mono WAV files in:
  analysis/cache/audio_sc/{layer}_{species_idx}_{xc_id}.wav
Reuses existing analysis/cache/audio/{species_idx}.wav when master aud_url matches xc_id.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "analysis" / "cache"
OLD_AUDIO_DIR = CACHE_DIR / "audio"
AUDIO_DIR = CACHE_DIR / "audio_sc"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def fetch_and_trim(
    layer: str, species_idx: int, xc_id: str, master_aud: str
) -> tuple[str, int, str, str]:
    wav_path = AUDIO_DIR / f"{layer}_{species_idx}_{xc_id}.wav"
    if wav_path.exists() and wav_path.stat().st_size >= 4000:
        return layer, species_idx, xc_id, "cached"

    # Reuse old cache if exact xc_id matches master aud_url
    old_wav = OLD_AUDIO_DIR / f"{species_idx}.wav"
    if (
        old_wav.exists()
        and old_wav.stat().st_size >= 4000
        and f"/{xc_id}/download" in master_aud
    ):
        shutil.copy2(old_wav, wav_path)
        return layer, species_idx, xc_id, "reused_cache"

    url = f"https://xeno-canto.org/{xc_id}/download"
    tmp_mp3 = AUDIO_DIR / f"{layer}_{species_idx}_{xc_id}.tmp.mp3"

    last_err = "unknown"
    for attempt in range(3):
        time.sleep(0.25 + attempt * 0.75)
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "AtlasOfBirdsong-ResearchAudit/1.0"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) < 2000:
                last_err = "too_small"
                continue
            tmp_mp3.write_bytes(data)

            # Primary: -ss 2.0 -t 5.0
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", "2.00",
                "-t", "5.0",
                "-i", str(tmp_mp3),
                "-ac", "1", "-ar", "22050",
                str(wav_path),
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=20)
            if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 4000:
                # Fallback: -ss 0.0 -t 5.0 if shorter
                cmd[5] = "0.00"
                subprocess.run(cmd, capture_output=True, timeout=20)

            if wav_path.exists() and wav_path.stat().st_size >= 4000:
                return layer, species_idx, xc_id, "ok"
            last_err = "ffmpeg_fail"
        except urllib.error.HTTPError as e:
            last_err = f"http_{e.code}"
            if e.code in (404, 410):
                break
        except Exception as e:
            last_err = f"err:{type(e).__name__}"
        finally:
            if tmp_mp3.exists():
                try:
                    tmp_mp3.unlink()
                except OSError:
                    pass

    return layer, species_idx, xc_id, last_err


def main() -> None:
    pairs = pd.read_csv(CACHE_DIR / "session6_dtw_pairs_sc.csv", dtype={"xc_a": str, "xc_b": str})
    clips: dict[tuple[str, int, str], str] = {}
    for row in pairs.itertuples(index=False):
        ka = (str(row.layer), int(row.idx_a), str(row.xc_a))
        kb = (str(row.layer), int(row.idx_b), str(row.xc_b))
        clips[ka] = str(row.master_aud_a) if pd.notna(row.master_aud_a) else ""
        clips[kb] = str(row.master_aud_b) if pd.notna(row.master_aud_b) else ""

    n_songs = sum(1 for (l, _, _) in clips if l == "Songs")
    n_calls = sum(1 for (l, _, _) in clips if l == "Calls")
    print(f"Fetching/verifying {len(clips)} unique clips (Songs={n_songs}, Calls={n_calls})...")

    layer_counts: dict[str, dict[str, int]] = {"Songs": {}, "Calls": {}}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(fetch_and_trim, layer, idx, xc, maud)
            for (layer, idx, xc), maud in clips.items()
        ]
        done = 0
        for fut in as_completed(futs):
            layer, _, _, status = fut.result()
            layer_counts[layer][status] = layer_counts[layer].get(status, 0) + 1
            done += 1
            if done % 60 == 0 or done == len(clips):
                print(f"  Progress: {done}/{len(clips)} | Songs={layer_counts['Songs']} | Calls={layer_counts['Calls']}")

    for layer in ("Songs", "Calls"):
        c = layer_counts[layer]
        ok_total = c.get("ok", 0) + c.get("cached", 0) + c.get("reused_cache", 0)
        tot = sum(c.values())
        print(f"Final [{layer}] download summary: {ok_total}/{tot} usable | breakdown={c}")


if __name__ == "__main__":
    main()
