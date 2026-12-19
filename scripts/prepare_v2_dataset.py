"""Assemble v2 multi-clip dataset combining all 17,170 Perch 2.0 clips + BioCLIP-2 photos + Xeno-Canto & Wikipedia vocalization text."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main() -> None:
    aligned = pd.read_parquet(DATA_DIR / "aligned_dataset_v1.parquet")
    species_manifest = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    xc_meta = json.loads((DATA_DIR / "xc_metadata.json").read_text(encoding="utf-8"))
    by_id = xc_meta.get("by_id", {})
    by_sci = xc_meta.get("by_sci", {})

    # Map species_id -> integer index 0..N-1 matching atlas_points.json order!
    sp_to_idx = {sid: i for i, sid in enumerate(aligned["species_id"].tolist())}
    fam_common_map = dict(
        zip(species_manifest["species_id"], species_manifest["family_common"].fillna(""))
    )

    # Build enriched vocalization descriptions (Wikipedia + Xeno-Canto types & remarks)
    rich_texts: list[str] = []
    acoustic_only_texts: list[str] = []
    xc_hit_count = 0

    for row in aligned.itertuples(index=False):
        sci = row.scientific_name or ""
        fam_c = fam_common_map.get(row.species_id) or row.family or ""
        order = row.order_name or ""
        wiki_voc = (row.vocalization_snippet or "").strip()
        xc_info = by_sci.get(sci, {})
        xc_types = (xc_info.get("types") or "").strip()
        xc_rmk = (xc_info.get("remarks") or "").strip()
        if xc_types or xc_rmk:
            xc_hit_count += 1

        parts = [f"{row.common_name} ({sci}), {fam_c} ({order})."]
        ac_parts = [f"{fam_c} ({order}) bird vocalization."]
        if xc_types:
            parts.append(f"Call types: {xc_types}.")
            ac_parts.append(f"Call types: {xc_types}.")
        if wiki_voc:
            parts.append(f"Voice: {wiki_voc}")
            ac_parts.append(f"Voice: {wiki_voc}")
        if xc_rmk:
            parts.append(f"Field notes: {xc_rmk}")
            ac_parts.append(f"Field notes: {xc_rmk}")

        rich_texts.append(" ".join(parts)[:1200])
        acoustic_only_texts.append(" ".join(ac_parts)[:1200])

    aligned["rich_text"] = rich_texts
    aligned["acoustic_text"] = acoustic_only_texts

    # Load ALL 17,170 Perch 2.0 clip embeddings
    audio_dir = DATA_DIR / "embeddings_v1" / "audio"
    shards = sorted(audio_dir.glob("audio_shard_*.parquet"))
    clips_df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    clips_df = clips_df[clips_df["species_id"].isin(sp_to_idx)].copy()
    clips_df["species_idx"] = clips_df["species_id"].map(sp_to_idx).astype(np.int32)

    # Attach per-clip XC call type/remarks where available
    xc_id_re = re.compile(r"xeno-canto\.org/(\d+)/")
    clip_notes = []
    for url in clips_df["url"].tolist():
        m = xc_id_re.search(url or "")
        info = by_id.get(m.group(1), {}) if m else {}
        t = info.get("type", "")
        r = info.get("rmk", "")
        clip_notes.append(f"{t}. {r}".strip(". ") if (t or r) else "")
    clips_df["clip_note"] = clip_notes

    # Compute L2-normalized centroid per species across all its clips
    n = len(aligned)
    dim = int(clips_df["dim"].iloc[0])
    centroid_sum = np.zeros((n, dim), dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)
    for idx, b in zip(clips_df["species_idx"].tolist(), clips_df["embedding"].tolist()):
        v = np.frombuffer(b, dtype=np.float16).astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        centroid_sum[idx] += v
        counts[idx] += 1
    norms = np.linalg.norm(centroid_sum, axis=-1, keepdims=True)
    centroids = (centroid_sum / np.maximum(norms, 1e-12)).astype(np.float16)
    aligned["centroid_audio_emb"] = [v.tobytes() for v in centroids]
    aligned["clip_count"] = counts

    sp_out = DATA_DIR / "v2_species.parquet"
    cl_out = DATA_DIR / "v2_clips.parquet"
    aligned.to_parquet(sp_out, index=False)
    clips_df[["species_idx", "species_id", "embedding", "dim", "clip_note"]].to_parquet(cl_out, index=False)

    print(
        f"[v2-prep] Species: {len(aligned):,} ({xc_hit_count:,} enriched with Xeno-Canto types/remarks) -> {sp_out.name} ({sp_out.stat().st_size / 1e6:.1f} MB)\n"
        f"[v2-prep] All clips: {len(clips_df):,} across {clips_df['species_idx'].nunique():,} species -> {cl_out.name} ({cl_out.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
