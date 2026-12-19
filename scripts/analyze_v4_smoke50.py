"""Analyze the 50-species v4 smoke test: before (v3 1-10 kHz window) vs. after (v4 target-logit window)
across both bad/low-frequency audio and good/solo passerine audio.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

LOW_FREQ_FAMILIES = {
    "Strigidae", "Tytonidae", "Columbidae", "Phasianidae",
    "Ardeidae", "Caprimulgidae", "Cuculidae", "Tinamidae",
}
ANCHOR_SCI = [
    "Bonasa umbellus",
    "Seiurus aurocapilla",
    "Phylloscopus nitidus",
    "Phylloscopus trochiloides",
    "Phylloscopus plumbeitarsus",
    "Botaurus lentiginosus",
    "Botaurus stellaris",
    "Bubo virginianus",
    "Columba palumbus",
]


def unpack_emb(series: pd.Series) -> np.ndarray:
    arr = np.vstack([np.frombuffer(b, dtype=np.float16) for b in series.tolist()]).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def main() -> None:
    tok = dotenv_values(ROOT / ".env").get("HF_TOKEN")
    local_shard = DATA_DIR / "v4_smoke50_shard_0000.parquet"
    if not local_shard.exists():
        dl = Path(
            hf_hub_download(
                repo_id="Prahalad2208/atlas-of-birdsong-data",
                filename="v4_smoke50/shards/v4_shard_0000.parquet",
                repo_type="dataset",
                token=tok,
            )
        )
        local_shard.write_bytes(dl.read_bytes())

    df = pd.read_parquet(local_shard)
    manifest = pd.read_parquet(DATA_DIR / "manifest_v4_smoke50.parquet")[
        ["xc_id", "vocal_type", "family", "family_sci", "was_in_v3", "also_count"]
    ]
    df = df.merge(manifest, on=["xc_id", "vocal_type"], how="left")

    df["window_shifted"] = (df["window_start_s"] - df["v3_window_start_s"]).abs() > 0.01
    df["logit_gain"] = df["target_logit"] - df["v3_target_logit"]
    df["group"] = df["family_sci"].apply(lambda f: "low_freq_tricky" if f in LOW_FREQ_FAMILIES else "solo_passerine")

    print(f"=== v4 Smoke-50 Summary ({len(df)} clips, {df['ebird_species_code'].nunique()} species) ===")
    print(f"Mapped to Perch 2.0 logits: {df['used_logit_window'].sum()}/{len(df)} ({100*df['used_logit_window'].mean():.1f}%)")
    print(f"Window shifted vs v3 (1-10kHz): {df['window_shifted'].sum()}/{len(df)} ({100*df['window_shifted'].mean():.1f}%)")
    print(f"Top-1 matches target: v3 = {100*df['v3_top1_matches_target'].mean():.1f}%  -->  v4 = {100*df['top1_pred_matches_target'].mean():.1f}%")
    print(f"Mean target logit:    v3 = {df['v3_target_logit'].mean():.2f}   -->  v4 = {df['target_logit'].mean():.2f}  (gain: +{df['logit_gain'].mean():.2f})")
    print(f"Mean v3<->v4 cosine:  {df['v3_v4_cosine_sim'].mean():.4f} (on shifted clips: {df[df['window_shifted']]['v3_v4_cosine_sim'].mean():.4f})")

    print("\n=== Breakdown: Low-Frequency/Tricky vs. Clean Solo Passerines ===")
    for grp, gdf in df.groupby("group"):
        v3_m = 100 * gdf["v3_top1_matches_target"].mean()
        v4_m = 100 * gdf["top1_pred_matches_target"].mean()
        shift = 100 * gdf["window_shifted"].mean()
        gain = gdf["logit_gain"].mean()
        cos_s = gdf[gdf["window_shifted"]]["v3_v4_cosine_sim"].mean()
        print(
            f"  {grp:16s} (n={len(gdf):3d}) | top1: {v3_m:5.1f}% -> {v4_m:5.1f}% "
            f"| logit +{gain:.2f} | shifted={shift:4.1f}% | shifted cos={cos_s:.3f}"
        )

    print("\n=== Anchor Species Case Studies (v3 1-10kHz vs. v4 Target-Logit) ===")
    for sci in ANCHOR_SCI:
        sdf = df[df["scientific_name"] == sci]
        if sdf.empty:
            continue
        cname = sdf["common_name"].iloc[0]
        print(f"\n  * {cname} ({sci}) [{sdf['ebird_species_code'].iloc[0]}]:")
        for r in sdf.itertuples(index=False):
            v3_ok = "OK" if r.v3_top1_matches_target else f"WRONG({r.v3_top1_pred_label})"
            v4_ok = "OK" if r.top1_pred_matches_target else f"WRONG({r.top1_pred_label})"
            print(
                f"    [{r.vocal_type:4s} xc={r.xc_id} q={r.quality} solo={int(r.is_solo)}] "
                f"t: {r.v3_window_start_s:4.1f}s -> {r.window_start_s:4.1f}s | "
                f"logit: {r.v3_target_logit:5.2f} -> {r.target_logit:5.2f} | "
                f"top1: {v3_ok} -> {v4_ok} | cos={r.v3_v4_cosine_sim:.3f}"
            )

    # Check within-smoke50 species-level cosine neighbors for Ruffed Grouse & P. nitidus
    print("\n=== Within-Smoke50 Species Centroid Neighbor Check (v3 vs v4) ===")
    for col_name, label in [("v3_embedding", "v3 (1-10kHz)"), ("embedding", "v4 (target-logit)")]:
        embs = unpack_emb(df[col_name])
        sp_vecs = {}
        sp_names = {}
        for sci, idxs in df.groupby("scientific_name").groups.items():
            v = embs[list(idxs)].mean(axis=0)
            v /= max(float(np.linalg.norm(v)), 1e-12)
            sp_vecs[sci] = v
            sp_names[sci] = df.loc[list(idxs)[0], "common_name"]
        scis = list(sp_vecs.keys())
        mat = np.stack([sp_vecs[s] for s in scis], axis=0)
        sim = mat @ mat.T
        np.fill_diagonal(sim, -2.0)
        print(f"\n  [{label}]")
        for q_sci in ["Bonasa umbellus", "Phylloscopus nitidus", "Botaurus lentiginosus", "Bubo virginianus"]:
            if q_sci not in scis:
                continue
            qi = scis.index(q_sci)
            top3 = np.argsort(sim[qi])[::-1][:3]
            nn_str = ", ".join(f"{sp_names[scis[j]]} ({sim[qi, j]:.3f})" for j in top3)
            print(f"    {sp_names[q_sci]:22s} -> {nn_str}")


if __name__ == "__main__":
    main()
