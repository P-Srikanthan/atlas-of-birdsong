"""Prep (Python): Compute Song-only and Call-only clip metadata (mean_target_logit_song/call)
and export full-layer (n=7,449 Songs; n=7,835 Calls) stratified 1,536-D cosine distance matrices
for R Partial Mantel and AVONET trait Partial Mantel analyses.

Strictly read-only on data/ and web/public/data/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "analysis" / "cache"


def save_cosdist(name: str, local_indices: np.ndarray, embs: np.ndarray, sp_idx_arr: np.ndarray) -> None:
    sub = embs[local_indices]
    sidx = sp_idx_arr[local_indices]
    sim = np.clip(sub @ sub.T, -1.0, 1.0)
    dist = (1.0 - sim).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    df = pd.DataFrame(dist, columns=[f"s{i}" for i in sidx])
    df.insert(0, "species_idx", sidx.astype(np.int32))
    df.to_parquet(CACHE_DIR / f"sc_cosdist_{name}.parquet", index=False)
    print(f"  Saved sc_cosdist_{name}.parquet: {dist.shape}")


def export_layer_cosdists(layer_tag: str, embs: np.ndarray, sp_idx: np.ndarray, master: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    sub_m = master.set_index("species_idx").loc[sp_idx].reset_index()
    valid_geo = (sub_m["in_cladetree"] & sub_m["geo_lat"].notna() & sub_m["geo_lon"].notna()).to_numpy()
    local_valid = np.where(valid_geo)[0]

    # 1. Global CladeTree stratified (n=1,200 proportional across VL groups)
    g_counts = sub_m.iloc[local_valid]["vocal_learning_group"].value_counts(normalize=True)
    global_loc = []
    for grp, frac in g_counts.items():
        pool = local_valid[sub_m.iloc[local_valid]["vocal_learning_group"].to_numpy() == grp]
        k = max(1, int(round(frac * 1200)))
        global_loc.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    global_loc = np.sort(np.concatenate(global_loc))
    save_cosdist(f"global_cladetree_{layer_tag}", global_loc, embs, sp_idx)

    # 2. CladeTree phylo_only (sequenced-only) global (n=1,000)
    po_pool = local_valid[sub_m.iloc[local_valid]["in_cladetree_phylo_only"].to_numpy()]
    po_loc = np.sort(rng.choice(po_pool, size=min(1000, len(po_pool)), replace=False))
    save_cosdist(f"global_phylo_only_{layer_tag}", po_loc, embs, sp_idx)

    # 3. BirdTree Stage 1 global (n=1,000, unique BirdTree tips + geo)
    bt_pool = local_valid[sub_m.iloc[local_valid]["birdtree_unique_tip"].to_numpy()]
    bt_loc = np.sort(rng.choice(bt_pool, size=min(1000, len(bt_pool)), replace=False))
    save_cosdist(f"global_birdtree_{layer_tag}", bt_loc, embs, sp_idx)

    # 4. Per vocal-learning group (full if <= 600, else 600)
    for grp in ["Oscines", "Parrots", "Hummingbirds", "Suboscines", "Other_NonLearners"]:
        pool = local_valid[sub_m.iloc[local_valid]["vocal_learning_group"].to_numpy() == grp]
        loc = np.sort(pool) if len(pool) <= 600 else np.sort(rng.choice(pool, size=600, replace=False))
        save_cosdist(f"grp_{grp}_{layer_tag}", loc, embs, sp_idx)


def main() -> None:
    print("=== Preparing Song/Call Clip Metadata & Cosine Distance Matrices ===")
    clips = pd.read_parquet(
        DATA_DIR / "v4_clips.parquet",
        columns=["species_idx", "vocal_type", "target_logit", "top1_matches", "is_solo"],
    )

    song_agg = (
        clips[clips["vocal_type"] == "song"]
        .groupby("species_idx", as_index=False)
        .agg(
            n_clips_song_v4=("target_logit", "size"),
            mean_target_logit_song=("target_logit", "mean"),
            top1_match_frac_song=("top1_matches", "mean"),
            solo_frac_song_v4=("is_solo", "mean"),
        )
    )
    call_agg = (
        clips[clips["vocal_type"] == "call"]
        .groupby("species_idx", as_index=False)
        .agg(
            n_clips_call_v4=("target_logit", "size"),
            mean_target_logit_call=("target_logit", "mean"),
            top1_match_frac_call=("top1_matches", "mean"),
            solo_frac_call_v4=("is_solo", "mean"),
        )
    )

    master = pd.read_parquet(CACHE_DIR / "master_species.parquet")
    meta = (
        master[["species_idx"]]
        .merge(song_agg, on="species_idx", how="left")
        .merge(call_agg, on="species_idx", how="left")
    )
    meta["n_clips_song_v4"] = meta["n_clips_song_v4"].fillna(0).astype(np.int32)
    meta["n_clips_call_v4"] = meta["n_clips_call_v4"].fillna(0).astype(np.int32)
    meta.to_parquet(CACHE_DIR / "song_call_clip_meta.parquet", index=False)
    print(
        f"Saved song_call_clip_meta.parquet: n={len(meta)} | "
        f"songs non-null={(meta['mean_target_logit_song'].notna()).sum()} | "
        f"calls non-null={(meta['mean_target_logit_call'].notna()).sum()}"
    )

    songs = np.load(CACHE_DIR / "audio_songs_1536.npy")
    song_idx = np.load(CACHE_DIR / "song_species_idx.npy")
    calls = np.load(CACHE_DIR / "audio_calls_1536.npy")
    call_idx = np.load(CACHE_DIR / "call_species_idx.npy")

    print("\nExporting Songs-only (n=7,449) cosine distance submatrices...")
    export_layer_cosdists("song", songs, song_idx, master)

    print("\nExporting Calls-only (n=7,835) cosine distance submatrices...")
    export_layer_cosdists("call", calls, call_idx, master)

    print("\nDone!")


if __name__ == "__main__":
    main()
