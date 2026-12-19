"""Session 3 (Python Bridge): Export exact 1,536-D cosine distance submatrices for R Partial Mantel.

Deterministic stratified sampling (seed=42) among species with valid CladeTree + geographic coordinates:
  - Global stratified sample (n=1,200, proportional across orders)
  - BirdTree-matched global stratified sample (n=1,000)
  - Per-group samples for 5 vocal-learning groups (full clade if <= 600, else stratified 600)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "analysis" / "cache"


def save_cosine_dist(name: str, indices: np.ndarray, audio_all: np.ndarray) -> None:
    sub = audio_all[indices]
    sim = np.clip(sub @ sub.T, -1.0, 1.0)
    dist = (1.0 - sim).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    # Save as parquet with species_idx column for instant R arrow::read_parquet()
    df = pd.DataFrame(dist, columns=[f"s{i}" for i in indices])
    df.insert(0, "species_idx", indices.astype(np.int32))
    df.to_parquet(CACHE_DIR / f"s3_cosdist_{name}.parquet", index=False)
    print(f"Saved s3_cosdist_{name}.parquet: {dist.shape}")


def main() -> None:
    rng = np.random.default_rng(42)
    master = pd.read_parquet(CACHE_DIR / "master_species.parquet")
    audio_all = np.load(CACHE_DIR / "audio_all_1536.npy")

    valid_geo = master["in_cladetree"] & master["geo_lat"].notna() & master["geo_lon"].notna()
    df_valid = master[valid_geo].copy()

    # 1. Global stratified sample (n=1,200 proportional across vocal_learning_group)
    n_global = 1200
    g_counts = df_valid["vocal_learning_group"].value_counts(normalize=True)
    global_idx = []
    for grp, frac in g_counts.items():
        pool = df_valid.loc[df_valid["vocal_learning_group"] == grp, "species_idx"].to_numpy()
        k = max(1, int(round(frac * n_global)))
        chosen = rng.choice(pool, size=min(k, len(pool)), replace=False)
        global_idx.append(chosen)
    global_idx = np.sort(np.concatenate(global_idx))
    save_cosine_dist("global_cladetree", global_idx, audio_all)

    # 2. BirdTree-matched global sample (n=1,000, unique BirdTree tips + geo)
    df_bt = df_valid[df_valid["birdtree_unique_tip"]].copy()
    bt_idx = np.sort(rng.choice(df_bt["species_idx"].to_numpy(), size=min(1000, len(df_bt)), replace=False))
    save_cosine_dist("global_birdtree", bt_idx, audio_all)

    # 3. CladeTree phylo_only (sequenced-only) global sample (n=1,000)
    df_po = df_valid[df_valid["in_cladetree_phylo_only"]].copy()
    po_idx = np.sort(rng.choice(df_po["species_idx"].to_numpy(), size=min(1000, len(df_po)), replace=False))
    save_cosine_dist("global_phylo_only", po_idx, audio_all)

    # 4. Per vocal-learning group samples (full if <= 600, else 600)
    for grp in ["Oscines", "Parrots", "Hummingbirds", "Suboscines", "Other_NonLearners"]:
        pool = df_valid.loc[df_valid["vocal_learning_group"] == grp, "species_idx"].to_numpy()
        if len(pool) <= 600:
            chosen = np.sort(pool)
        else:
            chosen = np.sort(rng.choice(pool, size=600, replace=False))
        save_cosine_dist(f"grp_{grp}", chosen, audio_all)

    print("Done exporting Session 3 exact cosine distance matrices.")


if __name__ == "__main__":
    main()
