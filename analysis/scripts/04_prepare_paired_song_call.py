"""Session 4 (Python Bridge): Compute exact paired Song vs. Call 1,536-D k-NN & cosine distance matrices.

Restricts strictly to the 7,178 species that have BOTH Song and Call 1,536-D embeddings
so that species composition cannot bias Song vs. Call comparisons.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "analysis" / "cache"


def top1_matches(embs: np.ndarray, genera: np.ndarray, families: np.ndarray, orders: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sim = (embs @ embs.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)
    nn1 = np.argmax(sim, axis=1)
    nn1_sim = sim[np.arange(len(embs)), nn1]
    same_gen = (genera[nn1] == genera).astype(np.int8)
    same_fam = (families[nn1] == families).astype(np.int8)
    same_ord = (orders[nn1] == orders).astype(np.int8)
    return same_gen, same_fam, same_ord, nn1_sim


def save_cosdist(name: str, sub_embs: np.ndarray, species_idx: np.ndarray) -> None:
    sim = np.clip(sub_embs @ sub_embs.T, -1.0, 1.0)
    dist = (1.0 - sim).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    df = pd.DataFrame(dist, columns=[f"s{i}" for i in species_idx])
    df.insert(0, "species_idx", species_idx.astype(np.int32))
    df.to_parquet(CACHE_DIR / f"s4_cosdist_{name}.parquet", index=False)


def main() -> None:
    rng = np.random.default_rng(42)
    master = pd.read_parquet(CACHE_DIR / "master_species.parquet")

    songs = np.load(CACHE_DIR / "audio_songs_1536.npy")
    song_idx = np.load(CACHE_DIR / "song_species_idx.npy")
    calls = np.load(CACHE_DIR / "audio_calls_1536.npy")
    call_idx = np.load(CACHE_DIR / "call_species_idx.npy")

    song_pos = {int(s): i for i, s in enumerate(song_idx)}
    call_pos = {int(s): i for i, s in enumerate(call_idx)}

    paired_idx = np.array(sorted(set(song_idx.tolist()) & set(call_idx.tolist())), dtype=np.int32)
    print(f"Paired species with BOTH Song and Call 1,536-D embeddings: {len(paired_idx)}")

    s_embs = np.stack([songs[song_pos[int(i)]] for i in paired_idx], axis=0)
    c_embs = np.stack([calls[call_pos[int(i)]] for i in paired_idx], axis=0)

    # Also compute within-species Song-vs-Call cosine similarity!
    sc_self_sim = np.sum(s_embs * c_embs, axis=1)

    sub_m = master.set_index("species_idx").loc[paired_idx].reset_index()
    genera = sub_m["genus"].fillna("").to_numpy()
    families = sub_m["family_sci"].fillna("").to_numpy()
    orders = sub_m["order_name"].fillna("").to_numpy()

    s_gen, s_fam, s_ord, s_sim = top1_matches(s_embs, genera, families, orders)
    c_gen, c_fam, c_ord, c_sim = top1_matches(c_embs, genera, families, orders)

    paired_df = pd.DataFrame({
        "species_idx": paired_idx,
        "song_nn1_gen": s_gen,
        "song_nn1_fam": s_fam,
        "song_nn1_ord": s_ord,
        "song_nn1_sim": s_sim,
        "call_nn1_gen": c_gen,
        "call_nn1_fam": c_fam,
        "call_nn1_ord": c_ord,
        "call_nn1_sim": c_sim,
        "song_call_self_sim": sc_self_sim,
    })
    paired_df.to_parquet(CACHE_DIR / "session4_paired_metrics.parquet", index=False)
    print(f"Paired Songs: Fam P@1={s_fam.mean()*100:.2f}%, Gen P@1={s_gen.mean()*100:.2f}%")
    print(f"Paired Calls: Fam P@1={c_fam.mean()*100:.2f}%, Gen P@1={c_gen.mean()*100:.2f}%")
    print(f"Median within-species Song-Call cosine similarity: {np.median(sc_self_sim):.4f}")

    # Export matched stratified subsamples for R Partial Mantel & K_mult (exact same species for Song & Call!)
    valid_geo = sub_m["in_cladetree"] & sub_m["geo_lat"].notna() & sub_m["geo_lon"].notna()
    local_valid = np.where(valid_geo.to_numpy())[0]

    # Global stratified 1,000 paired species
    g_counts = sub_m.iloc[local_valid]["vocal_learning_group"].value_counts(normalize=True)
    global_loc = []
    for grp, frac in g_counts.items():
        pool = local_valid[sub_m.iloc[local_valid]["vocal_learning_group"].to_numpy() == grp]
        k = max(1, int(round(frac * 1000)))
        global_loc.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    global_loc = np.sort(np.concatenate(global_loc))
    save_cosdist("global_song", s_embs[global_loc], paired_idx[global_loc])
    save_cosdist("global_call", c_embs[global_loc], paired_idx[global_loc])

    # Per 5 vocal-learning groups (full if <= 500, else 500)
    for grp in ["Oscines", "Parrots", "Hummingbirds", "Suboscines", "Other_NonLearners"]:
        pool = local_valid[sub_m.iloc[local_valid]["vocal_learning_group"].to_numpy() == grp]
        loc = np.sort(pool) if len(pool) <= 500 else np.sort(rng.choice(pool, size=500, replace=False))
        save_cosdist(f"grp_{grp}_song", s_embs[loc], paired_idx[loc])
        save_cosdist(f"grp_{grp}_call", c_embs[loc], paired_idx[loc])

    print("Saved all paired Session 4 cosine distance matrices.")


if __name__ == "__main__":
    main()
