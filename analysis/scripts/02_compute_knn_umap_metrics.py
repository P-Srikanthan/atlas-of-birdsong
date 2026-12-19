"""Session 2 (Python Bridge): Compute exact 1,536-D vs 2D UMAP fidelity metrics & per-species k-NN accuracy.

Computes:
  - Exact 1,536-D cosine k-NN (k=1, 5, 10) for All (n=8,812), Songs (n=7,449), Calls (n=7,835)
  - Exact 2D UMAP Euclidean k-NN (k=10)
  - Venna & Kaski (2001) Trustworthiness(k=10) and Continuity(k=10)
  - k-NN Recall@10 (2D UMAP vs 1,536-D cosine)
  - Per-species same-genus, same-family, same-order accuracy at k=1, 5, 10
  - Top-1 neighbor metadata (same country, same medoid recordist, cosine sim)

Strictly read-only on web/public/data/ and data/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DATA = ROOT / "web" / "public" / "data"
CACHE_DIR = ROOT / "analysis" / "cache"
TABLES_DIR = ROOT / "analysis" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def exact_trustworthiness_continuity(
    high_sim: np.ndarray,
    low_dist: np.ndarray,
    k: int = 10,
) -> tuple[float, float, float]:
    """Compute exact Venna & Kaski (2001) Trustworthiness, Continuity, and Recall@k.

    high_sim: (N, N) cosine similarity matrix (larger = closer)
    low_dist: (N, N) 2D Euclidean distance matrix (smaller = closer)
    """
    n = high_sim.shape[0]
    # Rank matrices (0 = self, 1..N-1 = neighbors)
    # To save memory and run fast, do row-by-row exact ranking
    trust_sum = 0.0
    cont_sum = 0.0
    recall_sum = 0.0

    for i in range(n):
        # High-D descending order (exclude self by setting self to +inf so rank 0 is self)
        hs = high_sim[i].copy()
        hs[i] = np.inf
        high_order = np.argsort(-hs)  # index 0 is self, 1..k are top-k
        high_nn = high_order[1 : k + 1]

        # Low-D ascending order (self = -inf so rank 0 is self)
        ld = low_dist[i].copy()
        ld[i] = -np.inf
        low_order = np.argsort(ld)
        low_nn = low_order[1 : k + 1]

        # Recall@k
        high_set = set(high_nn.tolist())
        low_set = set(low_nn.tolist())
        recall_sum += len(high_set & low_set) / k

        # Ranks (1-indexed for non-self)
        # Trustworthiness: points in low_nn but not high_nn
        intrusion = [j for j in low_nn if j not in high_set]
        if intrusion:
            high_ranks = np.empty(n, dtype=np.int32)
            high_ranks[high_order] = np.arange(n, dtype=np.int32)
            for j in intrusion:
                trust_sum += (int(high_ranks[j]) - k)

        # Continuity: points in high_nn but not low_nn
        extrusion = [j for j in high_nn if j not in low_set]
        if extrusion:
            low_ranks = np.empty(n, dtype=np.int32)
            low_ranks[low_order] = np.arange(n, dtype=np.int32)
            for j in extrusion:
                cont_sum += (int(low_ranks[j]) - k)

    norm = 2.0 / (n * k * (2 * n - 3 * k - 1))
    trust = 1.0 - norm * trust_sum
    cont = 1.0 - norm * cont_sum
    recall = recall_sum / n
    return float(trust), float(cont), float(recall)


def evaluate_layer(
    name: str,
    embs: np.ndarray,
    coords_2d: np.ndarray,
    genera: np.ndarray,
    families: np.ndarray,
    orders: np.ndarray,
    countries: np.ndarray | None = None,
    recordists: np.ndarray | None = None,
    species_idx: np.ndarray | None = None,
) -> tuple[dict, pd.DataFrame]:
    n = embs.shape[0]
    print(f"[{name}] Computing {n}x{n} exact cosine similarity & 2D distance matrices...")
    sim = (embs @ embs.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)

    low_dist = cdist(coords_2d, coords_2d, metric="euclidean").astype(np.float32)

    trust, cont, rec10 = exact_trustworthiness_continuity(sim, low_dist, k=10)
    print(f"[{name}] Trustworthiness@10={trust:.4f} | Continuity@10={cont:.4f} | Recall@10={rec10:.4f}")

    # Top-10 neighbors in 1,536-D cosine space
    top10 = np.argpartition(-sim, kth=10, axis=1)[:, :10]
    rows_idx = np.arange(n)[:, None]
    top10_sims = sim[rows_idx, top10]
    sort_ord = np.argsort(-top10_sims, axis=1)
    top10 = top10[rows_idx, sort_ord]
    top10_sims = top10_sims[rows_idx, sort_ord]

    # Per-species accuracies
    g_self = genera[:, None]
    f_self = families[:, None]
    o_self = orders[:, None]

    g_hit = (genera[top10] == g_self)
    f_hit = (families[top10] == f_self)
    o_hit = (orders[top10] == o_self)

    top1_idx = top10[:, 0]
    top1_sim = top10_sims[:, 0]

    # Also find top-1 cross-family neighbor in 1,536-D
    xfam_idx = np.full(n, -1, dtype=np.int32)
    xfam_sim = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        row_s = sim[i].copy()
        row_s[families == families[i]] = -np.inf
        j = int(np.argmax(row_s))
        xfam_idx[i] = j
        xfam_sim[i] = float(row_s[j])

    per_sp = pd.DataFrame({
        "species_idx": species_idx if species_idx is not None else np.arange(n, dtype=np.int32),
        "layer": name,
        "nn1_same_genus": g_hit[:, 0].astype(np.int8),
        "nn5_genus_prec": g_hit[:, :5].mean(axis=1),
        "nn10_genus_prec": g_hit.mean(axis=1),
        "nn1_same_family": f_hit[:, 0].astype(np.int8),
        "nn5_family_prec": f_hit[:, :5].mean(axis=1),
        "nn10_family_prec": f_hit.mean(axis=1),
        "nn1_same_order": o_hit[:, 0].astype(np.int8),
        "nn1_sim": top1_sim,
        "nn1_neighbor_local_idx": top1_idx,
        "xfam1_sim": xfam_sim,
        "xfam1_neighbor_local_idx": xfam_idx,
    })

    if countries is not None and recordists is not None:
        c_self = countries
        c_nn1 = countries[top1_idx]
        c_xfam1 = countries[xfam_idx]
        r_self = recordists
        r_nn1 = recordists[top1_idx]
        r_xfam1 = recordists[xfam_idx]

        per_sp["nn1_same_country"] = ((c_self != "") & (c_self == c_nn1)).astype(np.int8)
        per_sp["nn1_both_have_country"] = ((c_self != "") & (c_nn1 != "")).astype(np.int8)
        per_sp["xfam1_same_country"] = ((c_self != "") & (c_self == c_xfam1)).astype(np.int8)
        per_sp["xfam1_both_have_country"] = ((c_self != "") & (c_xfam1 != "")).astype(np.int8)

        per_sp["nn1_same_recordist"] = ((r_self != "") & (r_self == r_nn1)).astype(np.int8)
        per_sp["nn1_both_have_recordist"] = ((r_self != "") & (r_nn1 != "")).astype(np.int8)
        per_sp["xfam1_same_recordist"] = ((r_self != "") & (r_self == r_xfam1)).astype(np.int8)
        per_sp["xfam1_both_have_recordist"] = ((r_self != "") & (r_xfam1 != "")).astype(np.int8)

    summary = {
        "layer": name,
        "n_species": int(n),
        "trustworthiness_k10": round(trust, 5),
        "continuity_k10": round(cont, 5),
        "knn_recall_k10": round(rec10, 5),
        "same_genus_p1": round(float(g_hit[:, 0].mean()), 5),
        "same_family_p1": round(float(f_hit[:, 0].mean()), 5),
        "same_order_p1": round(float(o_hit[:, 0].mean()), 5),
    }
    return summary, per_sp


def main() -> None:
    master = pd.read_parquet(CACHE_DIR / "master_species.parquet")
    audio_all = np.load(CACHE_DIR / "audio_all_1536.npy")
    audio_songs = np.load(CACHE_DIR / "audio_songs_1536.npy")
    song_idx = np.load(CACHE_DIR / "song_species_idx.npy")
    audio_calls = np.load(CACHE_DIR / "audio_calls_1536.npy")
    call_idx = np.load(CACHE_DIR / "call_species_idx.npy")

    with open(WEB_DATA / "atlas_songs.json", encoding="utf-8") as f:
        songs_json = json.load(f)["entries"]
    with open(WEB_DATA / "atlas_calls.json", encoding="utf-8") as f:
        calls_json = json.load(f)["entries"]

    genera = master["genus"].fillna("").to_numpy()
    families = master["family_sci"].fillna("").to_numpy()
    orders = master["order_name"].fillna("").to_numpy()
    countries = master["atlas_country"].fillna("").to_numpy()
    recordists = master["medoid_recordist"].fillna("").to_numpy()

    coords_all = master[["umap_x", "umap_y"]].to_numpy(dtype=np.float32)
    coords_songs = np.array([[songs_json[str(i)]["x"], songs_json[str(i)]["y"]] for i in song_idx], dtype=np.float32)
    coords_calls = np.array([[calls_json[str(i)]["x"], calls_json[str(i)]["y"]] for i in call_idx], dtype=np.float32)

    summaries = []
    sum_all, df_all = evaluate_layer("All", audio_all, coords_all, genera, families, orders, countries, recordists, np.arange(len(master), dtype=np.int32))
    summaries.append(sum_all)

    sum_songs, df_songs = evaluate_layer("Songs", audio_songs, coords_songs, genera[song_idx], families[song_idx], orders[song_idx], None, None, song_idx)
    summaries.append(sum_songs)

    sum_calls, df_calls = evaluate_layer("Calls", audio_calls, coords_calls, genera[call_idx], families[call_idx], orders[call_idx], None, None, call_idx)
    summaries.append(sum_calls)

    # Also store HDBSCAN cluster IDs for Songs & Calls so R can compute AMI for all 3 layers
    song_clusters = pd.DataFrame({
        "species_idx": song_idx,
        "hdbscan_cluster_song": [int(songs_json[str(i)]["c"]) for i in song_idx],
    })
    call_clusters = pd.DataFrame({
        "species_idx": call_idx,
        "hdbscan_cluster_call": [int(calls_json[str(i)]["c"]) for i in call_idx],
    })

    df_all.to_parquet(CACHE_DIR / "session2_all_metrics.parquet", index=False)
    df_songs.merge(song_clusters, on="species_idx").to_parquet(CACHE_DIR / "session2_songs_metrics.parquet", index=False)
    df_calls.merge(call_clusters, on="species_idx").to_parquet(CACHE_DIR / "session2_calls_metrics.parquet", index=False)

    with open(TABLES_DIR / "session2_umap_fidelity.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print("Saved analysis/tables/session2_umap_fidelity.json")


if __name__ == "__main__":
    main()
