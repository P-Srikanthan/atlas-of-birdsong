"""Session 1 (Python Bridge): Extract read-only v4 Atlas tables, Song/Call 1536-D centroids, and PCA coords for R.

STRICTLY READ-ONLY on web/public/data/ and data/.
Writes outputs exclusively into analysis/cache/.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DATA = ROOT / "web" / "public" / "data"
RAW_DATA = ROOT / "data"
CACHE_DIR = ROOT / "analysis" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SUBOSCINE_FAMILIES = {
    # Old World Suboscines (Eurylaimides)
    "Calyptomenidae", "Eurylaimidae", "Philepittidae", "Pittidae", "Sapayoidae",
    # New World Suboscines (Tyrannides)
    "Conopophagidae", "Cotingidae", "Formicariidae", "Furnariidae", "Grallariidae",
    "Melanopareiidae", "Onychorhynchidae", "Oxyruncidae", "Pipridae", "Rhinocryptidae",
    "Thamnophilidae", "Tityridae", "Tyrannidae",
}

ACANTHISITTI_FAMILIES = {"Acanthisittidae"}
REC_BY_RE = re.compile(r"Recording by (.+?) via xeno-canto", re.IGNORECASE)


def l2_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def classify_vocal_learning(ord_name: str, fam_sci: str) -> tuple[bool, str]:
    if ord_name == "Psittaciformes":
        return True, "Parrots"
    if fam_sci == "Trochilidae":
        return True, "Hummingbirds"
    if ord_name == "Passeriformes":
        if fam_sci in ACANTHISITTI_FAMILIES:
            return False, "Other_NonLearners"
        if fam_sci in SUBOSCINE_FAMILIES:
            return False, "Suboscines"
        return True, "Oscines"
    return False, "Other_NonLearners"


def compute_pca(mat: np.ndarray, n_components: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic SVD-based PCA on centered L2-normalized embeddings."""
    x = mat.astype(np.float64)
    x_centered = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_centered, full_matrices=False)
    eigvals = (s ** 2) / (x.shape[0] - 1)
    var_ratio = eigvals / eigvals.sum()
    scores = (u[:, :n_components] * s[:n_components]).astype(np.float32)
    return scores, var_ratio[:n_components].astype(np.float64)


def main() -> None:
    print("Loading read-only v4 Atlas JSONs and binary embeddings...")
    with open(WEB_DATA / "atlas_points.json", encoding="utf-8") as f:
        points = json.load(f)
    with open(WEB_DATA / "atlas_songs.json", encoding="utf-8") as f:
        songs_json = json.load(f)
    with open(WEB_DATA / "atlas_calls.json", encoding="utf-8") as f:
        calls_json = json.load(f)

    species_list = points["species"]
    n_species = len(species_list)
    print(f"Loaded {n_species} species from atlas_points.json")

    audio_all = np.fromfile(WEB_DATA / "audio_embeddings_fp16.bin", dtype=np.float16).reshape(n_species, 1536).astype(np.float32)
    audio_all = l2_norm(audio_all)
    photo_all = np.fromfile(WEB_DATA / "photo_embeddings_fp16.bin", dtype=np.float16).reshape(n_species, 768).astype(np.float32)
    photo_all = l2_norm(photo_all)

    np.save(CACHE_DIR / "audio_all_1536.npy", audio_all)
    np.save(CACHE_DIR / "photo_768.npy", photo_all)

    # Load clip-level embeddings read-only from data/v4_clips.parquet
    print("Loading read-only data/v4_clips.parquet and data/v4_species.parquet...")
    clips_df = pd.read_parquet(RAW_DATA / "v4_clips.parquet")
    v4_sp_df = pd.read_parquet(RAW_DATA / "v4_species.parquet", columns=["species_id", "ebird_species_code", "clip_count"])
    print(f"Loaded {len(clips_df)} clips across {clips_df['species_idx'].nunique()} species")

    # Group clips by species_idx and vocal_type
    song_embs_by_sp: dict[int, list[np.ndarray]] = defaultdict(list)
    call_embs_by_sp: dict[int, list[np.ndarray]] = defaultdict(list)
    all_embs_by_sp: dict[int, list[np.ndarray]] = defaultdict(list)

    clip_stats = defaultdict(lambda: {
        "n_clips_total": 0,
        "n_clips_song": 0,
        "n_clips_call": 0,
        "solo_total": 0,
        "solo_song": 0,
        "solo_call": 0,
        "logits": [],
        "top1_matches": 0,
    })

    for row in clips_df.itertuples(index=False):
        sidx = int(row.species_idx)
        vtype = str(row.vocal_type).lower()
        raw_emb = row.embedding
        if isinstance(raw_emb, (bytes, bytearray, memoryview)):
            emb = np.frombuffer(raw_emb, dtype=np.float16).astype(np.float32)
        else:
            emb = np.asarray(raw_emb, dtype=np.float32)
        emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
        is_solo = bool(row.is_solo)
        logit = float(row.target_logit) if pd.notna(row.target_logit) else np.nan
        top1 = bool(row.top1_matches) if pd.notna(row.top1_matches) else False

        st = clip_stats[sidx]
        st["n_clips_total"] += 1
        st["solo_total"] += int(is_solo)
        if np.isfinite(logit):
            st["logits"].append(logit)
        st["top1_matches"] += int(top1)
        all_embs_by_sp[sidx].append(emb)

        if vtype == "song":
            st["n_clips_song"] += 1
            st["solo_song"] += int(is_solo)
            song_embs_by_sp[sidx].append(emb)
        elif vtype == "call":
            st["n_clips_call"] += 1
            st["solo_call"] += int(is_solo)
            call_embs_by_sp[sidx].append(emb)

    # Verify reconstructed all-clip centroids against audio_embeddings_fp16.bin
    recon_cos = []
    for sidx, embs in all_embs_by_sp.items():
        if sidx < n_species:
            c = l2_norm(np.mean(np.stack(embs, axis=0), axis=0, keepdims=True))[0]
            recon_cos.append(float(np.dot(c, audio_all[sidx])))
    print(f"Verification: median cosine(reconstructed_all, audio_embeddings_fp16.bin) = {np.median(recon_cos):.6f}, mean = {np.mean(recon_cos):.6f}")

    # Build Song and Call centroid matrices aligned to atlas_songs.json / atlas_calls.json
    song_entries = songs_json["entries"]
    call_entries = calls_json["entries"]

    song_indices = sorted(int(k) for k in song_entries.keys() if int(k) in song_embs_by_sp)
    call_indices = sorted(int(k) for k in call_entries.keys() if int(k) in call_embs_by_sp)

    audio_songs = np.stack([
        l2_norm(np.mean(np.stack(song_embs_by_sp[i], axis=0), axis=0, keepdims=True))[0]
        for i in song_indices
    ], axis=0).astype(np.float32)

    audio_calls = np.stack([
        l2_norm(np.mean(np.stack(call_embs_by_sp[i], axis=0), axis=0, keepdims=True))[0]
        for i in call_indices
    ], axis=0).astype(np.float32)

    np.save(CACHE_DIR / "audio_songs_1536.npy", audio_songs)
    np.save(CACHE_DIR / "song_species_idx.npy", np.array(song_indices, dtype=np.int32))
    np.save(CACHE_DIR / "audio_calls_1536.npy", audio_calls)
    np.save(CACHE_DIR / "call_species_idx.npy", np.array(call_indices, dtype=np.int32))

    print(f"Saved Song centroids: {audio_songs.shape} (atlas_songs entries: {len(song_entries)})")
    print(f"Saved Call centroids: {audio_calls.shape} (atlas_calls entries: {len(call_entries)})")

    # Compute PCA (top 50 PCs) for All, Songs, Calls, Photo
    print("Computing top-50 PCA embeddings for R comparative analyses...")
    pca_all, var_all = compute_pca(audio_all, 50)
    pca_songs, var_songs = compute_pca(audio_songs, 50)
    pca_calls, var_calls = compute_pca(audio_calls, 50)
    pca_photo, var_photo = compute_pca(photo_all, 50)

    pd.DataFrame(pca_all, columns=[f"PC{k+1}" for k in range(50)]).assign(species_idx=np.arange(n_species)).to_parquet(CACHE_DIR / "pca_audio_all.parquet", index=False)
    pd.DataFrame(pca_songs, columns=[f"PC{k+1}" for k in range(50)]).assign(species_idx=song_indices).to_parquet(CACHE_DIR / "pca_audio_songs.parquet", index=False)
    pd.DataFrame(pca_calls, columns=[f"PC{k+1}" for k in range(50)]).assign(species_idx=call_indices).to_parquet(CACHE_DIR / "pca_audio_calls.parquet", index=False)
    pd.DataFrame(pca_photo, columns=[f"PC{k+1}" for k in range(50)]).assign(species_idx=np.arange(n_species)).to_parquet(CACHE_DIR / "pca_photo.parquet", index=False)

    var_info = {
        "audio_all_cumvar_10": float(var_all[:10].sum()),
        "audio_all_cumvar_25": float(var_all[:25].sum()),
        "audio_all_cumvar_50": float(var_all[:50].sum()),
        "audio_songs_cumvar_50": float(var_songs[:50].sum()),
        "audio_calls_cumvar_50": float(var_calls[:50].sum()),
        "photo_cumvar_50": float(var_photo[:50].sum()),
        "recon_median_cosine": float(np.median(recon_cos)),
        "recon_mean_cosine": float(np.mean(recon_cos)),
    }
    with open(CACHE_DIR / "pca_variance.json", "w", encoding="utf-8") as f:
        json.dump(var_info, f, indent=2)
    print("PCA cumulative variance (top 50):", {k: round(v, 4) for k, v in var_info.items()})

    # Build base species table
    clip_count_map = dict(zip(v4_sp_df["ebird_species_code"], v4_sp_df["clip_count"]))
    rows = []
    for s in species_list:
        idx = int(s["i"])
        sci = str(s.get("sci", "")).strip()
        genus = sci.split(" ")[0] if sci else ""
        ord_name = str(s.get("ord", "")).strip()
        fam_sci = str(s.get("famSci", "")).strip()
        is_vl, vl_group = classify_vocal_learning(ord_name, fam_sci)

        st = clip_stats[idx]
        n_tot = st["n_clips_total"]
        n_s = st["n_clips_song"]
        n_c = st["n_clips_call"]

        nn = s.get("nn") or []
        top1_idx = int(nn[0][0]) if len(nn) > 0 else -1
        top1_sim = float(nn[0][1]) if len(nn) > 0 else np.nan

        xfam = s.get("xfam") or []
        xfam1_idx = int(xfam[0][0]) if len(xfam) > 0 else -1
        xfam1_sim = float(xfam[0][1]) if len(xfam) > 0 else np.nan

        aud_attr = str(s.get("audAttr", ""))
        m = REC_BY_RE.search(aud_attr)
        recordist = m.group(1).strip() if m else ""

        rows.append({
            "species_idx": idx,
            "ebird_code": str(s.get("code", "")),
            "common_name": str(s.get("name", "")),
            "scientific_name": sci,
            "genus": genus,
            "family_common": str(s.get("fam", "")),
            "family_sci": fam_sci,
            "order_name": ord_name,
            "is_vocal_learner": is_vl,
            "vocal_learning_group": vl_group,
            "umap_x": float(s.get("x", np.nan)),
            "umap_y": float(s.get("y", np.nan)),
            "hdbscan_cluster": int(s.get("c", -1)),
            "has_photo": bool(s.get("hasPhoto", False)),
            "has_song_atlas": str(idx) in song_entries,
            "has_call_atlas": str(idx) in call_entries,
            "has_song_emb": idx in song_embs_by_sp,
            "has_call_emb": idx in call_embs_by_sp,
            "clip_count_v4_species": int(clip_count_map.get(s.get("code", ""), n_tot)),
            "n_clips_total": n_tot,
            "n_clips_song": n_s,
            "n_clips_call": n_c,
            "solo_frac_total": (st["solo_total"] / n_tot) if n_tot > 0 else np.nan,
            "solo_frac_song": (st["solo_song"] / n_s) if n_s > 0 else np.nan,
            "solo_frac_call": (st["solo_call"] / n_c) if n_c > 0 else np.nan,
            "mean_target_logit": float(np.mean(st["logits"])) if st["logits"] else np.nan,
            "top1_match_frac": (st["top1_matches"] / n_tot) if n_tot > 0 else np.nan,
            "top1_nn_idx": top1_idx,
            "top1_nn_sim": top1_sim,
            "xfam1_idx": xfam1_idx,
            "xfam1_sim": xfam1_sim,
            "atlas_lat": float(s["lat"]) if s.get("lat") is not None else np.nan,
            "atlas_lon": float(s["lon"]) if s.get("lon") is not None else np.nan,
            "atlas_country": str(s.get("cnt", "")),
            "atlas_geo_exact": bool(s.get("geoExact", False)),
            "aud_url": str(s.get("aud", "")),
            "aud_start": float(s.get("audStart", 0.0)) if s.get("audStart") is not None else 0.0,
            "medoid_recordist": recordist,
        })

    df = pd.DataFrame(rows)
    df["genus_size_atlas"] = df.groupby("genus")["species_idx"].transform("count")
    df["family_size_atlas"] = df.groupby("family_sci")["species_idx"].transform("count")
    df["order_size_atlas"] = df.groupby("order_name")["species_idx"].transform("count")

    df.to_parquet(CACHE_DIR / "atlas_base_species.parquet", index=False)
    print(f"Wrote analysis/cache/atlas_base_species.parquet ({df.shape})")


if __name__ == "__main__":
    main()
