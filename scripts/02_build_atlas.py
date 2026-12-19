"""Build the 2D Atlas of Birdsong index, HDBSCAN clusters, nearest neighbors, and binary frontend assets.

Downloads/reads embedding shards (Perch 2.0 audio, BioCLIP-2 photo, BGE-small text),
selects each species' medoid recording in Perch space, computes 2D UMAP projection,
HDBSCAN cluster labels, top-10 cosine nearest neighbors + cross-family acoustic lookalikes,
and exports compact files to web/public/data/.

Usage:
  uv run scripts/02_build_atlas.py --hf-prefix smoke --out-dir web/public/data
  uv run scripts/02_build_atlas.py --hf-prefix v1 --out-dir web/public/data
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import hdbscan
import numpy as np
import pandas as pd
import umap
from dotenv import dotenv_values
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def resolve_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_p = ROOT / ".env"
    if env_p.exists():
        return dotenv_values(env_p).get("HF_TOKEN")
    return None


def load_parquet_shards(
    local_dir: Path,
    pattern: str,
    hf_repo: str | None,
    hf_prefix: str,
    hf_token: str | None,
) -> pd.DataFrame:
    """Load shards from local_dir or download missing ones from HF Hub."""
    local_dir.mkdir(parents=True, exist_ok=True)
    if hf_repo and hf_token:
        api = HfApi(token=hf_token)
        try:
            remote_files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
            regex = re.compile(pattern)
            matching = sorted(
                f for f in remote_files if f.startswith(f"{hf_prefix}/") and regex.search(f)
            )
            for rf in matching:
                target = local_dir / Path(rf).name
                if not target.exists():
                    downloaded = hf_hub_download(
                        repo_id=hf_repo,
                        filename=rf,
                        repo_type="dataset",
                        token=hf_token,
                        local_dir=str(local_dir.parent / "_hf_cache"),
                    )
                    target.write_bytes(Path(downloaded).read_bytes())
        except Exception as e:
            print(f"[hf] Warning listing/downloading {pattern}: {e}")

    regex = re.compile(pattern)
    files = sorted(p for p in local_dir.glob("*.parquet") if regex.search(p.name))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_parquet(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def unpack_fp16(series: pd.Series, dim: int) -> np.ndarray:
    arr = np.vstack([np.frombuffer(b, dtype=np.float16) for b in series.tolist()])
    assert arr.shape[1] == dim, f"Expected dim {dim}, got {arr.shape[1]}"
    return arr


def l2_norm_f32(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def generate_cluster_label(sub_df: pd.DataFrame) -> str:
    """Create a concise ecological/taxonomic label for an HDBSCAN cluster."""
    fams = sub_df["family_common"].fillna(sub_df["family"]).fillna("Birds").tolist()
    counts = Counter(fams).most_common(2)
    if not counts:
        return "Mixed Songbirds"
    top1, n1 = counts[0]
    if len(counts) == 1 or n1 / max(len(fams), 1) >= 0.55:
        return top1
    top2, n2 = counts[1]
    if n2 / max(len(fams), 1) >= 0.15:
        return f"{top1} & {top2}"
    return top1


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Atlas of Birdsong 2D map & neighbor indices")
    parser.add_argument("--hf-repo", type=str, default="Prahalad2208/atlas-of-birdsong-data")
    parser.add_argument("--hf-prefix", type=str, default="v1")
    parser.add_argument("--emb-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "web" / "public" / "data")
    args = parser.parse_args()

    emb_dir = args.emb_dir or (DATA_DIR / f"embeddings_{args.hf_prefix}")
    hf_token = resolve_hf_token()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    species_df = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    audio_manifest = pd.read_parquet(DATA_DIR / "manifest_audio.parquet")
    audio_meta_map = audio_manifest.set_index("media_id")[["license", "attribution", "duration_ms"]].to_dict("index")

    print(f"[load] Loading shards from {emb_dir} (HF {args.hf_repo}/{args.hf_prefix})...")
    audio_shards = load_parquet_shards(
        emb_dir / "audio", r"audio_shard_\d+\.parquet$", args.hf_repo, args.hf_prefix, hf_token
    )
    photo_shards = load_parquet_shards(
        emb_dir / "photo", r"photo_shard_\d+\.parquet$", args.hf_repo, args.hf_prefix, hf_token
    )
    text_shards = load_parquet_shards(
        emb_dir / "text", r"text_embeddings\.parquet$", args.hf_repo, args.hf_prefix, hf_token
    )

    if audio_shards.empty:
        raise RuntimeError("No audio embedding shards found!")

    audio_dim = int(audio_shards["dim"].iloc[0])
    photo_dim = int(photo_shards["dim"].iloc[0]) if not photo_shards.empty else 768
    text_dim = int(text_shards["dim"].iloc[0]) if not text_shards.empty else 384
    print(
        f"[load] Audio clips: {len(audio_shards):,} ({audio_shards['species_id'].nunique():,} species, {audio_dim}-D) | "
        f"Photos: {len(photo_shards):,} ({photo_dim}-D) | Text: {len(text_shards):,} ({text_dim}-D)"
    )

    # 1. Pick medoid recording per species in Perch space
    print("[medoid] Selecting medoid recording per species...")
    medoid_rows: list[dict[str, Any]] = []
    medoid_embs: list[np.ndarray] = []

    for sp_id, grp in audio_shards.groupby("species_id", sort=False):
        vecs = l2_norm_f32(unpack_fp16(grp["embedding"], audio_dim))
        if len(vecs) == 1:
            best_idx = 0
        else:
            centroid = vecs.mean(axis=0, keepdims=True)
            centroid = l2_norm_f32(centroid)[0]
            sims = vecs @ centroid
            best_idx = int(np.argmax(sims))
        row = grp.iloc[best_idx]
        meta = audio_meta_map.get(row["media_id"], {})
        medoid_rows.append(
            {
                "species_id": sp_id,
                "medoid_media_id": row["media_id"],
                "medoid_url": row["url"],
                "medoid_window_start_s": float(row["window_start_s"]),
                "medoid_license": meta.get("license") or "",
                "medoid_attribution": meta.get("attribution") or "",
                "medoid_duration_ms": int(meta["duration_ms"]) if pd.notna(meta.get("duration_ms")) else None,
            }
        )
        medoid_embs.append(vecs[best_idx])

    medoid_df = pd.DataFrame(medoid_rows)
    audio_mat = np.stack(medoid_embs, axis=0).astype(np.float32)  # (N, audio_dim), L2-normalized

    # Merge species metadata
    atlas_df = medoid_df.merge(species_df, on="species_id", how="inner").reset_index(drop=True)
    # Re-align audio_mat in case any species_id was dropped (shouldn't happen)
    if len(atlas_df) != len(medoid_df):
        keep_idx = medoid_df["species_id"].isin(set(atlas_df["species_id"])).values
        audio_mat = audio_mat[keep_idx]

    n_species = len(atlas_df)
    print(f"[atlas] Building atlas for {n_species:,} species...")

    # Align photo and text matrices to atlas_df order
    photo_lookup = {}
    if not photo_shards.empty:
        p_vecs = l2_norm_f32(unpack_fp16(photo_shards["embedding"], photo_dim))
        for sp_id, v in zip(photo_shards["species_id"].tolist(), p_vecs):
            photo_lookup[sp_id] = v

    text_lookup = {}
    if not text_shards.empty:
        t_vecs = l2_norm_f32(unpack_fp16(text_shards["embedding"], text_dim))
        for sp_id, v in zip(text_shards["species_id"].tolist(), t_vecs):
            text_lookup[sp_id] = v

    photo_mat = np.zeros((n_species, photo_dim), dtype=np.float32)
    has_photo = np.zeros(n_species, dtype=bool)
    text_mat = np.zeros((n_species, text_dim), dtype=np.float32)
    has_text = np.zeros(n_species, dtype=bool)

    for i, sp_id in enumerate(atlas_df["species_id"].tolist()):
        if sp_id in photo_lookup:
            photo_mat[i] = photo_lookup[sp_id]
            has_photo[i] = True
        if sp_id in text_lookup:
            text_mat[i] = text_lookup[sp_id]
            has_text[i] = True

    # 2. 2D UMAP Projection on L2-normalized Perch embeddings
    n_neighbors = min(25, max(5, n_species - 1))
    print(f"[umap] Projecting {n_species:,} x {audio_dim} -> 2D (n_neighbors={n_neighbors}, metric=cosine)...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.12,
        metric="cosine",
        random_state=42,
    )
    coords = reducer.fit_transform(audio_mat).astype(np.float32)
    # Normalize coordinates cleanly to [-100, 100] preserving aspect ratio
    coords -= coords.mean(axis=0, keepdims=True)
    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords = (coords / max_abs) * 100.0

    # 3. HDBSCAN clustering on 2D coordinates for crisp map regions
    min_cluster_size = max(4, min(45, n_species // 60)) if n_species >= 100 else max(3, n_species // 8)
    print(f"[hdbscan] Clustering 2D map (min_cluster_size={min_cluster_size})...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=max(2, min_cluster_size // 3),
        cluster_selection_method="leaf",
    )
    labels = clusterer.fit_predict(coords)
    atlas_df["cluster_id"] = labels

    clusters_meta: list[dict[str, Any]] = []
    for cid in sorted(set(labels.tolist())):
        if cid < 0:
            continue
        mask = labels == cid
        sub = atlas_df[mask]
        cx, cy = coords[mask].mean(axis=0)
        clusters_meta.append(
            {
                "id": int(cid),
                "label": generate_cluster_label(sub),
                "x": round(float(cx), 2),
                "y": round(float(cy), 2),
                "count": int(mask.sum()),
            }
        )
    clusters_meta.sort(key=lambda c: c["count"], reverse=True)
    print(f"[hdbscan] Found {len(clusters_meta)} clusters.")

    # 4. Exact Top-10 Nearest Neighbors + Top-3 Cross-Family Acoustic Lookalikes in full Perch space
    print("[nn] Computing full-dimension cosine similarity & cross-family acoustic lookalikes...")
    sim_mat = audio_mat @ audio_mat.T  # (N, N)
    np.fill_diagonal(sim_mat, -2.0)

    families_arr = atlas_df["family"].fillna("").tolist()
    top_k = min(10, n_species - 1)
    nn_all: list[list[list[Any]]] = []
    xfam_all: list[list[list[Any]]] = []
    xfam_max: list[float] = []

    for i in range(n_species):
        row_sim = sim_mat[i]
        # Top-10 overall
        top_idx = np.argpartition(row_sim, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(row_sim[top_idx])[::-1]]
        fam_i = families_arr[i]

        nn_list = []
        for j in top_idx:
            j_int = int(j)
            is_xfam = bool(fam_i and families_arr[j_int] and families_arr[j_int] != fam_i)
            nn_list.append([j_int, round(float(row_sim[j_int]), 4), 1 if is_xfam else 0])
        nn_all.append(nn_list)

        # Top-3 cross-family lookalikes (search top 150 first for speed, else full)
        cand_k = min(200, n_species - 1)
        cand_idx = np.argpartition(row_sim, -cand_k)[-cand_k:]
        cand_idx = cand_idx[np.argsort(row_sim[cand_idx])[::-1]]
        xf_list = []
        for j in cand_idx:
            j_int = int(j)
            if fam_i and families_arr[j_int] and families_arr[j_int] != fam_i:
                xf_list.append([j_int, round(float(row_sim[j_int]), 4)])
                if len(xf_list) == 3:
                    break
        xfam_all.append(xf_list)
        xfam_max.append(xf_list[0][1] if xf_list else 0.0)

    # 5. Export compact frontend files
    orders = sorted(atlas_df["order_name"].dropna().unique().tolist())
    families_common = sorted(
        atlas_df["family_common"].fillna(atlas_df["family"]).dropna().unique().tolist()
    )
    all_regions: set[str] = set()
    for regs in atlas_df["regions"]:
        if isinstance(regs, (list, np.ndarray)):
            all_regions.update(regs)
    regions_sorted = sorted(all_regions)

    species_records: list[dict[str, Any]] = []
    for i, row in enumerate(atlas_df.itertuples(index=False)):
        regs = list(row.regions) if isinstance(row.regions, (list, np.ndarray)) else []
        voc = str(row.vocalization_snippet or "").strip()
        if len(voc) > 280:
            voc = voc[:277].rstrip() + "..."
        species_records.append(
            {
                "i": i,
                "code": row.ebird_species_code,
                "name": row.common_name,
                "sci": row.scientific_name,
                "fam": row.family_common or row.family or "Unknown",
                "famSci": row.family or "",
                "ord": row.order_name or "Unknown",
                "x": round(float(coords[i, 0]), 3),
                "y": round(float(coords[i, 1]), 3),
                "c": int(labels[i]),
                "img": row.photo_url if pd.notna(row.photo_url) else "",
                "imgAttr": row.photo_attribution if pd.notna(row.photo_attribution) else "",
                "imgLic": row.photo_license if pd.notna(row.photo_license) else "",
                "aud": row.medoid_url,
                "audStart": round(float(row.medoid_window_start_s), 1),
                "audAttr": row.medoid_attribution,
                "audLic": row.medoid_license,
                "audDur": int(row.medoid_duration_ms) if pd.notna(row.medoid_duration_ms) else None,
                "reg": regs,
                "voc": voc,
                "nn": nn_all[i],
                "xfam": xfam_all[i],
                "xfamMax": round(float(xfam_max[i]), 4),
                "hasPhoto": bool(has_photo[i]),
            }
        )

    atlas_payload = {
        "meta": {
            "speciesCount": n_species,
            "audioDim": audio_dim,
            "photoDim": photo_dim,
            "textDim": text_dim,
            "orders": orders,
            "families": families_common,
            "regions": regions_sorted,
            "clusters": clusters_meta,
        },
        "species": species_records,
    }

    json_path = args.out_dir / "atlas_points.json"
    json_path.write_text(json.dumps(atlas_payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    # Binary float16 matrices for instant browser cosine search
    audio_bin = args.out_dir / "audio_embeddings_fp16.bin"
    photo_bin = args.out_dir / "photo_embeddings_fp16.bin"
    text_bin = args.out_dir / "text_embeddings_fp16.bin"

    audio_mat.astype("<f2").tofile(audio_bin)
    photo_mat.astype("<f2").tofile(photo_bin)
    text_mat.astype("<f2").tofile(text_bin)

    # Also save aligned dataset parquet for Step 4 contrastive adapter training
    aligned_path = DATA_DIR / f"aligned_dataset_{args.hf_prefix}.parquet"
    aligned_df = pd.DataFrame(
        {
            "species_id": atlas_df["species_id"].values,
            "ebird_species_code": atlas_df["ebird_species_code"].values,
            "common_name": atlas_df["common_name"].values,
            "scientific_name": atlas_df["scientific_name"].values,
            "family": atlas_df["family"].fillna("").values,
            "order_name": atlas_df["order_name"].fillna("").values,
            "vocalization_snippet": atlas_df["vocalization_snippet"].fillna("").values,
            "x": coords[:, 0],
            "y": coords[:, 1],
            "cluster_id": labels,
            "has_photo": has_photo,
            "has_text": has_text,
            "audio_emb": [v.astype(np.float16).tobytes() for v in audio_mat],
            "photo_emb": [v.astype(np.float16).tobytes() for v in photo_mat],
            "text_emb": [v.astype(np.float16).tobytes() for v in text_mat],
        }
    )
    aligned_df.to_parquet(aligned_path, index=False)

    print(
        f"[done] Exported:\n"
        f"  {json_path} ({json_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  {audio_bin} ({audio_bin.stat().st_size / 1e6:.2f} MB)\n"
        f"  {photo_bin} ({photo_bin.stat().st_size / 1e6:.2f} MB)\n"
        f"  {text_bin} ({text_bin.stat().st_size / 1e6:.2f} MB)\n"
        f"  {aligned_path} ({aligned_path.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
