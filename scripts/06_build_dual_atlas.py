"""Build v4 Dual Atlas (All, Songs, Calls) with 3-Clip Outlier Trimming + Quantitative Audit.

Loads v4 target-logit-windowed Perch 2.0 shards from HF Hub (`v4_clean/shards/`),
applies soft per-species outlier trimming (always keeping >= 1 clip) before computing:
  - L2-normalized centroid (for UMAP + full 1536-D cosine lookalikes)
  - Medoid recording (for playable MP3)

Rebuilds:
  - web/public/data/atlas_songs.json
  - web/public/data/atlas_calls.json
  - web/public/data/atlas_points.json  (updates acoustic coords, clusters, medoid audio, nn, xfam)

Also exports:
  - data/v4_species.parquet & data/v4_clips.parquet (for v4 Song/Call-conditioned contrastive adapter)
  - data/v4_atlas_audit.json (before-vs-after same-family precision, outlier trim stats, case studies)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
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
WEB_DATA = ROOT / "web" / "public" / "data"
XC_ID_RE = re.compile(r"xeno-canto\.org/(\d+)/")


def l2_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def cluster_label(fams: list[str]) -> str:
    counts = Counter(fams).most_common(2)
    if not counts:
        return "Mixed Vocalizations"
    top1, n1 = counts[0]
    if len(counts) == 1 or n1 / max(len(fams), 1) >= 0.55:
        return top1
    top2, n2 = counts[1]
    return f"{top1} & {top2}" if n2 / max(len(fams), 1) >= 0.15 else top1


def trim_outliers(cands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Soft per-species outlier trimming (always keeps >= 1 clip).

    Returns (kept_cands, reason) where reason is one of:
      'kept_all', 'dropped_logit_outlier', 'dropped_cosine_outlier', 'dropped_2clip_mismatch'
    """
    n = len(cands)
    if n <= 1:
        return cands, "kept_all"

    if n == 2:
        c0, c1 = cands[0], cands[1]
        l0 = c0.get("target_logit", float("nan"))
        l1 = c1.get("target_logit", float("nan"))
        m0 = bool(c0.get("top1_matches", False))
        m1 = bool(c1.get("top1_matches", False))
        if m0 and not m1 and math.isfinite(l0) and math.isfinite(l1) and (l0 - l1) >= 3.0:
            return [c0], "dropped_2clip_mismatch"
        if m1 and not m0 and math.isfinite(l0) and math.isfinite(l1) and (l1 - l0) >= 3.0:
            return [c1], "dropped_2clip_mismatch"
        return cands, "kept_all"

    # n >= 3 (typically 3 clips): check logit outlier first, then pairwise cosine outlier
    logits = [c.get("target_logit", float("nan")) for c in cands]
    matches = [bool(c.get("top1_matches", False)) for c in cands]
    if all(math.isfinite(x) for x in logits):
        # Find worst logit clip
        worst = int(np.argmin(logits))
        others = [i for i in range(n) if i != worst]
        min_other = min(logits[i] for i in others)
        others_match = sum(1 for i in others if matches[i])
        if (not matches[worst]) and (others_match >= 1) and ((min_other - logits[worst]) >= 3.5):
            return [cands[i] for i in others], "dropped_logit_outlier"

    # Pairwise cosine similarity check
    vecs = l2_norm(np.stack([c["emb"] for c in cands], axis=0))
    sim = vecs @ vecs.T
    if n == 3:
        pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
        best_a, best_b, third = max(pairs, key=lambda t: float(sim[t[0], t[1]]))
        s_ab = float(sim[best_a, best_b])
        s_third_max = max(float(sim[best_a, third]), float(sim[best_b, third]))
        if s_ab >= 0.60 and (s_ab - s_third_max) >= 0.15:
            return [cands[best_a], cands[best_b]], "dropped_cosine_outlier"
    else:
        # For >3 clips (e.g. combined All layer), drop single worst clip if far below mean pairwise sim
        mean_sims = [(float(sim[i].sum()) - 1.0) / (n - 1) for i in range(n)]
        worst = int(np.argmin(mean_sims))
        other_mean = float(np.mean([mean_sims[i] for i in range(n) if i != worst]))
        if other_mean >= 0.55 and (other_mean - mean_sims[worst]) >= 0.18:
            return [cands[i] for i in range(n) if i != worst], "dropped_cosine_outlier"

    return cands, "kept_all"


def compute_family_precision_from_entries(
    entries: dict[str, Any],
    master_species: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute Top-1, Top-5, Top-10 same-family precision from layer entries."""
    fams = [s.get("famSci", "") for s in master_species]
    hits = {1: 0, 5: 0, 10: 0}
    total = 0
    for k_str, e in entries.items():
        mi = int(k_str)
        fi = fams[mi]
        nn = e.get("nn") or []
        if not fi or not nn:
            continue
        total += 1
        for k in (1, 5, 10):
            top_k = nn[:k]
            hits[k] += sum(1 for item in top_k if fams[int(item[0])] == fi) / max(len(top_k), 1)
    if total == 0:
        return {"P@1": 0.0, "P@5": 0.0, "P@10": 0.0, "n": 0}
    return {
        "P@1": round(100.0 * hits[1] / total, 2),
        "P@5": round(100.0 * hits[5] / total, 2),
        "P@10": round(100.0 * hits[10] / total, 2),
        "n": total,
    }


def compute_family_precision_from_master(species: list[dict[str, Any]]) -> dict[str, float]:
    fams = [s.get("famSci", "") for s in species]
    hits = {1: 0, 5: 0, 10: 0}
    total = 0
    for s in species:
        fi = s.get("famSci", "")
        nn = s.get("nn") or []
        if not fi or not nn:
            continue
        total += 1
        for k in (1, 5, 10):
            top_k = nn[:k]
            hits[k] += sum(1 for item in top_k if fams[int(item[0])] == fi) / max(len(top_k), 1)
    return {
        "P@1": round(100.0 * hits[1] / max(total, 1), 2),
        "P@5": round(100.0 * hits[5] / max(total, 1), 2),
        "P@10": round(100.0 * hits[10] / max(total, 1), 2),
        "n": total,
    }


def build_layer(
    vocal_type: str,
    rows: list[dict[str, Any]],
    master_species: list[dict[str, Any]],
    out_path: Path,
) -> dict[str, Any]:
    n = len(rows)
    embs = l2_norm(np.stack([r["emb"] for r in rows], axis=0))
    print(f"[{vocal_type}] Projecting {n:,} x {embs.shape[1]} -> 2D cosine UMAP...", flush=True)
    reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.12, metric="cosine", random_state=42)
    coords = reducer.fit_transform(embs).astype(np.float32)
    coords -= coords.mean(axis=0, keepdims=True)
    coords = (coords / (float(np.max(np.abs(coords))) or 1.0)) * 100.0

    min_cs = max(25, min(45, n // 70))
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cs, min_samples=max(4, min_cs // 3), cluster_selection_method="leaf")
    labels = clusterer.fit_predict(coords)

    by_cl: dict[int, list[int]] = defaultdict(list)
    for local_i, cid in enumerate(labels.tolist()):
        if cid >= 0:
            by_cl[cid].append(local_i)

    clusters_meta = []
    for cid, idxs in sorted(by_cl.items()):
        pts = coords[idxs]
        cx, cy = pts.mean(axis=0)
        r = float(np.percentile(np.linalg.norm(pts - np.array([cx, cy]), axis=1), 78))
        fams = [master_species[rows[k]["master_i"]]["fam"] for k in idxs]
        clusters_meta.append({
            "id": int(cid),
            "label": cluster_label(fams),
            "x": round(float(cx), 2),
            "y": round(float(cy), 2),
            "count": len(idxs),
            "r": round(r, 2),
        })
    clusters_meta.sort(key=lambda c: c["count"], reverse=True)

    print(f"[{vocal_type}] Computing full-dim {vocal_type}-to-{vocal_type} cosine lookalikes...", flush=True)
    sim_mat = embs @ embs.T
    np.fill_diagonal(sim_mat, -2.0)

    master_indices = [r["master_i"] for r in rows]
    fams_sci = [master_species[mi]["famSci"] for mi in master_indices]

    entries: dict[str, Any] = {}
    for local_i in range(n):
        row_sim = sim_mat[local_i]
        top_idx = np.argpartition(row_sim, -10)[-10:]
        top_idx = top_idx[np.argsort(row_sim[top_idx])[::-1]]
        fam_i = fams_sci[local_i]

        nn = []
        for j in top_idx:
            j_int = int(j)
            is_xf = 1 if (fam_i and fams_sci[j_int] and fams_sci[j_int] != fam_i) else 0
            nn.append([master_indices[j_int], round(float(row_sim[j_int]), 4), is_xf])

        cand_k = min(200, n - 1)
        cand_idx = np.argpartition(row_sim, -cand_k)[-cand_k:]
        cand_idx = cand_idx[np.argsort(row_sim[cand_idx])[::-1]]
        xfam = []
        for j in cand_idx:
            j_int = int(j)
            if fam_i and fams_sci[j_int] and fams_sci[j_int] != fam_i:
                xfam.append([master_indices[j_int], round(float(row_sim[j_int]), 4)])
                if len(xfam) == 3:
                    break

        r = rows[local_i]
        mi = r["master_i"]
        entries[str(mi)] = {
            "x": round(float(coords[local_i, 0]), 3),
            "y": round(float(coords[local_i, 1]), 3),
            "c": int(labels[local_i]),
            "aud": r["url"],
            "audStart": round(float(r["window_start_s"]), 1),
            "audAttr": r["attribution"],
            "audLic": r["license"],
            "nn": nn,
            "xfam": xfam,
            "xfamMax": xfam[0][1] if xfam else 0.0,
        }

    payload = {
        "vocalType": vocal_type,
        "speciesCount": n,
        "clusters": clusters_meta,
        "entries": entries,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"[{vocal_type}] Wrote {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB, {n:,} species, {len(clusters_meta)} clusters)", flush=True)
    return payload


def extract_case_studies(
    master_species: list[dict[str, Any]],
    songs_entries: dict[str, Any],
    calls_entries: dict[str, Any],
) -> dict[str, Any]:
    targets = [
        "Bonasa umbellus",
        "Seiurus aurocapilla",
        "Phylloscopus nitidus",
        "Phylloscopus trochiloides",
        "Bubo virginianus",
        "Botaurus lentiginosus",
        "Columba palumbus",
    ]
    by_sci = {s["sci"]: s for s in master_species}
    out: dict[str, Any] = {}
    for sci in targets:
        sp = by_sci.get(sci)
        if not sp:
            continue
        mi = sp["i"]
        def fmt(nn_list):
            return [
                {"name": master_species[int(j)]["name"], "sci": master_species[int(j)]["sci"], "sim": float(sim)}
                for j, sim, *_ in (nn_list or [])[:5]
            ]
        out[sci] = {
            "name": sp["name"],
            "all_top5": fmt(sp.get("nn")),
            "song_top5": fmt(songs_entries.get(str(mi), {}).get("nn")),
            "call_top5": fmt(calls_entries.get(str(mi), {}).get("nn")),
        }
    return out


def main() -> None:
    tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
    repo = "Prahalad2208/atlas-of-birdsong-data"
    api = HfApi(token=tok)

    # Record baseline (v3) metrics BEFORE overwriting
    atlas = json.loads((WEB_DATA / "atlas_points.json").read_text(encoding="utf-8"))
    master_species = atlas["species"]
    prev_songs = json.loads((WEB_DATA / "atlas_songs.json").read_text(encoding="utf-8")) if (WEB_DATA / "atlas_songs.json").exists() else {"entries": {}}
    prev_calls = json.loads((WEB_DATA / "atlas_calls.json").read_text(encoding="utf-8")) if (WEB_DATA / "atlas_calls.json").exists() else {"entries": {}}

    baseline_metrics = {
        "all": compute_family_precision_from_master(master_species),
        "songs": compute_family_precision_from_entries(prev_songs.get("entries", {}), master_species),
        "calls": compute_family_precision_from_entries(prev_calls.get("entries", {}), master_species),
    }
    baseline_cases = extract_case_studies(master_species, prev_songs.get("entries", {}), prev_calls.get("entries", {}))
    print(f"[v4-atlas] Baseline v3 precision: {baseline_metrics}", flush=True)

    # 1. Download all v4_clean shards from HF Hub
    v4_dir = DATA_DIR / "embeddings_v4_clean"
    v4_dir.mkdir(parents=True, exist_ok=True)
    all_remote = api.list_repo_files(repo_id=repo, repo_type="dataset")
    v4_remote = sorted(f for f in all_remote if f.startswith("v4_clean/shards/v4_shard_") and f.endswith(".parquet"))
    print(f"[v4-atlas] Found {len(v4_remote)} v4_clean shards on HF Hub.", flush=True)
    for rf in v4_remote:
        target = v4_dir / Path(rf).name
        if not target.exists():
            loc = Path(hf_hub_download(repo_id=repo, filename=rf, repo_type="dataset", token=tok))
            target.write_bytes(loc.read_bytes())

    # 2. Load v4 embeddings + full logit metadata
    v4_dfs = [pd.read_parquet(p) for p in sorted(v4_dir.glob("v4_shard_*.parquet"))]
    v4_df = pd.concat(v4_dfs, ignore_index=True)
    print(
        f"[v4-atlas] Loaded {len(v4_df):,} v4 target-logit clip embeddings | "
        f"used_logit={100*v4_df['used_logit_window'].mean():.1f}% | "
        f"top1_match={100*v4_df['top1_pred_matches_target'].mean():.1f}%",
        flush=True,
    )

    # Fallback lookup from v1/v2/v3 ONLY if a species has zero v4 clips
    fallback_emb_by_xc: dict[str, tuple[np.ndarray, float]] = {}
    for p in sorted((DATA_DIR / "embeddings_v1" / "audio").glob("audio_shard_*.parquet")):
        df_old = pd.read_parquet(p, columns=["url", "window_start_s", "embedding"])
        for u, ws, b in zip(df_old["url"].tolist(), df_old["window_start_s"].tolist(), df_old["embedding"].tolist()):
            m = XC_ID_RE.search(u or "")
            if m:
                fallback_emb_by_xc[m.group(1)] = (np.frombuffer(b, dtype=np.float16).copy(), float(ws))
    for p in sorted((DATA_DIR / "embeddings_v2_sc").glob("*sc_shard_*.parquet")):
        df_old = pd.read_parquet(p, columns=["xc_id", "window_start_s", "embedding"])
        for xid, ws, b in zip(df_old["xc_id"].tolist(), df_old["window_start_s"].tolist(), df_old["embedding"].tolist()):
            fallback_emb_by_xc[str(xid)] = (np.frombuffer(b, dtype=np.float16).copy(), float(ws))

    code_to_master = {s["code"]: s["i"] for s in master_species}

    # Index v4 clips by (vocal_type, master_i)
    v4_grouped: dict[str, dict[int, list[dict[str, Any]]]] = {"song": defaultdict(list), "call": defaultdict(list)}
    for r in v4_df.itertuples(index=False):
        mi = code_to_master.get(str(r.ebird_species_code))
        if mi is None:
            continue
        vt = str(r.vocal_type)
        if vt not in v4_grouped:
            continue
        v4_grouped[vt][mi].append({
            "master_i": mi,
            "xc_id": str(r.xc_id),
            "vocal_type": vt,
            "emb": np.frombuffer(r.embedding, dtype=np.float16).copy(),
            "window_start_s": float(r.window_start_s),
            "target_logit": float(r.target_logit) if pd.notna(r.target_logit) else float("nan"),
            "top1_matches": bool(r.top1_pred_matches_target),
            "used_logit": bool(r.used_logit_window),
            "is_solo": bool(r.is_solo),
            "tier": int(r.tier),
            "url": str(r.url),
            "attribution": str(r.attribution),
            "license": str(r.license),
            "source": "v4",
        })

    # Fill any missing (vt, master_i) from v3 manifest fallback so coverage never drops
    v3_manifest = pd.read_parquet(DATA_DIR / "manifest_v3_medoids.parquet")
    fallback_added = Counter()
    for row in v3_manifest.itertuples(index=False):
        mi = code_to_master.get(str(row.ebird_species_code))
        vt = str(row.vocal_type)
        if mi is None or vt not in v4_grouped:
            continue
        if v4_grouped[vt].get(mi):
            continue
        hit = fallback_emb_by_xc.get(str(row.xc_id))
        if hit is None:
            continue
        emb_np, ws = hit
        v4_grouped[vt][mi].append({
            "master_i": mi,
            "xc_id": str(row.xc_id),
            "vocal_type": vt,
            "emb": emb_np,
            "window_start_s": ws,
            "target_logit": float("nan"),
            "top1_matches": False,
            "used_logit": False,
            "is_solo": False,
            "tier": 5,
            "url": str(row.url),
            "attribution": str(row.attribution),
            "license": str(row.license),
            "source": "v3_fallback",
        })
        fallback_added[vt] += 1

    print(f"[v4-atlas] v3 fallback clips added for download failures: {dict(fallback_added)}", flush=True)

    # 3. Trim outliers and build Songs & Calls layers
    trim_audit: dict[str, dict[str, int]] = {}
    layer_payloads: dict[str, dict[str, Any]] = {}
    trimmed_clips_for_adapter: list[dict[str, Any]] = []
    all_pool_by_mi: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for vt, out_name in [("song", "atlas_songs.json"), ("call", "atlas_calls.json")]:
        rows: list[dict[str, Any]] = []
        reasons = Counter()
        clips_before = 0
        clips_after = 0

        for mi in sorted(v4_grouped[vt].keys()):
            cands = v4_grouped[vt][mi]
            clips_before += len(cands)
            kept, reason = trim_outliers(cands)
            clips_after += len(kept)
            reasons[reason] += 1

            for kc in kept:
                all_pool_by_mi[mi].append(kc)
                trimmed_clips_for_adapter.append({
                    "species_idx": mi,
                    "xc_id": kc["xc_id"],
                    "vocal_type": vt,
                    "embedding": l2_norm(kc["emb"]).astype(np.float16).tobytes(),
                    "dim": int(kc["emb"].shape[0]),
                    "target_logit": kc["target_logit"],
                    "top1_matches": kc["top1_matches"],
                    "is_solo": kc["is_solo"],
                })

            if len(kept) == 1:
                chosen = dict(kept[0])
                chosen["emb"] = l2_norm(chosen["emb"])
                rows.append(chosen)
            else:
                vecs = l2_norm(np.stack([c["emb"] for c in kept], axis=0))
                centroid = l2_norm(vecs.mean(axis=0, keepdims=True))[0]
                best_k = int(np.argmax(vecs @ centroid))
                chosen = dict(kept[best_k])
                chosen["emb"] = centroid
                rows.append(chosen)

        trim_audit[vt] = {
            "species": len(rows),
            "clips_before": clips_before,
            "clips_after": clips_after,
            "clips_dropped": clips_before - clips_after,
            "reasons": dict(reasons),
        }
        print(f"[{vt}] Outlier trimming: {trim_audit[vt]}", flush=True)
        layer_payloads[vt] = build_layer(vt, rows, master_species, WEB_DATA / out_name)

    # 4. Rebuild master "All" layer in atlas_points.json using trimmed v4 centroids!
    v2_sp = pd.read_parquet(DATA_DIR / "v2_species.parquet")
    old_cent_by_code = {
        str(code): np.frombuffer(b, dtype=np.float16).astype(np.float32)
        for code, b in zip(v2_sp["ebird_species_code"].tolist(), v2_sp["centroid_audio_emb"].tolist())
    }

    n_master = len(master_species)
    all_embs = np.zeros((n_master, 1536), dtype=np.float32)
    all_medoids: list[dict[str, Any] | None] = [None] * n_master
    v4_all_covered = 0

    for mi in range(n_master):
        pool = all_pool_by_mi.get(mi, [])
        if pool:
            v4_all_covered += 1
            vecs = l2_norm(np.stack([c["emb"] for c in pool], axis=0))
            centroid = l2_norm(vecs.mean(axis=0, keepdims=True))[0]
            best_k = int(np.argmax(vecs @ centroid))
            all_embs[mi] = centroid
            all_medoids[mi] = pool[best_k]
        else:
            code = master_species[mi]["code"]
            if code in old_cent_by_code:
                all_embs[mi] = l2_norm(old_cent_by_code[code])
            else:
                # Try fallback clip by xc_id from existing master audio URL
                m = XC_ID_RE.search(master_species[mi].get("aud") or "")
                hit = fallback_emb_by_xc.get(m.group(1)) if m else None
                if hit is not None:
                    all_embs[mi] = l2_norm(hit[0])
                else:
                    all_embs[mi] = np.zeros(1536, dtype=np.float32)

    print(f"[all] Rebuilding master atlas_points.json ({v4_all_covered:,}/{n_master:,} updated with v4 centroids)...", flush=True)
    reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.12, metric="cosine", random_state=42)
    coords = reducer.fit_transform(all_embs).astype(np.float32)
    coords -= coords.mean(axis=0, keepdims=True)
    coords = (coords / (float(np.max(np.abs(coords))) or 1.0)) * 100.0

    clusterer = hdbscan.HDBSCAN(min_cluster_size=45, min_samples=15, cluster_selection_method="leaf")
    labels = clusterer.fit_predict(coords)

    by_cl: dict[int, list[int]] = defaultdict(list)
    for mi, cid in enumerate(labels.tolist()):
        if cid >= 0:
            by_cl[cid].append(mi)
    clusters_meta = []
    for cid, idxs in sorted(by_cl.items()):
        pts = coords[idxs]
        cx, cy = pts.mean(axis=0)
        r = float(np.percentile(np.linalg.norm(pts - np.array([cx, cy]), axis=1), 78))
        fams = [master_species[k]["fam"] for k in idxs]
        clusters_meta.append({
            "id": int(cid),
            "label": cluster_label(fams),
            "x": round(float(cx), 2),
            "y": round(float(cy), 2),
            "count": len(idxs),
            "r": round(r, 2),
        })
    clusters_meta.sort(key=lambda c: c["count"], reverse=True)

    sim_mat = all_embs @ all_embs.T
    np.fill_diagonal(sim_mat, -2.0)
    fams_sci = [s.get("famSci", "") for s in master_species]

    for mi in range(n_master):
        row_sim = sim_mat[mi]
        top_idx = np.argpartition(row_sim, -10)[-10:]
        top_idx = top_idx[np.argsort(row_sim[top_idx])[::-1]]
        fam_i = fams_sci[mi]
        nn = []
        for j in top_idx:
            j_int = int(j)
            is_xf = 1 if (fam_i and fams_sci[j_int] and fams_sci[j_int] != fam_i) else 0
            nn.append([j_int, round(float(row_sim[j_int]), 4), is_xf])

        cand_idx = np.argpartition(row_sim, -200)[-200:]
        cand_idx = cand_idx[np.argsort(row_sim[cand_idx])[::-1]]
        xfam = []
        for j in cand_idx:
            j_int = int(j)
            if fam_i and fams_sci[j_int] and fams_sci[j_int] != fam_i:
                xfam.append([j_int, round(float(row_sim[j_int]), 4)])
                if len(xfam) == 3:
                    break

        sp = master_species[mi]
        sp["x"] = round(float(coords[mi, 0]), 3)
        sp["y"] = round(float(coords[mi, 1]), 3)
        sp["c"] = int(labels[mi])
        sp["nn"] = nn
        sp["xfam"] = xfam
        sp["xfamMax"] = xfam[0][1] if xfam else 0.0
        med = all_medoids[mi]
        if med is not None:
            sp["aud"] = med["url"]
            sp["audStart"] = round(float(med["window_start_s"]), 1)
            sp["audAttr"] = med["attribution"]
            sp["audLic"] = med["license"]

    atlas["clusters"] = clusters_meta
    atlas["species"] = master_species
    (WEB_DATA / "atlas_points.json").write_text(
        json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )
    print(f"[all] Updated atlas_points.json ({len(clusters_meta)} clusters)", flush=True)

    # 5. Export v4_species.parquet & v4_clips.parquet matching exact v2_species row order
    #    (preserves the exact 810 held-out unseen species split for apples-to-apples v2 vs v4 comparison!)
    v4_sp = v2_sp.copy()
    v2_code_to_row = {str(c): idx for idx, c in enumerate(v4_sp["ebird_species_code"].tolist())}
    v4_cent_bytes = []
    for row_idx, code in enumerate(v4_sp["ebird_species_code"].tolist()):
        mi = code_to_master.get(str(code))
        if mi is not None and float(np.linalg.norm(all_embs[mi])) > 1e-6:
            v4_cent_bytes.append(all_embs[mi].astype(np.float16).tobytes())
        else:
            v4_cent_bytes.append(v4_sp["centroid_audio_emb"].iloc[row_idx])
    v4_sp["centroid_audio_emb"] = v4_cent_bytes
    v4_sp["song_text"] = ["Song: " + str(t) for t in v4_sp["rich_text"].fillna("").tolist()]
    v4_sp["call_text"] = ["Call: " + str(t) for t in v4_sp["rich_text"].fillna("").tolist()]
    v4_sp["song_ac_text"] = ["Song: " + str(t) for t in v4_sp["acoustic_text"].fillna("").tolist()]
    v4_sp["call_ac_text"] = ["Call: " + str(t) for t in v4_sp["acoustic_text"].fillna("").tolist()]
    v4_sp.to_parquet(DATA_DIR / "v4_species.parquet", index=False)

    # Remap trimmed clips to v2_species row index so species_idx aligns with v4_species.parquet
    master_to_v2_row = {
        mi: v2_code_to_row[master_species[mi]["code"]]
        for mi in range(n_master)
        if master_species[mi]["code"] in v2_code_to_row
    }
    v4_adapter_clips = []
    for cl in trimmed_clips_for_adapter:
        v2_i = master_to_v2_row.get(cl["species_idx"])
        if v2_i is not None:
            rec = dict(cl)
            rec["species_idx"] = v2_i
            v4_adapter_clips.append(rec)
    v4_cl_df = pd.DataFrame(v4_adapter_clips)
    v4_cl_df.to_parquet(DATA_DIR / "v4_clips.parquet", index=False)
    np.save(DATA_DIR / "v4_all_embs_8812.npy", all_embs.astype(np.float32))
    print(f"[v4-atlas] Exported v4_species.parquet ({len(v4_sp):,}), v4_clips.parquet ({len(v4_cl_df):,}), and v4_all_embs_8812.npy", flush=True)

    # 6. Compute v4 precision & save complete audit report
    v4_metrics = {
        "all": compute_family_precision_from_master(master_species),
        "songs": compute_family_precision_from_entries(layer_payloads["song"]["entries"], master_species),
        "calls": compute_family_precision_from_entries(layer_payloads["call"]["entries"], master_species),
    }
    v4_cases = extract_case_studies(
        master_species, layer_payloads["song"]["entries"], layer_payloads["call"]["entries"]
    )
    audit = {
        "v4_total_clips_loaded": int(len(v4_df)),
        "v4_used_logit_pct": round(100.0 * float(v4_df["used_logit_window"].mean()), 2),
        "v4_top1_match_pct": round(100.0 * float(v4_df["top1_pred_matches_target"].mean()), 2),
        "v4_solo_pct": round(100.0 * float(v4_df["is_solo"].mean()), 2),
        "v3_fallback_clips": dict(fallback_added),
        "outlier_trimming": trim_audit,
        "same_family_precision": {
            "v3_baseline": baseline_metrics,
            "v4_clean": v4_metrics,
        },
        "case_studies": {
            "v3_baseline": baseline_cases,
            "v4_clean": v4_cases,
        },
    }
    audit_path = DATA_DIR / "v4_atlas_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== v3 vs. v4 Same-Family Precision ===")
    for layer in ("all", "songs", "calls"):
        b = baseline_metrics[layer]
        n_m = v4_metrics[layer]
        print(
            f"  {layer:6s} | P@1: {b['P@1']:5.2f}% -> {n_m['P@1']:5.2f}% ({n_m['P@1']-b['P@1']:+.2f}) "
            f"| P@5: {b['P@5']:5.2f}% -> {n_m['P@5']:5.2f}% ({n_m['P@5']-b['P@5']:+.2f}) "
            f"| P@10: {b['P@10']:5.2f}% -> {n_m['P@10']:5.2f}% ({n_m['P@10']-b['P@10']:+.2f})"
        )
    print(f"\n[v4-atlas] Saved full audit -> {audit_path.name}", flush=True)


if __name__ == "__main__":
    main()
