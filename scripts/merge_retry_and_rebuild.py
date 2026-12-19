"""Download v1_retry Perch 2.0 shards, merge into v1 audio shards, rebuild full atlas, and re-apply verified geo & iNat IDs."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
AUDIO_DIR = DATA_DIR / "embeddings_v1" / "audio"
ATLAS_JSON = ROOT / "web" / "public" / "data" / "atlas_points.json"


def main() -> None:
    tok = dotenv_values(ROOT / ".env")["HF_TOKEN"]
    repo = "Prahalad2208/atlas-of-birdsong-data"
    api = HfApi(token=tok)
    remote = sorted(
        f for f in api.list_repo_files(repo_id=repo, repo_type="dataset")
        if f.startswith("v1_retry/shards/audio_shard_") and f.endswith(".parquet")
    )
    print(f"[merge] Found {len(remote)} retry audio shards on HF Hub: {remote}", flush=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    for idx, rf in enumerate(remote):
        local = Path(hf_hub_download(repo_id=repo, filename=rf, repo_type="dataset", token=tok))
        target = AUDIO_DIR / f"audio_shard_{18 + idx:04d}.parquet"
        target.write_bytes(local.read_bytes())
        df = pd.read_parquet(target, columns=["species_id"])
        print(f"[merge] Saved {target.name} ({len(df):,} clips, {df['species_id'].nunique():,} species)", flush=True)

    # Rebuild full atlas (medoids, 2D UMAP, HDBSCAN, full 1536-D cosine neighbors, fp16 binaries)
    print("[merge] Running scripts/02_build_atlas.py...", flush=True)
    rc = subprocess.call(
        [sys.executable, str(ROOT / "scripts" / "02_build_atlas.py"), "--hf-prefix", "v1", "--out-dir", str(ROOT / "web" / "public" / "data")]
    )
    if rc != 0:
        raise RuntimeError(f"02_build_atlas.py failed with exit code {rc}")

    # Re-apply cached iNat taxon IDs, verified XC + GBIF sightings (zero fake ocean fallbacks!), and cluster contour radii
    atlas = json.loads(ATLAS_JSON.read_text(encoding="utf-8"))
    manifest = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    inat_map = {
        row.ebird_species_code: int(row.inat_taxon_id)
        for row in manifest.itertuples(index=False)
        if pd.notna(row.inat_taxon_id)
    }
    xc_geo = json.loads((DATA_DIR / "xc_geo_cache.json").read_text(encoding="utf-8")).get("by_sci", {})
    gbif_geo = json.loads((DATA_DIR / "gbif_geo_cache.json").read_text(encoding="utf-8"))

    inat_hits = 0
    geo_hits = 0
    for sp in atlas["species"]:
        tid = inat_map.get(sp["code"])
        sp["inat"] = tid if tid else None
        if tid:
            inat_hits += 1
        sci = sp["sci"]
        if sci in xc_geo:
            sp["lat"], sp["lon"], sp["cnt"] = xc_geo[sci]
            sp["geoExact"] = True
            geo_hits += 1
        elif sci in gbif_geo:
            sp["lat"], sp["lon"], sp["cnt"] = gbif_geo[sci]
            sp["geoExact"] = True
            geo_hits += 1
        else:
            sp["lat"] = None
            sp["lon"] = None
            sp["cnt"] = ""
            sp["geoExact"] = False

    by_cluster: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for sp in atlas["species"]:
        if sp["c"] >= 0:
            by_cluster[sp["c"]].append((sp["x"], sp["y"]))
    for cl in atlas["meta"]["clusters"]:
        pts = by_cluster.get(cl["id"], [])
        if pts:
            arr = np.array(pts, dtype=np.float32)
            dists = np.linalg.norm(arr - np.array([cl["x"], cl["y"]], dtype=np.float32), axis=1)
            cl["r"] = round(float(np.percentile(dists, 78)), 2)
        else:
            cl["r"] = 8.0

    ATLAS_JSON.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(
        f"[merge] Updated {ATLAS_JSON.name}: {len(atlas['species']):,} total species | "
        f"{inat_hits:,} iNat ranges | {geo_hits:,} verified sightings",
        flush=True,
    )

    # Check Phylloscopus nitidus <-> Phylloscopus trochiloides!
    sp_list = atlas["species"]
    nit = next((s for s in sp_list if s["sci"] == "Phylloscopus nitidus"), None)
    tro = next((s for s in sp_list if s["sci"] == "Phylloscopus trochiloides"), None)
    if nit:
        print(
            "[check] P. nitidus top 6 neighbors:",
            [(sp_list[n[0]]["name"], sp_list[n[0]]["sci"], round(n[1] * 100, 1)) for n in nit["nn"][:6]],
            flush=True,
        )
    if nit and tro:
        embs = np.fromfile(ROOT / "web" / "public" / "data" / "audio_embeddings_fp16.bin", dtype="<f2").reshape(
            len(sp_list), atlas["meta"]["audioDim"]
        ).astype(np.float32)
        sims = embs @ embs[nit["i"]]
        rank = int((sims > sims[tro["i"]]).sum())
        print(
            f"[check] P. nitidus <-> P. trochiloides cosine similarity = {sims[tro['i']] * 100:.1f}% (rank #{rank} of {len(sp_list):,})",
            flush=True,
        )


if __name__ == "__main__":
    main()
