"""Enrich web/public/data/atlas_points.json with:
  1. inat_taxon_id (from manifest_species.parquet) for live iNaturalist range heatmap tiles
  2. Real median (lat, lon) & country from Xeno-Canto API v3 (by family, ~30s)
  3. Subtle cluster contour radii for the 23 HDBSCAN acoustic islands
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ATLAS_JSON = ROOT / "web" / "public" / "data" / "atlas_points.json"

# Fallback coordinates for fledgling ebird region keys when XC family sample didn't include a rare species
REGION_FALLBACK_COORDS: dict[str, tuple[float, float]] = {
    "ebird:IN": (21.5, 78.9),
    "ebird:US-CA": (36.8, -119.4),
    "ebird:CA": (56.1, -106.3),
    "ebird:CA-BC": (53.7, -127.6),
    "ebird:CA-AB": (53.9, -116.6),
    "ebird:CA-AB-EL": (53.5, -113.5),
    "ebird:CA-BC-CV": (49.7, -125.0),
}


def resolve_xc_key() -> str:
    if os.environ.get("XENO_CANTO_API_KEY"):
        return os.environ["XENO_CANTO_API_KEY"]
    for p in [
        ROOT / ".env",
        ROOT / ".env.local",
        ROOT.parent / "Vibe_Coding" / "Bird_watching_app" / ".env.local",
    ]:
        if p.exists():
            k = dotenv_values(p).get("XENO_CANTO_API_KEY")
            if k:
                return k
    raise RuntimeError("XENO_CANTO_API_KEY not found.")


async def fetch_family_geo(
    client: httpx.AsyncClient,
    family: str,
    api_key: str,
    sem: asyncio.Semaphore,
) -> list[dict]:
    async with sem:
        for attempt in range(3):
            try:
                r = await client.get(
                    "https://xeno-canto.org/api/3/recordings",
                    params={"query": f"fam:{family}", "per_page": 500, "key": api_key},
                    timeout=25.0,
                )
                if r.status_code == 429:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return []
                return r.json().get("recordings") or []
            except Exception:
                if attempt == 2:
                    return []
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


async def fetch_geo_coords(families: list[str]) -> tuple[dict[str, tuple[float, float, str]], dict[str, tuple[float, float]]]:
    cache_path = DATA_DIR / "xc_geo_cache.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"[geo] Loaded cached coordinates for {len(cached['by_sci']):,} species.", flush=True)
        return cached["by_sci"], cached["by_fam"]

    api_key = resolve_xc_key()
    sem = asyncio.Semaphore(8)
    sci_lats: dict[str, list[float]] = defaultdict(list)
    sci_lons: dict[str, list[float]] = defaultdict(list)
    sci_cnts: dict[str, Counter] = defaultdict(Counter)
    fam_lats: dict[str, list[float]] = defaultdict(list)
    fam_lons: dict[str, list[float]] = defaultdict(list)

    print(f"[geo] Fetching Xeno-Canto recording coordinates across {len(families)} families...", flush=True)
    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        tasks = [(fam, fetch_family_geo(client, fam, api_key, sem)) for fam in families]

        async def run_one(fam: str, coro):
            return fam, await coro

        done = 0
        for fut in asyncio.as_completed([run_one(f, c) for f, c in tasks]):
            fam, recs = await fut
            done += 1
            for rec in recs:
                lat_s = rec.get("lat")
                lon_s = rec.get("lon") or rec.get("lng")
                if not lat_s or not lon_s:
                    continue
                try:
                    lat = float(lat_s)
                    lon = float(lon_s)
                    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                        continue
                except ValueError:
                    continue
                sci = f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
                cnt = (rec.get("cnt") or "").strip()
                if sci:
                    sci_lats[sci].append(lat)
                    sci_lons[sci].append(lon)
                    if cnt:
                        sci_cnts[sci][cnt] += 1
                fam_lats[fam].append(lat)
                fam_lons[fam].append(lon)
            if done % 40 == 0 or done == len(families):
                print(
                    f"[geo] Progress: {done}/{len(families)} families | {len(sci_lats):,} species geocoded",
                    flush=True,
                )

    by_sci: dict[str, list] = {}
    for sci, lats in sci_lats.items():
        top_cnt = sci_cnts[sci].most_common(1)[0][0] if sci_cnts[sci] else ""
        by_sci[sci] = [round(float(np.median(lats)), 3), round(float(np.median(sci_lons[sci])), 3), top_cnt]

    by_fam: dict[str, list] = {}
    for fam, lats in fam_lats.items():
        if lats:
            by_fam[fam] = [round(float(np.median(lats)), 3), round(float(np.median(fam_lons[fam])), 3)]

    cache_path.write_text(json.dumps({"by_sci": by_sci, "by_fam": by_fam}), encoding="utf-8")
    print(f"[geo] Cached {len(by_sci):,} species & {len(by_fam):,} family centroids.", flush=True)
    return by_sci, by_fam  # type: ignore


def main() -> None:
    atlas = json.loads(ATLAS_JSON.read_text(encoding="utf-8"))
    manifest = pd.read_parquet(DATA_DIR / "manifest_species.parquet")

    # Map ebird_species_code -> inat_taxon_id
    inat_map = {
        row.ebird_species_code: int(row.inat_taxon_id)
        for row in manifest.itertuples(index=False)
        if pd.notna(row.inat_taxon_id)
    }

    families = sorted({s["famSci"] for s in atlas["species"] if s.get("famSci")})
    by_sci, by_fam = asyncio.run(fetch_geo_coords(families))

    rng = np.random.default_rng(42)
    exact_geo = 0
    fallback_geo = 0
    inat_hits = 0

    for sp in atlas["species"]:
        tid = inat_map.get(sp["code"])
        if tid:
            sp["inat"] = tid
            inat_hits += 1
        else:
            sp["inat"] = None

        sci = sp["sci"]
        if sci in by_sci:
            lat, lon, cnt = by_sci[sci]
            sp["lat"] = lat
            sp["lon"] = lon
            sp["cnt"] = cnt
            sp["geoExact"] = True
            exact_geo += 1
        else:
            # Check ebird region fallback, then family centroid with tiny deterministic jitter so points don't stack
            lat, lon = None, None
            for r in sp.get("reg", []):
                if r in REGION_FALLBACK_COORDS:
                    lat, lon = REGION_FALLBACK_COORDS[r]
                    break
            if lat is None and sp.get("famSci") in by_fam:
                lat, lon = by_fam[sp["famSci"]]
            if lat is not None and lon is not None:
                sp["lat"] = round(float(np.clip(lat + rng.normal(0, 1.8), -82, 82)), 3)
                sp["lon"] = round(float(np.clip(lon + rng.normal(0, 2.5), -178, 178)), 3)
                sp["cnt"] = ""
                sp["geoExact"] = False
                fallback_geo += 1
            else:
                sp["lat"] = None
                sp["lon"] = None
                sp["cnt"] = ""
                sp["geoExact"] = False

    # Compute cluster contour radii (75th percentile distance from centroid) for cartographic halos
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
        f"[done] Enriched {ATLAS_JSON.name} ({ATLAS_JSON.stat().st_size / 1e6:.2f} MB):\n"
        f"  iNat taxon IDs: {inat_hits:,} / {len(atlas['species']):,}\n"
        f"  Exact XC geo  : {exact_geo:,} species\n"
        f"  Fallback geo  : {fallback_geo:,} species",
        flush=True,
    )


if __name__ == "__main__":
    main()
