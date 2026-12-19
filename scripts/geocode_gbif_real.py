"""Geocode all remaining bird species using real GBIF occurrence sightings.

Crucial fix: Instead of averaging coordinates (which can land in oceans for wide-ranging birds
or families), picks an ACTUAL real observation coordinate (geographic medoid of sightings)
so every single species pin sits on a verified real-world sighting location.

Usage:
  uv run scripts/geocode_gbif_real.py
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ATLAS_JSON = ROOT / "web" / "public" / "data" / "atlas_points.json"
CACHE_PATH = DATA_DIR / "gbif_geo_cache.json"


def pick_real_medoid(points: list[tuple[float, float, str]]) -> tuple[float, float, str]:
    """Pick an ACTUAL real sighting (lat, lon) closest to the median (never an ocean midpoint!)."""
    if len(points) == 1:
        return points[0]
    lats = np.array([p[0] for p in points], dtype=np.float32)
    lons = np.array([p[1] for p in points], dtype=np.float32)
    med_lat = float(np.median(lats))
    med_lon = float(np.median(lons))
    d2 = (lats - med_lat) ** 2 + (lons - med_lon) ** 2
    best = int(np.argmin(d2))
    cnts = Counter(p[2] for p in points if p[2])
    top_cnt = cnts.most_common(1)[0][0] if cnts else points[best][2]
    return (round(points[best][0], 3), round(points[best][1], 3), top_cnt)


async def fetch_gbif_species(
    client: httpx.AsyncClient,
    sci: str,
    sem: asyncio.Semaphore,
) -> tuple[str, tuple[float, float, str] | None]:
    async with sem:
        for attempt in range(4):
            try:
                r = await client.get(
                    "https://api.gbif.org/v1/occurrence/search",
                    params={
                        "q": sci,
                        "classKey": 212,
                        "hasCoordinate": "true",
                        "hasGeospatialIssue": "false",
                        "limit": 8,
                    },
                    timeout=15.0,
                )
                if r.status_code in (429, 502, 503, 504):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return sci, None
                results = r.json().get("results") or []
                pts: list[tuple[float, float, str]] = []
                for rec in results:
                    lat = rec.get("decimalLatitude")
                    lon = rec.get("decimalLongitude")
                    if lat is None or lon is None:
                        continue
                    if not (-85 <= lat <= 85 and -180 <= lon <= 180):
                        continue
                    cnt = (rec.get("country") or "").strip()
                    pts.append((float(lat), float(lon), cnt))
                if pts:
                    return sci, pick_real_medoid(pts)
                return sci, None
            except Exception:
                if attempt == 3:
                    return sci, None
                await asyncio.sleep(1.0 * (attempt + 1))
    return sci, None


async def main_async() -> None:
    atlas = json.loads(ATLAS_JSON.read_text(encoding="utf-8"))
    cache: dict[str, list] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # Also re-check any species not yet exact (plus Jamaican Owl etc.)
    missing = sorted(
        {
            sp["sci"]
            for sp in atlas["species"]
            if not sp.get("geoExact") and sp["sci"] not in cache
        }
    )
    print(f"[gbif] Geocoding {len(missing):,} species with real GBIF sightings (cache={len(cache):,})...", flush=True)

    sem = asyncio.Semaphore(8)
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=10)
    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (open-source bioacoustics)"}

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        tasks = [fetch_gbif_species(client, sci, sem) for sci in missing]
        done = 0
        hits = 0
        for fut in asyncio.as_completed(tasks):
            sci, res = await fut
            done += 1
            if res is not None:
                cache[sci] = [res[0], res[1], res[2]]
                hits += 1
            if done % 500 == 0 or done == len(missing):
                print(f"[gbif] Progress: {done:,}/{len(missing):,} ({hits:,} real sightings found)", flush=True)
                CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")

    # Apply verified coordinates to atlas_points.json (and clear any unverified fallback coords!)
    total_exact = 0
    for sp in atlas["species"]:
        if sp.get("geoExact"):
            total_exact += 1
            continue
        sci = sp["sci"]
        if sci in cache:
            lat, lon, cnt = cache[sci]
            sp["lat"] = lat
            sp["lon"] = lon
            sp["cnt"] = cnt
            sp["geoExact"] = True
            total_exact += 1
        else:
            sp["lat"] = None
            sp["lon"] = None
            sp["cnt"] = ""
            sp["geoExact"] = False

    ATLAS_JSON.write_text(json.dumps(atlas, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"[done] Updated {ATLAS_JSON.name}: {total_exact:,} / {len(atlas['species']):,} species with REAL sighting coordinates!", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
