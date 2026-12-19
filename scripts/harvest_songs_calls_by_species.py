"""Per-species Xeno-Canto API v3 harvester for clean q:A/B/C Songs AND Calls across all ~8,812 atlas species.

Makes 1 API call per missing species (`gen:<G> sp:<S>`, per_page=50) to collect BOTH
its best Song and its best Call simultaneously, reusing all 20,984 already-embedded clips
and checkpointing every 500 species to data/xc_per_species_sc_cache.json.

Usage:
  uv run scripts/harvest_songs_calls_by_species.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import httpx
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_PATH = DATA_DIR / "xc_per_species_sc_cache.json"
XC_ID_RE = re.compile(r"xeno-canto\.org/(\d+)/")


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


def quality_rank(q: str) -> int:
    return {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}.get((q or "").upper(), 0)


def classify_type(t: str) -> str | None:
    tl = (t or "").lower()
    has_song = any(w in tl for w in ("song", "duet", "subsong", "dawn"))
    has_call = any(w in tl for w in ("call", "alarm", "flight", "begging", "rattle", "drum", "chatter"))
    if has_song and not has_call:
        return "song"
    if has_call and not has_song:
        return "call"
    if has_song:
        return "song"
    if has_call:
        return "call"
    return None


def pick_best(recs: list[dict], target_type: str, existing_ids: set[str]) -> dict | None:
    best = None
    best_key = (-1, -1)
    for rec in recs:
        rid = str(rec.get("id") or "")
        if not rid:
            continue
        q_score = quality_rank(rec.get("q") or "")
        if q_score < 3:
            continue
        if classify_type(rec.get("type") or "") != target_type:
            continue
        key = (q_score, 1 if rid in existing_ids else 0)
        if key > best_key:
            best_key = key
            lic_raw = rec.get("lic") or ""
            lic = lic_raw.split("/")[-2] if "/" in lic_raw else "cc"
            best = {
                "xc_id": rid,
                "quality": rec.get("q") or "",
                "quality_score": q_score,
                "url": f"https://xeno-canto.org/{rid}/download",
                "attribution": f"Recording by {rec.get('rec') or 'Xeno-Canto contributor'} via xeno-canto",
                "license": lic,
                "already_embedded": rid in existing_ids,
            }
    return best


async def fetch_species(
    client: httpx.AsyncClient,
    sci: str,
    api_key: str,
    existing_ids: set[str],
    sem: asyncio.Semaphore,
) -> tuple[str, dict]:
    parts = sci.split()
    if len(parts) < 2:
        return sci, {"song": None, "call": None}
    q = f"gen:{parts[0]} sp:{parts[1]}"
    async with sem:
        for attempt in range(4):
            try:
                r = await client.get(
                    "https://xeno-canto.org/api/3/recordings",
                    params={"query": q, "per_page": 50, "key": api_key},
                    timeout=20.0,
                )
                if r.status_code in (429, 502, 503, 504):
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return sci, {"song": None, "call": None}
                recs = r.json().get("recordings") or []
                return sci, {
                    "song": pick_best(recs, "song", existing_ids),
                    "call": pick_best(recs, "call", existing_ids),
                }
            except Exception:
                if attempt == 3:
                    return sci, {"song": None, "call": None}
                await asyncio.sleep(1.5 * (attempt + 1))
    return sci, {"song": None, "call": None}


async def main_async() -> None:
    api_key = resolve_xc_key()
    atlas = json.loads((ROOT / "web" / "public" / "data" / "atlas_points.json").read_text(encoding="utf-8"))
    species_list = atlas["species"]
    manifest_sp = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    code_to_sp_id = dict(zip(manifest_sp["ebird_species_code"], manifest_sp["species_id"]))

    # Index ALL 20,984 already-embedded XC IDs (v1 + v2_song_call)
    existing_ids: set[str] = set()
    for p in sorted((DATA_DIR / "embeddings_v1" / "audio").glob("audio_shard_*.parquet")):
        for u in pd.read_parquet(p, columns=["url"])["url"].tolist():
            m = XC_ID_RE.search(u or "")
            if m:
                existing_ids.add(m.group(1))
    for p in sorted((DATA_DIR / "embeddings_v2_sc").glob("sc_shard_*.parquet")):
        for xid in pd.read_parquet(p, columns=["xc_id"])["xc_id"].tolist():
            existing_ids.add(str(xid))
    print(f"[sc-sp] Indexed {len(existing_ids):,} already-embedded Perch 2.0 recordings.", flush=True)

    # Seed cache from previous family pass + any previous per-species cache
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    prev_manifest = DATA_DIR / "manifest_songs_calls.parquet"
    if prev_manifest.exists():
        pm = pd.read_parquet(prev_manifest)
        for row in pm.itertuples(index=False):
            entry = cache.setdefault(row.scientific_name, {"song": None, "call": None})
            vt = row.vocal_type
            if entry.get(vt) is None:
                entry[vt] = {
                    "xc_id": str(row.xc_id),
                    "quality": row.quality,
                    "quality_score": int(row.quality_score),
                    "url": row.url,
                    "attribution": row.attribution,
                    "license": row.license,
                    "already_embedded": str(row.xc_id) in existing_ids,
                }

    # Only query species that don't yet have BOTH song and call in cache (and haven't been queried yet)
    queried_flag = "_queried"
    todo_sci = [
        sp["sci"]
        for sp in species_list
        if not (cache.get(sp["sci"], {}).get("song") and cache.get(sp["sci"], {}).get("call"))
        and not cache.get(sp["sci"], {}).get(queried_flag)
    ]
    print(
        f"[sc-sp] Total atlas species: {len(species_list):,} | Already complete/cached: {len(species_list) - len(todo_sci):,} | "
        f"To query per-species: {len(todo_sci):,}",
        flush=True,
    )

    sem = asyncio.Semaphore(8)
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=10)
    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}

    async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
        tasks = [fetch_species(client, sci, api_key, existing_ids, sem) for sci in todo_sci]
        done = 0
        for fut in asyncio.as_completed(tasks):
            sci, res = await fut
            done += 1
            cur = cache.setdefault(sci, {"song": None, "call": None})
            if res["song"] and (not cur.get("song") or res["song"]["quality_score"] > cur["song"]["quality_score"]):
                cur["song"] = res["song"]
            if res["call"] and (not cur.get("call") or res["call"]["quality_score"] > cur["call"]["quality_score"]):
                cur["call"] = res["call"]
            cur[queried_flag] = True

            if done % 500 == 0 or done == len(todo_sci):
                n_s = sum(1 for v in cache.values() if v.get("song"))
                n_c = sum(1 for v in cache.values() if v.get("call"))
                print(
                    f"[sc-sp] Progress: {done:,}/{len(todo_sci):,} | songs: {n_s:,} species | calls: {n_c:,} species",
                    flush=True,
                )
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    # Export updated full-coverage manifest_songs_calls.parquet!
    rows = []
    for sp in species_list:
        entry = cache.get(sp["sci"], {})
        sp_id = code_to_sp_id.get(sp["code"], sp["code"])
        for vt in ("song", "call"):
            rec = entry.get(vt)
            if not rec:
                continue
            rid = str(rec["xc_id"])
            rows.append({
                "xc_id": rid,
                "species_id": sp_id,
                "ebird_species_code": sp["code"],
                "scientific_name": sp["sci"],
                "common_name": sp["name"],
                "family": sp["famSci"],
                "vocal_type": vt,
                "quality": rec["quality"],
                "quality_score": int(rec["quality_score"]),
                "url": rec["url"],
                "attribution": rec["attribution"],
                "license": rec["license"],
                "already_embedded": rid in existing_ids,
            })

    out_df = pd.DataFrame(rows)
    out_path = DATA_DIR / "manifest_songs_calls.parquet"
    out_df.to_parquet(out_path, index=False)

    reused = int(out_df["already_embedded"].sum())
    to_embed = int((~out_df["already_embedded"]).sum())
    n_songs = out_df[out_df["vocal_type"] == "song"]["ebird_species_code"].nunique()
    n_calls = out_df[out_df["vocal_type"] == "call"]["ebird_species_code"].nunique()
    print(
        f"\n[sc-sp] Saved full-coverage {out_path.name} ({len(out_df):,} total clips):\n"
        f"  Species with clean Song (q:A-C): {n_songs:,}\n"
        f"  Species with clean Call (q:A-C): {n_calls:,}\n"
        f"  Reused from existing embeddings: {reused:,}\n"
        f"  New clips to embed on Colab    : {to_embed:,}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main_async())
