"""Harvest top-3 highest-quality (q:A/B/C) Songs AND top-3 Calls per species from Xeno-Canto API v3
for true multi-clip medoid selection in Perch 2.0 space.

Reuses all 25,009 already-embedded Perch 2.0 recordings so Colab only embeds new 2nd/3rd clips.
Checkpoints every 500 species to data/xc_v3_top3_cache.json.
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
CACHE_PATH = DATA_DIR / "xc_v3_top3_cache.json"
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


def pick_top_k(recs: list[dict], target_type: str, existing_ids: set[str], k: int = 3) -> list[dict]:
    cands = []
    seen = set()
    for rec in recs:
        rid = str(rec.get("id") or "")
        if not rid or rid in seen:
            continue
        q_score = quality_rank(rec.get("q") or "")
        if q_score < 3:
            continue
        if classify_type(rec.get("type") or "") != target_type:
            continue
        seen.add(rid)
        lic_raw = rec.get("lic") or ""
        lic = lic_raw.split("/")[-2] if "/" in lic_raw else "cc"
        cands.append({
            "xc_id": rid,
            "quality": rec.get("q") or "",
            "quality_score": q_score,
            "url": f"https://xeno-canto.org/{rid}/download",
            "attribution": f"Recording by {rec.get('rec') or 'Xeno-Canto contributor'} via xeno-canto",
            "license": lic,
            "already_embedded": rid in existing_ids,
        })
    # Sort by quality first, then prefer already-embedded recordings to save Colab time
    cands.sort(key=lambda r: (r["quality_score"], 1 if r["already_embedded"] else 0), reverse=True)
    return cands[:k]


async def fetch_species_top3(
    client: httpx.AsyncClient,
    sci: str,
    api_key: str,
    existing_ids: set[str],
    sem: asyncio.Semaphore,
) -> tuple[str, dict]:
    parts = sci.split()
    if len(parts) < 2:
        return sci, {"songs": [], "calls": []}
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
                    return sci, {"songs": [], "calls": []}
                recs = r.json().get("recordings") or []
                return sci, {
                    "songs": pick_top_k(recs, "song", existing_ids, k=3),
                    "calls": pick_top_k(recs, "call", existing_ids, k=3),
                }
            except Exception:
                if attempt == 3:
                    return sci, {"songs": [], "calls": []}
                await asyncio.sleep(1.5 * (attempt + 1))
    return sci, {"songs": [], "calls": []}


async def main_async() -> None:
    api_key = resolve_xc_key()
    atlas = json.loads((ROOT / "web" / "public" / "data" / "atlas_points.json").read_text(encoding="utf-8"))
    species_list = atlas["species"]
    manifest_sp = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    code_to_sp_id = dict(zip(manifest_sp["ebird_species_code"], manifest_sp["species_id"]))

    # Index ALL 25,009 already-embedded Perch 2.0 recordings
    existing_ids: set[str] = set()
    for p in sorted((DATA_DIR / "embeddings_v1" / "audio").glob("audio_shard_*.parquet")):
        for u in pd.read_parquet(p, columns=["url"])["url"].tolist():
            m = XC_ID_RE.search(u or "")
            if m:
                existing_ids.add(m.group(1))
    for p in sorted((DATA_DIR / "embeddings_v2_sc").glob("*sc_shard_*.parquet")):
        for xid in pd.read_parquet(p, columns=["xc_id"])["xc_id"].tolist():
            existing_ids.add(str(xid))
    print(f"[v3-harv] Indexed {len(existing_ids):,} already-embedded Perch 2.0 recordings.", flush=True)

    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    todo_sci = [sp["sci"] for sp in species_list if sp["sci"] not in cache]
    print(f"[v3-harv] Species total={len(species_list):,} | cached={len(cache):,} | to query={len(todo_sci):,}", flush=True)

    sem = asyncio.Semaphore(10)
    limits = httpx.Limits(max_connections=20, max_keepalive_connections=12)
    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}

    async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
        tasks = [fetch_species_top3(client, sci, api_key, existing_ids, sem) for sci in todo_sci]
        done = 0
        for fut in asyncio.as_completed(tasks):
            sci, res = await fut
            done += 1
            cache[sci] = res
            if done % 500 == 0 or done == len(todo_sci):
                total_s = sum(len(v.get("songs", [])) for v in cache.values())
                total_c = sum(len(v.get("calls", [])) for v in cache.values())
                print(
                    f"[v3-harv] Progress: {done:,}/{len(todo_sci):,} | song clips={total_s:,} | call clips={total_c:,}",
                    flush=True,
                )
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    # Export v3 manifest (deduplicated by xc_id per vocal_type)
    rows = []
    seen_pair = set()
    for sp in species_list:
        entry = cache.get(sp["sci"], {})
        sp_id = code_to_sp_id.get(sp["code"], sp["code"])
        for vt, key in [("song", "songs"), ("call", "calls")]:
            for rec in entry.get(key, []):
                rid = str(rec["xc_id"])
                if (sp["code"], vt, rid) in seen_pair:
                    continue
                seen_pair.add((sp["code"], vt, rid))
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
    out_path = DATA_DIR / "manifest_v3_medoids.parquet"
    out_df.to_parquet(out_path, index=False)

    reused = int(out_df["already_embedded"].sum())
    to_embed = int((~out_df["already_embedded"]).sum())
    n_song_sp = out_df[out_df["vocal_type"] == "song"]["ebird_species_code"].nunique()
    n_call_sp = out_df[out_df["vocal_type"] == "call"]["ebird_species_code"].nunique()
    print(
        f"\n[v3-harv] Saved {out_path.name} ({len(out_df):,} total clips):\n"
        f"  Species with Song clips (up to 3): {n_song_sp:,}\n"
        f"  Species with Call clips (up to 3): {n_call_sp:,}\n"
        f"  Reused from existing embeddings  : {reused:,}\n"
        f"  New clips to embed on Colab      : {to_embed:,}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main_async())
