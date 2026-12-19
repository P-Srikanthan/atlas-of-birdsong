"""Build clean Song-only and Call-only manifests from Xeno-Canto API v3 (by family)
while reusing any already-embedded v1 Perch 2.0 recordings that match.

Outputs:
  - data/manifest_songs_calls.parquet (1 row per recording to use, tagged vocal_type='song'|'call',
    with already_embedded=True/False so Colab only downloads & embeds missing clips!)
"""

from __future__ import annotations

import asyncio
import os
import re
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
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


async def fetch_family_vocal(
    client: httpx.AsyncClient,
    family: str,
    vtype: str,
    api_key: str,
    sem: asyncio.Semaphore,
) -> list[dict]:
    async with sem:
        for attempt in range(3):
            try:
                r = await client.get(
                    "https://xeno-canto.org/api/3/recordings",
                    params={
                        "query": f"fam:{family} type:{vtype}",
                        "per_page": 500,
                        "key": api_key,
                    },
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
                await asyncio.sleep(1.2 * (attempt + 1))
    return []


async def main_async() -> None:
    api_key = resolve_xc_key()
    species_df = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    sci_to_sp = {
        row.scientific_name: (row.species_id, row.ebird_species_code, row.common_name, row.family)
        for row in species_df.itertuples(index=False)
    }

    # Index all already-embedded v1 XC recording IDs so we can reuse their Perch 2.0 vectors for free!
    existing_xc_ids: set[str] = set()
    audio_dir = DATA_DIR / "embeddings_v1" / "audio"
    for p in sorted(audio_dir.glob("audio_shard_*.parquet")):
        df = pd.read_parquet(p, columns=["url"])
        for u in df["url"].tolist():
            m = XC_ID_RE.search(u or "")
            if m:
                existing_xc_ids.add(m.group(1))
    print(f"[sc] Indexed {len(existing_xc_ids):,} already-embedded v1 Xeno-Canto recordings.", flush=True)

    families = sorted(species_df["family"].dropna().unique().tolist())
    sem = asyncio.Semaphore(8)
    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}

    # Store candidates per (species_id, vocal_type) -> list of dicts
    cands: dict[tuple[str, str], list[dict]] = defaultdict(list)

    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        jobs = [(fam, vt) for fam in families for vt in ("song", "call")]
        print(f"[sc] Querying Xeno-Canto API v3 for {len(jobs)} (family x song/call) slices...", flush=True)

        async def run_job(fam: str, vt: str):
            recs = await fetch_family_vocal(client, fam, vt, api_key, sem)
            return vt, recs

        done = 0
        total_recs = 0
        for fut in asyncio.as_completed([run_job(f, vt) for f, vt in jobs]):
            vt, recs = await fut
            done += 1
            total_recs += len(recs)
            for rec in recs:
                sci = f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
                sp_info = sci_to_sp.get(sci)
                if not sp_info:
                    continue
                rid = str(rec.get("id") or "")
                if not rid:
                    continue
                q_score = quality_rank(rec.get("q") or "")
                if q_score < 3:  # Skip D/E low-quality recordings
                    continue
                # Ensure type really matches (prefer pure song or pure call)
                inferred = classify_type(rec.get("type") or "") or vt
                if inferred != vt:
                    continue
                sp_id, code, common, fam_sci = sp_info
                cands[(sp_id, vt)].append(
                    {
                        "xc_id": rid,
                        "species_id": sp_id,
                        "ebird_species_code": code,
                        "scientific_name": sci,
                        "common_name": common,
                        "family": fam_sci,
                        "vocal_type": vt,
                        "quality": rec.get("q") or "",
                        "quality_score": q_score,
                        "url": f"https://xeno-canto.org/{rid}/download",
                        "attribution": f"Recording by {rec.get('rec') or 'Xeno-Canto contributor'} via xeno-canto",
                        "license": (rec.get("lic") or "").split("/")[-2] if "/" in (rec.get("lic") or "") else "cc",
                        "already_embedded": rid in existing_xc_ids,
                    }
                )
            if done % 60 == 0 or done == len(jobs):
                n_song_sp = len({k[0] for k in cands if k[1] == "song"})
                n_call_sp = len({k[0] for k in cands if k[1] == "call"})
                print(
                    f"[sc] Progress: {done}/{len(jobs)} queries | {total_recs:,} recs | "
                    f"songs: {n_song_sp:,} species | calls: {n_call_sp:,} species",
                    flush=True,
                )

    # Pick top 1-2 highest-quality clips per (species_id, vocal_type), strongly preferring q:A/B and already_embedded
    selected_rows: list[dict] = []
    for (sp_id, vt), rows in cands.items():
        # Deduplicate by xc_id
        dedup = {r["xc_id"]: r for r in rows}
        ranked = sorted(
            dedup.values(),
            key=lambda r: (r["quality_score"], 1 if r["already_embedded"] else 0),
            reverse=True,
        )
        # Keep top 1 (or 2 if already embedded) to stay super fast on Colab!
        top1 = ranked[0]
        selected_rows.append(top1)
        if len(ranked) > 1 and ranked[1]["already_embedded"]:
            selected_rows.append(ranked[1])

    out_df = pd.DataFrame(selected_rows)
    out_path = DATA_DIR / "manifest_songs_calls.parquet"
    out_df.to_parquet(out_path, index=False)

    reused = int(out_df["already_embedded"].sum())
    to_embed = int((~out_df["already_embedded"]).sum())
    n_songs = out_df[out_df["vocal_type"] == "song"]["species_id"].nunique()
    n_calls = out_df[out_df["vocal_type"] == "call"]["species_id"].nunique()
    print(
        f"\n[sc] Saved {out_path.name} ({len(out_df):,} total clips):\n"
        f"  Species with clean Song (q:A-C): {n_songs:,}\n"
        f"  Species with clean Call (q:A-C): {n_calls:,}\n"
        f"  Reused from v1 embeddings      : {reused:,}\n"
        f"  New clips to embed on Colab    : {to_embed:,}",
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main_async())
