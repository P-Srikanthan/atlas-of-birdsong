"""Fast Xeno-Canto API v3 metadata fetcher (by avian family, 500 recs/call).

Collects call types (`type`) and recordist remarks (`rmk`) across all 240 avian families
in our atlas in ~25-40 seconds, matching both exact recording IDs and scientific names.

Usage:
  uv run scripts/fetch_xc_metadata.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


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


async def fetch_family(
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
                    params={"query": f"fam:{family} q:A", "per_page": 500, "key": api_key},
                    timeout=25.0,
                )
                if r.status_code == 429:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return []
                data = r.json()
                return data.get("recordings") or []
            except Exception:
                if attempt == 2:
                    return []
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


async def main_async() -> None:
    api_key = resolve_xc_key()
    species_df = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    families = sorted(species_df["family"].dropna().unique().tolist())
    print(f"[xc] Fetching Xeno-Canto metadata for {len(families)} families (500 recs/call)...", flush=True)

    sem = asyncio.Semaphore(6)
    by_id: dict[str, dict[str, str]] = {}
    by_sci_types: dict[str, Counter] = defaultdict(Counter)
    by_sci_rmks: dict[str, list[str]] = defaultdict(list)

    headers = {"User-Agent": "AtlasOfBirdsong/1.0 (bioacoustics research)"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        tasks = [fetch_family(client, fam, api_key, sem) for fam in families]
        done = 0
        total_recs = 0
        for coro in asyncio.as_completed(tasks):
            recs = await coro
            done += 1
            total_recs += len(recs)
            for rec in recs:
                rid = str(rec.get("id") or "")
                typ = clean_text(rec.get("type") or "")
                rmk = clean_text(rec.get("rmk") or "")
                sci = f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
                if rid and (typ or rmk):
                    by_id[rid] = {"type": typ, "rmk": rmk[:240]}
                if sci:
                    if typ:
                        for part in typ.split(","):
                            p = part.strip().lower()
                            if p and len(p) <= 40:
                                by_sci_types[sci][p] += 1
                    if rmk and len(rmk) >= 18 and len(by_sci_rmks[sci]) < 3:
                        if rmk not in by_sci_rmks[sci]:
                            by_sci_rmks[sci].append(rmk[:200])
            if done % 30 == 0 or done == len(families):
                print(
                    f"[xc] Progress: {done}/{len(families)} families | "
                    f"{total_recs:,} recs | {len(by_sci_types):,} species with call types",
                    flush=True,
                )

    out_species: dict[str, dict[str, str]] = {}
    for sci in set(by_sci_types.keys()) | set(by_sci_rmks.keys()):
        top_types = [t for t, _ in by_sci_types[sci].most_common(5)]
        out_species[sci] = {
            "types": ", ".join(top_types),
            "remarks": " | ".join(by_sci_rmks[sci][:2]),
        }

    out_path = DATA_DIR / "xc_metadata.json"
    out_path.write_text(
        json.dumps({"by_id": by_id, "by_sci": out_species}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[xc] Saved {out_path} ({len(by_id):,} recordings, {len(out_species):,} species)", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
