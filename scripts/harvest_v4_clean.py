"""Harvest v4 clean top-3 Songs and top-3 Calls per species from Xeno-Canto API v3
with solo-recording preference (also == []) and full provenance logging.

Tiered fallback hierarchy (maximizes solo q:A/B while preserving ~8,812 species coverage):
  Tier 1: solo (also == []) AND quality A/B  (A > B, tiebreak: was_in_v3)
  Tier 2: non-solo          AND quality A/B  (A > B, fewer background species, tiebreak: was_in_v3)
  Tier 3: solo (also == []) AND quality C    (tiebreak: was_in_v3)
  Tier 4: non-solo          AND quality C    (fewer background species, tiebreak: was_in_v3)

Outputs:
  - data/xc_v4_clean_cache.json          (checkpointed every 500 species; includes also, type_raw, length, rmk)
  - data/manifest_v4_clean.parquet       (or data/manifest_v4_smoke50.parquet with --smoke-50)
  - data/v4_harvest_stats.json           (structured provenance audit for analysis & blog post)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_PATH = DATA_DIR / "xc_v4_clean_cache.json"
XC_ID_RE = re.compile(r"xeno-canto\.org/(\d+)/")

# Curated anchor species for the 50-species smoke test (bad/low-freq + good/solo passerines)
SMOKE_ANCHOR_SCI = [
    # Core v4 diagnostic targets
    "Bonasa umbellus",            # Ruffed Grouse (<1 kHz drumming; matched Ovenbird in v3!)
    "Seiurus aurocapilla",        # Ovenbird (background contaminant in Ruffed Grouse clips)
    "Phylloscopus nitidus",       # Green Warbler (should match P. trochiloides / P. plumbeitarsus)
    "Phylloscopus trochiloides",  # Greenish Warbler
    "Phylloscopus plumbeitarsus", # Two-barred Warbler
    # Low-frequency owls, bitterns, grouse, pigeons
    "Botaurus lentiginosus",      # American Bittern
    "Botaurus stellaris",         # Eurasian Bittern
    "Bubo virginianus",           # Great Horned Owl
    "Bubo bubo",                  # Eurasian Eagle-Owl
    "Dendragapus obscurus",       # Dusky Grouse
    "Centrocercus urophasianus",  # Greater Sage-Grouse
    "Columba palumbus",           # Common Wood-Pigeon
    "Zenaida macroura",           # Mourning Dove
    "Patagioenas fasciata",       # Band-tailed Pigeon
]

LOW_FREQ_FAMILIES = {
    "Strigidae", "Tytonidae", "Columbidae", "Phasianidae",
    "Ardeidae", "Caprimulgidae", "Cuculidae", "Tinamidae",
}
CLEAN_PASSERINE_FAMILIES = {
    "Phylloscopidae", "Parulidae", "Turdidae", "Troglodytidae",
    "Passerellidae", "Fringillidae", "Sylviidae", "Muscicapidae",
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


def quality_rank(q: str) -> int:
    return {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1}.get((q or "").upper(), 0)


def parse_also(raw_also: Any) -> list[str]:
    if not raw_also:
        return []
    if isinstance(raw_also, list):
        return [str(x).strip() for x in raw_also if str(x).strip()]
    s = str(raw_also).strip()
    return [s] if s else []


def classify_type(t: str) -> str | None:
    tl = (t or "").lower()
    has_song = any(w in tl for w in ("song", "duet", "subsong", "dawn"))
    has_call = any(w in tl for w in ("call", "alarm", "flight", "begging", "rattle", "drum", "chatter", "boom"))
    if has_song and not has_call:
        return "song"
    if has_call and not has_song:
        return "call"
    if has_song:
        return "song"
    if has_call:
        return "call"
    return None


def compute_tier(is_solo: bool, q_score: int) -> int:
    # 1 = solo A/B, 2 = non-solo A/B, 3 = solo C, 4 = non-solo C
    if q_score >= 4:
        return 1 if is_solo else 2
    return 3 if is_solo else 4


def tier_label(tier: int) -> str:
    return {
        1: "tier1_solo_AB",
        2: "tier2_nonsolo_AB",
        3: "tier3_solo_C",
        4: "tier4_nonsolo_C",
    }.get(tier, "unknown")


def pick_top_k(
    recs: list[dict[str, Any]],
    target_type: str,
    v3_ids: set[str],
    k: int = 3,
) -> list[dict[str, Any]]:
    cands: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in recs:
        rid = str(rec.get("id") or "")
        if not rid or rid in seen:
            continue
        q_str = (rec.get("q") or "").upper()
        q_score = quality_rank(q_str)
        if q_score < 3:  # drop D, E, no score
            continue
        type_raw = (rec.get("type") or "").strip()
        if classify_type(type_raw) != target_type:
            continue
        seen.add(rid)

        also_list = parse_also(rec.get("also"))
        is_solo = len(also_list) == 0
        tier = compute_tier(is_solo, q_score)
        lic_raw = rec.get("lic") or ""
        lic = lic_raw.split("/")[-2] if "/" in lic_raw else "cc"
        cands.append({
            "xc_id": rid,
            "quality": q_str,
            "quality_score": q_score,
            "also": also_list,
            "also_count": len(also_list),
            "is_solo": is_solo,
            "tier": tier,
            "tier_label": tier_label(tier),
            "type_raw": type_raw[:200],
            "length": str(rec.get("length") or ""),
            "rmk": str(rec.get("rmk") or "")[:300],
            "url": f"https://xeno-canto.org/{rid}/download",
            "attribution": f"Recording by {rec.get('rec') or 'Xeno-Canto contributor'} via xeno-canto",
            "license": lic,
            "was_in_v3": rid in v3_ids,
        })

    # Sort: lowest tier first (1 < 2 < 3 < 4), highest quality_score (A > B),
    # fewest background species, then prefer already-in-v3 on ties.
    cands.sort(
        key=lambda r: (
            -r["tier"],
            r["quality_score"],
            -r["also_count"],
            1 if r["was_in_v3"] else 0,
        ),
        reverse=True,
    )
    return cands[:k]


async def fetch_species_top3(
    client: httpx.AsyncClient,
    sci: str,
    api_key: str,
    v3_ids: set[str],
    sem: asyncio.Semaphore,
) -> tuple[str, dict[str, Any]]:
    parts = sci.split()
    if len(parts) < 2:
        return sci, {"songs": [], "calls": [], "pool_size": 0}
    q = f"gen:{parts[0]} sp:{parts[1]}"
    async with sem:
        for attempt in range(4):
            try:
                r = await client.get(
                    "https://xeno-canto.org/api/3/recordings",
                    params={"query": q, "per_page": 100, "key": api_key},
                    timeout=25.0,
                )
                if r.status_code in (429, 502, 503, 504):
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    return sci, {"songs": [], "calls": [], "pool_size": 0}
                recs = r.json().get("recordings") or []
                return sci, {
                    "songs": pick_top_k(recs, "song", v3_ids, k=3),
                    "calls": pick_top_k(recs, "call", v3_ids, k=3),
                    "pool_size": len(recs),
                }
            except Exception:
                if attempt == 3:
                    return sci, {"songs": [], "calls": [], "pool_size": 0}
                await asyncio.sleep(1.5 * (attempt + 1))
    return sci, {"songs": [], "calls": [], "pool_size": 0}


def select_smoke_50_species(species_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sci = {sp["sci"]: sp for sp in species_list}
    selected: list[dict[str, Any]] = []
    seen_sci: set[str] = set()

    for sci in SMOKE_ANCHOR_SCI:
        if sci in by_sci and sci not in seen_sci:
            selected.append(by_sci[sci])
            seen_sci.add(sci)

    # Add 18 more low-frequency / tricky species (deterministic spread)
    low_cands = [
        sp for sp in species_list
        if sp["sci"] not in seen_sci and sp.get("famSci") in LOW_FREQ_FAMILIES and sp.get("hasPhoto")
    ]
    step_lo = max(1, len(low_cands) // 18)
    for sp in low_cands[::step_lo][:18]:
        selected.append(sp)
        seen_sci.add(sp["sci"])

    # Fill remaining up to 50 with clean passerines (warblers, thrushes, wrens, finches)
    need = 50 - len(selected)
    pass_cands = [
        sp for sp in species_list
        if sp["sci"] not in seen_sci and sp.get("famSci") in CLEAN_PASSERINE_FAMILIES and sp.get("hasPhoto")
    ]
    step_hi = max(1, len(pass_cands) // max(need, 1))
    for sp in pass_cands[::step_hi][:need]:
        selected.append(sp)
        seen_sci.add(sp["sci"])

    return selected[:50]


async def main_async(args: argparse.Namespace) -> None:
    api_key = resolve_xc_key()
    atlas = json.loads((ROOT / "web" / "public" / "data" / "atlas_points.json").read_text(encoding="utf-8"))
    all_species = atlas["species"]
    manifest_sp = pd.read_parquet(DATA_DIR / "manifest_species.parquet")
    code_to_sp_id = dict(zip(manifest_sp["ebird_species_code"], manifest_sp["species_id"]))

    # Index v3 clip IDs so we can track reuse vs. swaps
    v3_ids: set[str] = set()
    v3_manifest_path = DATA_DIR / "manifest_v3_medoids.parquet"
    if v3_manifest_path.exists():
        v3_ids = set(pd.read_parquet(v3_manifest_path, columns=["xc_id"])["xc_id"].astype(str).tolist())
    print(f"[v4-harv] Indexed {len(v3_ids):,} existing v3 xc_ids for reuse/audit tracking.", flush=True)

    target_species = select_smoke_50_species(all_species) if args.smoke_50 else all_species
    mode_tag = "smoke50" if args.smoke_50 else "full"
    print(f"[v4-harv] Mode={mode_tag} | Target species={len(target_species):,}", flush=True)

    cache: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    todo_sci = [sp["sci"] for sp in target_species if sp["sci"] not in cache]
    print(f"[v4-harv] Cached={len(cache):,} | Remaining to query={len(todo_sci):,}", flush=True)

    if todo_sci:
        sem = asyncio.Semaphore(args.concurrency)
        limits = httpx.Limits(max_connections=args.concurrency + 8, max_keepalive_connections=args.concurrency)
        headers = {"User-Agent": "AtlasOfBirdsong/4.0 (bioacoustics research)"}

        async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
            tasks = [fetch_species_top3(client, sci, api_key, v3_ids, sem) for sci in todo_sci]
            done = 0
            for fut in asyncio.as_completed(tasks):
                sci, res = await fut
                done += 1
                cache[sci] = res
                if done % 500 == 0 or done == len(todo_sci):
                    total_s = sum(len(cache[s["sci"]].get("songs", [])) for s in target_species if s["sci"] in cache)
                    total_c = sum(len(cache[s["sci"]].get("calls", [])) for s in target_species if s["sci"] in cache)
                    print(
                        f"[v4-harv] Progress: {done:,}/{len(todo_sci):,} | songs={total_s:,} | calls={total_c:,}",
                        flush=True,
                    )
                    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    # Build manifest DataFrame
    rows: list[dict[str, Any]] = []
    seen_pair: set[tuple[str, str]] = set()
    for sp in target_species:
        entry = cache.get(sp["sci"], {})
        sp_id = code_to_sp_id.get(sp["code"], sp["code"])
        for vt, key in [("song", "songs"), ("call", "calls")]:
            for rank_idx, rec in enumerate(entry.get(key, []), start=1):
                pair = (vt, str(rec["xc_id"]))
                if pair in seen_pair:
                    continue
                seen_pair.add(pair)
                rows.append({
                    "xc_id": str(rec["xc_id"]),
                    "species_id": sp_id,
                    "ebird_species_code": sp["code"],
                    "scientific_name": sp["sci"],
                    "common_name": sp["name"],
                    "family": sp.get("fam", ""),
                    "family_sci": sp.get("famSci", ""),
                    "vocal_type": vt,
                    "clip_rank": rank_idx,
                    "quality": rec["quality"],
                    "quality_score": int(rec["quality_score"]),
                    "is_solo": bool(rec["is_solo"]),
                    "also_count": int(rec["also_count"]),
                    "also_species": "; ".join(rec.get("also", [])),
                    "tier": int(rec["tier"]),
                    "tier_label": rec["tier_label"],
                    "type_raw": rec.get("type_raw", ""),
                    "length": rec.get("length", ""),
                    "rmk": rec.get("rmk", ""),
                    "url": rec["url"],
                    "attribution": rec["attribution"],
                    "license": rec["license"],
                    "was_in_v3": bool(rec["was_in_v3"]),
                })

    df = pd.DataFrame(rows)
    out_manifest = DATA_DIR / ("manifest_v4_smoke50.parquet" if args.smoke_50 else "manifest_v4_clean.parquet")
    df.to_parquet(out_manifest, index=False)

    # Build structured provenance audit stats
    tier_counts = Counter(df["tier_label"].tolist())
    qual_counts = Counter(df["quality"].tolist())
    vt_counts = Counter(df["vocal_type"].tolist())
    stats = {
        "mode": mode_tag,
        "target_species": len(target_species),
        "species_with_any_clip": int(df["ebird_species_code"].nunique()),
        "species_with_song": int(df[df["vocal_type"] == "song"]["ebird_species_code"].nunique()),
        "species_with_call": int(df[df["vocal_type"] == "call"]["ebird_species_code"].nunique()),
        "total_clips": int(len(df)),
        "vocal_type_counts": dict(vt_counts),
        "tier_counts": dict(tier_counts),
        "quality_counts": dict(qual_counts),
        "solo_clips": int(df["is_solo"].sum()),
        "solo_pct": round(100.0 * float(df["is_solo"].mean()), 2) if len(df) else 0.0,
        "reused_from_v3_clips": int(df["was_in_v3"].sum()),
        "swapped_new_clips": int((~df["was_in_v3"]).sum()),
        "swapped_pct": round(100.0 * float((~df["was_in_v3"]).mean()), 2) if len(df) else 0.0,
    }
    stats_path = DATA_DIR / (f"v4_harvest_stats_{mode_tag}.json" if args.smoke_50 else "v4_harvest_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\n[v4-harv] Saved {out_manifest.name}: {len(df):,} clips across {stats['species_with_any_clip']:,} species")
    print(f"[v4-harv] Solo (also==[]): {stats['solo_clips']:,} ({stats['solo_pct']}%) | Swapped vs v3: {stats['swapped_new_clips']:,} ({stats['swapped_pct']}%)")
    print(f"[v4-harv] Tiers: {stats['tier_counts']}")
    print(f"[v4-harv] Saved provenance log -> {stats_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-50", action="store_true", help="Harvest only the 50-species smoke test set.")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent XC API v3 requests.")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
