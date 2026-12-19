"""Export species, media, regional checklists, and Wikipedia vocalization text from fledgling DB.

Usage:
    uv run --with psycopg[binary] --with python-dotenv --with pandas --with pyarrow --with httpx --with huggingface_hub scripts/export_manifest.py --stats-only
    uv run --with psycopg[binary] --with python-dotenv --with pandas --with pyarrow --with httpx --with huggingface_hub scripts/export_manifest.py --fetch-wiki
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import psycopg
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

FLEDGLING_ENV_CANDIDATES = [
    ROOT / ".env",
    ROOT / ".env.local",
    ROOT.parent / "Vibe_Coding" / "Bird_watching_app" / ".env.local",
    ROOT.parent / "fledgling" / ".env.local",
]


def resolve_database_url() -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    for p in FLEDGLING_ENV_CANDIDATES:
        if p.exists():
            vals = dotenv_values(p)
            url = vals.get("DATABASE_URL") or vals.get("DIRECT_URL")
            if url:
                print(f"[db] Loaded database connection from {p.name} ({p.parent.name})")
                return url
    raise RuntimeError(
        "DATABASE_URL not found in environment or local .env/.env.local files."
    )


def resolve_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_path = ROOT / ".env"
    if env_path.exists():
        return dotenv_values(env_path).get("HF_TOKEN")
    return None


def print_stats(db_url: str) -> None:
    hf_token = resolve_hf_token()
    if hf_token:
        try:
            from huggingface_hub import HfApi

            who = HfApi(token=hf_token).whoami()
            print(f"[hf] Authenticated as: {who.get('name')}")
        except Exception as e:
            print(f"[hf] Token check failed: {e}")

    with psycopg.connect(db_url) as conn:
        with conn.cursor() as cur:
            queries = [
                ("species", "SELECT count(*) FROM species"),
                ("inat_ids", "SELECT count(*) FROM species WHERE inat_taxon_id IS NOT NULL"),
                ("photos", "SELECT count(*) FROM species_media WHERE type = 'photo'"),
                ("photo_species", "SELECT count(DISTINCT species_id) FROM species_media WHERE type = 'photo'"),
                ("audio", "SELECT count(*) FROM species_media WHERE type = 'audio'"),
                ("audio_species", "SELECT count(DISTINCT species_id) FROM species_media WHERE type = 'audio'"),
                ("regions", "SELECT count(DISTINCT region_key) FROM region_species"),
                ("region_rows", "SELECT count(*) FROM region_species"),
            ]
            for label, q in queries:
                cur.execute(q)
                print(f"[db] {label:15s}: {cur.fetchone()[0]:,}")

            cur.execute(
                "SELECT source, url, quality_score, duration_ms, license, attribution "
                "FROM species_media WHERE type = 'audio' LIMIT 3"
            )
            print("\n[db] Sample audio rows:")
            for r in cur.fetchall():
                print(" ", r)

            cur.execute(
                "SELECT source, url, quality_score, license, attribution "
                "FROM species_media WHERE type = 'photo' LIMIT 2"
            )
            print("\n[db] Sample photo rows:")
            for r in cur.fetchall():
                print(" ", r)

            cur.execute(
                "SELECT region_key, count(*) FROM region_species "
                "GROUP BY region_key ORDER BY count(*) DESC LIMIT 12"
            )
            print("\n[db] Top regions:")
            for r in cur.fetchall():
                print(" ", r)


VOICE_HEADING_RE = re.compile(
    r"==+\s*(?:Voice|Vocalizations?|Vocalisation|Song|Songs?|Calls?|Songs?\s+and\s+calls?|Sound|Acoustics?)\s*==+",
    re.IGNORECASE,
)
ANY_HEADING_RE = re.compile(r"\n==+[^=\n]+==+\n")


WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
WIKI_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", re.DOTALL | re.IGNORECASE)
WIKI_TMPL_RE = re.compile(r"\{\{[^{}]*\}\}")
WIKI_TAG_RE = re.compile(r"<[^>]+>")


def strip_wikitext(raw: str) -> str:
    s = WIKI_REF_RE.sub(" ", raw)
    # Strip nested templates iteratively (up to 3 levels)
    for _ in range(3):
        s2 = WIKI_TMPL_RE.sub(" ", s)
        if s2 == s:
            break
        s = s2
    s = WIKI_LINK_RE.sub(r"\1", s)
    s = WIKI_TAG_RE.sub(" ", s)
    s = s.replace("'''", "").replace("''", "")
    s = re.sub(r"\[\s*https?://[^\]]+\]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_vocalization_snippet(wikitext: str) -> str:
    """Extract the vocalization/voice section from a Wikipedia article's wikitext."""
    if not wikitext:
        return ""
    m = VOICE_HEADING_RE.search(wikitext)
    if m:
        rest = wikitext[m.end() :]
        next_h = ANY_HEADING_RE.search(rest)
        section = rest[: next_h.start()] if next_h else rest
        clean = strip_wikitext(section)
        if len(clean) >= 25:
            return clean[:1200]
    # Fallback: search for sentences mentioning song/call/voice/vocal/whistle/trill/chirp
    plain = strip_wikitext(wikitext[:12000])
    sentences = re.split(r"(?<=[.!?])\s+", plain)
    vocal_kw = re.compile(
        r"\b(song|sing|sings|call|calls|voice|vocal|whistle|trill|chirp|warble|chatter|shriek|hoot|coo|drum|croak|buzz|rattle|piping|melodious|harsh|nasal|liquid|flute)\b",
        re.IGNORECASE,
    )
    matched = [s.strip() for s in sentences if len(s) > 20 and vocal_kw.search(s)]
    if matched:
        return " ".join(matched[:4])[:1000]
    return ""


async def fetch_wiki_batch(
    client: httpx.AsyncClient,
    titles: list[str],
    sem: asyncio.Semaphore,
) -> dict[str, str]:
    """Fetch full wikitext revisions for up to 50 Wikipedia titles in one request."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "titles": "|".join(titles),
    }
    async with sem:
        for attempt in range(3):
            try:
                r = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params=params,
                    timeout=25.0,
                )
                if r.status_code == 429:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                query = data.get("query", {})
                norm_map = {n["from"]: n["to"] for n in query.get("normalized", [])}
                redir_map = {rd["from"]: rd["to"] for rd in query.get("redirects", [])}
                pages_by_title: dict[str, str] = {}
                for page in query.get("pages", []):
                    if page.get("missing"):
                        continue
                    revs = page.get("revisions") or []
                    if revs:
                        content = revs[0].get("slots", {}).get("main", {}).get("content", "")
                        if content:
                            pages_by_title[page["title"]] = content

                results: dict[str, str] = {}
                for orig in titles:
                    t = norm_map.get(orig, orig)
                    t = redir_map.get(t, t)
                    if t in pages_by_title:
                        snippet = extract_vocalization_snippet(pages_by_title[t])
                        if snippet:
                            results[orig] = snippet
                return results
            except Exception:
                if attempt == 2:
                    return {}
                await asyncio.sleep(1.5 * (attempt + 1))
    return {}


async def fetch_all_wikipedia_vocalizations(
    species_df: pd.DataFrame,
    concurrency: int = 6,
) -> dict[str, str]:
    """Fetch Wikipedia vocalization snippets for species using common_name then scientific_name."""
    headers = {
        "User-Agent": "AtlasOfBirdsong/1.0 (https://github.com/P-Srikanthan/atlas-of-birdsong; bioacoustics research)"
    }
    sem = asyncio.Semaphore(concurrency)
    found: dict[str, str] = {}

    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        # Pass 1: common_name (50 titles per API call -> ~224 calls)
        common_names = species_df["common_name"].dropna().unique().tolist()
        batches = [common_names[i : i + 50] for i in range(0, len(common_names), 50)]
        print(
            f"[wiki] Fetching vocalizations for {len(common_names):,} common names ({len(batches)} batches)...",
            flush=True,
        )
        tasks = [fetch_wiki_batch(client, b, sem) for b in batches]
        done = 0
        for coro in asyncio.as_completed(tasks):
            res = await coro
            found.update(res)
            done += 1
            if done % 25 == 0 or done == len(batches):
                print(
                    f"[wiki] Pass 1 progress: {done}/{len(batches)} batches ({len(found):,} snippets)",
                    flush=True,
                )

        # Pass 2: scientific_name for species still missing
        missing_sci = (
            species_df.loc[~species_df["common_name"].isin(found), "scientific_name"]
            .dropna()
            .unique()
            .tolist()
        )
        if missing_sci:
            batches2 = [missing_sci[i : i + 50] for i in range(0, len(missing_sci), 50)]
            print(
                f"[wiki] Pass 2: fetching {len(missing_sci):,} scientific names ({len(batches2)} batches)...",
                flush=True,
            )
            tasks2 = [fetch_wiki_batch(client, b, sem) for b in batches2]
            done2 = 0
            for coro in asyncio.as_completed(tasks2):
                res = await coro
                found.update(res)
                done2 += 1
                if done2 % 25 == 0 or done2 == len(batches2):
                    print(
                        f"[wiki] Pass 2 progress: {done2}/{len(batches2)} batches ({len(found):,} total snippets)",
                        flush=True,
                    )

    return found


def export_manifest(db_url: str, fetch_wiki: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[export] Connecting to fledgling Postgres...")
    with psycopg.connect(db_url) as conn:
        species_df = pd.read_sql_query(
            """
            SELECT
                id::text AS species_id,
                ebird_species_code,
                scientific_name,
                common_name,
                family,
                family_common,
                order_name,
                inat_taxon_id
            FROM species
            ORDER BY ebird_species_code
            """,
            conn,
        )
        media_df = pd.read_sql_query(
            """
            SELECT
                id::text AS media_id,
                species_id::text AS species_id,
                type::text AS type,
                url,
                source::text AS source,
                license,
                attribution,
                quality_score,
                duration_ms
            FROM species_media
            ORDER BY species_id, type, quality_score DESC, duration_ms DESC NULLS LAST
            """,
            conn,
        )
        region_df = pd.read_sql_query(
            """
            SELECT
                species_id::text AS species_id,
                region_key
            FROM region_species
            """,
            conn,
        )

    print(
        f"[export] Loaded {len(species_df):,} species, {len(media_df):,} media rows, "
        f"{len(region_df):,} region-species rows."
    )

    # Top photo per species
    photos = (
        media_df[media_df["type"] == "photo"]
        .drop_duplicates(subset=["species_id"], keep="first")
        .rename(
            columns={
                "url": "photo_url",
                "license": "photo_license",
                "attribution": "photo_attribution",
                "quality_score": "photo_quality",
            }
        )[["species_id", "photo_url", "photo_license", "photo_attribution", "photo_quality"]]
    )

    # Audio list per species (up to 5 highest quality)
    audio_df = media_df[media_df["type"] == "audio"].copy()
    audio_counts = audio_df.groupby("species_id").size().rename("audio_count")

    # Attach species metadata to audio table
    audio_manifest = audio_df.merge(
        species_df[["species_id", "ebird_species_code", "scientific_name", "common_name", "family", "order_name"]],
        on="species_id",
        how="inner",
    )

    # Regions per species
    regions_grouped = (
        region_df.groupby("species_id")["region_key"]
        .apply(lambda s: sorted(set(s.tolist())))
        .rename("regions")
    )

    # Assemble species manifest
    out = species_df.merge(photos, on="species_id", how="left")
    out = out.merge(audio_counts, on="species_id", how="left")
    out["audio_count"] = out["audio_count"].fillna(0).astype(int)
    out = out.merge(regions_grouped, on="species_id", how="left")
    out["regions"] = out["regions"].apply(lambda x: x if isinstance(x, list) else [])

    # Also embed top audio URL directly on species row for convenience
    top_audio = (
        audio_df.drop_duplicates(subset=["species_id"], keep="first")
        .rename(
            columns={
                "url": "primary_audio_url",
                "license": "primary_audio_license",
                "attribution": "primary_audio_attribution",
                "duration_ms": "primary_audio_duration_ms",
            }
        )[
            [
                "species_id",
                "primary_audio_url",
                "primary_audio_license",
                "primary_audio_attribution",
                "primary_audio_duration_ms",
            ]
        ]
    )
    out = out.merge(top_audio, on="species_id", how="left")

    # Optional Wikipedia vocalization text enrichment
    wiki_cache = DATA_DIR / "wiki_vocalizations.json"
    wiki_map: dict[str, str] = {}
    if wiki_cache.exists():
        wiki_map = json.loads(wiki_cache.read_text(encoding="utf-8"))
        print(f"[wiki] Loaded {len(wiki_map):,} cached Wikipedia vocalization snippets.")
    if fetch_wiki:
        wiki_map = asyncio.run(fetch_all_wikipedia_vocalizations(out))
        wiki_cache.write_text(json.dumps(wiki_map, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[wiki] Saved {len(wiki_map):,} snippets to {wiki_cache}")

    def build_vocalization_text(row: Any) -> str:
        snippet = wiki_map.get(row["common_name"]) or wiki_map.get(row["scientific_name"]) or ""
        fam = row["family_common"] or row["family"] or ""
        order = row["order_name"] or ""
        header = f"{row['common_name']} ({row['scientific_name']}), {fam} ({order})."
        if snippet:
            return f"{header} Vocalization: {snippet}"
        return f"{header} Bird song and call."

    out["vocalization_snippet"] = out.apply(
        lambda r: wiki_map.get(r["common_name"]) or wiki_map.get(r["scientific_name"]) or "",
        axis=1,
    )
    out["vocalization_text"] = out.apply(build_vocalization_text, axis=1)

    species_path = DATA_DIR / "manifest_species.parquet"
    audio_path = DATA_DIR / "manifest_audio.parquet"
    out.to_parquet(species_path, index=False)
    audio_manifest.to_parquet(audio_path, index=False)

    has_wiki = (out["vocalization_snippet"].str.len() > 0).sum()
    print(f"[export] Wrote {species_path} ({len(out):,} species, {has_wiki:,} with Wikipedia vocalization text)")
    print(f"[export] Wrote {audio_path} ({len(audio_manifest):,} audio clips across {audio_manifest['species_id'].nunique():,} species)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export bird species & media manifest from fledgling DB")
    parser.add_argument("--stats-only", action="store_true", help="Print DB stats and exit")
    parser.add_argument("--fetch-wiki", action="store_true", help="Fetch Wikipedia vocalization text")
    args = parser.parse_args()

    db_url = resolve_database_url()
    if args.stats_only:
        print_stats(db_url)
    else:
        export_manifest(db_url, fetch_wiki=args.fetch_wiki)


if __name__ == "__main__":
    main()
