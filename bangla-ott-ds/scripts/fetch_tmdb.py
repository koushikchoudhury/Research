"""Enrich the seed titles with public metadata from TMDB (year, overview, ids).

Needs a free TMDB API key (https://www.themoviedb.org/settings/api):

    set TMDB_API_KEY=...            (Windows)   /   export TMDB_API_KEY=...
    python scripts/fetch_tmdb.py

Writes data/seed/hoichoi_seed_titles_tmdb.csv next to the seed file. Review the
matches by hand: short titles such as "Hello" or "Paap" can match the wrong show.
The simulator keeps using the original seed file, so nothing breaks if a match
is wrong.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bangla_ott.config import SEED_CATALOG  # noqa: E402

API = "https://api.themoviedb.org/3"


def search(title: str, kind: str, key: str) -> dict | None:
    endpoint = "tv" if kind == "series" else "movie"
    r = requests.get(f"{API}/search/{endpoint}", params={"api_key": key, "query": title}, timeout=20)
    r.raise_for_status()
    hits = [h for h in r.json().get("results", []) if h.get("original_language") == "bn"]
    return hits[0] if hits else None


def main():
    key = os.getenv("TMDB_API_KEY")
    if not key:
        sys.exit("Set TMDB_API_KEY first (free at themoviedb.org).")
    seed = pd.read_csv(SEED_CATALOG)
    rows = []
    for r in seed.itertuples():
        h = search(r.title, r.kind, key)
        rows.append({
            "title": r.title, "tmdb_id": h and h["id"], "tmdb_name": h and (h.get("name") or h.get("title")),
            "year": h and (h.get("first_air_date") or h.get("release_date") or "")[:4],
            "tmdb_overview": h and h.get("overview"), "tmdb_popularity": h and h.get("popularity"),
        })
        print(f"{r.title:45s} -> {rows[-1]['tmdb_name']} ({rows[-1]['year']})")
        time.sleep(0.25)
    out = seed.merge(pd.DataFrame(rows), on="title", how="left")
    dest = SEED_CATALOG.with_name("hoichoi_seed_titles_tmdb.csv")
    out.to_csv(dest, index=False)
    print("written", dest)


if __name__ == "__main__":
    main()
