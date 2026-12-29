"""Live TMDB data for the real hoichoi titles: rating, votes, popularity, year, overview.

Needs ``TMDB_API_KEY`` (free at themoviedb.org > Settings > API). Either the
v3 "API Key" or the v4 "API Read Access Token" works. Without a key nothing is
called and the app shows a "coming soon" line.

Attribution required by TMDB: "This product uses the TMDB API but is not
endorsed or certified by TMDB."
"""
from __future__ import annotations

import os

import pandas as pd
import requests

API = os.getenv("TMDB_API_BASE", "https://api.themoviedb.org/3")  # override only for tests
ATTRIBUTION = "This product uses the TMDB API but is not endorsed or certified by TMDB."


def _auth(key: str) -> tuple[dict, dict]:
    """v4 read tokens are JWTs (start with 'eyJ') and go in a header; v3 keys go in the query."""
    if key.startswith("eyJ"):
        return {"Authorization": f"Bearer {key}"}, {}
    return {}, {"api_key": key}


def _best(results: list[dict], kind: str) -> dict | None:
    """Prefer Bengali-language results made in India or Bangladesh."""
    def score(r):
        countries = set(r.get("origin_country") or [])
        return (r.get("original_language") == "bn", bool(countries & {"IN", "BD"}), r.get("vote_count", 0))
    bengali = [r for r in results if r.get("original_language") == "bn"]
    return max(bengali, key=score) if bengali else None


def fetch_tmdb(seed: pd.DataFrame, api_key: str | None = None, timeout: int = 15) -> pd.DataFrame:
    """One row per seed title found on TMDB. Titles with no Bengali match are left out."""
    key = api_key or os.getenv("TMDB_API_KEY")
    if not key:
        raise RuntimeError("TMDB_API_KEY not set")
    headers, base_params = _auth(key)
    rows = []
    with requests.Session() as s:
        for r in seed.itertuples():
            endpoint = "tv" if r.kind == "series" else "movie"
            resp = s.get(f"{API}/search/{endpoint}", headers=headers, timeout=timeout,
                         params={**base_params, "query": r.title, "include_adult": "false"})
            if resp.status_code == 401:
                raise RuntimeError("TMDB rejected the key (HTTP 401)")
            resp.raise_for_status()
            hit = _best(resp.json().get("results", []), r.kind)
            if not hit:
                continue
            date = hit.get("first_air_date") or hit.get("release_date") or ""
            rows.append({
                "title": r.title, "tmdb_id": hit["id"], "tmdb_name": hit.get("name") or hit.get("title"),
                "year": int(date[:4]) if date[:4].isdigit() else None,
                "rating": hit.get("vote_average"), "votes": hit.get("vote_count", 0),
                "popularity": hit.get("popularity"), "overview": hit.get("overview") or "",
                "tmdb_url": f"https://www.themoviedb.org/{endpoint}/{hit['id']}",
            })
    return pd.DataFrame(rows, columns=["title", "tmdb_id", "tmdb_name", "year", "rating", "votes",
                                       "popularity", "overview", "tmdb_url"])
