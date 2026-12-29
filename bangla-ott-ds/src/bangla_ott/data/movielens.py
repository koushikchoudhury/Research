"""Public proxy dataset: MovieLens (ml-latest-small) in this project's schema.

There is no public hoichoi viewing data, so the recommenders are also checked
on real human behaviour from MovieLens. Ratings become "plays" (minutes =
rating x 24) and MovieLens genres are mapped onto this project's genres, so
every model in ``recsys`` runs unchanged.

Download first:  python scripts/download_movielens.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, GENRES

ML_DIR = DATA_DIR / "movielens" / "ml-latest-small"
ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

GENRE_MAP = {
    "Mystery": "mystery", "Thriller": "thriller", "Crime": "crime", "Horror": "horror", "Comedy": "comedy",
    "Romance": "romance", "Drama": "drama", "Children": "kids", "Animation": "kids", "Adventure": "adventure",
    "Musical": "musical", "War": "historical", "Western": "historical", "Film-Noir": "detective",
    "Fantasy": "family", "Action": "thriller", "Sci-Fi": "adventure", "Documentary": "historical",
}


def load_movielens(path: Path = ML_DIR, min_ratings: int = 5) -> dict[str, pd.DataFrame]:
    if not (path / "ratings.csv").exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_movielens.py")
    r = pd.read_csv(path / "ratings.csv")
    m = pd.read_csv(path / "movies.csv")
    keep = r["movieId"].value_counts()
    r = r[r["movieId"].isin(keep[keep >= min_ratings].index)]
    m = m[m["movieId"].isin(r["movieId"].unique())].reset_index(drop=True)
    m["item_id"] = np.arange(len(m))
    uid = {u: i for i, u in enumerate(sorted(r["userId"].unique()))}

    genres = m["genres"].str.split("|").apply(
        lambda gs: "|".join(dict.fromkeys(GENRE_MAP[g] for g in gs if g in GENRE_MAP)) or "drama")
    cat = pd.DataFrame({
        "item_id": m["item_id"], "title": m["title"], "title_bn": m["title"], "kind": "film", "origin": "IN",
        "genres": genres, "description_bn": m["title"], "description_en": m["title"] + " " + genres.str.replace("|", " "),
        "is_synthetic": False, "quality_latent": 0.0, "n_episodes": 1, "episode_minutes": 120,
        "release_day": -1, "released_in_window": False,
    })
    for g in GENRES:
        cat[f"g_{g}"] = cat["genres"].str.split("|").apply(lambda gs, g=g: g in gs).astype(np.int8)
    cat["primary_genre"] = cat["genres"].str.split("|").str[0]

    item = dict(zip(m["movieId"], m["item_id"]))
    ts = pd.to_datetime(r["timestamp"], unit="s")
    ev = pd.DataFrame({
        "user_id": r["userId"].map(uid).to_numpy(), "item_id": r["movieId"].map(item).to_numpy(), "ts": ts,
        "day": (ts - ts.min()).dt.days.to_numpy(), "minutes": (r["rating"] * 24).to_numpy(),
        "completed": (r["rating"] >= 3.5).to_numpy(),
    })
    users = pd.DataFrame({"user_id": np.arange(len(uid)), "region": "movielens"})
    return {"catalog": cat, "events": ev, "users": users}
