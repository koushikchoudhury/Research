"""Shared loaders and helpers for the Streamlit views."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bangla_ott.config import ARTIFACT_DIR, SimConfig  # noqa: E402

import ui  # noqa: E402

DISCLAIMER = ("Unofficial portfolio project, hoichoi as the case study. Title names come from public listings; all viewers, "
              "plays and subscriptions are simulated, not hoichoi data. Posters are generated in code.")
DISCLAIMER_BN = ("অনানুষ্ঠানিক পোর্টফোলিও প্রজেক্ট, হইচই কেস স্টাডি। টাইটেলের নাম পাবলিক তালিকা থেকে; দর্শক, প্লে আর "
                 "সাবস্ক্রিপশন সবই সিমুলেটেড, হইচই-এর আসল ডেটা নয়। পোস্টারগুলো কোডে আঁকা।")


def init():
    """Called once by the router (Home.py) before any view runs."""
    # Streamlit Cloud secrets -> environment (LLM keys, provider)
    try:
        for k, v in st.secrets.items():
            if isinstance(v, str):
                os.environ.setdefault(k, v)
    except Exception:
        pass
    ui.setup_theme()
    ensure_artifacts()


@st.cache_resource(show_spinner=False)
def _build_artifacts() -> bool:
    """Runs once per server; visitors arriving meanwhile wait instead of starting a second build."""
    if not (ARTIFACT_DIR / "summary.json").exists():
        from bangla_ott.pipeline import run
        run(SimConfig.small(), out=ARTIFACT_DIR, use_bpr=False)
    return True


def ensure_artifacts():
    if (ARTIFACT_DIR / "summary.json").exists():
        return
    with st.spinner("First start: simulating viewers and training models (about 30 s)…"):
        _build_artifacts()


def page(title: str, subtitle: str = ""):
    ui.hero(title, subtitle)


def footer(bengali: bool = False):
    ui.footer(DISCLAIMER_BN if bengali else DISCLAIMER)


@st.cache_data
def table(name: str) -> pd.DataFrame:
    p = ARTIFACT_DIR / name
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return pd.read_parquet(p)


@st.cache_data
def data(name: str) -> pd.DataFrame:
    return pd.read_parquet(ARTIFACT_DIR / "data" / f"{name}.parquet")


@st.cache_data
def js(name: str) -> dict:
    return json.loads((ARTIFACT_DIR / name).read_text())


@st.cache_resource
def model(name: str):
    return joblib.load(ARTIFACT_DIR / name)


def with_meta(df: pd.DataFrame) -> pd.DataFrame:
    """Add the catalogue columns posters need (genre, release day) to any table with item_id."""
    cat = data("catalog")[["item_id", "primary_genre", "release_day", "title", "title_bn", "kind", "origin", "genres",
                           "description_bn"]]
    keep = [c for c in df.columns if c not in cat.columns or c == "item_id"]
    return df[keep].merge(cat, on="item_id", how="left")


def new_cutoff() -> int:
    """Titles released in the last 60 simulated days get a 'নতুন' (new) badge."""
    return int(data("events")["day"].max()) - 60


# ---------------------------------------------------------------- live data --
LIVE_TTL = 6 * 3600  # refresh public data at most every 6 hours


def _seed_real() -> pd.DataFrame:
    cat = data("catalog")
    return cat[~cat["is_synthetic"]][["item_id", "title", "title_bn", "kind", "origin", "genres",
                                       "primary_genre", "release_day", "description_bn"]]


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def live_tmdb() -> tuple[pd.DataFrame | None, str, str]:
    """(table or None, status, fetched-at). None when no key is set or the call failed."""
    import datetime as dt

    from bangla_ott.live.tmdb import fetch_tmdb
    if not os.getenv("TMDB_API_KEY"):
        return None, "no_key", ""
    try:
        df = fetch_tmdb(_seed_real()).merge(_seed_real(), on="title")
        return df, "ok", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception as exc:
        print(f"[live] TMDB failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return None, "error", ""


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def live_youtube() -> tuple[pd.DataFrame | None, str, str]:
    import datetime as dt

    from bangla_ott.live.youtube import fetch_youtube
    if not os.getenv("YOUTUBE_API_KEY"):
        return None, "no_key", ""
    try:
        df = fetch_youtube(_seed_real()).merge(_seed_real(), on="title")
        return df, "ok", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception as exc:
        print(f"[live] YouTube failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return None, "error", ""


def live_enabled() -> bool:
    """Live sections are shown only once at least one key is set; otherwise the app looks as before."""
    return bool(os.getenv("TMDB_API_KEY") or os.getenv("YOUTUBE_API_KEY"))


def live_note(source: str, status: str) -> str:
    return {"error": f"{source} data is not available right now."}.get(status, "")


def provider_index(providers: list[str]) -> int:
    """Pre-select LLM_PROVIDER from secrets/env when it is usable."""
    want = os.getenv("LLM_PROVIDER", "none").lower()
    return providers.index(want) if want in providers else 0
