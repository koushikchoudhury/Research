"""Shared loaders for the Streamlit pages."""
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

DISCLAIMER = ("Unofficial portfolio project modelled on a Bengali OTT platform (hoichoi used as the case study). "
              "Title names come from public listings; **all viewers, plays and subscriptions are simulated** "
              "and no figure is real hoichoi data.")


def setup(title: str, icon: str = "📺"):
    st.set_page_config(page_title=f"{title} · Bangla OTT DS", page_icon=icon, layout="wide")
    # Streamlit Cloud secrets -> environment (LLM keys, provider)
    try:
        for k, v in st.secrets.items():
            if isinstance(v, str):
                os.environ.setdefault(k, v)
    except Exception:
        pass
    ensure_artifacts()


def ensure_artifacts():
    if (ARTIFACT_DIR / "summary.json").exists():
        return
    from bangla_ott.pipeline import run
    with st.spinner("First run: simulating viewers and training models (about a minute)…"):
        run(SimConfig.small(), out=ARTIFACT_DIR, use_bpr=False)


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


def provider_index(providers: list[str]) -> int:
    """Pre-select LLM_PROVIDER from secrets/env when it is usable."""
    want = os.getenv("LLM_PROVIDER", "none").lower()
    return providers.index(want) if want in providers else 0


def title_label(cat: pd.DataFrame) -> dict[int, str]:
    return {r.item_id: f"{r.title} · {r.title_bn}" for r in cat.itertuples()}
