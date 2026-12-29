"""Bengali festival calendar used by the simulator and the content analytics.

Dates are approximate (lunar festivals move every year) and are only meant to
create realistic seasonality in synthetic data.
"""
from __future__ import annotations

import pandas as pd

# name, start, end, regions affected, viewing multiplier, signup multiplier
FESTIVALS: list[dict] = [
    {"name": "Durga Puja", "start": "2025-09-27", "end": "2025-10-02",
     "regions": ["kolkata", "rest_of_wb", "rest_of_india", "diaspora"],
     # people are out pandal-hopping: fewer streams on the days themselves ...
     "view_mult": 0.8,
     # ... but the pre-Puja release slate drives signups
     "signup_mult": 2.2},
    {"name": "Pre-Puja releases", "start": "2025-09-15", "end": "2025-09-26",
     "regions": ["kolkata", "rest_of_wb", "rest_of_india", "diaspora", "bangladesh"],
     "view_mult": 1.25, "signup_mult": 1.8},
    {"name": "Kali Puja / Diwali", "start": "2025-10-20", "end": "2025-10-21",
     "regions": ["kolkata", "rest_of_wb", "rest_of_india"], "view_mult": 0.9, "signup_mult": 1.2},
    {"name": "Winter holidays", "start": "2025-12-24", "end": "2026-01-01",
     "regions": ["kolkata", "rest_of_wb", "rest_of_india", "diaspora", "bangladesh"],
     "view_mult": 1.3, "signup_mult": 1.4},
    {"name": "Eid al-Fitr", "start": "2026-03-19", "end": "2026-03-24",
     "regions": ["bangladesh", "diaspora"], "view_mult": 1.45, "signup_mult": 2.0},
    {"name": "Pohela Boishakh", "start": "2026-04-14", "end": "2026-04-14",
     "regions": ["kolkata", "rest_of_wb", "bangladesh", "diaspora"], "view_mult": 1.2, "signup_mult": 1.5},
    {"name": "Eid al-Adha", "start": "2026-05-26", "end": "2026-05-30",
     "regions": ["bangladesh", "diaspora"], "view_mult": 1.35, "signup_mult": 1.6},
]


def festival_frame() -> pd.DataFrame:
    df = pd.DataFrame(FESTIVALS)
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def multipliers(dates: pd.DatetimeIndex, regions: list[str], key: str) -> "pd.DataFrame":
    """Return a (date x region) frame of multipliers for `key` (view_mult / signup_mult)."""
    out = pd.DataFrame(1.0, index=dates, columns=regions)
    for f in festival_frame().itertuples():
        mask = (dates >= f.start) & (dates <= f.end)
        for r in f.regions:
            if r in out.columns:
                out.loc[mask, r] *= getattr(f, key)
    return out


def festival_of(date: pd.Timestamp) -> str | None:
    for f in festival_frame().itertuples():
        if f.start <= date <= f.end:
            return f.name
    return None
