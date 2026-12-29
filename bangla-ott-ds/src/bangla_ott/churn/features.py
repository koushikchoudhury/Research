"""Churn feature engineering.

One row per billing period that reached its renewal date inside the window.
Features are computed at ``cutoff = renewal_day - lead_days`` (default 7 days
before renewal) so the retention team has a week to act. Only events strictly
before the cutoff are used: no leakage from the last week.

Label: ``churned = 1`` if the subscriber did not renew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["region", "plan", "channel", "device", "age_band"]
NUMERIC = [
    "tenure_days", "n_prior_periods", "is_winback", "price",
    "minutes_28d", "minutes_7d", "minutes_prev_28d", "trend_ratio", "active_days_28d",
    "plays_28d", "completion_rate_28d", "distinct_titles_28d", "genre_entropy_28d",
    "bd_content_share_28d", "new_release_share_28d", "autoplay_share_28d", "tv_share_28d",
    "days_since_last_watch", "series_in_progress", "finished_series_28d", "abandoned_titles_28d",
]


def _entropy(counts: pd.Series) -> float:
    p = counts.to_numpy(dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum()) if len(p) else 0.0


def build_snapshots(subs: pd.DataFrame, lead_days: int = 7, min_history: int = 35,
                    last_day: int | None = None) -> pd.DataFrame:
    s = subs[subs["status"].isin(["churned", "renewed"])].copy()
    s["cutoff_day"] = s["end_day"] - lead_days
    s = s[s["cutoff_day"] >= min_history]
    if last_day is not None:
        s = s[s["end_day"] <= last_day]
    # count all earlier periods of this user (including ones before min_history)
    earlier = subs.sort_values("start_day").groupby("user_id").cumcount()
    s["n_prior_periods"] = earlier.loc[s.index].to_numpy()
    s["churned"] = s["status"].eq("churned").astype(int)
    return s[["period_id", "user_id", "plan", "price", "is_winback", "start_day", "end_day",
              "cutoff_day", "n_prior_periods", "churned"]].reset_index(drop=True)


def build_features(snapshots: pd.DataFrame, events: pd.DataFrame, users: pd.DataFrame,
                   catalog: pd.DataFrame, start_date: pd.Timestamp | None = None) -> pd.DataFrame:
    cat = catalog.set_index("item_id")
    ev = events[["user_id", "item_id", "day", "minutes", "completed", "device", "source", "episode"]].copy()
    ev["origin_bd"] = (cat.loc[ev["item_id"], "origin"].to_numpy() == "BD")
    ev["is_new_release"] = (ev["day"] - cat.loc[ev["item_id"], "release_day"].to_numpy()).between(0, 30)
    ev["genre"] = cat.loc[ev["item_id"], "primary_genre"].to_numpy()
    ev["is_series"] = cat.loc[ev["item_id"], "kind"].to_numpy() == "series"
    ev["n_eps"] = cat.loc[ev["item_id"], "n_episodes"].to_numpy()

    snap = snapshots[["period_id", "user_id", "cutoff_day"]]
    m = ev.merge(snap, on="user_id")
    m = m[m["day"] < m["cutoff_day"]]
    m["age"] = m["cutoff_day"] - m["day"]
    w28 = m[m["age"] <= 28]
    w7 = w28[w28["age"] <= 7]
    prev = m[(m["age"] > 28) & (m["age"] <= 56)]

    g = w28.groupby("period_id")
    f = pd.DataFrame({
        "minutes_28d": g["minutes"].sum(),
        "active_days_28d": g["day"].nunique(),
        "plays_28d": g.size(),
        "completion_rate_28d": g["completed"].mean(),
        "distinct_titles_28d": g["item_id"].nunique(),
        "bd_content_share_28d": g["origin_bd"].mean(),
        "new_release_share_28d": g["is_new_release"].mean(),
        "autoplay_share_28d": g["source"].apply(lambda x: (x == "autoplay_next").mean()),
        "tv_share_28d": g["device"].apply(lambda x: (x == "smart_tv").mean()),
        "genre_entropy_28d": g["genre"].apply(lambda x: _entropy(x.value_counts())),
    })
    f["minutes_7d"] = w7.groupby("period_id")["minutes"].sum()
    f["minutes_prev_28d"] = prev.groupby("period_id")["minutes"].sum()

    # series state at cutoff: last series play per (period, item)
    ser = w28[w28["is_series"]]
    last = ser.sort_values("day").groupby(["period_id", "item_id"]).agg(
        max_ep=("episode", "max"), n_eps=("n_eps", "first"), last_day=("day", "max"),
        last_completed=("completed", "last"), cutoff=("cutoff_day", "first"))
    last["finished"] = (last["max_ep"] >= last["n_eps"]) & last["last_completed"]
    last["in_progress"] = ~last["finished"] & (last["cutoff"] - last["last_day"] <= 10)
    f["finished_series_28d"] = last.groupby("period_id")["finished"].sum()
    f["series_in_progress"] = last.groupby("period_id")["in_progress"].any().astype(int)
    first_ep_fail = w28[(w28["episode"] <= 1) & ~w28["completed"]]
    f["abandoned_titles_28d"] = first_ep_fail.groupby("period_id")["item_id"].nunique()
    f["last_day"] = m.groupby("period_id")["day"].max()

    out = snapshots.merge(f, left_on="period_id", right_index=True, how="left")
    out = out.merge(users[["user_id", "region", "channel", "device", "age_band", "signup_date"]], on="user_id")
    fill0 = [c for c in NUMERIC if c in out.columns and c not in ("days_since_last_watch",)]
    out[fill0] = out[fill0].fillna(0)
    out["days_since_last_watch"] = (out["cutoff_day"] - out["last_day"]).fillna(999).clip(upper=120)
    out["trend_ratio"] = (out["minutes_28d"] + 30) / (out["minutes_prev_28d"] + 30)
    if start_date is None:  # day 0 of the simulation
        start_date = events["ts"].min().normalize() - pd.Timedelta(days=int(events["day"].min()))
    start = start_date
    signup_day = (out["signup_date"] - pd.Timestamp(start)).dt.days
    out["tenure_days"] = (out["cutoff_day"] - signup_day).clip(lower=0)
    out["is_winback"] = out["is_winback"].astype(int)
    return out.drop(columns=["last_day", "signup_date"])
