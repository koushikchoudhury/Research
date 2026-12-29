"""Content analytics for a Bengali OTT catalogue.

Answers the questions a content / programming team asks every week:

* Which titles drive viewing, completion and binge-watching?  (``title_scorecard``)
* Which titles bring in new subscribers?                      (``acquisition_titles``)
* Are viewers of a title more likely to renew?               (``retention_lift``)
* How do genres trend by region over the year?               (``genre_trends``)
* What did Durga Puja / Eid do to viewing?                   (``festival_effect``)
* When do people watch?                                      (``daypart_heatmap``)
* How fast does a new release decay?                         (``release_decay``)
* Do Kolkata and Bangladesh viewers watch each other's shows? (``cross_border``)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.calendar import festival_frame


def _with_meta(events: pd.DataFrame, catalog: pd.DataFrame, users: pd.DataFrame | None = None) -> pd.DataFrame:
    cols = ["item_id", "title", "title_bn", "kind", "origin", "primary_genre", "n_episodes", "release_day", "is_synthetic"]
    m = events.merge(catalog[cols], on="item_id")
    if users is not None:
        m = m.merge(users[["user_id", "region"]], on="user_id")
    return m


def title_scorecard(events, catalog, min_viewers: int = 30) -> pd.DataFrame:
    m = _with_meta(events, catalog)
    g = m.groupby("item_id")
    first_ep = m[m["episode"] <= 1]
    sc = pd.DataFrame({
        "viewers": g["user_id"].nunique(),
        "hours": g["minutes"].sum() / 60,
        "plays": g.size(),
        "ep1_completion": first_ep.groupby("item_id")["completed"].mean(),
    })
    # series: share of starters who reach the final episode
    ser = m[m["kind"] == "series"]
    reached = ser[ser["episode"] >= ser["n_episodes"]].groupby("item_id")["user_id"].nunique()
    sc["finish_rate"] = (reached / sc["viewers"]).where(sc.index.isin(ser["item_id"]))
    # binge: >= 3 episodes of the same show on the same day
    per_day = ser.groupby(["item_id", "user_id", "day"]).size()
    binge = (per_day >= 3).groupby(level=0).mean()
    sc["binge_rate"] = binge
    sc["hours_per_viewer"] = sc["hours"] / sc["viewers"]
    sc = sc[sc["viewers"] >= min_viewers]
    out = catalog.set_index("item_id")[["title", "title_bn", "kind", "origin", "genres", "is_synthetic", "released_in_window"]].join(sc, how="inner")
    return out.sort_values("hours", ascending=False).reset_index()


def acquisition_titles(events, subs, catalog, window_days: int = 3, top: int = 20) -> pd.DataFrame:
    """First title watched within N days of a brand-new subscription (not a renewal)."""
    first = subs.sort_values("start_day").groupby("user_id").first()
    new_subs = first[(first["start_day"] >= 0) & ~first["is_winback"]]
    ev = events.merge(new_subs[["start_day"]], left_on="user_id", right_index=True)
    ev = ev[(ev["day"] >= ev["start_day"]) & (ev["day"] < ev["start_day"] + window_days)]
    first_title = ev.sort_values("ts").groupby("user_id")["item_id"].first()
    counts = first_title.value_counts().rename("new_subscribers_first_title")
    out = catalog.set_index("item_id")[["title", "title_bn", "origin", "primary_genre", "released_in_window"]].join(counts, how="inner")
    out["share"] = out["new_subscribers_first_title"] / counts.sum()
    return out.sort_values("new_subscribers_first_title", ascending=False).head(top).reset_index()


def retention_lift(events, subs, users, catalog, min_viewers: int = 80) -> pd.DataFrame:
    """Renewal rate of a title's viewers vs. comparable non-viewers.

    Comparable = same region and plan, and similar engagement (watch-time
    decile) in the period. This is *associational*: heavy watchers renew more
    anyway, which the engagement stratification only partly removes.
    """
    closed = subs[subs["status"].isin(["churned", "renewed"])][["period_id", "user_id", "start_day", "end_day", "plan", "status"]]
    ev = events[["user_id", "item_id", "day", "minutes"]].merge(closed, on="user_id")
    ev = ev[(ev["day"] >= ev["start_day"]) & (ev["day"] < ev["end_day"])]
    per = closed.merge(ev.groupby("period_id")["minutes"].sum().rename("minutes"), on="period_id", how="left").fillna({"minutes": 0})
    per = per.merge(users[["user_id", "region"]], on="user_id")
    per["eng_decile"] = pd.qcut(per["minutes"].rank(method="first"), 10, labels=False)
    per["renewed"] = per["status"].eq("renewed").astype(float)
    per["stratum"] = per["region"] + "|" + per["plan"] + "|" + per["eng_decile"].astype(str)
    base = per.groupby("stratum")["renewed"].agg(["mean", "size"])

    watched = ev[["period_id", "item_id"]].drop_duplicates()
    viewers = watched.groupby("item_id")["period_id"].nunique()
    rows = []
    per_i = per.set_index("period_id")
    for item_id in viewers[viewers >= min_viewers].index:
        pids = watched.loc[watched["item_id"] == item_id, "period_id"]
        v = per_i.loc[pids]
        expected = base.loc[v["stratum"], "mean"].to_numpy()
        rows.append({"item_id": item_id, "viewer_periods": len(v), "renewal_rate": v["renewed"].mean(),
                     "expected_rate": expected.mean(), "lift_pp": 100 * (v["renewed"].mean() - expected.mean())})
    out = pd.DataFrame(rows).merge(catalog[["item_id", "title", "origin", "primary_genre"]], on="item_id")
    return out.sort_values("lift_pp", ascending=False).reset_index(drop=True)


def genre_trends(events, catalog, users, freq: str = "M") -> pd.DataFrame:
    m = _with_meta(events, catalog, users)
    m["period"] = m["ts"].dt.to_period(freq).dt.to_timestamp()
    t = m.groupby(["period", "region", "primary_genre"])["minutes"].sum().rename("minutes").reset_index()
    t["share"] = t["minutes"] / t.groupby(["period", "region"])["minutes"].transform("sum")
    return t


def festival_effect(events, users, start_date: str) -> pd.DataFrame:
    """Daily minutes per subscriber during each festival vs the 4 weeks before it."""
    m = events.merge(users[["user_id", "region"]], on="user_id")
    daily = m.groupby(["day", "region"]).agg(minutes=("minutes", "sum"), viewers=("user_id", "nunique")).reset_index()
    daily["date"] = pd.Timestamp(start_date) + pd.to_timedelta(daily["day"], unit="D")
    rows = []
    for f in festival_frame().itertuples():
        during = daily[(daily["date"] >= f.start) & (daily["date"] <= f.end)]
        before = daily[(daily["date"] >= f.start - pd.Timedelta(days=28)) & (daily["date"] < f.start)]
        if during.empty or before.empty:
            continue
        for r in sorted(daily["region"].unique()):
            d, b = during[during["region"] == r], before[before["region"] == r]
            rows.append({"festival": f.name, "region": r,
                         "viewers_per_day_change_pct": 100 * (d["viewers"].mean() / b["viewers"].mean() - 1),
                         "minutes_per_day_change_pct": 100 * (d["minutes"].mean() / b["minutes"].mean() - 1)})
    return pd.DataFrame(rows)


def daypart_heatmap(events) -> pd.DataFrame:
    e = events.assign(weekday=events["ts"].dt.day_name().str[:3], hour=events["ts"].dt.hour)
    h = e.pivot_table(index="weekday", columns="hour", values="minutes", aggfunc="sum").fillna(0)
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return (h.reindex(order) / h.to_numpy().sum() * 100).round(3)


def release_decay(events, catalog, max_days: int = 60) -> pd.DataFrame:
    """Average daily viewers of in-window releases by days since release."""
    new = catalog[catalog["released_in_window"]][["item_id", "release_day", "kind"]]
    m = events.merge(new, on="item_id")
    m["since"] = m["day"] - m["release_day"]
    m = m[(m["since"] >= 0) & (m["since"] <= max_days)]
    d = m.groupby(["item_id", "kind", "since"])["user_id"].nunique().rename("viewers").reset_index()
    return d.groupby(["kind", "since"])["viewers"].mean().rename("avg_daily_viewers").reset_index()


def cross_border(events, catalog, users) -> pd.DataFrame:
    """Share of each region's watch-time going to Indian vs Bangladeshi productions."""
    m = _with_meta(events, catalog, users)
    t = m.pivot_table(index="region", columns="origin", values="minutes", aggfunc="sum")
    return (t.div(t.sum(1), axis=0) * 100).round(1).rename(columns={"BD": "bangladesh_made_%", "IN": "india_made_%"})


def kpis(events, subs, users, last_day: int) -> dict:
    active = subs[(subs["start_day"] <= last_day) & (subs["end_day"] > last_day)]
    last30 = events[events["day"] > last_day - 30]
    closed = subs[subs["status"].isin(["churned", "renewed"])]
    monthly = closed[closed["plan"] == "monthly"]
    return {
        "active_subscribers": int(active["user_id"].nunique()),
        "monthly_active_viewers": int(last30["user_id"].nunique()),
        "watch_hours_30d": float(last30["minutes"].sum() / 60),
        "hours_per_viewer_30d": float(last30["minutes"].sum() / 60 / max(last30["user_id"].nunique(), 1)),
        "monthly_plan_churn_rate": float(monthly["status"].eq("churned").mean()),
        "renewal_churn_rate_all_plans": float(closed["status"].eq("churned").mean()),
        "titles": int(events["item_id"].nunique()),
    }
