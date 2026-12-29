"""Synthetic Bengali OTT viewer simulator.

Generates four tables over a one-year window:

* ``catalog``        - titles (real hoichoi seed titles + synthetic ones)
* ``users``          - subscribers with region, plan, channel, device
* ``events``         - one row per episode/film play with minutes watched
* ``subscriptions``  - one row per billing period, with renew / churn outcome

The generative story (so models have something real to learn):

1. Every viewer has a latent genre taste shaped by region (Kolkata loves
   detectives and literary adaptations, Bangladesh leans to gritty thrillers)
   and a preference for content from their own country.
2. On each day a subscriber may open the app. The chance depends on their
   activity level, weekends, festivals (Durga Puja, Eid ...), whether a series
   is in progress, and a running *satisfaction* score.
3. They either continue a series (binge several episodes) or pick a new title
   (taste match + quality + newness + trending). Poorly matched titles are
   abandoned early, which lowers satisfaction.
4. At each renewal date churn probability rises with low recent watch time,
   long gaps, low satisfaction, price sensitivity and monthly plans, and falls
   when a series is in progress. Churned viewers can be won back later.

None of the numbers are real hoichoi data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (CHANNELS, DEVICES, GENRES, ORIGIN_AFFINITY, PLANS,
                      REGION_GENRE_BIAS, REGIONS, SimConfig)
from .calendar import multipliers
from .catalog import build_catalog, genre_matrix

_HOURS_WEEKDAY = np.array([2, 1, .5, .3, .2, .3, .8, 1.5, 2, 2, 2, 2.5, 3.5, 3.5, 3, 3,
                           3.5, 4, 5, 6.5, 8.5, 10.5, 11, 7], dtype=float)
_HOURS_WEEKEND = np.array([3, 2, 1, .5, .3, .3, .6, 1.2, 2.5, 3.5, 4.5, 5, 5.5, 5.5, 5, 5,
                           5, 5.5, 6, 7, 8.5, 10, 10, 6.5], dtype=float)
_SOURCES = np.array(["home_row", "search", "recommended_for_you", "genre_row"])
_SOURCE_P = np.array([0.38, 0.18, 0.28, 0.16])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _choice(rng, d: dict[str, float], size: int) -> np.ndarray:
    keys = list(d)
    p = np.array([d[k] for k in keys], dtype=float)
    return rng.choice(keys, size=size, p=p / p.sum())


def _make_users(cfg: SimConfig, rng, dates: pd.DatetimeIndex, new_release_boost: np.ndarray):
    U, D = cfg.n_users, len(dates)
    region = _choice(rng, REGIONS, U)
    channel = _choice(rng, CHANNELS, U)
    # telco bundles are far more common in Bangladesh
    bd = region == "bangladesh"
    channel[bd & (rng.random(U) < 0.25)] = "telco_bundle"
    plan = _choice(rng, {k: v["share"] for k, v in PLANS.items()}, U)
    device = _choice(rng, DEVICES, U)
    age_band = _choice(rng, {"18-24": .22, "25-34": .36, "35-44": .22, "45-54": .12, "55+": .08}, U)

    # taste over genres: Dirichlet around the regional bias
    taste = np.zeros((U, len(GENRES)), dtype=np.float32)
    for r in REGIONS:
        idx = np.where(region == r)[0]
        bias = np.array([REGION_GENRE_BIAS[r].get(g, 1.0) for g in GENRES])
        taste[idx] = rng.dirichlet(0.5 * bias, size=len(idx))
    activity = np.clip(np.exp(rng.normal(np.log(0.16), 0.75, U)), 0.01, 0.85)
    price_sens = rng.beta(2, 5, U)

    # signup days: existing base before window, rest spread over window
    existing = rng.random(U) < cfg.initial_subscriber_share
    signup_day = np.empty(U, dtype=int)
    signup_day[existing] = -rng.integers(1, 720, existing.sum())
    smult = multipliers(dates, list(REGIONS), "signup_mult")
    weekend = np.where(dates.dayofweek >= 4, 1.15, 1.0)
    trend = np.linspace(0.9, 1.15, D)
    for r in REGIONS:
        idx = np.where(~existing & (region == r))[0]
        w = smult[r].to_numpy() * weekend * trend * (1 + new_release_boost)
        signup_day[idx] = rng.choice(D, size=len(idx), p=w / w.sum())

    users = pd.DataFrame({
        "user_id": np.arange(U), "region": region, "channel": channel, "plan": plan,
        "device": device, "age_band": age_band,
        "signup_date": dates[0] + pd.to_timedelta(signup_day, unit="D"),
        # latent columns are for diagnostics only - never use them as features
        "latent_activity": activity.round(4), "latent_price_sensitivity": price_sens.round(4),
        "latent_top_genre": np.array(GENRES)[taste.argmax(1)],
    })
    return users, taste, activity, price_sens, signup_day


def simulate(cfg: SimConfig | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    D = len(dates)
    cat = build_catalog(cfg.n_items, cfg.start_date, cfg.end_date, cfg.seed)
    I = len(cat)
    G = genre_matrix(cat)
    rel_day = ((cat["release_date"] - dates[0]).dt.days).to_numpy()
    cat["release_day"] = rel_day  # days since simulation start (negative = back catalogue)
    quality = cat["quality_latent"].to_numpy(np.float32)
    n_eps = cat["n_episodes"].to_numpy()
    ep_min = cat["episode_minutes"].to_numpy(np.float32)
    is_series = cat["kind"].eq("series").to_numpy()

    # releases per day -> boosts signups
    new_counts = np.bincount(rel_day[(rel_day >= 0) & (rel_day < D)], minlength=D).astype(float)
    new_release_boost = np.convolve(new_counts, np.ones(7) / 7, mode="same") * 0.6

    users, taste, activity, price_sens, signup_day = _make_users(cfg, rng, dates, new_release_boost)
    U = len(users)
    region = users["region"].to_numpy()
    region_idx = np.array([list(REGIONS).index(r) for r in region])
    taste_n = taste / np.linalg.norm(taste, axis=1, keepdims=True)
    match = (taste_n @ G.T).astype(np.float32)  # U x I cosine
    origin = cat["origin"].to_numpy()
    origin_bonus = np.zeros((U, I), dtype=np.float32)
    for r in REGIONS:
        rows = region == r
        bonus = np.where(origin == "BD", ORIGIN_AFFINITY[r]["BD"], ORIGIN_AFFINITY[r]["IN"])
        origin_bonus[rows] = bonus
    base_score = 4.0 * match + origin_bonus + 0.6 * quality[None, :]

    view_mult = multipliers(dates, list(REGIONS), "view_mult").to_numpy()  # D x R
    plan_days = np.array([PLANS[p]["days"] for p in users["plan"]])
    plan_price = np.array([PLANS[p]["price"] for p in users["plan"]])
    # per-renewal effect: long plans renew rarely, but each renewal is a bigger decision
    plan_eff = np.select([users["plan"].eq("quarterly"), users["plan"].eq("annual")], [0.15, 0.45], 0.0)
    chan = users["channel"].to_numpy()
    chan_eff = np.select([chan == "telco_bundle", chan == "paid_social", chan == "referral"], [0.5, 0.35, -0.2], 0.0)
    primary_device = users["device"].to_numpy()
    device_names = np.array(list(DEVICES))

    # --- state -----------------------------------------------------------
    sub_active = np.zeros(U, dtype=bool)
    period_end = np.full(U, -10_000)
    cur_period_row = np.full(U, -1)
    n_renew = np.zeros(U, dtype=int)
    ever_churned = np.zeros(U, dtype=bool)
    cur_item = np.full(U, -1)
    cur_ep = np.zeros(U, dtype=int)
    seen = np.zeros((U, I), dtype=bool)
    satisfaction = np.zeros(U, dtype=np.float32)
    minutes_day = np.zeros((U, D), dtype=np.float32)
    last_watch = np.full(U, -10_000)
    item_views = np.zeros((D, I), dtype=np.float32)

    periods: list[list] = []  # user, start, end, plan, price, is_winback, status

    def open_period(u_idx: np.ndarray, start_day: np.ndarray, winback: bool):
        for u, s in zip(u_idx, start_day):
            plan = users.at[u, "plan"] if not winback else "monthly"
            days = PLANS[plan]["days"]
            cur_period_row[u] = len(periods)
            periods.append([u, s, s + days, plan, PLANS[plan]["price"], winback, "active_at_end"])
            period_end[u] = s + days
            plan_days[u] = days
        sub_active[u_idx] = True

    # existing subscribers: random position inside their current period
    ex = np.where(signup_day < 0)[0]
    offs = (rng.random(len(ex)) * plan_days[ex]).astype(int)
    open_period(ex, -offs, winback=False)
    n_renew[ex] = rng.integers(0, 8, len(ex))

    ev_chunks: list[dict] = []
    for d in range(D):
        date = dates[d]
        weekend = date.dayofweek >= 4  # Fri/Sat/Sun evenings

        # 1) renewals ------------------------------------------------------
        due = np.where(sub_active & (period_end == d))[0]
        if len(due):
            lo = max(0, d - 28)
            m28 = minutes_day[due, lo:d].sum(1)
            gap = np.minimum(d - last_watch[due], 60)
            z_m = np.log1p(m28) / np.log1p(600)
            logit = (cfg.churn_intercept - 2.0 * z_m + 0.045 * gap - 1.2 * satisfaction[due]
                     + 2.0 * (price_sens[due] - 0.28) + plan_eff[due] + chan_eff[due]
                     - 0.12 * np.minimum(n_renew[due], 6) - 0.5 * (cur_item[due] >= 0)
                     + rng.normal(0, 0.35, len(due)))
            churn = rng.random(len(due)) < _sigmoid(logit)
            for u, c in zip(due, churn):
                periods[cur_period_row[u]][6] = "churned" if c else "renewed"
            stay = due[~churn]
            n_renew[stay] += 1
            open_period(stay, np.full(len(stay), d), winback=False)
            gone = due[churn]
            sub_active[gone] = False
            ever_churned[gone] = True
            cur_item[gone] = -1

        # 2) win-backs and new signups ---------------------------------------
        lapsed = np.where(ever_churned & ~sub_active & (d - period_end > 14))[0]
        if len(lapsed):
            boost = view_mult[d, region_idx[lapsed]] * (1 + new_release_boost[d])
            wb = lapsed[rng.random(len(lapsed)) < cfg.winback_daily_prob * boost]
            if len(wb):
                open_period(wb, np.full(len(wb), d), winback=True)
                satisfaction[wb] = 0.0
        new = np.where(signup_day == d)[0]
        if len(new):
            open_period(new, np.full(len(new), d), winback=False)

        # 3) viewing -----------------------------------------------------------
        tenure = d - signup_day
        p_act = (activity * view_mult[d, region_idx] * (1.2 if weekend else 1.0)
                 * np.exp(0.7 * satisfaction) * np.where(cur_item >= 0, 1.35, 1.0)
                 * np.where(tenure < 14, 1.4, 1.0))
        act = sub_active & (rng.random(U) < np.clip(p_act, 0, 0.95))
        idx = np.where(act)[0]
        satisfaction[sub_active] -= 0.004  # boredom drift without new matches
        if len(idx) == 0:
            continue

        cont = (cur_item[idx] >= 0) & (rng.random(len(idx)) < 0.72)
        item = cur_item[idx].copy()
        start_ep = cur_ep[idx].copy()
        new_u = idx[~cont]
        newness_flag = np.zeros(len(idx), dtype=bool)
        if len(new_u):
            released = rel_day <= d
            age = d - rel_day
            newness = np.where(released & (age < 120), 1.8 * np.exp(-np.maximum(age, 0) / 12), 0.0)
            trending = 0.22 * np.log1p(item_views[max(0, d - 7):d].sum(0)) if d else 0.0
            sc = base_score[new_u] + newness + trending - 3.0 * seen[new_u]
            sc[:, ~released] = -np.inf
            sc = sc + rng.gumbel(size=sc.shape)
            choice = sc.argmax(1)
            item[~cont] = choice
            start_ep[~cont] = 0
            newness_flag[~cont] = newness[choice] > 0.4
            # switching to a new series replaces the one in progress
            sw = is_series[choice]
            cur_item[new_u[sw]] = choice[sw]
            cur_ep[new_u[sw]] = 0

        left = n_eps[item] - start_ep
        p_binge = 0.42 if weekend else 0.55
        k = np.where(is_series[item], np.minimum(rng.geometric(p_binge, len(idx)), np.minimum(left, 6)), 1)
        k = np.maximum(k, 1)
        m = match[idx, item]
        ep_offset = np.arange(6)[None, :]
        pc = _sigmoid(0.2 + 3.2 * (m[:, None] - 0.3) + 0.55 * quality[item][:, None]
                      + 0.35 * ((start_ep[:, None] + ep_offset) > 0))
        comp = rng.random((len(idx), 6)) < pc
        valid = ep_offset < k[:, None]
        fail = ~comp & valid
        has_fail = fail.any(1)
        first_fail = np.where(has_fail, fail.argmax(1), k)
        n_watch = np.where(has_fail, first_fail + 1, k)

        # build event rows
        rep = np.repeat(np.arange(len(idx)), n_watch)
        j = np.concatenate([np.arange(n) for n in n_watch])
        completed = ~(has_fail[rep] & (j == n_watch[rep] - 1))
        it = item[rep]
        mins = ep_min[it] * np.where(completed, rng.uniform(0.9, 1.0, len(rep)), rng.uniform(0.04, 0.7, len(rep)))
        uu = idx[rep]
        hours_p = _HOURS_WEEKEND if weekend else _HOURS_WEEKDAY
        hour = rng.choice(24, size=len(idx), p=hours_p / hours_p.sum())
        ts = (date + pd.to_timedelta(hour[rep], unit="h")
              + pd.to_timedelta(rng.integers(0, 60, len(rep)) + 35 * j, unit="m"))
        dev = np.where(rng.random(len(idx)) < 0.8, primary_device[idx], rng.choice(device_names, len(idx)))
        src = np.where(cont, "continue_watching",
                       np.where(newness_flag & (rng.random(len(idx)) < 0.55), "new_release_banner",
                                rng.choice(_SOURCES, len(idx), p=_SOURCE_P)))
        src = np.where(j > 0, "autoplay_next", src[rep])
        ev_chunks.append({
            "user_id": uu, "item_id": it, "ts": ts, "day": np.full(len(rep), d),
            "episode": np.where(is_series[it], start_ep[rep] + j + 1, 0),
            "minutes": mins.round(1), "completed": completed,
            "device": dev[rep], "source": src,
        })

        # state updates
        np.add.at(minutes_day[:, d], uu, mins)
        np.add.at(item_views[d], it, 1)
        last_watch[idx] = d
        comp_rate = np.bincount(rep, weights=completed, minlength=len(idx)) / n_watch
        satisfaction[idx] = np.clip(0.88 * satisfaction[idx] + 0.12 * 3.0 * (comp_rate - 0.6), -1.5, 1.5)
        end_ep = start_ep + n_watch
        ser = is_series[item]
        finished = ser & ~has_fail & (end_ep >= n_eps[item])
        abandon = ser & has_fail & (rng.random(len(idx)) < 0.55)
        seen[idx[~ser], item[~ser]] = True
        seen[idx[finished | abandon], item[finished | abandon]] = True
        keep = ser & ~finished & ~abandon
        cur_item[idx[keep]] = item[keep]
        cur_ep[idx[keep]] = np.where(has_fail[keep], end_ep[keep] - 1, end_ep[keep])
        cur_item[idx[finished | abandon]] = -1

        if verbose and d % 60 == 0:
            print(f"  day {d:3d} {date.date()} subs={sub_active.sum():6d} active={len(idx):5d} events={len(rep):6d}")

    events = pd.DataFrame({k: np.concatenate([c[k] for c in ev_chunks]) for k in ev_chunks[0]})
    events["ts"] = pd.to_datetime(events["ts"])
    events = events.sort_values(["ts", "user_id"]).reset_index(drop=True)
    events.insert(0, "event_id", np.arange(len(events)))

    subs = pd.DataFrame(periods, columns=["user_id", "start_day", "end_day", "plan", "price", "is_winback", "status"])
    subs.insert(0, "period_id", np.arange(len(subs)))
    subs["start_date"] = dates[0] + pd.to_timedelta(subs["start_day"], unit="D")
    subs["end_date"] = dates[0] + pd.to_timedelta(subs["end_day"], unit="D")
    # periods that end after the window are still running
    subs.loc[subs["end_day"] >= D, "status"] = "active_at_end"

    return {"catalog": cat, "users": users, "events": events, "subscriptions": subs}


def save(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)


def load(out_dir: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(out_dir.glob("*.parquet"))}
