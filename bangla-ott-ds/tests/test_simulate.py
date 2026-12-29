import numpy as np


def test_tables_and_keys(tables):
    ev, users, cat, subs = tables["events"], tables["users"], tables["catalog"], tables["subscriptions"]
    assert len(cat) == 150 and len(users) == 800 and len(ev) > 10_000
    assert ev["item_id"].between(0, len(cat) - 1).all()
    assert set(subs["status"]) <= {"renewed", "churned", "active_at_end"}
    assert (ev["minutes"] > 0).all()


def test_no_plays_before_release(tables):
    ev, cat = tables["events"], tables["catalog"]
    rel = cat.set_index("item_id")["release_day"].loc[ev["item_id"]].to_numpy()
    assert (ev["day"].to_numpy() >= rel).all()


def test_plays_only_while_subscribed(tables):
    ev, subs = tables["events"], tables["subscriptions"]
    s = subs[["user_id", "start_day", "end_day"]]
    m = ev[["event_id", "user_id", "day"]].merge(s, on="user_id")
    covered = m[(m["day"] >= m["start_day"]) & (m["day"] < m["end_day"])]["event_id"].nunique()
    assert covered == len(ev)


def test_regional_taste_signal(tables):
    """Bangladesh viewers should watch more Bangladeshi content than Kolkata viewers."""
    m = tables["events"].merge(tables["users"][["user_id", "region"]]).merge(tables["catalog"][["item_id", "origin"]])
    share = m.groupby("region")["origin"].apply(lambda s: (s == "BD").mean())
    assert share["bangladesh"] > share["kolkata"] + 0.15


def test_churn_rates_plausible(tables):
    closed = tables["subscriptions"].query("status != 'active_at_end'")
    rate = closed["status"].eq("churned").mean()
    assert 0.03 < rate < 0.3
    assert np.isfinite(rate)
