"""Offline evaluation with a time-based split (no peeking into the future).

Train on plays before ``split_day``; the test set is every title a viewer
*started* in the next ``horizon`` days that they had not watched before.
Candidates are titles released by the end of the test window (a platform
knows its own release slate), minus titles the viewer already watched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import Hybrid, Interactions, Recommender


@dataclass
class Split:
    train: Interactions
    truth: dict[int, set[int]]   # user -> items started in the test window
    eval_users: np.ndarray
    test_end_day: int


def time_split(events, users, catalog, split_day: int, horizon: int = 28,
               max_users: int | None = 4000, seed: int = 0) -> Split:
    train = Interactions.from_events(events, users, catalog, ref_day=split_day)
    test = events[(events["day"] >= split_day) & (events["day"] < split_day + horizon)]
    pairs = test[["user_id", "item_id"]].drop_duplicates()
    seen = train.matrix
    keep = np.array([seen[u, i] == 0 for u, i in pairs.itertuples(index=False)]) if len(pairs) else []
    pairs = pairs[keep]
    truth = pairs.groupby("user_id")["item_id"].apply(set).to_dict()
    eval_users = np.array(sorted(truth))
    if max_users and len(eval_users) > max_users:
        eval_users = np.sort(np.random.default_rng(seed).choice(eval_users, max_users, replace=False))
    return Split(train, truth, eval_users, split_day + horizon)


def _mask(scores: np.ndarray, split: Split, user_ids: np.ndarray) -> np.ndarray:
    s = scores.astype(np.float64, copy=True)
    not_released = split.train.catalog["release_day"].to_numpy() >= split.test_end_day
    s[:, not_released] = -np.inf
    m = split.train.matrix[user_ids]
    rows = np.repeat(np.arange(len(user_ids)), np.diff(m.indptr))
    s[rows, m.indices] = -np.inf
    return s


def metrics_at_k(scores: np.ndarray, split: Split, user_ids: np.ndarray, k: int = 10) -> dict:
    s = _mask(scores, split, user_ids)
    top = np.argsort(-s, axis=1)[:, :k]
    cat = split.train.catalog
    pop = np.asarray((split.train.matrix > 0).sum(0)).ravel() + 1
    novelty_all = -np.log2(pop / pop.sum())
    discounts = 1 / np.log2(np.arange(2, k + 2))
    rec, ndcg, hit, nov = [], [], [], []
    for row, u in enumerate(user_ids):
        t = split.truth[u]
        rel = np.array([i in t for i in top[row]], dtype=float)
        rec.append(rel.sum() / min(len(t), k))
        hit.append(float(rel.any()))
        ideal = discounts[: min(len(t), k)].sum()
        ndcg.append((rel * discounts).sum() / ideal)
        nov.append(novelty_all[top[row]].mean())
    bd_users = split.train.users["region"].to_numpy()[user_ids] == "bangladesh"
    bd_share = (cat["origin"].to_numpy()[top] == "BD").mean(1)
    return {
        f"recall@{k}": float(np.mean(rec)), f"ndcg@{k}": float(np.mean(ndcg)), f"hit@{k}": float(np.mean(hit)),
        "coverage": float(len(np.unique(top)) / s.shape[1]), "novelty_bits": float(np.mean(nov)),
        "bd_content_share_for_bd_users": float(bd_share[bd_users].mean()) if bd_users.any() else np.nan,
        "n_users": int(len(user_ids)),
    }


def evaluate_models(models: dict[str, Recommender], split: Split, k: int = 10, fit: bool = True,
                    batch: int = 1000) -> pd.DataFrame:
    """Fit (optionally) and evaluate each model overall and for cold-start viewers."""
    n_seen = np.diff(split.train.matrix.indptr)
    segments = {
        "all": split.eval_users,
        "cold_start(<3 titles)": split.eval_users[n_seen[split.eval_users] < 3],
        "warm(>=3 titles)": split.eval_users[n_seen[split.eval_users] >= 3],
    }
    rows = []
    for name, model in models.items():
        if fit:
            model.fit(split.train)
        for seg, uids in segments.items():
            if len(uids) == 0:
                continue
            scores = np.vstack([model.score(uids[s:s + batch]) for s in range(0, len(uids), batch)])
            rows.append({"model": name, "segment": seg, **metrics_at_k(scores, split, uids, k)})
    return pd.DataFrame(rows)


def tune_hybrid(hybrid: Hybrid, split: Split, k: int = 10, grid: list[dict] | None = None) -> tuple[dict, pd.DataFrame]:
    """Pick blend weights on a validation split (components must already be fit on split.train)."""
    hybrid.fit(split.train, fit_components=False)
    uids = split.eval_users[np.diff(split.train.matrix.indptr)[split.eval_users] >= 3]
    comp = hybrid.component_scores(uids)
    grid = grid or [
        {"als": a, "item_knn": b, "content": c, "region_popularity": round(1 - a - b - c, 2)}
        for a in (0.2, 0.35, 0.5, 0.65) for b in (0.0, 0.15, 0.3) for c in (0.0, 0.1, 0.2)
        if a + b + c <= 1.0
    ]
    res = []
    for w in grid:
        m = metrics_at_k(hybrid.blend(comp, uids, w), split, uids, k)
        res.append({**w, **m})
    res = pd.DataFrame(res).sort_values(f"ndcg@{k}", ascending=False)
    best = res.iloc[0][list(grid[0])].to_dict()
    return best, res
