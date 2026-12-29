"""Recommendation models for a Bengali OTT catalogue.

All models share one interface::

    model.fit(data: Interactions) -> model
    model.score(user_ids) -> np.ndarray  # (len(user_ids), n_items), higher = better

Models
------
* ``Popularity``      trending titles (distinct viewers in the last N days)
* ``RegionPopularity``trending titles within the viewer's region (Kolkata vs
                      Bangladesh tastes differ a lot)
* ``ItemKNN``         item-item cosine collaborative filtering
* ``ALS``             implicit-feedback matrix factorisation (Hu, Koren &
                      Volinsky 2008), written in NumPy
* ``ContentKNN``      Bangla text embeddings of synopses + genres; works for
                      brand-new titles with no views (item cold start)
* ``Hybrid``          rank-normalised blend of the above, with a cold-start
                      fallback for new viewers
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..nlp.embed import TextEmbedder, item_text


@dataclass
class Interactions:
    """User x item confidence matrix built from play events up to ``ref_day``."""

    matrix: sp.csr_matrix          # confidence-weighted (episode-equivalents, log scaled)
    users: pd.DataFrame            # user_id, region (index aligned with matrix rows)
    catalog: pd.DataFrame          # item_id aligned with matrix columns
    events: pd.DataFrame           # the events used (for popularity windows)
    ref_day: int                   # first day NOT included

    @classmethod
    def from_events(cls, events: pd.DataFrame, users: pd.DataFrame, catalog: pd.DataFrame,
                    ref_day: int | None = None) -> "Interactions":
        ref_day = int(events["day"].max()) + 1 if ref_day is None else ref_day
        ev = events[events["day"] < ref_day]
        ep_min = catalog.set_index("item_id")["episode_minutes"]
        agg = ev.groupby(["user_id", "item_id"], as_index=False)["minutes"].sum()
        eps = agg["minutes"].to_numpy() / ep_min.loc[agg["item_id"]].to_numpy()
        conf = np.log1p(eps * 2.0).astype(np.float32)
        m = sp.csr_matrix((conf, (agg["user_id"], agg["item_id"])), shape=(len(users), len(catalog)))
        return cls(m, users.reset_index(drop=True), catalog.reset_index(drop=True), ev, ref_day)

    @property
    def n_items(self) -> int:
        return self.matrix.shape[1]


class Recommender:
    name = "base"

    def fit(self, data: Interactions) -> "Recommender":
        self.data = data
        return self

    def score(self, user_ids: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class Popularity(Recommender):
    name = "popularity"

    def __init__(self, window_days: int = 28):
        self.window_days = window_days

    def fit(self, data):
        super().fit(data)
        ev = data.events[data.events["day"] >= data.ref_day - self.window_days]
        pop = ev.groupby("item_id")["user_id"].nunique()
        self.pop = np.zeros(data.n_items, dtype=np.float32)
        self.pop[pop.index] = np.log1p(pop.to_numpy())
        return self

    def score(self, user_ids):
        return np.tile(self.pop, (len(user_ids), 1))


class RegionPopularity(Recommender):
    name = "region_popularity"

    def __init__(self, window_days: int = 28):
        self.window_days = window_days

    def fit(self, data):
        super().fit(data)
        ev = data.events[data.events["day"] >= data.ref_day - self.window_days]
        ev = ev.merge(data.users[["user_id", "region"]], on="user_id")
        self.regions = sorted(data.users["region"].unique())
        self.table = np.zeros((len(self.regions), data.n_items), dtype=np.float32)
        for r, grp in ev.groupby("region"):
            pop = grp.groupby("item_id")["user_id"].nunique()
            self.table[self.regions.index(r), pop.index] = np.log1p(pop.to_numpy())
        self.user_region = data.users["region"].map(self.regions.index).to_numpy()
        return self

    def score(self, user_ids):
        return self.table[self.user_region[user_ids]]


class ItemKNN(Recommender):
    name = "item_knn"

    def __init__(self, shrink: float = 10.0, top_k: int = 20):
        self.shrink, self.top_k = shrink, top_k

    def fit(self, data):
        super().fit(data)
        X = (data.matrix > 0).astype(np.float32).tocsc()
        co = (X.T @ X).toarray()
        n = np.diag(co).copy()
        sim = co / (np.sqrt(np.outer(n, n)) + self.shrink)
        np.fill_diagonal(sim, 0)
        if self.top_k < sim.shape[0]:  # keep only each item's top-k neighbours
            thresh = -np.sort(-sim, axis=1)[:, self.top_k - 1:self.top_k]
            sim[sim < thresh] = 0
        self.sim = sim.astype(np.float32)
        return self

    def score(self, user_ids):
        return np.asarray(self.data.matrix[user_ids] @ self.sim)


class ALS(Recommender):
    """Implicit ALS: minimise sum c_ui (p_ui - x_u.y_i)^2 + reg(|x|^2 + |y|^2)."""

    name = "als"

    def __init__(self, factors: int = 16, reg: float = 5.0, alpha: float = 2.0, iters: int = 10, seed: int = 0):
        # defaults chosen on a validation split (see scripts/run_pipeline.py)
        self.factors, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iters, seed

    @staticmethod
    def _solve(C: sp.csr_matrix, Y: np.ndarray, reg: float) -> np.ndarray:
        f = Y.shape[1]
        YtY = Y.T @ Y
        out = np.zeros((C.shape[0], f), dtype=np.float32)
        eye = reg * np.eye(f, dtype=np.float32)
        for u in range(C.shape[0]):
            s, e = C.indptr[u], C.indptr[u + 1]
            if s == e:
                continue
            idx, c = C.indices[s:e], C.data[s:e]
            Yu = Y[idx]
            A = YtY + (Yu.T * (c - 1)) @ Yu + eye
            b = Yu.T @ c
            out[u] = np.linalg.solve(A, b)
        return out

    def fit(self, data):
        super().fit(data)
        rng = np.random.default_rng(self.seed)
        C = data.matrix.copy()
        C.data = 1.0 + self.alpha * C.data
        Ct = C.T.tocsr()
        U, I = C.shape
        self.X = (rng.normal(0, 0.01, (U, self.factors))).astype(np.float32)
        self.Y = (rng.normal(0, 0.01, (I, self.factors))).astype(np.float32)
        for _ in range(self.iters):
            self.X = self._solve(C, self.Y, self.reg)
            self.Y = self._solve(Ct, self.X, self.reg)
        return self

    def score(self, user_ids):
        return self.X[user_ids] @ self.Y.T


class ContentKNN(Recommender):
    name = "content"

    def __init__(self, backend: str = "tfidf", embedder: TextEmbedder | None = None):
        self.backend = backend
        self.embedder = embedder

    def fit(self, data):
        super().fit(data)
        texts = item_text(data.catalog)
        if self.embedder is None:
            self.embedder = TextEmbedder(self.backend).fit(texts)
        self.item_vecs = self.embedder.transform(texts)
        prof = data.matrix @ self.item_vecs
        norms = np.linalg.norm(prof, axis=1, keepdims=True)
        self.profiles = np.divide(prof, norms, out=np.zeros_like(prof), where=norms > 0)
        return self

    def score(self, user_ids):
        return self.profiles[user_ids] @ self.item_vecs.T

    def similar_items(self, item_id: int, k: int = 10) -> np.ndarray:
        sims = self.item_vecs @ self.item_vecs[item_id]
        sims[item_id] = -np.inf
        return np.argsort(-sims)[:k]


def _rank_norm(s: np.ndarray) -> np.ndarray:
    """Per-row percentile rank in [0, 1] so different score scales can be blended."""
    order = np.argsort(np.argsort(s, axis=1), axis=1)
    return order / max(s.shape[1] - 1, 1)


class Hybrid(Recommender):
    name = "hybrid"

    def __init__(self, components: dict[str, Recommender] | None = None,
                 weights: dict[str, float] | None = None, cold_start_min_items: int = 3):
        self.components = components or {
            "als": ALS(), "item_knn": ItemKNN(), "content": ContentKNN(),
            "region_popularity": RegionPopularity(),
        }
        self.weights = weights or {"als": 0.4, "item_knn": 0.25, "content": 0.15, "region_popularity": 0.2}
        # new viewers: regional trending wins on the validation split (content and CF
        # profiles are too thin with < 3 titles); see recsys_metrics.csv
        self.cold_weights = {"region_popularity": 1.0}
        self.cold_start_min_items = cold_start_min_items

    def fit(self, data, fit_components: bool = True):
        super().fit(data)
        if fit_components:
            for m in self.components.values():
                m.fit(data)
        self.n_seen = np.diff(data.matrix.indptr)
        return self

    def component_scores(self, user_ids) -> dict[str, np.ndarray]:
        return {k: _rank_norm(m.score(user_ids)) for k, m in self.components.items()}

    def blend(self, comp: dict[str, np.ndarray], user_ids, weights=None) -> np.ndarray:
        weights = weights or self.weights
        warm = sum(w * comp[k] for k, w in weights.items() if k in comp)
        cold = sum(w * comp[k] for k, w in self.cold_weights.items() if k in comp)
        is_cold = (self.n_seen[user_ids] < self.cold_start_min_items)[:, None]
        return np.where(is_cold, cold, warm)

    def score(self, user_ids):
        return self.blend(self.component_scores(user_ids), user_ids)


def recommend(model: Recommender, user_id: int, k: int = 10, exclude_seen: bool = True,
              released_by_day: int | None = None) -> pd.DataFrame:
    """Top-k titles for one user, as a catalogue slice with a score column."""
    data = model.data
    s = model.score(np.array([user_id]))[0].astype(float)
    if exclude_seen:
        s[data.matrix[user_id].indices] = -np.inf
    if released_by_day is not None:
        s[data.catalog["release_day"].to_numpy() > released_by_day] = -np.inf
    top = np.argsort(-s)[:k]
    out = data.catalog.iloc[top][["item_id", "title", "title_bn", "kind", "origin", "genres"]].copy()
    out["score"] = s[top]
    return out.reset_index(drop=True)
