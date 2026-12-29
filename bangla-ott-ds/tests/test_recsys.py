import numpy as np
import pytest

from bangla_ott.recsys.evaluate import evaluate_models, time_split
from bangla_ott.recsys.models import (ALS, ContentKNN, Hybrid, Interactions, ItemKNN, Popularity,
                                      RegionPopularity, recommend)


@pytest.fixture(scope="module")
def split(tables):
    D = int(tables["events"]["day"].max()) + 1
    return time_split(tables["events"], tables["users"], tables["catalog"], split_day=D - 28, max_users=500)


def test_interactions_shape(tables):
    data = Interactions.from_events(tables["events"], tables["users"], tables["catalog"])
    assert data.matrix.shape == (len(tables["users"]), len(tables["catalog"]))
    assert data.matrix.nnz > 0 and (data.matrix.data > 0).all()


def test_models_score_shapes(split):
    uids = split.eval_users[:7]
    for m in [Popularity(), RegionPopularity(), ItemKNN(), ALS(iters=3), ContentKNN()]:
        s = m.fit(split.train).score(uids)
        assert s.shape == (7, split.train.n_items) and np.isfinite(s).all()


def test_personalised_beats_random(split):
    class Random(Popularity):
        def score(self, user_ids):
            return np.random.default_rng(0).random((len(user_ids), self.data.n_items))

    res = evaluate_models({"random": Random(), "als": ALS(iters=5)}, split)
    r = res[res["segment"] == "all"].set_index("model")["ndcg@10"]
    assert r["als"] > r["random"]


def test_recommend_excludes_seen(split):
    h = Hybrid(components={"als": ALS(iters=3), "region_popularity": RegionPopularity()},
               weights={"als": 0.5, "region_popularity": 0.5}).fit(split.train)
    u = int(split.eval_users[0])
    rec = recommend(h, u, k=10)
    assert len(rec) == 10
    assert not set(rec["item_id"]) & set(split.train.matrix[u].indices)


def test_bpr_torch_optional(split):
    pytest.importorskip("torch")
    from bangla_ott.recsys.bpr_torch import BPR
    m = BPR(epochs=2, factors=8).fit(split.train)
    assert m.losses[-1] < m.losses[0] + 1e-6
