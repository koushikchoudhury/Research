"""End-to-end pipeline: simulate -> recommend -> churn -> content -> A/B -> artifacts.

    python scripts/run_pipeline.py            # full run (~2-3 min on a laptop)
    python scripts/run_pipeline.py --small    # quick run for tests / cloud cold start
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .churn.features import build_features, build_snapshots
from .churn.model import decile_table, train_and_evaluate
from .config import ARTIFACT_DIR, SimConfig
from .content import analytics as A
from .data.simulate import load, save, simulate
from .experiments.ab import simulate_reco_ab, simulate_retention_offer
from .recsys.evaluate import evaluate_models, time_split, tune_hybrid
from .recsys.models import (ALS, ContentKNN, Hybrid, Interactions, ItemKNN, Popularity,
                            RegionPopularity)


def _log(msg: str, t0: float):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _components() -> dict:
    return {"als": ALS(), "item_knn": ItemKNN(), "content": ContentKNN(), "region_popularity": RegionPopularity()}


def run(cfg: SimConfig | None = None, out: Path = ARTIFACT_DIR, use_bpr: bool = True,
        regenerate: bool = False) -> dict:
    cfg = cfg or SimConfig()
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = out / "data"

    # 1. data ------------------------------------------------------------------
    if regenerate or not (data_dir / "events.parquet").exists():
        _log(f"simulating {cfg.n_users:,} viewers x {cfg.n_items} titles", t0)
        save(simulate(cfg, verbose=False), data_dir)
    T = load(data_dir)
    ev, users, cat, subs = T["events"], T["users"], T["catalog"], T["subscriptions"]
    D = int(ev["day"].max()) + 1
    _log(f"data: {len(ev):,} plays, {len(subs):,} billing periods", t0)

    # 2. recommendations: tune blend on validation window, report on test window --
    val = time_split(ev, users, cat, split_day=D - 56, max_users=3000)
    comps = _components()
    for m in comps.values():
        m.fit(val.train)
    best_w, grid = tune_hybrid(Hybrid(components=comps), val)
    grid.to_csv(out / "recsys_hybrid_tuning.csv", index=False)
    _log(f"hybrid weights (validation): {best_w}", t0)

    test = time_split(ev, users, cat, split_day=D - 28, max_users=4000)
    models = {"popularity": Popularity(), "region_popularity": RegionPopularity(), "item_knn": ItemKNN(),
              "als": ALS(), "content": ContentKNN()}
    if use_bpr:
        try:
            from .recsys.bpr_torch import BPR
            models["bpr_torch"] = BPR()
        except ImportError:
            _log("PyTorch not installed: skipping BPR", t0)
    res = evaluate_models(models, test)
    hyb = Hybrid(components={k: models[k] for k in ["als", "item_knn", "content", "region_popularity"]}, weights=best_w)
    hyb.fit(test.train, fit_components=False)
    res = pd.concat([res, evaluate_models({"hybrid": hyb}, test, fit=False)], ignore_index=True)
    res.to_csv(out / "recsys_metrics.csv", index=False)
    _log("recsys evaluated", t0)

    # final model on all data, for the app
    full = Interactions.from_events(ev, users, cat)
    final = Hybrid(components=_components(), weights=best_w).fit(full)
    full.events = full.events.iloc[:0]  # don't pickle 1M+ rows
    joblib.dump(final, out / "recsys_hybrid.joblib", compress=3)

    # content map: 2-D projection of Bangla text embeddings + clusters
    vecs = final.components["content"].item_vecs
    xy = PCA(2, random_state=0).fit_transform(vecs)
    cl = KMeans(10, n_init=10, random_state=0).fit_predict(vecs)
    cat.assign(x=xy[:, 0], y=xy[:, 1], cluster=cl)[
        ["item_id", "title", "title_bn", "origin", "kind", "primary_genre", "genres", "is_synthetic", "x", "y", "cluster"]
    ].to_parquet(out / "content_map.parquet", index=False)

    # 3. churn ---------------------------------------------------------------------
    feat = build_features(build_snapshots(subs), ev, users, cat, start_date=pd.Timestamp(cfg.start_date))
    cr = train_and_evaluate(feat)
    feat.to_parquet(out / "churn_features.parquet", index=False)
    cr.metrics.to_csv(out / "churn_metrics.csv", index=False)
    cr.calibration.to_csv(out / "churn_calibration.csv", index=False)
    cr.importance.to_csv(out / "churn_importance.csv", index=False)
    cr.coefficients.to_csv(out / "churn_coefficients.csv", index=False)
    cr.test_scored.to_parquet(out / "churn_test_scored.parquet", index=False)
    decile_table(cr.test_scored).to_csv(out / "churn_deciles.csv", index=False)
    joblib.dump(cr.models, out / "churn_models.joblib", compress=3)
    _log(f"churn: {cr.metrics.round(3).to_dict('records')[:2]}", t0)

    # 4. content analytics -------------------------------------------------------------
    tables = {
        "content_scorecard": A.title_scorecard(ev, cat),
        "content_acquisition": A.acquisition_titles(ev, subs, cat),
        "content_retention_lift": A.retention_lift(ev, subs, users, cat),
        "content_genre_trends": A.genre_trends(ev, cat, users),
        "content_festival": A.festival_effect(ev, users, cfg.start_date),
        "content_release_decay": A.release_decay(ev, cat),
        "content_cross_border": A.cross_border(ev, cat, users).reset_index(),
        "content_daypart": A.daypart_heatmap(ev).reset_index(),
    }
    for name, df in tables.items():
        df.columns = [str(c) for c in df.columns]
        df.to_parquet(out / f"{name}.parquet", index=False)
    kpis = A.kpis(ev, subs, users, D - 1)
    (out / "kpis.json").write_text(json.dumps(kpis, indent=2))
    daily = ev.groupby("day").agg(viewers=("user_id", "nunique"), minutes=("minutes", "sum")).reset_index()
    daily["date"] = pd.Timestamp(cfg.start_date) + pd.to_timedelta(daily["day"], unit="D")
    daily.to_parquet(out / "daily.parquet", index=False)
    _log("content analytics done", t0)

    # 5. experiments ---------------------------------------------------------------------
    ab = simulate_reco_ab(ev, true_lift=0.04)
    (out / "ab_reco.json").write_text(json.dumps(ab, indent=2, default=float))
    dec, pol = simulate_retention_offer(cr.test_scored)
    dec.to_csv(out / "ab_retention_deciles.csv", index=False)
    pol.to_csv(out / "ab_retention_policies.csv", index=False)
    pre = ev[(ev["day"] >= D - 42) & (ev["day"] < D - 14)].groupby("user_id")["minutes"].sum()
    np.save(out / "pre_minutes_sample.npy", pre.to_numpy()[:20000])
    _log("experiments done", t0)

    summary = {"config": {k: str(v) for k, v in cfg.__dict__.items()}, "runtime_s": round(time.time() - t0, 1),
               "hybrid_weights": best_w, "n_plays": int(len(ev)), "n_users": int(len(users)), "n_titles": int(len(cat))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _log("all artifacts written to " + str(out), t0)
    return summary
