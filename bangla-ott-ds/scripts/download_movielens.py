"""Download MovieLens ml-latest-small (~1 MB) and evaluate the recommenders on it.

    python scripts/download_movielens.py            # download + evaluate
    python scripts/download_movielens.py --no-eval  # download only

MovieLens is a different domain (rated Hollywood films, not Bengali streaming),
so it validates the *implementations* on real human data; it says nothing about
hoichoi viewers. Licence: GroupLens research use, see their README.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bangla_ott.data.movielens import ML_DIR, ML_URL, load_movielens  # noqa: E402


def download():
    if (ML_DIR / "ratings.csv").exists():
        print("already downloaded:", ML_DIR)
        return
    print("downloading", ML_URL)
    r = requests.get(ML_URL, timeout=60)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(ML_DIR.parent)
    print("saved to", ML_DIR)


def evaluate():
    from bangla_ott.recsys.evaluate import evaluate_models, time_split
    from bangla_ott.recsys.models import ALS, ItemKNN, Popularity

    T = load_movielens()
    ev = T["events"]
    split_day = int(ev["day"].quantile(0.9))
    split = time_split(ev, T["users"], T["catalog"], split_day=split_day, horizon=365 * 3)
    res = evaluate_models({"popularity": Popularity(window_days=365), "item_knn": ItemKNN(top_k=50),
                           "als": ALS(factors=32, reg=1.0, alpha=5.0)}, split)
    print(res[res["segment"] == "all"][["model", "recall@10", "ndcg@10", "coverage", "n_users"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    download()
    if not a.no_eval:
        evaluate()
