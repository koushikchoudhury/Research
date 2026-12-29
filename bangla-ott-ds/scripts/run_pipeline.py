"""Run the whole project end to end and write artifacts/ for the Streamlit app.

    python scripts/run_pipeline.py                 # full: 12k viewers, 600 titles, 1 year
    python scripts/run_pipeline.py --small         # fast: 1.5k viewers, 250 titles, 7 months
    python scripts/run_pipeline.py --users 30000   # bigger simulation
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bangla_ott.config import ARTIFACT_DIR, SimConfig  # noqa: E402
from bangla_ott.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="quick configuration")
    ap.add_argument("--users", type=int, help="number of simulated viewers")
    ap.add_argument("--items", type=int, help="catalogue size (min = seed titles)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-bpr", action="store_true", help="skip the PyTorch BPR model")
    ap.add_argument("--regenerate", action="store_true", help="re-simulate even if data exists")
    ap.add_argument("--out", type=Path, default=ARTIFACT_DIR)
    a = ap.parse_args()
    cfg = SimConfig.small() if a.small else SimConfig()
    cfg.seed = a.seed
    if a.users:
        cfg.n_users = a.users
    if a.items:
        cfg.n_items = a.items
    run(cfg, out=a.out, use_bpr=not a.no_bpr, regenerate=a.regenerate)
