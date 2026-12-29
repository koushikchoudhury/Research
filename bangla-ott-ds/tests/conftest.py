import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bangla_ott.config import SimConfig  # noqa: E402
from bangla_ott.data.simulate import simulate  # noqa: E402


@pytest.fixture(scope="session")
def tables():
    cfg = SimConfig(n_users=800, n_items=150, end_date="2025-12-31", seed=3)
    return simulate(cfg, verbose=False)
