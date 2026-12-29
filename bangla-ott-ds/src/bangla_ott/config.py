"""Central configuration for the Bengali OTT data-science project.

Everything here is illustrative. The simulation is modelled on a Bengali-first
streaming service such as hoichoi (Kolkata + Bangladesh + diaspora audience,
original web series heavy catalogue), but no number below is a real hoichoi
figure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SEED_CATALOG = DATA_DIR / "seed" / "hoichoi_seed_titles.csv"
GENERATED_DIR = DATA_DIR / "generated"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

GENRES: list[str] = [
    "detective", "mystery", "thriller", "crime", "horror", "comedy", "romance",
    "drama", "family", "adventure", "musical", "literary_adaptation", "kids",
    "historical",
]

# Share of subscribers by region (illustrative).
REGIONS: dict[str, float] = {
    "kolkata": 0.34,
    "rest_of_wb": 0.22,
    "bangladesh": 0.28,
    "rest_of_india": 0.06,
    "diaspora": 0.10,
}

# Genre affinity multipliers by region: Kolkata loves its detectives and
# literary adaptations, Bangladesh viewers lean to gritty thrillers, etc.
REGION_GENRE_BIAS: dict[str, dict[str, float]] = {
    "kolkata": {"detective": 1.8, "literary_adaptation": 1.6, "mystery": 1.3, "comedy": 1.1},
    "rest_of_wb": {"family": 1.6, "drama": 1.4, "comedy": 1.3, "romance": 1.2},
    "bangladesh": {"thriller": 1.8, "crime": 1.6, "drama": 1.2, "romance": 1.2},
    "rest_of_india": {"thriller": 1.3, "comedy": 1.3, "romance": 1.2},
    "diaspora": {"literary_adaptation": 1.4, "family": 1.4, "historical": 1.5, "detective": 1.2},
}

# Preference for content produced in the viewer's own country (log-odds bonus).
ORIGIN_AFFINITY: dict[str, dict[str, float]] = {
    "kolkata": {"IN": 0.5, "BD": -0.2},
    "rest_of_wb": {"IN": 0.6, "BD": -0.3},
    "bangladesh": {"IN": -0.1, "BD": 0.9},
    "rest_of_india": {"IN": 0.4, "BD": -0.4},
    "diaspora": {"IN": 0.1, "BD": 0.1},
}

PLANS: dict[str, dict[str, float]] = {
    # price is an illustrative INR-equivalent, period in days
    "monthly": {"share": 0.55, "price": 99.0, "days": 30},
    "quarterly": {"share": 0.20, "price": 249.0, "days": 90},
    "annual": {"share": 0.25, "price": 599.0, "days": 365},
}

CHANNELS: dict[str, float] = {
    "organic": 0.45,
    "telco_bundle": 0.20,
    "paid_social": 0.20,
    "referral": 0.15,
}

DEVICES: dict[str, float] = {"mobile": 0.62, "smart_tv": 0.23, "web": 0.15}


@dataclass
class SimConfig:
    """Knobs for the synthetic viewer simulation."""

    n_users: int = 12_000
    n_items: int = 600
    start_date: str = "2025-07-01"
    end_date: str = "2026-06-30"
    initial_subscriber_share: float = 0.6
    seed: int = 7
    # churn model intercept; tuned so monthly-plan churn lands near 10-15 %
    churn_intercept: float = -0.45
    winback_daily_prob: float = 0.0025
    out_dir: Path = field(default_factory=lambda: GENERATED_DIR)

    @classmethod
    def small(cls) -> "SimConfig":
        """A fast configuration for tests and Streamlit Cloud cold starts."""
        return cls(n_users=1_500, n_items=250, end_date="2026-01-31")
