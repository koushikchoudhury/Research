"""A/B testing toolkit: power analysis, CUPED, sample-ratio checks and two
simulated experiments on the synthetic platform.

1. ``simulate_reco_ab``   - new hybrid "Recommended for you" row vs the
   popularity row; primary metric = watch minutes per user in 14 days, with
   CUPED using the pre-period minutes as covariate.
2. ``simulate_retention_offer`` - a discount offer to subscribers flagged by
   the churn model; shows why targeting by *uplift* beats targeting by *risk*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- power -----

def sample_size_proportion(p_base: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8,
                           two_sided: bool = True) -> int:
    """Users per arm to detect an absolute change ``mde_abs`` in a rate."""
    z_a = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_b = stats.norm.ppf(power)
    p2 = p_base + mde_abs
    pbar = (p_base + p2) / 2
    n = ((z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(p_base * (1 - p_base) + p2 * (1 - p2))) ** 2
         / mde_abs ** 2)
    return int(np.ceil(n))


def sample_size_mean(sd: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8,
                     variance_reduction: float = 0.0) -> int:
    """Users per arm for a difference in means; ``variance_reduction`` = CUPED R^2."""
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    var = sd ** 2 * (1 - variance_reduction)
    return int(np.ceil(2 * var * (z_a + z_b) ** 2 / mde_abs ** 2))


def mde_mean(sd: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((z_a + z_b) * sd * np.sqrt(2 / n_per_arm))


# ---------------------------------------------------------------- analysis --

def srm_check(n_control: int, n_treatment: int, expected_split: float = 0.5) -> float:
    """Chi-square p-value for sample-ratio mismatch (p < 0.001 = investigate)."""
    total = n_control + n_treatment
    exp = [total * (1 - expected_split), total * expected_split]
    return float(stats.chisquare([n_control, n_treatment], exp).pvalue)


def cuped_adjust(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED: y - theta (x - mean x). Returns adjusted y and the variance reduction."""
    theta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    return y_adj, float(1 - np.var(y_adj, ddof=1) / np.var(y, ddof=1))


def diff_in_means(y: np.ndarray, treat: np.ndarray, alpha: float = 0.05) -> dict:
    a, b = y[~treat], y[treat]
    d = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"control_mean": float(a.mean()), "treatment_mean": float(b.mean()), "diff": float(d),
            "rel_lift_pct": float(100 * d / a.mean()), "ci_low": float(d - z * se), "ci_high": float(d + z * se),
            "p_value": float(2 * (1 - stats.norm.cdf(abs(d / se))))}


def bootstrap_ci(y: np.ndarray, treat: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = y[~treat], y[treat]
    diffs = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n_boot)]
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ---------------------------------------------------------------- simulations

def simulate_reco_ab(events: pd.DataFrame, true_lift: float = 0.04, n_users: int | None = None,
                     split_day: int | None = None, pre_days: int = 28, post_days: int = 14,
                     seed: int = 0) -> dict:
    """Re-use real (synthetic) viewing as the control world and add a multiplicative
    treatment effect, so the variance structure is realistic."""
    rng = np.random.default_rng(seed)
    split_day = split_day or int(events["day"].max()) - post_days
    pre = events[(events["day"] >= split_day - pre_days) & (events["day"] < split_day)]
    post = events[(events["day"] >= split_day) & (events["day"] < split_day + post_days)]
    users = pre["user_id"].unique()
    if n_users and n_users < len(users):
        users = rng.choice(users, n_users, replace=False)
    x = pre.groupby("user_id")["minutes"].sum().reindex(users).fillna(0).to_numpy()
    y0 = post.groupby("user_id")["minutes"].sum().reindex(users).fillna(0).to_numpy()
    treat = rng.random(len(users)) < 0.5
    # heterogeneous effect: engaged users benefit more from a better row
    effect = true_lift * (0.5 + rng.gamma(2.0, 0.5, len(users)))
    y = np.where(treat, y0 * (1 + effect), y0)
    raw = diff_in_means(y, treat)
    y_adj, vr = cuped_adjust(y, x)
    cup = diff_in_means(y_adj, treat)
    return {"n_control": int((~treat).sum()), "n_treatment": int(treat.sum()),
            "srm_p_value": srm_check(int((~treat).sum()), int(treat.sum())),
            "raw": raw, "cuped": cup, "cuped_variance_reduction": vr,
            "bootstrap_ci_raw": bootstrap_ci(y, treat, n_boot=500, seed=seed),
            "true_mean_lift_pct": float(100 * effect[treat].mean()),
            "sd_minutes": float(y0.std()), "pre_post_corr": float(np.corrcoef(x, y0)[0, 1])}


def simulate_retention_offer(scored: pd.DataFrame, p_col: str = "p_gbm", offer_cost: float = 25.0,
                             ltv_periods: float = 6.0, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomised discount offer on the churn-model test set.

    Assumed (unknown to the analyst) response: the offer cuts churn most for
    *medium* risk viewers; the riskiest have mentally left already and the
    safest would have stayed anyway (they just pocket the discount).
    Economics: a saved subscriber is worth ``ltv_periods`` more billing
    periods; the discount ``offer_cost`` is paid by every offered user who renews.
    Returns per-decile uplift and a comparison of targeting policies. (The
    "uplift" policy picks deciles on the same experiment it is scored on, so in
    practice validate it on a fresh test.)
    """
    rng = np.random.default_rng(seed)
    df = scored.copy()
    p = df[p_col].to_numpy()
    rel_cut = 0.45 * np.exp(-((np.log(p) - np.log(0.12)) ** 2) / 0.8)  # peaks around p ~ 0.12
    treat = rng.random(len(df)) < 0.5
    p_eff = np.where(treat, p * (1 - rel_cut), p)
    df["treated"] = treat
    df["churn_sim"] = (rng.random(len(df)) < p_eff).astype(int)

    dec = df.groupby("risk_decile").apply(lambda g: pd.Series({
        "n": len(g),
        "churn_control": g.loc[~g["treated"], "churn_sim"].mean(),
        "churn_offer": g.loc[g["treated"], "churn_sim"].mean(),
    }), include_groups=False).reset_index()
    dec["uplift_pp"] = 100 * (dec["churn_control"] - dec["churn_offer"])
    price = df.groupby("risk_decile")["price"].mean().to_numpy()
    dec["saved_revenue_per_1000"] = 1000 * dec["uplift_pp"] / 100 * price * ltv_periods
    dec["offer_cost_per_1000"] = 1000 * (1 - dec["churn_offer"]) * offer_cost
    dec["net_value_per_1000"] = dec["saved_revenue_per_1000"] - dec["offer_cost_per_1000"]

    def policy(deciles):
        sel = dec[dec["risk_decile"].isin(deciles)]
        return {"deciles": ",".join(map(str, deciles)), "users_per_1000_targeted": 100 * len(deciles),
                "net_value": float((sel["net_value_per_1000"] / 10).sum())}

    by_uplift = dec.sort_values("uplift_pp", ascending=False)["risk_decile"].head(3).tolist()
    policies = pd.DataFrame([
        {"policy": "top-3 risk deciles", **policy([10, 9, 8])},
        {"policy": "top-3 uplift deciles (from experiment)", **policy(sorted(by_uplift))},
        {"policy": "everyone", **policy(list(range(1, 11)))},
    ])
    return dec, policies
