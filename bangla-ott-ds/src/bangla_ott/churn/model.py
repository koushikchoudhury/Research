"""Churn models: an interpretable logistic regression and a gradient-boosted
tree model, trained on a time-based split and checked for calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import CATEGORICAL, NUMERIC


def logistic_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])


def gbm_pipeline(seed: int = 0) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        categorical_features=list(range(len(CATEGORICAL))), random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def lift_at(y: np.ndarray, p: np.ndarray, frac: float = 0.1) -> float:
    n = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:n]
    return float(y[top].mean() / max(y.mean(), 1e-9))


def evaluate(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "lift@10%": lift_at(y, p, 0.1),
        "base_rate": float(y.mean()), "n": int(len(y)),
    }


@dataclass
class ChurnResult:
    models: dict
    metrics: pd.DataFrame
    calibration: pd.DataFrame
    importance: pd.DataFrame
    test_scored: pd.DataFrame
    split_day: int
    coefficients: pd.DataFrame = field(default_factory=pd.DataFrame)


def train_and_evaluate(feat: pd.DataFrame, test_frac: float = 0.3, seed: int = 0) -> ChurnResult:
    """Time-based split on cutoff day: train on earlier renewals, test on later ones."""
    split_day = int(np.quantile(feat["cutoff_day"], 1 - test_frac))
    # training rows must have their renewal outcome known before the split
    train = feat[feat["end_day"] < split_day]
    test = feat[feat["cutoff_day"] >= split_day]
    X_tr, y_tr = train[CATEGORICAL + NUMERIC], train["churned"].to_numpy()
    X_te, y_te = test[CATEGORICAL + NUMERIC], test["churned"].to_numpy()

    models = {"logistic": logistic_pipeline().fit(X_tr, y_tr), "gbm": gbm_pipeline(seed).fit(X_tr, y_tr)}
    rows, cal = [], []
    scored = test[["period_id", "user_id", "cutoff_day", "end_day", "plan", "price", "region", "churned"]].copy()
    for name, m in models.items():
        p = m.predict_proba(X_te)[:, 1]
        scored[f"p_{name}"] = p
        rows.append({"model": name, **evaluate(y_te, p)})
        frac_pos, mean_pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        cal.append(pd.DataFrame({"model": name, "mean_predicted": mean_pred, "observed_rate": frac_pos}))
    # naive baseline: rank by days since last watch
    rows.append({"model": "baseline(days_since_last_watch)",
                 **evaluate(y_te, test["days_since_last_watch"].to_numpy() / 120)})

    sample = test.sample(min(len(test), 4000), random_state=seed)
    imp = permutation_importance(models["gbm"], sample[CATEGORICAL + NUMERIC], sample["churned"],
                                 scoring="roc_auc", n_repeats=5, random_state=seed)
    importance = (pd.DataFrame({"feature": CATEGORICAL + NUMERIC, "importance": imp.importances_mean,
                                "std": imp.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    lr = models["logistic"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coef": lr.named_steps["clf"].coef_[0]})
    coefs = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    scored["risk_decile"] = pd.qcut(scored["p_gbm"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    return ChurnResult(models, pd.DataFrame(rows), pd.concat(cal, ignore_index=True), importance,
                       scored, split_day, coefs)


def decile_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Churn rate and revenue at risk by predicted-risk decile (10 = riskiest)."""
    t = scored.groupby("risk_decile").agg(
        n=("churned", "size"), predicted=("p_gbm", "mean"), actual=("churned", "mean"),
        revenue_at_risk=("price", lambda s: float((s * scored.loc[s.index, "p_gbm"]).sum())))
    return t.sort_index(ascending=False).reset_index()


def explain_row(model: Pipeline, row: pd.DataFrame, top: int = 6) -> pd.DataFrame:
    """Per-feature contribution (coef x standardised value) from the logistic model."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    x = pre.transform(row[CATEGORICAL + NUMERIC])
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contrib = pd.DataFrame({"feature": pre.get_feature_names_out(), "contribution": x * clf.coef_[0]})
    contrib = contrib[contrib["contribution"].abs() > 1e-6]
    return contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index).head(top)
