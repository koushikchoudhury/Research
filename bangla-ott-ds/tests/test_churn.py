from bangla_ott.churn.features import CATEGORICAL, NUMERIC, build_features, build_snapshots
from bangla_ott.churn.model import decile_table, explain_row, train_and_evaluate


def test_features_have_no_future_information(tables):
    snap = build_snapshots(tables["subscriptions"])
    feat = build_features(snap, tables["events"], tables["users"], tables["catalog"],
                          start_date=__import__("pandas").Timestamp("2025-07-01"))
    assert set(CATEGORICAL + NUMERIC) <= set(feat.columns)
    assert feat[NUMERIC].notna().all().all()
    # last play used must be strictly before the cutoff
    assert (feat["days_since_last_watch"] >= 1).all()


def test_model_learns_signal(tables):
    snap = build_snapshots(tables["subscriptions"])
    feat = build_features(snap, tables["events"], tables["users"], tables["catalog"])
    r = train_and_evaluate(feat, test_frac=0.35)
    auc = r.metrics.set_index("model")["roc_auc"]
    assert auc["logistic"] > 0.6
    assert len(decile_table(r.test_scored)) == 10
    ex = explain_row(r.models["logistic"], feat.iloc[[0]])
    assert len(ex) > 0
