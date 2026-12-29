import plotly.graph_objects as go
import streamlit as st
from common import footer, model, page, table

import ui
from bangla_ott.churn.model import explain_row

FEAT_EN = {
    "completion_rate_28d": "completion rate", "minutes_28d": "minutes, 28 d", "tenure_days": "tenure",
    "channel": "acquisition channel", "n_prior_periods": "prior renewals", "genre_entropy_28d": "genre variety",
    "days_since_last_watch": "days since last watch", "minutes_prev_28d": "minutes, previous 28 d",
    "abandoned_titles_28d": "abandoned titles", "bd_content_share_28d": "Bangladeshi content share",
    "plan": "plan", "region": "region", "active_days_28d": "active days", "plays_28d": "plays",
    "distinct_titles_28d": "distinct titles", "minutes_7d": "minutes, 7 d", "series_in_progress": "series in progress",
    "trend_ratio": "watch trend", "device": "device", "age_band": "age band", "price": "price",
    "new_release_share_28d": "new-release share", "autoplay_share_28d": "autoplay share", "tv_share_28d": "TV share",
    "finished_series_28d": "finished series", "is_winback": "win-back",
}

page("Churn prediction", "Who may leave, known 7 days before renewal")

m = table("churn_metrics.csv").set_index("model")
dec = table("churn_deciles.csv")
ui.kpis([
    ("target", f"{m.loc['logistic', 'roc_auc']:.2f}", "ROC-AUC"),
    ("trend", f"{m.loc['logistic', 'lift@10%']:.1f}×", "churn lift, riskiest 10%"),
    ("repeat", f"{100 * m.loc['logistic', 'base_rate']:.0f}%", "average churn"),
    ("alert", f"₹{dec.iloc[0]['revenue_at_risk'] / 1000:,.0f}k", "revenue at risk, top decile"),
])

c1, c2 = st.columns(2)
with c1:
    st.subheader("Churn by risk decile")
    d = dec.sort_values("risk_decile")
    fig = go.Figure([
        go.Bar(x=d["risk_decile"], y=100 * d["actual"], name="actual", marker_color=ui.ACCENT),
        go.Scatter(x=d["risk_decile"], y=100 * d["predicted"], name="predicted", mode="lines+markers",
                   line=dict(color="#ffc078", width=3)),
    ])
    fig.update_layout(height=330, xaxis=dict(title="risk decile (10 = riskiest)", dtick=1),
                      yaxis=dict(ticksuffix="%"), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("Main churn drivers")
    imp = table("churn_importance.csv").head(8).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"].map(lambda f: FEAT_EN.get(f, f)), orientation="h",
                           marker_color="#5fc4ff"))
    fig.update_layout(height=330, xaxis_title="importance", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("One subscriber")
feat = table("churn_features.parquet")
scored = table("churn_test_scored.parquet").sort_values("p_gbm", ascending=False).head(150)
pid = st.selectbox("High-risk subscriber", scored["period_id"],
                   format_func=lambda p: f"Viewer #{int(scored.set_index('period_id').at[p, 'user_id'])}")
row = feat[feat["period_id"] == pid]
p = float(scored.set_index("period_id").at[pid, "p_gbm"])
g1, g2 = st.columns([1, 2])
with g1:
    fig = go.Figure(go.Indicator(mode="gauge+number", value=100 * p, number=dict(suffix="%"),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ui.ACCENT),
                                            steps=[dict(range=[0, 20], color="#1f3a2a"), dict(range=[20, 50], color="#3a331f"),
                                                   dict(range=[50, 100], color="#3a1f22")])))
    fig.update_layout(height=230)
    st.plotly_chart(fig, width="stretch")
    st.caption("Actual outcome: " + ("churned" if int(row["churned"].iloc[0]) else "renewed"))
with g2:
    ex = explain_row(model("churn_models.joblib")["logistic"], row).iloc[::-1]
    names = ex["feature"].str.replace("num__", "").str.replace("cat__", "")
    names = names.map(lambda f: next((v for k, v in FEAT_EN.items() if f.startswith(k)), f))
    fig = go.Figure(go.Bar(x=ex["contribution"], y=names, orientation="h",
                           marker_color=[ui.ACCENT if v > 0 else "#9ff0b8" for v in ex["contribution"]]))
    fig.update_layout(height=260, xaxis_title="← towards renewal · towards churn →", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
footer()
