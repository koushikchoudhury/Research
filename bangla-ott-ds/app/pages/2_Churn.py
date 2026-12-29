import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import DISCLAIMER, model, setup, table

from bangla_ott.churn.model import explain_row

setup("Churn", "📉")
st.title("📉 Churn prediction")
st.caption(DISCLAIMER)
st.markdown("Each row is a billing period. Features are computed **7 days before renewal** so the retention "
            "team has a week to act; the label is whether the viewer renewed. Train on earlier renewals, "
            "test on later ones.")

m = table("churn_metrics.csv")
st.dataframe(m.round(3), hide_index=True, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Calibration")
    cal = table("churn_calibration.csv")
    fig = px.line(cal, x="mean_predicted", y="observed_rate", color="model", markers=True)
    mx = float(cal[["mean_predicted", "observed_rate"]].max().max())
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dash", color="grey"), name="perfect"))
    fig.update_layout(height=340, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("What drives churn (permutation importance, GBM)")
    imp = table("churn_importance.csv").head(12).sort_values("importance")
    fig = px.bar(imp, x="importance", y="feature", orientation="h", error_x="std")
    fig.update_layout(height=340, margin=dict(t=10, b=10), yaxis_title="")
    st.plotly_chart(fig, width="stretch")

st.subheader("Risk deciles")
dec = table("churn_deciles.csv")
st.dataframe(dec.round(3), hide_index=True, width="stretch")
st.caption("Decile 10 = highest predicted risk. Revenue at risk = price × predicted churn probability.")

st.subheader("Explain one subscriber")
feat = table("churn_features.parquet")
scored = table("churn_test_scored.parquet")
models = model("churn_models.joblib")
top = scored.sort_values("p_gbm", ascending=False).head(200)
pid = st.selectbox("High-risk billing periods (test set)", top["period_id"],
                   format_func=lambda p: f"period {p} · viewer {int(top.set_index('period_id').at[p, 'user_id'])} · "
                                         f"risk {top.set_index('period_id').at[p, 'p_gbm']:.0%}")
row = feat[feat["period_id"] == pid]
cols = ["region", "plan", "channel", "minutes_28d", "minutes_prev_28d", "days_since_last_watch",
        "completion_rate_28d", "series_in_progress", "abandoned_titles_28d", "tenure_days"]
st.dataframe(row[cols].round(2), hide_index=True, width="stretch")
ex = explain_row(models["logistic"], row)
fig = px.bar(ex.sort_values("contribution"), x="contribution", y="feature", orientation="h",
             color=ex.sort_values("contribution")["contribution"] > 0,
             color_discrete_map={True: "#d62728", False: "#2ca02c"})
fig.update_layout(height=300, showlegend=False, margin=dict(t=10, b=10), yaxis_title="",
                  xaxis_title="push towards churn (+) / renewal (−), logistic model")
st.plotly_chart(fig, width="stretch")
st.caption(f"Actual outcome: {'churned' if int(row['churned'].iloc[0]) else 'renewed'}")
