import plotly.graph_objects as go
import streamlit as st
from common import data, footer, js, page, table

import ui
from bangla_ott.experiments.ab import sample_size_mean, sample_size_proportion, simulate_reco_ab

page("A/B lab", "Did the new feature really work, and how many viewers do we need?")

ab = js("ab_reco.json")
c1, c2, c3 = st.columns(3)
true_lift = c1.slider("True lift", 0.0, 0.15, 0.04, 0.01, format="%.2f")
n_users = c2.slider("Viewers in test", 1000, 12000, 6000, 500)
seed = c3.number_input("Seed", 0, 999, 0)
if st.button("Run experiment", type="primary") or "ab_run" not in st.session_state:
    st.session_state["ab_run"] = simulate_reco_ab(data("events"), true_lift, n_users=n_users, seed=int(seed))
r = st.session_state["ab_run"]

ui.kpis([
    ("flask", f"{r['raw']['p_value']:.3f}", "p-value, raw"),
    ("target", f"{r['cuped']['p_value']:.3f}", "p-value, CUPED"),
    ("trend", f"{100 * r['cuped_variance_reduction']:.0f}%", "variance removed"),
    ("users", f"{r['n_control']:,} / {r['n_treatment']:,}", "control / treatment"),
])
fig = go.Figure()
for name, res, color in [("raw", r["raw"], "#8a8a96"), ("CUPED", r["cuped"], ui.ACCENT)]:
    fig.add_trace(go.Scatter(x=[res["diff"]], y=[name], mode="markers", marker=dict(size=16, color=color),
                             error_x=dict(type="data", symmetric=False, array=[res["ci_high"] - res["diff"]],
                                          arrayminus=[res["diff"] - res["ci_low"]], thickness=3, color=color),
                             showlegend=False))
fig.add_vline(x=0, line_dash="dash", line_color="#666")
fig.update_layout(height=200, xaxis_title="extra minutes per viewer (95% CI)")
st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("Sample size")
p1, p2 = st.columns(2)
with p1:
    mde = st.slider("Churn drop to detect (absolute)", 0.005, 0.05, 0.01, 0.005, format="%.3f")
    st.metric("Viewers per arm", f"{sample_size_proportion(0.11, -mde):,}")
with p2:
    lift = st.slider("Watch-time lift to detect", 0.01, 0.20, 0.04)
    mean = ab["raw"]["control_mean"]
    n0 = sample_size_mean(ab["sd_minutes"], lift * mean)
    n1 = sample_size_mean(ab["sd_minutes"], lift * mean, variance_reduction=ab["cuped_variance_reduction"])
    st.metric("Viewers per arm, with CUPED", f"{n1:,}", delta=f"{n1 - n0:,}", delta_color="inverse")

st.divider()
st.subheader("Who should get the retention offer?")
dec = table("ab_retention_deciles.csv")
pol = table("ab_retention_policies.csv")
d1, d2 = st.columns([3, 2])
with d1:
    fig = go.Figure(go.Bar(x=dec["risk_decile"], y=dec["uplift_pp"], marker_color=ui.ACCENT))
    fig.update_layout(height=300, xaxis=dict(title="risk decile", dtick=1), yaxis_title="churn reduction (points)")
    st.plotly_chart(fig, width="stretch")
with d2:
    names = {"top-3 risk deciles": "3 riskiest deciles", "top-3 uplift deciles (from experiment)": "3 best-responding deciles",
             "everyone": "everyone"}
    fig = go.Figure(go.Bar(x=pol["policy"].map(names), y=pol["net_value"],
                           marker_color=["#9ff0b8", "#5fc4ff", "#8a8a96"]))
    fig.update_layout(height=300, yaxis_title="net value per 1,000 (₹)")
    st.plotly_chart(fig, width="stretch")
footer()
