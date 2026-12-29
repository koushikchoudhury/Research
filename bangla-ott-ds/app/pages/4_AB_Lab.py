import plotly.graph_objects as go
import streamlit as st
from common import DISCLAIMER, data, js, setup, table

from bangla_ott.experiments.ab import (mde_mean, sample_size_mean, sample_size_proportion,
                                       simulate_reco_ab)

setup("A/B lab", "🧪")
st.title("🧪 A/B testing lab")
st.caption(DISCLAIMER)

st.subheader("1 · Sample size")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Rate metric** (e.g. renewal / churn)")
    base = st.number_input("Baseline rate", 0.01, 0.99, 0.11, 0.01)
    mde = st.number_input("Change to detect (absolute)", 0.001, 0.2, 0.01, 0.001, format="%.3f")
    st.metric("Users per arm", f"{sample_size_proportion(base, -mde):,}")
with c2:
    st.markdown("**Mean metric** (watch-minutes per user, 14 days)")
    ab = js("ab_reco.json")
    sd = st.number_input("Std. dev. of minutes", 10.0, 2000.0, float(round(ab["sd_minutes"], 1)))
    lift = st.slider("Relative lift to detect", 0.01, 0.20, 0.04)
    mean = ab["raw"]["control_mean"]
    vr = st.slider("CUPED variance reduction (R²)", 0.0, 0.8, float(round(ab["cuped_variance_reduction"], 2)))
    n0, n1 = sample_size_mean(sd, lift * mean), sample_size_mean(sd, lift * mean, variance_reduction=vr)
    st.metric("Users per arm", f"{n1:,}", delta=f"{n1 - n0:,} vs no CUPED", delta_color="inverse")

st.divider()
st.subheader("2 · Simulated test: hybrid row vs popularity row")
st.markdown("Control = the viewers' real (simulated) next-14-day watch-time; treatment adds a heterogeneous lift. "
            "CUPED uses each viewer's previous 28 days as the covariate.")
c = st.columns(3)
true_lift = c[0].slider("True average lift", 0.0, 0.15, 0.04, 0.01)
n_users = c[1].slider("Viewers in test", 1000, 12000, 6000, 500)
seed = c[2].number_input("Random seed", 0, 999, 0)
if st.button("Run experiment") or "ab_run" not in st.session_state:
    st.session_state["ab_run"] = simulate_reco_ab(data("events"), true_lift, n_users=n_users, seed=int(seed))
r = st.session_state["ab_run"]
fig = go.Figure()
for i, (name, res) in enumerate([("raw difference", r["raw"]), ("CUPED-adjusted", r["cuped"])]):
    fig.add_trace(go.Scatter(x=[res["diff"]], y=[name], mode="markers", marker=dict(size=12),
                             error_x=dict(type="data", symmetric=False, array=[res["ci_high"] - res["diff"]],
                                          arrayminus=[res["diff"] - res["ci_low"]]), showlegend=False))
fig.add_vline(x=0, line_dash="dash", line_color="grey")
fig.update_layout(height=220, margin=dict(t=10, b=10), xaxis_title="extra minutes per viewer (95% CI)")
st.plotly_chart(fig, width="stretch")
cols = st.columns(4)
cols[0].metric("Raw p-value", f"{r['raw']['p_value']:.3f}")
cols[1].metric("CUPED p-value", f"{r['cuped']['p_value']:.3f}")
cols[2].metric("Variance removed", f"{100 * r['cuped_variance_reduction']:.0f}%")
cols[3].metric("SRM p-value", f"{r['srm_p_value']:.2f}", help="< 0.001 would mean the split is broken")

st.divider()
st.subheader("3 · Retention offer: target by uplift, not by risk")
dec = table("ab_retention_deciles.csv")
fig = go.Figure(go.Bar(x=dec["risk_decile"], y=dec["uplift_pp"]))
fig.update_layout(height=300, margin=dict(t=10, b=10), xaxis_title="churn-risk decile (10 = riskiest)",
                  yaxis_title="churn reduction from offer, pp")
st.plotly_chart(fig, width="stretch")
st.dataframe(table("ab_retention_policies.csv").round(1), hide_index=True, width="stretch")
st.caption("Net value per 1,000 test subscribers, assuming a saved viewer stays 6 more periods and the discount "
           "costs ₹25 per renewing offered viewer. Offering everyone wastes discounts on people who would stay.")
