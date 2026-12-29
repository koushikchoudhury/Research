import plotly.graph_objects as go
import streamlit as st
from common import footer, model, page, table

import ui
from bangla_ott.churn.model import explain_row

FEAT_BN = {
    "completion_rate_28d": "শেষ করার হার", "minutes_28d": "২৮ দিনে মিনিট", "tenure_days": "কতদিনের গ্রাহক",
    "channel": "কোথা থেকে এসেছেন", "n_prior_periods": "আগের রিনিউ", "genre_entropy_28d": "জনরার বৈচিত্র্য",
    "days_since_last_watch": "শেষ দেখার পর দিন", "minutes_prev_28d": "আগের ২৮ দিনে মিনিট",
    "abandoned_titles_28d": "মাঝপথে ছাড়া টাইটেল", "bd_content_share_28d": "বাংলাদেশি কনটেন্ট",
    "plan": "প্ল্যান", "region": "অঞ্চল", "active_days_28d": "সক্রিয় দিন", "plays_28d": "প্লে",
    "distinct_titles_28d": "আলাদা টাইটেল", "minutes_7d": "৭ দিনে মিনিট", "series_in_progress": "সিরিজ চলছে",
    "trend_ratio": "দেখার ট্রেন্ড", "device": "ডিভাইস", "age_band": "বয়স", "price": "দাম",
    "new_release_share_28d": "নতুন রিলিজ", "autoplay_share_28d": "অটোপ্লে", "tv_share_28d": "টিভিতে দেখা",
    "finished_series_28d": "শেষ করা সিরিজ", "is_winback": "ফিরে আসা গ্রাহক",
}

page("চার্ন প্রেডিকশন", "রিনিউয়ের ৭ দিন আগে জানা যায় কে চলে যেতে পারেন")

m = table("churn_metrics.csv").set_index("model")
dec = table("churn_deciles.csv")
ui.kpis([
    ("target", f"{m.loc['logistic', 'roc_auc']:.2f}", "ROC-AUC"),
    ("trend", f"{m.loc['logistic', 'lift@10%']:.1f}×", "ঝুঁকির শীর্ষ ১০%-এ চার্ন"),
    ("repeat", f"{100 * m.loc['logistic', 'base_rate']:.0f}%", "গড় চার্ন"),
    ("alert", f"₹{dec.iloc[0]['revenue_at_risk'] / 1000:,.0f}k", "শীর্ষ ঝুঁকিতে রাজস্ব"),
])

c1, c2 = st.columns(2)
with c1:
    st.subheader("ঝুঁকির ধাপে চার্ন")
    d = dec.sort_values("risk_decile")
    fig = go.Figure([
        go.Bar(x=d["risk_decile"], y=100 * d["actual"], name="আসল", marker_color=ui.ACCENT),
        go.Scatter(x=d["risk_decile"], y=100 * d["predicted"], name="মডেলের অনুমান", mode="lines+markers",
                   line=dict(color="#ffc078", width=3)),
    ])
    fig.update_layout(height=330, xaxis=dict(title="ঝুঁকির ধাপ (১০ = সবচেয়ে বেশি)", dtick=1),
                      yaxis=dict(ticksuffix="%"), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
with c2:
    st.subheader("চার্নের মূল কারণ")
    imp = table("churn_importance.csv").head(8).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"].map(lambda f: FEAT_BN.get(f, f)), orientation="h",
                           marker_color="#5fc4ff"))
    fig.update_layout(height=330, xaxis_title="গুরুত্ব", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("একজন গ্রাহক")
feat = table("churn_features.parquet")
scored = table("churn_test_scored.parquet").sort_values("p_gbm", ascending=False).head(150)
pid = st.selectbox("ঝুঁকিতে থাকা গ্রাহক", scored["period_id"],
                   format_func=lambda p: f"দর্শক #{int(scored.set_index('period_id').at[p, 'user_id'])}")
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
    st.caption("আসলে: " + ("চলে গেছেন" if int(row["churned"].iloc[0]) else "রিনিউ করেছেন"))
with g2:
    ex = explain_row(model("churn_models.joblib")["logistic"], row).iloc[::-1]
    names = ex["feature"].str.replace("num__", "").str.replace("cat__", "")
    names = names.map(lambda f: next((v for k, v in FEAT_BN.items() if f.startswith(k)), f))
    fig = go.Figure(go.Bar(x=ex["contribution"], y=names, orientation="h",
                           marker_color=[ui.ACCENT if v > 0 else "#9ff0b8" for v in ex["contribution"]]))
    fig.update_layout(height=260, xaxis_title="← রিনিউয়ের দিকে · চার্নের দিকে →", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
footer()
