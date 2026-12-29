import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from common import DISCLAIMER, data, model, setup, table

from bangla_ott.recsys.models import recommend

setup("Recommendations", "🎬")
st.title("🎬 Recommendations")
st.caption(DISCLAIMER)

res = table("recsys_metrics.csv")
st.subheader("Offline evaluation (train on 11 months, test on the next 28 days)")
seg = st.radio("Viewer segment", res["segment"].unique().tolist(), horizontal=True)
r = res[res["segment"] == seg].sort_values("ndcg@10")
c1, c2 = st.columns([3, 2])
with c1:
    fig = px.bar(r, x="ndcg@10", y="model", orientation="h", text=r["ndcg@10"].round(3))
    fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis_title="")
    st.plotly_chart(fig, width="stretch")
with c2:
    st.dataframe(r[["model", "recall@10", "ndcg@10", "hit@10", "coverage", "bd_content_share_for_bd_users"]]
                 .sort_values("ndcg@10", ascending=False).round(3), hide_index=True, width="stretch")
st.caption("Coverage = share of the catalogue that appears in anyone's top-10. "
           "Last column = how much Bangladeshi content Bangladesh viewers are shown.")

st.divider()
st.subheader("Try it on a viewer")
hyb = model("recsys_hybrid.joblib")
users = data("users")
events = data("events")
cat = data("catalog")
region = st.selectbox("Region", ["any"] + sorted(users["region"].unique()))
pool = users if region == "any" else users[users["region"] == region]
n_seen = np.diff(hyb.data.matrix.indptr)
uid = st.number_input("Viewer id", min_value=0, max_value=int(users["user_id"].max()),
                      value=int(pool["user_id"].iloc[0]), step=1)
u = users.loc[uid]
st.write(f"**Region:** {u['region']} · **plan:** {u['plan']} · **device:** {u['device']} · "
         f"**titles watched:** {n_seen[uid]}" + (" · _cold-start viewer_" if n_seen[uid] < 3 else ""))

left, right = st.columns(2)
with left:
    st.markdown("**Recently watched**")
    h = (events[events["user_id"] == uid].sort_values("ts", ascending=False)
         .drop_duplicates("item_id").head(10).merge(cat[["item_id", "title", "title_bn", "genres", "origin"]], on="item_id"))
    st.dataframe(h[["title", "title_bn", "genres", "origin"]], hide_index=True, width="stretch")
with right:
    st.markdown("**Hybrid recommendations**")
    rec = recommend(hyb, uid, k=10)
    st.dataframe(rec[["title", "title_bn", "genres", "origin", "kind"]], hide_index=True, width="stretch")

with st.expander("Why? Component scores for these titles"):
    comp = hyb.component_scores(np.array([uid]))
    st.dataframe(pd.DataFrame({k: v[0][rec["item_id"]] for k, v in comp.items()}, index=rec["title"]).round(2),
                 width="stretch")
    st.caption(f"Blend weights: {hyb.weights}. Cold-start viewers use {hyb.cold_weights}.")

st.divider()
st.subheader("More like this (Bangla text embeddings)")
labels = {r.item_id: f"{r.title} · {r.title_bn}" for r in cat.itertuples()}
item = st.selectbox("Title", cat["item_id"], format_func=labels.get, index=0)
content = hyb.components["content"]
sims = content.similar_items(int(item), k=8)
st.dataframe(cat.iloc[sims][["title", "title_bn", "genres", "origin", "description_bn"]], hide_index=True,
             width="stretch")
