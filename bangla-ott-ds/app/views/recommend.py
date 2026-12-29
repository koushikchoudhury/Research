import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import data, footer, model, new_cutoff, page, table, with_meta

import ui
from bangla_ott.recsys.models import recommend

MODEL_BN = {"popularity": "Popularity", "region_popularity": "Region trending", "item_knn": "Item-KNN", "als": "ALS",
            "bpr_torch": "BPR (PyTorch)", "content": "Bangla content", "hybrid": "Hybrid"}
SEG_BN = {"all": "All viewers", "cold_start(<3 titles)": "New viewers", "warm(>=3 titles)": "Returning viewers"}

page("Recommendations", "What to show whom: seven models and one hybrid")

res = table("recsys_metrics.csv")
seg = st.segmented_control("Viewers", list(SEG_BN), format_func=SEG_BN.get, default="all", label_visibility="collapsed")
r = res[res["segment"] == (seg or "all")].sort_values("ndcg@10")
colors = [ui.ACCENT if m == "hybrid" else "#4a4a55" for m in r["model"]]
fig = go.Figure(go.Bar(y=r["model"].map(MODEL_BN), x=r["ndcg@10"], orientation="h", marker_color=colors,
                       text=r["ndcg@10"].round(3), textposition="outside"))
fig.update_layout(height=300, xaxis_title="NDCG@10 (tested on the next 28 days)", yaxis_title=None)
st.plotly_chart(fig, width="stretch")

st.divider()
users = data("users")
hyb = model("recsys_hybrid.joblib")
n_seen = np.diff(hyb.data.matrix.indptr)
c1, c2 = st.columns([1, 3])
with c1:
    region = st.selectbox("Region", sorted(users["region"].unique()), format_func=ui.REGION_EN.get)
    pool = users[(users["region"] == region) & (n_seen[users["user_id"]] >= 3)]["user_id"].to_numpy()
    if len(pool) == 0:
        pool = users[users["region"] == region]["user_id"].to_numpy()
    uid = int(st.selectbox("Viewer", pool[:300], format_func=lambda u: f"Viewer #{u}"))
    u = users.loc[uid]
    ui.kpis([("users", ui.REGION_EN[u["region"]], f"{u['plan']} plan"), ("film", str(n_seen[uid]), "titles watched")])
with c2:
    st.markdown("**Watched**")
    ev = data("events")
    hist = ev[ev["user_id"] == uid].sort_values("ts", ascending=False).drop_duplicates("item_id").head(8)
    ui.posters(with_meta(hist[["item_id"]]))
    st.markdown("**Recommended**")
    rec = with_meta(recommend(hyb, uid, k=10)[["item_id", "score"]])
    ui.posters(rec, score_col="score", new_after_day=new_cutoff())

with st.expander("How much each model contributed"):
    comp = hyb.component_scores(np.array([uid]))
    w = {k: v for k, v in hyb.weights.items() if v > 0}
    contrib = pd.DataFrame({k: comp[k][0][rec["item_id"]] * wt for k, wt in w.items()}, index=rec["title_bn"])
    fig = go.Figure([go.Bar(x=contrib.index, y=contrib[k], name=MODEL_BN.get(k, k)) for k in contrib])
    fig.update_layout(barmode="stack", height=300, legend=dict(orientation="h", y=1.15), yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("More like this")
cat = data("catalog")
labels = dict(zip(cat["item_id"], cat["title_bn"] + " · " + cat["title"]))
item = st.selectbox("Title", cat["item_id"], format_func=labels.get, label_visibility="collapsed")
sims = hyb.components["content"].similar_items(int(item), k=10)
ui.posters(with_meta(pd.DataFrame({"item_id": sims})))
footer()
