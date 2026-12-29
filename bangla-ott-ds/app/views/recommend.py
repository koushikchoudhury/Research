import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import data, footer, model, new_cutoff, page, table, with_meta

import ui
from bangla_ott.recsys.models import recommend

MODEL_BN = {"popularity": "জনপ্রিয়", "region_popularity": "অঞ্চলের ট্রেন্ড", "item_knn": "Item-KNN", "als": "ALS",
            "bpr_torch": "BPR (PyTorch)", "content": "বাংলা কনটেন্ট", "hybrid": "হাইব্রিড"}
SEG_BN = {"all": "সব দর্শক", "cold_start(<3 titles)": "নতুন দর্শক", "warm(>=3 titles)": "পুরনো দর্শক"}

page("রেকমেন্ডেশন", "কাকে কী দেখাব: সাতটা মডেল, একটা হাইব্রিড")

res = table("recsys_metrics.csv")
seg = st.segmented_control("দর্শক", list(SEG_BN), format_func=SEG_BN.get, default="all", label_visibility="collapsed")
r = res[res["segment"] == (seg or "all")].sort_values("ndcg@10")
colors = [ui.ACCENT if m == "hybrid" else "#4a4a55" for m in r["model"]]
fig = go.Figure(go.Bar(y=r["model"].map(MODEL_BN), x=r["ndcg@10"], orientation="h", marker_color=colors,
                       text=r["ndcg@10"].round(3), textposition="outside"))
fig.update_layout(height=300, xaxis_title="NDCG@10 (পরের ২৮ দিনে যাচাই)", yaxis_title=None)
st.plotly_chart(fig, width="stretch")

st.divider()
users = data("users")
hyb = model("recsys_hybrid.joblib")
n_seen = np.diff(hyb.data.matrix.indptr)
c1, c2 = st.columns([1, 3])
with c1:
    region = st.selectbox("অঞ্চল", sorted(users["region"].unique()), format_func=ui.REGION_BN.get)
    pool = users[(users["region"] == region) & (n_seen[users["user_id"]] >= 3)]["user_id"].to_numpy()
    if len(pool) == 0:
        pool = users[users["region"] == region]["user_id"].to_numpy()
    uid = int(st.selectbox("দর্শক", pool[:300], format_func=lambda u: f"দর্শক #{u}"))
    u = users.loc[uid]
    ui.kpis([("users", ui.REGION_BN[u["region"]], ui.PLAN_BN[u["plan"]]), ("film", str(n_seen[uid]), "টাইটেল দেখেছেন")])
with c2:
    st.markdown("**দেখেছেন**")
    ev = data("events")
    hist = ev[ev["user_id"] == uid].sort_values("ts", ascending=False).drop_duplicates("item_id").head(8)
    ui.posters(with_meta(hist[["item_id"]]))
    st.markdown("**আপনার জন্য**")
    rec = with_meta(recommend(hyb, uid, k=10)[["item_id", "score"]])
    ui.posters(rec, score_col="score", new_after_day=new_cutoff())

with st.expander("কোন মডেল কতটা ভোট দিল"):
    comp = hyb.component_scores(np.array([uid]))
    w = {k: v for k, v in hyb.weights.items() if v > 0}
    contrib = pd.DataFrame({k: comp[k][0][rec["item_id"]] * wt for k, wt in w.items()}, index=rec["title_bn"])
    fig = go.Figure([go.Bar(x=contrib.index, y=contrib[k], name=MODEL_BN.get(k, k)) for k in contrib])
    fig.update_layout(barmode="stack", height=300, legend=dict(orientation="h", y=1.15), yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.subheader("এর মতো আরও")
cat = data("catalog")
labels = dict(zip(cat["item_id"], cat["title_bn"] + " · " + cat["title"]))
item = st.selectbox("টাইটেল", cat["item_id"], format_func=labels.get, label_visibility="collapsed")
sims = hyb.components["content"].similar_items(int(item), k=10)
ui.posters(with_meta(pd.DataFrame({"item_id": sims})))
footer()
