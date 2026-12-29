import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import data, footer, model, new_cutoff, page, table, with_meta

import ui

FEST_BN = {"Durga Puja": "দুর্গাপূজা", "Pre-Puja releases": "পুজোর রিলিজ", "Kali Puja / Diwali": "কালীপূজা",
           "Winter holidays": "শীতের ছুটি", "Eid al-Fitr": "ঈদুল ফিতর", "Pohela Boishakh": "পয়লা বৈশাখ",
           "Eid al-Adha": "ঈদুল আজহা"}
DAY_BN = {"Mon": "সোম", "Tue": "মঙ্গল", "Wed": "বুধ", "Thu": "বৃহঃ", "Fri": "শুক্র", "Sat": "শনি", "Sun": "রবি"}

page("কনটেন্ট অ্যানালিটিক্স", "কোন গল্প চলছে, কোনটা গ্রাহক আনছে, কখন মানুষ দেখে")

t1, t2, t3, t4, t5 = st.tabs(["টাইটেল", "নতুন গ্রাহক", "ট্রেন্ড ও উৎসব", "কখন দেখে", "কনটেন্ট ম্যাপ"])

with t1:
    sc = with_meta(table("content_scorecard.parquet"))
    f1, f2 = st.columns(2)
    origin = f1.segmented_control("দেশ", ["IN", "BD"], selection_mode="multi", default=["IN", "BD"],
                                  format_func={"IN": "কলকাতা", "BD": "বাংলাদেশ"}.get)
    kind = f2.segmented_control("ধরন", ["series", "film"], selection_mode="multi", default=["series", "film"],
                                format_func={"series": "সিরিজ", "film": "সিনেমা"}.get)
    f = sc[sc["origin"].isin(origin or ["IN", "BD"]) & sc["kind"].isin(kind or ["series", "film"])].head(15)
    f["cap"] = f["hours"].map(lambda h: f"{h:,.0f} ঘণ্টা")
    ui.posters(f, caption_col="cap", score_col="hours", grid=True, new_after_day=new_cutoff())
    st.subheader("শুরু বনাম শেষ")
    s = sc[sc["kind"] == "series"]
    fig = px.scatter(s, x="ep1_completion", y="finish_rate", size="viewers", color="origin", hover_name="title_bn",
                     color_discrete_map={"IN": "#5fc4ff", "BD": "#9ff0b8"},
                     labels={"ep1_completion": "প্রথম পর্ব শেষ করেছেন", "finish_rate": "পুরো সিরিজ শেষ করেছেন"})
    fig.update_layout(height=380, legend_title=None, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

with t2:
    st.subheader("যে টাইটেল দিয়ে নতুন গ্রাহক শুরু করেন")
    acq = with_meta(table("content_acquisition.parquet").head(10))
    acq["cap"] = acq["new_subscribers_first_title"].map(lambda n: f"{n} নতুন গ্রাহক")
    ui.posters(acq, caption_col="cap", score_col="new_subscribers_first_title")
    st.subheader("দর্শকরা কি বেশি রিনিউ করেন?")
    rl = table("content_retention_lift.parquet")
    both = pd.concat([rl.head(8), rl.tail(8)]).merge(data("catalog")[["item_id", "title_bn"]], on="item_id")
    both = both.sort_values("lift_pp")
    fig = go.Figure(go.Bar(x=both["lift_pp"], y=both["title_bn"], orientation="h",
                           marker_color=[ui.ACCENT if v < 0 else "#9ff0b8" for v in both["lift_pp"]]))
    fig.update_layout(height=460, xaxis_title="রিনিউ হার, একই ধরনের দর্শকের তুলনায় (পয়েন্ট)", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

with t3:
    gt = table("content_genre_trends.parquet")
    reg = st.segmented_control("অঞ্চল", sorted(gt["region"].unique()), default="kolkata", format_func=ui.REGION_BN.get)
    g = gt[gt["region"] == (reg or "kolkata")].copy()
    g["genre_bn"] = g["primary_genre"].map(ui.GENRE_BN)
    fig = px.area(g, x="period", y="share", color="genre_bn",
                  color_discrete_map={ui.GENRE_BN[k]: v[2] for k, v in ui.PALETTE.items()})
    fig.update_layout(height=360, legend_title=None, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    fe = table("content_festival.parquet")
    fe = fe[fe["festival"] != "Pre-Puja releases"].copy()
    fe["fest_bn"] = fe["festival"].map(FEST_BN)
    fe["region_bn"] = fe["region"].map(ui.REGION_BN)
    fig = px.bar(fe, x="fest_bn", y="minutes_per_day_change_pct", color="region_bn", barmode="group")
    fig.update_layout(height=340, legend_title=None, xaxis_title=None, yaxis_title="দেখা কমল / বাড়ল", yaxis_ticksuffix="%")
    st.plotly_chart(fig, width="stretch")

with t4:
    hm = table("content_daypart.parquet").set_index("weekday")
    hm.index = hm.index.map(DAY_BN)
    fig = px.imshow(hm, aspect="auto", color_continuous_scale=["#14141a", "#5a0a12", ui.ACCENT, "#ffc078"],
                    labels={"x": "ঘণ্টা", "y": "", "color": "%"})
    fig.update_layout(height=380, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    rd = table("content_release_decay.parquet")
    rd["kind_bn"] = rd["kind"].map({"series": "সিরিজ", "film": "সিনেমা"})
    fig = px.line(rd, x="since", y="avg_daily_viewers", color="kind_bn",
                  color_discrete_sequence=[ui.ACCENT, "#5fc4ff"])
    fig.update_layout(height=300, legend_title=None, xaxis_title="রিলিজের পর দিন", yaxis_title="রোজের দর্শক")
    st.plotly_chart(fig, width="stretch")

with t5:
    cm = table("content_map.parquet")
    cm["genre_bn"] = cm["primary_genre"].map(ui.GENRE_BN)
    fig = px.scatter(cm, x="x", y="y", color="genre_bn", hover_name="title_bn", symbol="origin",
                     color_discrete_map={ui.GENRE_BN[k]: v[2] for k, v in ui.PALETTE.items()})
    fig.update_traces(marker=dict(size=9, opacity=.85))
    fig.update_layout(height=460, legend_title=None, xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, width="stretch")
    q = st.text_input("খোঁজো", "পুরনো বাড়িতে ভূতের গল্প", label_visibility="collapsed",
                      placeholder="বাংলা, Banglish বা English-এ লেখো")
    content = model("recsys_hybrid.joblib").components["content"]
    top, sims = content.embedder.search(q, content.item_vecs, k=10)
    ui.posters(with_meta(pd.DataFrame({"item_id": top, "sim": sims})), score_col="sim")
footer()
