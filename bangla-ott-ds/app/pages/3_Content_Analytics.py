import plotly.express as px
import streamlit as st
from common import DISCLAIMER, data, model, setup, table

setup("Content analytics", "📊")
st.title("📊 Content analytics")
st.caption(DISCLAIMER)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Title scorecard", "Acquisition & retention", "Trends & festivals",
                                         "When people watch", "Content map & Bangla search"])

with tab1:
    sc = table("content_scorecard.parquet")
    c = st.columns(3)
    origin = c[0].multiselect("Made in", ["IN", "BD"], default=["IN", "BD"])
    kind = c[1].multiselect("Format", ["series", "film"], default=["series", "film"])
    real_only = c[2].toggle("Real titles only", value=False)
    f = sc[sc["origin"].isin(origin) & sc["kind"].isin(kind)]
    if real_only:
        f = f[~f["is_synthetic"]]
    st.dataframe(f[["title", "title_bn", "kind", "origin", "genres", "viewers", "hours", "hours_per_viewer",
                    "ep1_completion", "finish_rate", "binge_rate", "released_in_window"]].round(3),
                 hide_index=True, width="stretch", height=420)
    fig = px.scatter(f[f["kind"] == "series"], x="ep1_completion", y="finish_rate", size="viewers",
                     color="origin", hover_name="title", labels={"ep1_completion": "episode-1 completion",
                                                                  "finish_rate": "share of starters who finish"})
    fig.update_layout(height=380, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Top-right = strong hook and strong pay-off. High episode-1 but low finish = the show loses people mid-season.")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("First title watched by new subscribers")
        st.dataframe(table("content_acquisition.parquet")[["title", "title_bn", "origin", "primary_genre",
                                                            "new_subscribers_first_title", "share"]].round(3),
                     hide_index=True, width="stretch")
    with c2:
        st.subheader("Renewal lift of a title's viewers")
        rl = table("content_retention_lift.parquet")
        st.dataframe(rl[["title", "origin", "primary_genre", "viewer_periods", "renewal_rate", "expected_rate", "lift_pp"]]
                     .round(3), hide_index=True, width="stretch", height=380)
        st.caption("Compared with viewers of the same region, plan and engagement decile. Associational, not causal.")

with tab3:
    gt = table("content_genre_trends.parquet")
    reg = st.selectbox("Region", sorted(gt["region"].unique()))
    fig = px.area(gt[gt["region"] == reg], x="period", y="share", color="primary_genre",
                  labels={"share": "share of watch-time", "period": ""})
    fig.update_layout(height=380, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Festival effect (vs the 4 weeks before)")
    fe = table("content_festival.parquet")
    fig = px.bar(fe, x="festival", y="minutes_per_day_change_pct", color="region", barmode="group",
                 labels={"minutes_per_day_change_pct": "daily watch-minutes change, %"})
    fig.update_layout(height=380, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Durga Puja days dip in Bengal (people are out pandal-hopping) after a pre-Puja release surge; "
               "Eid lifts Bangladesh and the diaspora.")
    st.subheader("How fast new releases fade")
    rd = table("content_release_decay.parquet")
    fig = px.line(rd, x="since", y="avg_daily_viewers", color="kind",
                  labels={"since": "days since release", "avg_daily_viewers": "avg daily viewers per title"})
    fig.update_layout(height=320, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")

with tab4:
    hm = table("content_daypart.parquet").set_index("weekday")
    fig = px.imshow(hm, aspect="auto", labels={"x": "hour", "y": "", "color": "% of minutes"},
                    color_continuous_scale="Viridis")
    fig.update_layout(height=360, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Prime time is 9-11 pm every day; weekends add daytime viewing. Release new episodes before 8 pm.")

with tab5:
    cm = table("content_map.parquet")
    color = st.radio("Colour by", ["primary_genre", "origin", "cluster"], horizontal=True)
    fig = px.scatter(cm, x="x", y="y", color=cm[color].astype(str), hover_name="title",
                     hover_data=["title_bn", "genres"], symbol="kind")
    fig.update_layout(height=480, margin=dict(t=10, b=10), xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Search the catalogue in Bangla, Banglish or English")
    q = st.text_input("Query", "পুরনো বাড়িতে ভূতের গল্প")
    hyb = model("recsys_hybrid.joblib")
    content = hyb.components["content"]
    top, sims = content.embedder.search(q, content.item_vecs, k=8)
    cat = data("catalog")
    out = cat.iloc[top][["title", "title_bn", "genres", "origin", "description_bn"]].assign(similarity=sims.round(3))
    st.dataframe(out, hide_index=True, width="stretch")
