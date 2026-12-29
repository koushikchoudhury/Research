import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import (data, footer, live_enabled, live_note, live_tmdb, live_youtube, model, new_cutoff, page,
                    table, with_meta)

import ui

GENRE = {k: ui.GENRE_EN.get(k, k) for k in ui.PALETTE}

page("Content analytics", "What people watch, what brings them in, and when they watch")

names = ["Titles", "Acquisition & retention", "Trends & festivals", "When people watch", "Content map"]
if live_enabled():  # the live tab appears only once a TMDB or YouTube key is set
    names.append("Real buzz (live)")
tabs = st.tabs(names)
t1, t2, t3, t4, t5 = tabs[:5]

with t1:
    sc = with_meta(table("content_scorecard.parquet"))
    f1, f2 = st.columns(2)
    origin = f1.segmented_control("Made in", ["IN", "BD"], selection_mode="multi", default=["IN", "BD"],
                                  format_func={"IN": "Kolkata", "BD": "Bangladesh"}.get)
    kind = f2.segmented_control("Format", ["series", "film"], selection_mode="multi", default=["series", "film"],
                                format_func={"series": "Series", "film": "Film"}.get)
    f = sc[sc["origin"].isin(origin or ["IN", "BD"]) & sc["kind"].isin(kind or ["series", "film"])].head(15)
    f["cap"] = f["hours"].map(lambda h: f"{h:,.0f} hours")
    ui.posters(f, caption_col="cap", score_col="hours", grid=True, new_after_day=new_cutoff())
    st.subheader("Hook vs pay-off")
    s = sc[sc["kind"] == "series"]
    fig = px.scatter(s, x="ep1_completion", y="finish_rate", size="viewers", color="origin", hover_name="title",
                     color_discrete_map={"IN": "#5fc4ff", "BD": "#9ff0b8"},
                     labels={"ep1_completion": "finished episode 1", "finish_rate": "finished the series", "origin": "made in"})
    fig.update_layout(height=380, legend_title=None, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

with t2:
    st.subheader("First title watched by new subscribers")
    acq = with_meta(table("content_acquisition.parquet").head(10))
    acq["cap"] = acq["new_subscribers_first_title"].map(lambda n: f"{n} new subscribers")
    ui.posters(acq, caption_col="cap", score_col="new_subscribers_first_title")
    st.subheader("Do a title's viewers renew more?")
    rl = table("content_retention_lift.parquet")
    both = pd.concat([rl.head(8), rl.tail(8)]).merge(data("catalog")[["item_id", "title_bn"]], on="item_id")
    both = both.sort_values("lift_pp")
    fig = go.Figure(go.Bar(x=both["lift_pp"], y=both["title_bn"], orientation="h",
                           marker_color=[ui.ACCENT if v < 0 else "#9ff0b8" for v in both["lift_pp"]]))
    fig.update_layout(height=460, xaxis_title="renewal rate vs similar viewers (points)", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

with t3:
    gt = table("content_genre_trends.parquet")
    reg = st.segmented_control("Region", sorted(gt["region"].unique()), default="kolkata", format_func=ui.REGION_EN.get)
    g = gt[gt["region"] == (reg or "kolkata")].copy()
    g["genre_bn"] = g["primary_genre"].map(GENRE)
    fig = px.area(g, x="period", y="share", color="genre_bn",
                  color_discrete_map={GENRE[k]: v[2] for k, v in ui.PALETTE.items()})
    fig.update_layout(height=360, legend_title=None, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    fe = table("content_festival.parquet")
    fe = fe[fe["festival"] != "Pre-Puja releases"].copy()
    fe["fest_bn"] = fe["festival"]
    fe["region_bn"] = fe["region"].map(ui.REGION_EN)
    fig = px.bar(fe, x="fest_bn", y="minutes_per_day_change_pct", color="region_bn", barmode="group")
    fig.update_layout(height=340, legend_title=None, xaxis_title=None, yaxis_title="daily watch-time change", yaxis_ticksuffix="%")
    st.plotly_chart(fig, width="stretch")

with t4:
    hm = table("content_daypart.parquet").set_index("weekday")
    fig = px.imshow(hm, aspect="auto", color_continuous_scale=["#14141a", "#5a0a12", ui.ACCENT, "#ffc078"],
                    labels={"x": "hour", "y": "", "color": "%"})
    fig.update_layout(height=380, coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")
    rd = table("content_release_decay.parquet")
    rd["kind_bn"] = rd["kind"].map({"series": "Series", "film": "Film"})
    fig = px.line(rd, x="since", y="avg_daily_viewers", color="kind_bn",
                  color_discrete_sequence=[ui.ACCENT, "#5fc4ff"])
    fig.update_layout(height=300, legend_title=None, xaxis_title="days since release", yaxis_title="daily viewers")
    st.plotly_chart(fig, width="stretch")

with t5:
    cm = table("content_map.parquet")
    cm["genre_bn"] = cm["primary_genre"].map(GENRE)
    fig = px.scatter(cm, x="x", y="y", color="genre_bn", hover_name="title", symbol="origin",
                     color_discrete_map={GENRE[k]: v[2] for k, v in ui.PALETTE.items()})
    fig.update_traces(marker=dict(size=9, opacity=.85))
    fig.update_layout(height=460, legend_title=None, xaxis=dict(visible=False), yaxis=dict(visible=False))
    st.plotly_chart(fig, width="stretch")
    q = st.text_input("Search", "পুরনো বাড়িতে ভূতের গল্প", label_visibility="collapsed",
                      placeholder="Search in Bangla, Banglish or English")
    content = model("recsys_hybrid.joblib").components["content"]
    top, sims = content.embedder.search(q, content.item_vecs, k=10)
    ui.posters(with_meta(pd.DataFrame({"item_id": top, "sim": sims})), score_col="sim")
if live_enabled():
    with tabs[5]:
        yt, yt_status, yt_at = live_youtube()
        tm, tm_status, tm_at = live_tmdb()
        if yt is not None and len(yt):
            st.subheader("Trailer views · YouTube")
            y = yt.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=y["views"], y=y["title"], orientation="h",
                                   marker_color=[ui.ACCENT if o == "IN" else "#9ff0b8" for o in y["origin"]],
                                   customdata=y[["video_title", "likes"]],
                                   hovertemplate="%{customdata[0]}<br>%{x:,} views · %{customdata[1]:,} likes<extra></extra>"))
            fig.update_layout(height=460, xaxis_title="views of the most-viewed trailer", yaxis_title=None)
            st.plotly_chart(fig, width="stretch")
            fig = px.scatter(yt, x="views", y="likes", size="comments", color="origin", hover_name="title",
                             log_x=True, log_y=True, color_discrete_map={"IN": ui.ACCENT, "BD": "#9ff0b8"},
                             labels={"views": "trailer views", "likes": "likes", "origin": "made in"})
            fig.update_layout(height=360)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Live from YouTube Data API · official hoichoi channels · updated {yt_at}")
        elif live_note("YouTube", yt_status):
            st.caption(live_note("YouTube", yt_status))
        if tm is not None and len(tm):
            st.subheader("Ratings and popularity · TMDB")
            t = tm.sort_values("popularity", ascending=False).copy()
            t["cap"] = t.apply(lambda r: f"{r.rating:.1f}/10 · {int(r.votes):,} votes", axis=1)
            ui.posters(t.head(15), caption_col="cap", score_col="popularity", grid=True)
            fig = px.scatter(t[t["votes"] > 0], x="votes", y="rating", size="popularity", color="origin",
                             hover_name="title", log_x=True, color_discrete_map={"IN": ui.ACCENT, "BD": "#9ff0b8"},
                             labels={"votes": "TMDB votes", "rating": "TMDB rating", "origin": "made in"})
            fig.update_layout(height=360)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Live from TMDB · updated {tm_at} · This product uses the TMDB API but is not endorsed or "
                       "certified by TMDB.")
        elif live_note("TMDB", tm_status):
            st.caption(live_note("TMDB", tm_status))
footer()
