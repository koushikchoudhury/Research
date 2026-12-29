import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import footer, js, new_cutoff, page, table, with_meta

import ui
from bangla_ott.data.calendar import festival_frame
from bangla_ott.genai.insights import brief, facts
from bangla_ott.genai.llm import LLM, available_providers
from common import live_enabled, live_note, live_tmdb, live_youtube, provider_index


page("Bangla OTT Data Science", "Recommendations, churn and content analytics for a hoichoi-style streaming platform")

k = js("kpis.json")
ui.kpis([
    ("users", f"{k['active_subscribers']:,}", "active subscribers"),
    ("play", f"{k['monthly_active_viewers']:,}", "viewers, 30 days"),
    ("clock", f"{k['watch_hours_30d'] / 1000:,.1f}k", "hours watched, 30 days"),
    ("repeat", f"{100 * k['monthly_plan_churn_rate']:.1f}%", "monthly churn"),
    ("film", f"{k['titles']}", "titles"),
])

st.subheader("Most watched right now")
top = with_meta(table("content_scorecard.parquet").head(12))
top["cap"] = top["hours"].map(lambda h: f"{h:,.0f} hours")
ui.posters(top, caption_col="cap", score_col="hours", new_after_day=new_cutoff())

if live_enabled():  # hidden until a TMDB or YouTube key is set
    st.subheader("Real buzz (live)")
    tm, tm_status, tm_at = live_tmdb()
    yt, yt_status, yt_at = live_youtube()
    if yt is not None and len(yt):
        st.markdown("**Most trailer views** · live from YouTube")
        y = yt.head(10).copy()
        y["cap"] = y["views"].map(lambda v: f"{v / 1e6:.1f}M views" if v >= 1e6 else f"{v / 1e3:,.0f}k views")
        ui.posters(y, caption_col="cap", score_col="views")
    elif live_note("YouTube", yt_status):
        st.caption(live_note("YouTube", yt_status))
    if tm is not None and len(tm):
        st.markdown("**Top rated** · live from TMDB")
        t = tm[tm["votes"] >= 3].sort_values(["rating", "votes"], ascending=False).head(10).copy()
        t["cap"] = t.apply(lambda r: f"{r.rating:.1f}/10 · {int(r.votes):,} votes", axis=1)
        ui.posters(t, caption_col="cap", score_col="rating")
    elif live_note("TMDB", tm_status):
        st.caption(live_note("TMDB", tm_status))
    stamps = [f"YouTube updated {yt_at}" if yt_at else "", f"TMDB updated {tm_at}" if tm_at else ""]
    if any(stamps):
        st.caption(" · ".join(x for x in stamps if x))

left, right = st.columns([3, 2])
with left:
    st.subheader("Daily viewers")
    daily = table("daily.parquet")
    fig = go.Figure(go.Scatter(x=daily["date"], y=daily["viewers"], fill="tozeroy", mode="lines",
                               line=dict(color=ui.ACCENT, width=1.5), fillcolor="rgba(229,9,20,.18)"))
    fests = [f for f in festival_frame().itertuples() if f.name != "Pre-Puja releases"]
    for i, f in enumerate(fests):
        fig.add_vrect(x0=f.start, x1=f.end + pd.Timedelta(days=1), opacity=0.15, line_width=0, fillcolor="#ffc078")
        fig.add_annotation(x=f.start, y=1.0 + 0.07 * (i % 2), yref="paper", text=f.name,
                           showarrow=False, font=dict(size=11, color="#ffc078"), xanchor="left")
    lo, hi = daily["viewers"].min(), daily["viewers"].max()
    fig.update_layout(height=320, yaxis_title=None, xaxis_title=None, showlegend=False, margin=dict(t=45),
                      yaxis_range=[lo * 0.85, hi * 1.05])
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("Who watches whose stories")
    xb = table("content_cross_border.parquet")
    xb["region_en"] = xb["region"].map(ui.REGION_EN)
    fig = go.Figure([
        go.Bar(y=xb["region_en"], x=xb["india_made_%"], name="Made in India", orientation="h", marker_color="#5fc4ff"),
        go.Bar(y=xb["region_en"], x=xb["bangladesh_made_%"], name="Made in Bangladesh", orientation="h",
               marker_color="#9ff0b8"),
    ])
    fig.update_layout(barmode="stack", height=320, xaxis=dict(ticksuffix="%", range=[0, 100]),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

st.subheader("Inside")
c = st.columns(5)
links = [("views/recommend.py", "Recommendations", ":material/movie:"), ("views/churn.py", "Churn prediction", ":material/trending_down:"),
         ("views/content.py", "Content analytics", ":material/insights:"), ("views/ab_lab.py", "A/B testing", ":material/science:"),
         ("views/ki_dekhbo.py", "কী দেখব? chat", ":material/chat:")]
for col, (path, label, icon) in zip(c, links):
    col.page_link(path, label=label, icon=icon)

with st.expander("Write the weekly brief"):
    provs = available_providers()
    prov = st.selectbox("Writer", provs, index=provider_index(provs))
    if st.button("Write"):
        f = facts(k, table("content_scorecard.parquet"), table("content_acquisition.parquet"),
                  table("content_festival.parquet"), table("content_cross_border.parquet").set_index("region"),
                  table("churn_metrics.csv"))
        with st.spinner("Writing…"):
            text, _ = brief(f, LLM(prov), language="English")
        st.markdown(text)

footer()
