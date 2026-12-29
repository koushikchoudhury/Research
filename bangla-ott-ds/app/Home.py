"""Overview page.  Run:  streamlit run app/Home.py"""
import pandas as pd
import plotly.express as px
import streamlit as st
from common import DISCLAIMER, js, provider_index, setup, table

from bangla_ott.data.calendar import festival_frame
from bangla_ott.genai.insights import brief, facts
from bangla_ott.genai.llm import LLM, available_providers

setup("Overview", "📺")
st.title("📺 Bengali OTT data science: হইচই-style platform")
st.caption(DISCLAIMER)

k = js("kpis.json")
c = st.columns(5)
c[0].metric("Active subscribers", f"{k['active_subscribers']:,}")
c[1].metric("Viewers, last 30 days", f"{k['monthly_active_viewers']:,}")
c[2].metric("Watch-hours, 30 days", f"{k['watch_hours_30d']:,.0f}")
c[3].metric("Hours per viewer", f"{k['hours_per_viewer_30d']:.1f}")
c[4].metric("Monthly-plan churn / renewal", f"{100 * k['monthly_plan_churn_rate']:.1f}%")

st.subheader("Daily viewers, with festivals")
daily = table("daily.parquet")
fig = px.line(daily, x="date", y="viewers", labels={"viewers": "distinct viewers", "date": ""})
for f in festival_frame().itertuples():
    fig.add_vrect(x0=f.start, x1=f.end + pd.Timedelta(days=1), opacity=0.12, line_width=0,
                  annotation_text=f.name, annotation_position="top left", annotation_font_size=10)
fig.update_layout(height=360, margin=dict(t=30, b=10))
st.plotly_chart(fig, width="stretch")

left, right = st.columns([1, 1])
with left:
    st.subheader("Who watches whose shows?")
    st.dataframe(table("content_cross_border.parquet"), hide_index=True, width="stretch")
    st.caption("Share of each region's watch-time going to India-made vs Bangladesh-made titles.")
with right:
    st.subheader("Top titles by watch-hours")
    sc = table("content_scorecard.parquet").head(10)
    st.dataframe(sc[["title", "title_bn", "origin", "kind", "viewers", "hours", "finish_rate"]].round(2),
                 hide_index=True, width="stretch")

st.subheader("📝 Weekly brief")
provs = available_providers()
prov = st.selectbox("Writer", provs, index=provider_index(provs), help="'none' = template; others need a key or a local Ollama")
lang = st.radio("Language", ["English", "Bengali"], horizontal=True)
if st.button("Write brief"):
    f = facts(k, table("content_scorecard.parquet"), table("content_acquisition.parquet"),
              table("content_festival.parquet"), table("content_cross_border.parquet").set_index("region"),
              table("churn_metrics.csv"))
    text, used = brief(f, LLM(prov), language=lang)
    st.markdown(text)
    st.caption("Written by " + (f"{prov} from computed facts" if used else "template"))

with st.expander("What is in this project?"):
    st.markdown("""
* **Recommendations**: popularity, region-aware trending, item-KNN, implicit ALS, PyTorch BPR,
  Bangla text embeddings and a tuned hybrid, evaluated on a time split (recall/NDCG@10, coverage, novelty,
  Bangladesh-content share).
* **Churn**: features 7 days before each renewal, logistic regression + gradient boosting, calibration,
  lift, risk deciles, per-subscriber explanations.
* **Content analytics**: title scorecard, acquisition titles, retention lift, genre trends by region,
  festival effects, daypart heatmap, release decay, content map from Bangla embeddings.
* **A/B lab**: power and sample size, CUPED, SRM check, bootstrap, retention-offer uplift targeting.
* **Ki dekhbo?**: grounded recommendation chat in Bangla / Banglish / English with an LLM switch.
""")
summary = js("summary.json")
st.caption(f"Simulation: {summary['n_users']:,} viewers · {summary['n_titles']} titles · {summary['n_plays']:,} plays")
