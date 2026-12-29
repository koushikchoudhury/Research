import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import footer, js, new_cutoff, page, table, with_meta

import ui
from bangla_ott.data.calendar import festival_frame
from bangla_ott.genai.insights import brief, facts
from bangla_ott.genai.llm import LLM, available_providers
from common import provider_index

FEST_BN = {"Durga Puja": "দুর্গাপূজা", "Pre-Puja releases": "পুজোর রিলিজ", "Kali Puja / Diwali": "কালীপূজা",
           "Winter holidays": "শীতের ছুটি", "Eid al-Fitr": "ঈদুল ফিতর", "Pohela Boishakh": "পয়লা বৈশাখ",
           "Eid al-Adha": "ঈদুল আজহা"}

page("বাংলা OTT ডেটা সায়েন্স", "হইচই-ধাঁচের প্ল্যাটফর্মে রেকমেন্ডেশন, চার্ন আর কনটেন্ট অ্যানালিটিক্স")

k = js("kpis.json")
ui.kpis([
    ("users", f"{k['active_subscribers']:,}", "সক্রিয় গ্রাহক"),
    ("play", f"{k['monthly_active_viewers']:,}", "৩০ দিনে দর্শক"),
    ("clock", f"{k['watch_hours_30d'] / 1000:,.1f}k", "৩০ দিনে ঘণ্টা দেখা"),
    ("repeat", f"{100 * k['monthly_plan_churn_rate']:.1f}%", "মাসিক চার্ন"),
    ("film", f"{k['titles']}", "টাইটেল"),
])

st.subheader("এখন সবচেয়ে বেশি দেখা হচ্ছে")
top = with_meta(table("content_scorecard.parquet").head(12))
top["cap"] = top["hours"].map(lambda h: f"{h:,.0f} ঘণ্টা")
ui.posters(top, caption_col="cap", score_col="hours", new_after_day=new_cutoff())

left, right = st.columns([3, 2])
with left:
    st.subheader("রোজের দর্শক")
    daily = table("daily.parquet")
    fig = go.Figure(go.Scatter(x=daily["date"], y=daily["viewers"], fill="tozeroy", mode="lines",
                               line=dict(color=ui.ACCENT, width=1.5), fillcolor="rgba(229,9,20,.18)"))
    fests = [f for f in festival_frame().itertuples() if f.name != "Pre-Puja releases"]
    for i, f in enumerate(fests):
        fig.add_vrect(x0=f.start, x1=f.end + pd.Timedelta(days=1), opacity=0.15, line_width=0, fillcolor="#ffc078")
        fig.add_annotation(x=f.start, y=1.0 + 0.07 * (i % 2), yref="paper", text=FEST_BN.get(f.name, f.name),
                           showarrow=False, font=dict(size=11, color="#ffc078"), xanchor="left")
    lo, hi = daily["viewers"].min(), daily["viewers"].max()
    fig.update_layout(height=320, yaxis_title=None, xaxis_title=None, showlegend=False, margin=dict(t=45),
                      yaxis_range=[lo * 0.85, hi * 1.05])
    st.plotly_chart(fig, width="stretch")
with right:
    st.subheader("কে কার গল্প দেখে")
    xb = table("content_cross_border.parquet")
    xb["region_bn"] = xb["region"].map(ui.REGION_BN)
    fig = go.Figure([
        go.Bar(y=xb["region_bn"], x=xb["india_made_%"], name="ভারতের তৈরি", orientation="h", marker_color="#5fc4ff"),
        go.Bar(y=xb["region_bn"], x=xb["bangladesh_made_%"], name="বাংলাদেশের তৈরি", orientation="h",
               marker_color="#9ff0b8"),
    ])
    fig.update_layout(barmode="stack", height=320, xaxis=dict(ticksuffix="%", range=[0, 100]),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

st.subheader("ভেতরে কী আছে")
c = st.columns(5)
links = [("views/recommend.py", "রেকমেন্ডেশন", ":material/movie:"), ("views/churn.py", "চার্ন প্রেডিকশন", ":material/trending_down:"),
         ("views/content.py", "কনটেন্ট অ্যানালিটিক্স", ":material/insights:"), ("views/ab_lab.py", "A/B টেস্ট", ":material/science:"),
         ("views/ki_dekhbo.py", "কী দেখব? চ্যাট", ":material/chat:")]
for col, (path, label, icon) in zip(c, links):
    col.page_link(path, label=label, icon=icon)

with st.expander("সাপ্তাহিক রিপোর্ট লিখে দাও"):
    provs = available_providers()
    prov = st.selectbox("লেখক", provs, index=provider_index(provs))
    if st.button("লেখো"):
        f = facts(k, table("content_scorecard.parquet"), table("content_acquisition.parquet"),
                  table("content_festival.parquet"), table("content_cross_border.parquet").set_index("region"),
                  table("churn_metrics.csv"))
        with st.spinner("লিখছি…"):
            text, _ = brief(f, LLM(prov), language="Bengali")
        st.markdown(text)

footer()
