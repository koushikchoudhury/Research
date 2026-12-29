"""App entry point and navigation.   Run:  streamlit run app/Home.py"""
import streamlit as st

st.set_page_config(page_title="বাংলা OTT ডেটা সায়েন্স", page_icon=":material/live_tv:", layout="wide")

from common import init  # noqa: E402

init()

pages = [
    st.Page("views/overview.py", title="ওভারভিউ", icon=":material/dashboard:", default=True),
    st.Page("views/recommend.py", title="রেকমেন্ডেশন", icon=":material/movie:"),
    st.Page("views/churn.py", title="চার্ন", icon=":material/trending_down:"),
    st.Page("views/content.py", title="কনটেন্ট", icon=":material/insights:"),
    st.Page("views/ab_lab.py", title="A/B ল্যাব", icon=":material/science:"),
    st.Page("views/ki_dekhbo.py", title="কী দেখব?", icon=":material/chat:"),
]
st.navigation(pages).run()
