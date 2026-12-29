"""App entry point and navigation.   Run:  streamlit run app/Home.py"""
import streamlit as st

st.set_page_config(page_title="Bangla OTT Data Science", page_icon=":material/live_tv:", layout="wide")

from common import init  # noqa: E402

init()

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/recommend.py", title="Recommendations", icon=":material/movie:"),
    st.Page("views/churn.py", title="Churn", icon=":material/trending_down:"),
    st.Page("views/content.py", title="Content", icon=":material/insights:"),
    st.Page("views/ab_lab.py", title="A/B lab", icon=":material/science:"),
    st.Page("views/ki_dekhbo.py", title="কী দেখব?", icon=":material/chat:"),
]
st.navigation(pages).run()
