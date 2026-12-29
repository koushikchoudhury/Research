import streamlit as st
from common import DISCLAIMER, data, model, provider_index, setup

from bangla_ott.genai.assistant import WatchAssistant
from bangla_ott.genai.llm import LLM, available_providers, calls_left_today

setup("Ki dekhbo?", "💬")
st.title("💬 কী দেখব? · Ki dekhbo?")
st.caption(DISCLAIMER)

with st.sidebar:
    provs = available_providers()
    prov = st.selectbox("LLM", provs, index=provider_index(provs), help="'none' answers from retrieval only. "
                        "Set OPENROUTER_API_KEY / GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY or run Ollama to enable others.")
    if prov not in ("none", "ollama"):
        st.caption(f"LLM answers left today: {calls_left_today()} (then retrieval-only answers)")
    personal = st.toggle("Personalise for a viewer", value=False)
    uid = st.number_input("Viewer id", 0, int(data("users")["user_id"].max()), 0) if personal else None
    if st.button("Clear chat"):
        st.session_state["chat"] = []

hyb = model("recsys_hybrid.joblib")
bot = WatchAssistant(data("catalog"), hyb.components["content"], hyb, LLM(prov))

st.session_state.setdefault("chat", [])
for m in st.session_state["chat"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

examples = ["আজ রাতে একটা টানটান গোয়েন্দা সিরিজ দেখতে চাই", "Bangladesh-er notun thriller bolo",
            "পরিবারের সবাই মিলে দেখার মতো হাসির কিছু"]
st.caption("Try: " + " · ".join(f"“{e}”" for e in examples))

if q := st.chat_input("কী দেখতে চান? / Ki dekhte chao? / What do you feel like watching?"):
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    history = [m for m in st.session_state["chat"][:-1] if m["role"] in ("user", "assistant")]
    with st.spinner("ভাবছি…"):
        res = bot.answer(q, user_id=uid, history=history)
    with st.chat_message("assistant"):
        st.markdown(res["reply"])
        with st.expander("Retrieved candidates"):
            st.dataframe(res["candidates"][["title", "title_bn", "kind", "origin", "genres", "match_score"]],
                         hide_index=True, width="stretch")
            i = res["intent"]
            st.caption(f"Parsed: genres={i.genres or '-'} · country={i.origin or '-'} · format={i.kind or '-'} · "
                       f"new={i.recent} · question language={i.language} · LLM used={res['used_llm']}")
            if res["llm_error"]:
                st.caption(f"LLM error (answer came from retrieval): {res['llm_error'][:200]}")
    st.session_state["chat"].append({"role": "assistant", "content": res["reply"]})
