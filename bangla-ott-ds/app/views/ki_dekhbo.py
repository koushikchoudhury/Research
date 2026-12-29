import pandas as pd
import streamlit as st
from common import data, footer, model, new_cutoff, page, provider_index, with_meta

import ui
from bangla_ott.genai.assistant import WatchAssistant
from bangla_ott.genai.conversation import ChatState, Conversation
from bangla_ott.genai.llm import LLM, available_providers, calls_left_today

page("কী দেখব?", "মনের কথা লেখো, বাংলা, Banglish বা English-এ")

with st.sidebar:
    provs = available_providers()
    prov = st.selectbox("LLM", provs, index=provider_index(provs))
    quota_box = st.empty()  # filled at the end of the run, after this question's call
    personal = st.toggle("একজন দর্শকের জন্য", value=False)
    uid = st.number_input("দর্শক", 0, int(data("users")["user_id"].max()), 0) if personal else None
    if st.button("চ্যাট মুছে দাও"):
        st.session_state["chat"] = []
        st.session_state["chat_state"] = ChatState()

hyb = model("recsys_hybrid.joblib")
bot = Conversation(WatchAssistant(data("catalog"), hyb.components["content"], hyb, LLM(prov)))
st.session_state.setdefault("chat", [])
st.session_state.setdefault("chat_state", ChatState())


def title_table(items: list[int], scores: list[float] | None = None) -> pd.DataFrame:
    c = with_meta(pd.DataFrame({"item_id": items}))
    out = pd.DataFrame({
        "টাইটেল": c["title_bn"],
        "ইংরেজি নাম": c["title"],
        "ধরন": c["kind"].map({"series": "সিরিজ", "film": "সিনেমা"}),
        "দেশ": c["origin"].map({"BD": "বাংলাদেশ", "IN": "কলকাতা"}),
        "জনরা": c["genres"].map(lambda g: ", ".join(ui.GENRE_BN.get(x, x) for x in g.split("|"))),
        "গল্প": c["description_bn"],
    })
    if scores is not None:
        out["মিল"] = scores
    return out


def show(msg: dict, key: str):
    with st.chat_message(msg["role"]):
        if msg.get("focus") is not None:  # a question about one title: its poster next to the answer
            c1, c2 = st.columns([1, 4])
            with c1:
                ui.posters(with_meta(pd.DataFrame({"item_id": [msg["focus"]]})), new_after_day=new_cutoff())
            with c2:
                st.markdown(msg["content"])
        else:
            st.markdown(msg["content"])
        if msg.get("items"):
            ui.posters(with_meta(pd.DataFrame({"item_id": msg["items"]})), new_after_day=new_cutoff())
            csv = title_table(msg["items"], msg.get("scores")).to_csv(index=False).encode("utf-8-sig")
            st.download_button("তালিকা CSV ডাউনলোড", csv, file_name="ki-dekhbo.csv", mime="text/csv",
                               icon=":material/download:", key=f"dl-{key}")


for n, m in enumerate(st.session_state["chat"]):
    show(m, str(n))

chat = st.session_state["chat"]
if not chat:
    ex = ["আজ রাতে একটা টানটান গোয়েন্দা সিরিজ", "Bangladesh-er notun thriller", "পরিবারের সবাই মিলে হাসির কিছু"]
    pick = st.pills("উদাহরণ", ex, label_visibility="collapsed")
elif chat[-1]["role"] == "assistant" and chat[-1].get("chips"):
    pick = st.pills("মুড", chat[-1]["chips"], label_visibility="collapsed", key=f"chips-{len(chat)}")
else:
    pick = None

q = st.chat_input("কী দেখতে চাও?") or pick
if q:
    user_msg = {"role": "user", "content": q}
    st.session_state["chat"].append(user_msg)
    show(user_msg, "new-user")
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["chat"][:-1]]
    with st.spinner("ভাবছি…"):
        res = bot.turn(q, st.session_state["chat_state"], user_id=uid, history=history)
    st.session_state["chat_state"] = res["state"]
    cands = res["candidates"]
    msg = {"role": "assistant", "content": res["reply"], "focus": res["focus"], "chips": res["chips"],
           "items": cands["item_id"].tolist() if len(cands) else [],
           "scores": cands["match_score"].tolist() if len(cands) else None}
    st.session_state["chat"].append(msg)
    show(msg, "new-bot")
    if msg["items"]:
        with st.expander("সার্চে পাওয়া সব টাইটেল"):
            st.dataframe(title_table(msg["items"], msg["scores"]), hide_index=True, width="stretch")
    if msg["chips"]:
        st.rerun()  # draw the mood chips under this answer
if prov not in ("none", "ollama"):
    quota_box.caption(f"আজ আর {calls_left_today()}টা LLM উত্তর")
footer(bengali=True)
