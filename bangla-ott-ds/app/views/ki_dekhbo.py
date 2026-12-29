import pandas as pd
import streamlit as st
from common import data, footer, model, new_cutoff, page, provider_index, with_meta

import ui
from bangla_ott.genai.assistant import WatchAssistant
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

hyb = model("recsys_hybrid.joblib")
bot = WatchAssistant(data("catalog"), hyb.components["content"], hyb, LLM(prov))
st.session_state.setdefault("chat", [])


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
        st.markdown(msg["content"])
        if msg.get("items"):
            ui.posters(with_meta(pd.DataFrame({"item_id": msg["items"]})), new_after_day=new_cutoff())
            csv = title_table(msg["items"], msg.get("scores")).to_csv(index=False).encode("utf-8-sig")
            st.download_button("তালিকা CSV ডাউনলোড", csv, file_name="ki-dekhbo.csv", mime="text/csv",
                               icon=":material/download:", key=f"dl-{key}")


for n, m in enumerate(st.session_state["chat"]):
    show(m, str(n))

if not st.session_state["chat"]:
    ex = ["আজ রাতে একটা টানটান গোয়েন্দা সিরিজ", "Bangladesh-er notun thriller", "পরিবারের সবাই মিলে হাসির কিছু"]
    pick = st.pills("উদাহরণ", ex, label_visibility="collapsed")
else:
    pick = None

q = st.chat_input("কী দেখতে চাও?") or pick
if q:
    user_msg = {"role": "user", "content": q}
    st.session_state["chat"].append(user_msg)
    show(user_msg, "new-user")
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["chat"][:-1]]
    with st.spinner("ভাবছি…"):
        res = bot.answer(q, user_id=uid, history=history)
    msg = {"role": "assistant", "content": res["reply"], "items": res["candidates"]["item_id"].tolist(),
           "scores": res["candidates"]["match_score"].tolist()}
    st.session_state["chat"].append(msg)
    show(msg, "new-bot")
    with st.expander("সার্চে পাওয়া সব টাইটেল"):
        st.dataframe(title_table(msg["items"], msg["scores"]), hide_index=True, width="stretch")
        i = res["intent"]
        st.caption(f"জনরা: {', '.join(ui.GENRE_BN.get(g, g) for g in i.genres) or '-'} · দেশ: {i.origin or '-'} · "
                   f"ধরন: {i.kind or '-'} · নতুন: {i.recent} · LLM: {res['used_llm']}")
        if res["llm_error"]:
            st.caption(res["llm_error"][:200])
if prov not in ("none", "ollama"):
    quota_box.caption(f"আজ আর {calls_left_today()}টা LLM উত্তর")
footer(bengali=True)
