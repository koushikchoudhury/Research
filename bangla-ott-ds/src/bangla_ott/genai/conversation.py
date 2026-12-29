"""Conversation layer for 'Ki dekhbo?': remembers the chat and understands follow-ups.

Every turn is routed to one of five kinds of answer:

* ``smalltalk`` - greetings and thanks: a short reply and mood chips, no LLM call
* ``ask``       - a vague request ("ki dekhbo?"): one question back with mood chips
* ``title``     - a question about one title ("Byomkesh kemon?"): its details plus
                  five similar titles
* ``more``      - "aro dao" / "onno kichu": the same request, without titles already shown
* ``list``      - a new or refined request ("series na, film"): changed fields override the
                  previous request, the rest is kept

The title list always comes from retrieval; the LLM (if on) only writes the lines.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

import pandas as pd

from ..nlp.bangla import normalize
from .assistant import GENRE_BN, Intent, WatchAssistant, _bn_digits, parse_intent

MOOD_CHIPS = ["গোয়েন্দা", "থ্রিলার", "হাসির", "ভৌতিক", "প্রেম", "পারিবারিক"]

GREETINGS = ["hi", "hello", "hey", "hii", "namaskar", "nomoskar", "নমস্কার", "হাই", "হ্যালো", "assalamualaikum",
             "আসসালামু আলাইকুম", "salam", "সালাম", "good morning", "good evening", "শুভ সন্ধ্যা"]
THANKS = ["thanks", "thank you", "thank u", "thx", "dhonnobad", "dhonyobad", "ধন্যবাদ"]
OK_WORDS = ["thik ache", "ঠিক আছে", "darun", "দারুণ", "osadharon", "ok", "okay", "accha", "আচ্ছা"]
HOW_ARE_YOU = ["kemon acho", "kemon achen", "কেমন আছ", "কেমন আছেন", "how are you"]
MORE = ["aro", "আরও", "আরো", "more", "another", "onno kichu", "অন্য কিছু", "onyo kichu", "eta na", "এগুলো না",
        "egulo na", "ar ki ache", "আর কী আছে", "aro dao", "next"]
TITLE_CUES = ["kemon", "কেমন", "ki niye", "কী নিয়ে", "কি নিয়ে", "golpo ki", "গল্প কী", "about", "worth",
              "dekhbo ki", "দেখব কি", "valo", "bhalo", "ভালো", "review", "রিভিউ", "ki eta", "কী এটা", "tell me"]
VAGUE = ["ki dekhbo", "কী দেখব", "কি দেখব", "kichu dekhao", "কিছু দেখাও", "suggest", "recommend", "ki dekhi",
         "kichu bolo", "কিছু বলো", "what to watch", "what should i watch", "bore", "boring lagche"]


@dataclass
class ChatState:
    intent: Intent | None = None
    query: str = ""
    shown: list[int] = field(default_factory=list)
    focus: int | None = None        # title the last answer was about (for "aro" after a title question)
    mode: str = ""


def _has(t: str, words: list[str]) -> bool:
    for w in words:
        if (re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t) if w.isascii() else w in t):
            return True
    return False


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = t.translate(str.maketrans({"ী": "ি", "ূ": "ু", "\u200c": None, "\u200d": None}))
    return re.sub(r"[\s\-_*.,!?।:;'\"()]+", " ", t).strip()


class Conversation:
    def __init__(self, assistant: WatchAssistant):
        self.a = assistant
        cat = assistant.cat
        # names to look for, longest first; very short English names only count with a question cue
        names = []
        for r in cat.itertuples():
            for n in {r.title, r.title_bn}:
                f = _fold(n)
                if len(f) >= 3:
                    names.append((f, int(r.item_id)))
        self.names = sorted(names, key=lambda x: -len(x[0]))

    # -- routing helpers -------------------------------------------------------
    def find_title(self, text: str) -> int | None:
        f = f" {_fold(text)} "
        for name, item in self.names:
            if f" {name} " in f:
                return item
        return None

    @staticmethod
    def _signals(i: Intent) -> bool:
        return bool(i.genres or i.origin or i.kind or i.recent)

    # -- one turn ----------------------------------------------------------------
    def turn(self, message: str, state: ChatState, user_id: int | None = None,
             history: list[dict] | None = None, k: int = 5) -> dict:
        t = normalize(message)
        words = t.split()
        parsed = parse_intent(message)
        base = {"candidates": pd.DataFrame(), "focus": None, "chips": [], "used_llm": False, "llm_error": None}

        # 1. small talk: greetings, thanks, "kemon acho", a bare "ok/darun"
        #    ("hello kemon acho" is a greeting; "Hello kemon?" asks about the show Hello)
        social = _has(t, GREETINGS + THANKS + HOW_ARE_YOU) or (len(words) <= 2 and _has(t, OK_WORDS))
        if social and not self._signals(parsed) and len(words) <= 5 and \
                (self.find_title(message) is None or _has(t, HOW_ARE_YOU) or len(words) <= 1):
            if _has(t, THANKS) or _has(t, OK_WORDS):
                return {**base, "type": "smalltalk", "state": state, "chips": MOOD_CHIPS[:3],
                        "reply": "তোমাকেও ধন্যবাদ! আরও কিছু দেখতে চাইলে বলো, কেমন মুড?"}
            if _has(t, HOW_ARE_YOU):
                return {**base, "type": "smalltalk", "state": state, "chips": MOOD_CHIPS,
                        "reply": "ভালো আছি! আজ কী দেখার ইচ্ছে, কেমন মুড?"}
            return {**base, "type": "smalltalk", "state": state, "chips": MOOD_CHIPS,
                    "reply": "নমস্কার! আমি তোমার জন্য সিরিজ বা সিনেমা খুঁজে দিতে পারি। আজ কেমন মুড?"}

        # 2. "aro dao" / "onno kichu" -> same request, nothing already shown
        if _has(t, MORE) and not self._signals(parsed) and state.mode:
            if state.focus is not None:
                return self._title(state.focus, message, state, history, k, more=True)
            return self._list(state.query, state.intent or parsed, state, user_id, history, k, keep_shown=True)

        # 3. a question about one title
        item = self.find_title(message)
        if item is not None and (_has(t, TITLE_CUES) or (len(words) <= 4 and not parsed.genres)):
            return self._title(item, message, state, history, k)

        # 4. vague request -> ask the mood
        if not self._signals(parsed) and (_has(t, VAGUE) or len(words) <= 3) and not state.mode:
            return {**base, "type": "ask", "state": state, "chips": MOOD_CHIPS,
                    "reply": "নিশ্চয়ই! কেমন মুড আজ? একটা বেছে নাও, বা নিজের মতো করে লেখো।"}

        # 5. refinement of the previous request ("series na, film", "shudhu bangladesher")
        if state.intent is not None and not parsed.genres and self._signals(parsed) and len(words) <= 6:
            prev = state.intent
            merged = replace(prev, origin=parsed.origin or prev.origin, kind=parsed.kind or prev.kind,
                             recent=parsed.recent or prev.recent, language=parsed.language)
            return self._list(f"{state.query} {message}", merged, state, user_id, history, k, keep_shown=False)

        # 6. a new request
        if not self._signals(parsed) and state.intent is not None and _has(t, VAGUE):
            return {**base, "type": "ask", "state": state, "chips": MOOD_CHIPS,
                    "reply": "আচ্ছা, এবার কেমন মুড? একটা বেছে নাও।"}
        return self._list(message, parsed, ChatState(), user_id, history, k, keep_shown=False)

    # -- answers -----------------------------------------------------------------
    def _list(self, query, intent, state, user_id, history, k, keep_shown):
        exclude = state.shown if keep_shown else []
        cands, intent = self.a.retrieve(query, user_id, k, intent=intent, exclude=exclude)
        context = self._context(state) if keep_shown or state.intent else ""
        reply, used, err = self.a.write(query, cands, history, context)
        if keep_shown:
            reply = reply.replace("আপনার জন্য কয়েকটা পছন্দ:", "আরও কয়েকটা, আগেরগুলো বাদ দিয়ে:", 1)
        new_state = ChatState(intent=intent, query=query, mode="list",
                              shown=(exclude + cands["item_id"].tolist()))
        return {"type": "list", "reply": reply, "candidates": cands, "focus": None, "chips": [],
                "used_llm": used, "llm_error": err, "state": new_state}

    def _title(self, item, message, state, history, k, more=False):
        r = self.a.cat.loc[self.a.cat["item_id"] == item].iloc[0]
        shown = state.shown if more else [item]
        sims = [int(i) for i in self.a.content.similar_items(item, k=k + len(shown) + 5) if int(i) not in shown][:k]
        cands = self.a.cat.set_index("item_id").loc[sims].reset_index()[
            ["item_id", "title", "title_bn", "kind", "origin", "genres", "description_bn", "description_en", "n_episodes"]]
        cands["match_score"] = 0.0
        fmt = f"{_bn_digits(int(r.n_episodes))} পর্বের সিরিজ" if r.kind == "series" else "সিনেমা"
        genres = ", ".join(GENRE_BN.get(g, g) for g in r.genres.split("|"))
        made = "বাংলাদেশ" if r.origin == "BD" else "কলকাতা"
        if more:
            head = f"**{r.title_bn}**-এর মতো আরও কয়েকটা:"
            reply, used, err = self.a.write(f"more titles like {r.title}", cands, history, self._context(state))
            reply = reply.replace("আপনার জন্য কয়েকটা পছন্দ:", head, 1)
        else:
            about = f"**{r.title_bn}** · {fmt} · {genres} · {made}\n\n{r.description_bn}"
            used, err = False, None
            if self.a.llm.enabled:
                system = ("You help viewers of a Bengali streaming service. In 2 short sentences of Bengali (Bangla "
                          "script), tell the viewer what this title is like and who would enjoy it, using ONLY the "
                          "facts given. Do not invent cast, ratings or plot details.")
                facts = (f"Title: {r.title_bn} ({r.title}); format: {r.kind}; episodes: {int(r.n_episodes)}; "
                         f"made in {'Bangladesh' if r.origin == 'BD' else 'India'}; genres: {r.genres}; "
                         f"synopsis: {r.description_en}")
                try:
                    from .assistant import tidy_reply
                    text = tidy_reply(self.a.llm.chat([{"role": "user", "content": f"{message}\n\nFACTS: {facts}"}],
                                                      system=system, max_tokens=400)).strip()
                    others = [n for n in pd.concat([self.a.cat["title"], self.a.cat["title_bn"]])
                              if len(n) > 4 and n not in (r.title, r.title_bn) and n in text]
                    if text and not others:  # the LLM may only talk about this one title
                        about = f"**{r.title_bn}** · {fmt} · {genres} · {made}\n\n{text}"
                        used = True
                    elif others:
                        err = "title answer named other titles"
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
            reply = about + "\n\n**এর মতো আরও:**\n" + "\n".join(self.a._template_line(c) for c in cands.itertuples())
        new_state = ChatState(intent=parse_intent(r.genres.replace("|", " ")), query=r.title, mode="title",
                              focus=item, shown=shown + sims)
        return {"type": "title", "reply": reply, "candidates": cands, "focus": None if more else item, "chips": [],
                "used_llm": used, "llm_error": err, "state": new_state}

    def _context(self, state: ChatState) -> str:
        if not state.mode:
            return ""
        i = state.intent
        bits = []
        if i is not None:
            if i.genres:
                bits.append("genres " + ", ".join(i.genres))
            if i.origin:
                bits.append("made in " + ("Bangladesh" if i.origin == "BD" else "India"))
            if i.kind:
                bits.append(i.kind)
            if i.recent:
                bits.append("new releases")
        titles = self.a.cat.set_index("item_id").loc[state.shown[-10:], "title_bn"].tolist() if state.shown else []
        return (f"the viewer earlier asked for {'; '.join(bits) or state.query}; already shown: "
                f"{', '.join(titles)}. This is a follow-up, so say these are more or different picks.")
