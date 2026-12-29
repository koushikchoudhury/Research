"""'Ki dekhbo?' - a grounded recommendation chat assistant.

Retrieval-augmented: the assistant first retrieves candidate titles with
(1) Bangla text search over synopses, (2) the viewer's personalised hybrid
scores and (3) genre / country / format filters parsed from the message. The
LLM may only talk about those candidates; a post-check rejects any reply that
names a catalogue title outside the candidate list and falls back to a
template answer. With ``LLM_PROVIDER=none`` the template answer is used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..nlp.bangla import is_bengali, normalize
from .llm import LLM

# keyword -> genre (Bengali script, romanised Bengali and English)
GENRE_KEYWORDS: dict[str, list[str]] = {
    "detective": ["গোয়েন্দা", "goyenda", "goenda", "detective", "sleuth", "byomkesh", "feluda"],
    "mystery": ["রহস্য", "rahasya", "rohossho", "rohosso", "mystery", "suspense"],
    "thriller": ["থ্রিলার", "thriller", "tense", "টানটান"],
    "crime": ["অপরাধ", "crime", "khun", "খুন", "murder", "police", "পুলিশ", "thana", "থানা"],
    "horror": ["ভূত", "bhoot", "bhut", "ভৌতিক", "horror", "scary", "ghost", "bhoy", "ভয়"],
    "comedy": ["হাসি", "hasi", "hashi", "মজা", "moja", "comedy", "funny", "light"],
    "romance": ["প্রেম", "prem", "bhalobasa", "ভালোবাসা", "romance", "romantic", "love"],
    "drama": ["drama", "ড্রামা", "emotional", "আবেগ"],
    "family": ["পরিবার", "poribar", "family", "sobai mile", "সবাই মিলে"],
    "adventure": ["অভিযান", "obhijan", "adventure", "guptodhon", "গুপ্তধন", "treasure"],
    "musical": ["গান", "gaan", "music", "musical"],
    "literary_adaptation": ["সাহিত্য", "sahitya", "classic", "উপন্যাস", "novel", "tagore", "রবীন্দ্র", "sarat", "শরৎ"],
    "kids": ["ছোটদের", "chotoder", "kids", "children", "baccha", "বাচ্চা"],
    "historical": ["ইতিহাস", "itihas", "historical", "history", "1971", "একাত্তর"],
}
ORIGIN_KEYWORDS = {"BD": ["bangladesh", "বাংলাদেশ", "dhaka", "ঢাকা", "bd"],
                   "IN": ["kolkata", "কলকাতা", "west bengal", "পশ্চিমবঙ্গ"]}
KIND_KEYWORDS = {"series": ["series", "সিরিজ", "web series", "season", "binge"],
                 "film": ["film", "movie", "সিনেমা", "ছবি", "cinema", "chobi", "chhobi"]}


@dataclass
class Intent:
    genres: list[str]
    origin: str | None
    kind: str | None
    language: str  # "bn" (Bengali script), "bn_roman", "en"


def detect_language(text: str) -> str:
    if is_bengali(text):
        return "bn"
    roman_markers = ["ki", "kichu", "dekhbo", "bolo", "chai", "valo", "bhalo", "ekta", "kono", "dekhte", "amar", "ache"]
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "bn_roman" if len(words & set(roman_markers)) >= 1 else "en"


def parse_intent(text: str) -> Intent:
    t = normalize(text)
    genres = [g for g, kws in GENRE_KEYWORDS.items() if any(k in t for k in kws)]
    def has(kw: str) -> bool:  # word match for latin keywords, substring for Bengali
        return bool(re.search(rf"\b{re.escape(kw)}\b", t)) if kw.isascii() else kw in t

    origin = next((o for o, kws in ORIGIN_KEYWORDS.items() if any(has(k) for k in kws)), None)
    kind = next((k for k, kws in KIND_KEYWORDS.items() if any(w in t for w in kws)), None)
    return Intent(genres, origin, kind, detect_language(text))


class WatchAssistant:
    def __init__(self, catalog: pd.DataFrame, content_model, hybrid=None, llm: LLM | None = None):
        self.cat = catalog.reset_index(drop=True)
        self.content = content_model  # fitted ContentKNN (has embedder + item_vecs)
        self.hybrid = hybrid
        self.llm = llm or LLM()

    # -- retrieval ---------------------------------------------------------------
    def retrieve(self, message: str, user_id: int | None = None, k: int = 5) -> tuple[pd.DataFrame, Intent]:
        intent = parse_intent(message)
        n = len(self.cat)
        q = self.content.embedder.transform([message], is_query=True)[0]
        text_sim = self.content.item_vecs @ q
        score = 0.45 * _rank01(text_sim)
        if intent.genres:
            gm = self.cat[[f"g_{g}" for g in intent.genres]].to_numpy().sum(1) > 0
            score += 0.35 * gm
        if user_id is not None and self.hybrid is not None:
            score += 0.30 * _rank01(self.hybrid.score(np.array([user_id]))[0])
            seen = self.hybrid.data.matrix[user_id].indices
            score[seen] = -np.inf
        else:
            score += 0.10 * _rank01(self.cat["quality_latent"].to_numpy())  # stand-in for editorial picks
        if intent.origin:
            score[self.cat["origin"].to_numpy() != intent.origin] -= 1.0
        if intent.kind:
            score[self.cat["kind"].to_numpy() != intent.kind] -= 1.0
        top = np.argsort(-score)[:k]
        out = self.cat.iloc[top][["item_id", "title", "title_bn", "kind", "origin", "genres",
                                  "description_bn", "description_en", "n_episodes"]].copy()
        out["match_score"] = score[top].round(3)
        return out.reset_index(drop=True), intent

    # -- generation --------------------------------------------------------------
    def _template(self, cands: pd.DataFrame, intent: Intent) -> str:
        if intent.language == "bn":
            lines = ["আপনার জন্য কয়েকটা পছন্দ:"]
            for r in cands.itertuples():
                fmt = f"{_bn_digits(r.n_episodes)} পর্বের সিরিজ" if r.kind == "series" else "সিনেমা"
                lines.append(f"• **{r.title_bn}** ({fmt}) — {r.description_bn}")
        elif intent.language == "bn_roman":
            lines = ["Tomar jonno kichu suggestion:"]
            for r in cands.itertuples():
                fmt = f"{r.n_episodes} episode-er series" if r.kind == "series" else "film"
                lines.append(f"• **{r.title}** ({fmt}, {r.genres.replace('|', ', ')}) — {r.description_en}")
        else:
            lines = ["Here are a few picks for you:"]
            for r in cands.itertuples():
                fmt = f"{r.n_episodes}-episode series" if r.kind == "series" else "film"
                lines.append(f"• **{r.title}** ({fmt}, {r.genres.replace('|', ', ')}) — {r.description_en}")
        return "\n".join(lines)

    def _grounded(self, reply: str, cands: pd.DataFrame) -> bool:
        allowed = set(cands["title"]) | set(cands["title_bn"])
        mentioned = [t for t in pd.concat([self.cat["title"], self.cat["title_bn"]])
                     if len(t) > 4 and t in reply]
        return all(any(m in a for a in allowed) for m in mentioned) and any(a in reply for a in allowed)

    def answer(self, message: str, user_id: int | None = None, history: list[dict] | None = None,
               k: int = 5) -> dict:
        cands, intent = self.retrieve(message, user_id, k)
        reply, used_llm = self._template(cands, intent), False
        if self.llm.enabled:
            lang = {"bn": "Bengali (Bangla script)", "bn_roman": "romanised Bengali (Bangla in English letters)",
                    "en": "English"}[intent.language]
            listing = "\n".join(
                f"- {r.title} / {r.title_bn} | {r.kind} | made in {'Bangladesh' if r.origin == 'BD' else 'India'} | "
                f"genres: {r.genres} | {r.description_en}" for r in cands.itertuples())
            system = ("You are a friendly recommendation assistant for a Bengali streaming service. "
                      "Recommend ONLY titles from the CANDIDATES list, never any other title. "
                      "Pick the 3 best for the request, one short line each on why. "
                      f"Reply in {lang}. Be concise and warm.")
            msgs = list(history or [])[-6:] + [{"role": "user", "content": f"{message}\n\nCANDIDATES:\n{listing}"}]
            try:
                out = self.llm.chat(msgs, system=system)
                if self._grounded(out, cands):
                    reply, used_llm = out, True
            except Exception as exc:  # network / quota errors -> template
                reply += f"\n\n_(LLM unavailable: {type(exc).__name__}; showing retrieval results)_"
        return {"reply": reply, "candidates": cands, "intent": intent, "used_llm": used_llm}


def _bn_digits(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = np.argsort(np.argsort(np.where(np.isfinite(x), x, -1e9)))
    return r / max(len(x) - 1, 1)
