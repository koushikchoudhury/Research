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
import sys
import unicodedata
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
    "family": ["পরিবার", "পারিবারিক", "poribar", "paribarik", "family", "sobai mile", "সবাই মিলে"],
    "adventure": ["অভিযান", "obhijan", "adventure", "guptodhon", "গুপ্তধন", "treasure"],
    "musical": ["গান", "gaan", "music", "musical"],
    "literary_adaptation": ["সাহিত্য", "sahitya", "classic", "উপন্যাস", "novel", "tagore", "রবীন্দ্র", "sarat", "শরৎ"],
    "kids": ["ছোটদের", "chotoder", "kids", "children", "baccha", "বাচ্চা"],
    "historical": ["ইতিহাস", "itihas", "historical", "history", "1971", "একাত্তর"],
}
ORIGIN_KEYWORDS = {"BD": ["bangladesh", "বাংলাদেশ", "bangladeshi", "dhaka", "ঢাকা", "bd"],
                   "IN": ["kolkata", "কলকাতা", "west bengal", "পশ্চিমবঙ্গ"]}
RECENT_KEYWORDS = ["notun", "নতুন", "new", "latest", "recent", "sobcheye notun", "শেষ"]
KIND_KEYWORDS = {"series": ["series", "সিরিজ", "web series", "season", "binge"],
                 "film": ["film", "movie", "সিনেমা", "ছবি", "cinema", "chobi", "chhobi"]}


# moods -> genres (a mood can point to several genres)
MOOD_KEYWORDS: dict[str, list[str]] = {
    "mon kharap": ["comedy", "family"], "মন খারাপ": ["comedy", "family"], "sad": ["comedy", "family"],
    "halka": ["comedy"], "হালকা": ["comedy"], "relax": ["comedy", "family"],
    "jomjomat": ["thriller", "adventure"], "জমজমাট": ["thriller", "adventure"], "exciting": ["thriller", "adventure"],
    "action": ["thriller", "crime"], "twist": ["mystery", "thriller"], "mathar kaj": ["mystery", "detective"],
    "kanna": ["drama"], "কান্না": ["drama"], "romantic mood": ["romance"],
}
NEGATIONS = {"na", "না", "noy", "নয়", "not", "nah"}

GENRE_BN = {
    "detective": "গোয়েন্দা", "mystery": "রহস্য", "thriller": "থ্রিলার", "crime": "অপরাধ", "horror": "ভৌতিক",
    "comedy": "কমেডি", "romance": "প্রেম", "drama": "ড্রামা", "family": "পারিবারিক", "adventure": "অভিযান",
    "musical": "গানের", "literary_adaptation": "সাহিত্য অবলম্বনে", "kids": "ছোটদের", "historical": "ঐতিহাসিক",
}


@dataclass
class Intent:
    genres: list[str]
    origin: str | None
    kind: str | None
    language: str  # language of the *question*: "bn" (Bengali script), "bn_roman", "en"
    recent: bool = False


def detect_language(text: str) -> str:
    if is_bengali(text):
        return "bn"
    roman_markers = ["ki", "kichu", "dekhbo", "bolo", "chai", "valo", "bhalo", "ekta", "kono", "dekhte", "amar",
                     "ache", "notun", "dao", "din", "golpo", "bhoot", "goyenda", "hasi", "prem"]
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "bn_roman" if len(words & set(roman_markers)) >= 1 else "en"


def _pick(t: str, options: dict[str, list[str]]) -> str | None:
    """The option named last in the text and not followed by a negation ("series na, film" -> film)."""
    best, best_pos = None, -1
    for key, kws in options.items():
        for kw in kws:
            pat = rf"\b{re.escape(kw)}\b" if kw.isascii() else re.escape(kw)
            for m in re.finditer(pat, t):
                after = re.findall(r"[\w\u0980-\u09ff]+", t[m.end():])[:1]
                if after and after[0] in NEGATIONS:
                    continue
                if m.start() > best_pos:
                    best, best_pos = key, m.start()
    return best


def parse_intent(text: str) -> Intent:
    t = normalize(text)
    genres = [g for g, kws in GENRE_KEYWORDS.items() if any(k in t for k in kws)]
    for mood, gs in MOOD_KEYWORDS.items():
        if mood in t:
            genres += [g for g in gs if g not in genres]

    def has(kw: str) -> bool:  # word match for latin keywords, substring for Bengali
        return bool(re.search(rf"\b{re.escape(kw)}\b", t)) if kw.isascii() else kw in t

    origin = _pick(t, ORIGIN_KEYWORDS)
    kind = _pick(t, KIND_KEYWORDS)
    recent = any(has(k) for k in RECENT_KEYWORDS)
    return Intent(genres, origin, kind, detect_language(text), recent)


class WatchAssistant:
    def __init__(self, catalog: pd.DataFrame, content_model, hybrid=None, llm: LLM | None = None):
        self.cat = catalog.reset_index(drop=True)
        self.content = content_model  # fitted ContentKNN (has embedder + item_vecs)
        self.hybrid = hybrid
        self.llm = llm or LLM()

    # -- retrieval ---------------------------------------------------------------
    def retrieve(self, message: str, user_id: int | None = None, k: int = 5, intent: Intent | None = None,
                 exclude: list[int] | None = None) -> tuple[pd.DataFrame, Intent]:
        intent = intent or parse_intent(message)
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
        # country / format asked for: matching titles always come first
        if intent.origin:
            score[self.cat["origin"].to_numpy() != intent.origin] -= 3.0
        if intent.kind:
            score[self.cat["kind"].to_numpy() != intent.kind] -= 3.0
        if intent.recent:  # "notun" -> favour the latest releases
            score += 0.4 * _rank01(self.cat["release_day"].to_numpy())
        if exclude:
            score[np.asarray(exclude, dtype=int)] = -np.inf
        top = np.argsort(-score)[:k]
        out = self.cat.iloc[top][["item_id", "title", "title_bn", "kind", "origin", "genres",
                                  "description_bn", "description_en", "n_episodes"]].copy()
        out["match_score"] = score[top].round(3)
        return out.reset_index(drop=True), intent

    # -- generation --------------------------------------------------------------
    @staticmethod
    def _template_line(r) -> str:
        fmt = f"{_bn_digits(r.n_episodes)} পর্বের সিরিজ" if r.kind == "series" else "সিনেমা"
        genres = ", ".join(GENRE_BN.get(g, g) for g in r.genres.split("|"))
        made = "বাংলাদেশ" if r.origin == "BD" else "কলকাতা"
        return f"- **{r.title_bn}** · {fmt} · {genres} · {made}"

    def _template(self, cands: pd.DataFrame, intent: Intent | None = None) -> str:
        """Retrieval-only answer, always in Bengali: one short line per title."""
        return "\n".join(["আপনার জন্য কয়েকটা পছন্দ:", ""] + [self._template_line(r) for r in cands.itertuples()])

    def _merge(self, llm_text: str, cands: pd.DataFrame) -> tuple[str, int]:
        """Always all candidates, in retrieval order: the LLM's line where it wrote one for that
        title, otherwise the template line. Returns (reply, number of titles the LLM covered)."""
        lines = [ln.strip() for ln in llm_text.splitlines() if ln.strip()]
        used: set[int] = set()
        out, covered = [], 0
        for r in cands.itertuples():
            keys = {_fold(r.title_bn), _fold(r.title)}
            hit = next((i for i, ln in enumerate(lines) if i not in used and any(k in _fold(ln) for k in keys)), None)
            if hit is None:
                out.append(self._template_line(r))
                continue
            used.add(hit)
            covered += 1
            item = re.sub(r"^([-*•]|[০-৯\d]{1,2}[.)।])\s*", "", lines[hit])
            out.append(f"- {item}")
        first_item = min(used) if used else len(lines)
        intro = next((ln for ln in lines[:first_item] if not re.match(r"^([-*•]|[০-৯\d]{1,2}[.)।])", ln)), "")
        return "\n".join([intro or "আপনার জন্য কয়েকটা পছন্দ:", ""] + out), covered

    def _grounded(self, reply: str, cands: pd.DataFrame) -> bool:
        allowed = set(cands["title"]) | set(cands["title_bn"])
        mentioned = [t for t in pd.concat([self.cat["title"], self.cat["title_bn"]])
                     if len(t) > 4 and t in reply]
        return all(any(m in a for a in allowed) for m in mentioned) and any(a in reply for a in allowed)

    def write(self, message: str, cands: pd.DataFrame, history: list[dict] | None = None,
              context: str = "") -> tuple[str, bool, str | None]:
        """Bengali reply listing every candidate; the LLM's lines where it wrote them, template lines
        otherwise. Returns (reply, used_llm, llm_error)."""
        reply, used_llm, llm_error = self._template(cands, None), False, None
        if not self.llm.enabled or cands.empty:
            return reply, used_llm, llm_error
        lang = "Bengali (Bangla script), whatever language the user writes in"
        listing = "\n".join(
            f"- {r.title_bn} ({r.title}) | {r.kind} | made in {'Bangladesh' if r.origin == 'BD' else 'India'} | "
            f"genres: {r.genres} | {r.description_en}" for r in cands.itertuples())
        system = ("You are a friendly recommendation assistant for a Bengali streaming service, chatting with a viewer. "
                  "Recommend ONLY titles from the CANDIDATES list, never any other title. "
                  "Write one markdown bullet for EACH of the CANDIDATES, in the given order: "
                  "the title in bold, then one short line on why it suits the request. "
                  "Start with one short friendly sentence that follows on from the conversation, nothing after the list. "
                  "Write each title in Bengali script exactly as given in the list. "
                  f"Reply in {lang}. Be concise and warm.")
        note = f"\n\nCONVERSATION SO FAR: {context}" if context else ""
        msgs = list(history or [])[-6:] + [{"role": "user", "content": f"{message}{note}\n\nCANDIDATES:\n{listing}"}]
        try:
            out = tidy_reply(self.llm.chat(msgs, system=system))
            merged, covered = self._merge(out, cands)
            if not self._grounded(out, cands):
                llm_error = "reply named titles outside the candidates"
            elif covered == 0:
                llm_error = "reply matched none of the titles"
            else:
                reply, used_llm = merged, True
                if covered < len(cands):  # filled in from the template; note it in the log only
                    print(f"[ki-dekhbo] LLM covered {covered} of {len(cands)} titles; rest filled in",
                          file=sys.stderr, flush=True)
        except Exception as exc:  # network / quota errors -> template answer, details only in the log
            llm_error = f"{type(exc).__name__}: {exc}"
        if llm_error:
            print(f"[ki-dekhbo] LLM not used ({self.llm.provider}/{self.llm.model}): {llm_error}",
                  file=sys.stderr, flush=True)
        return reply, used_llm, llm_error

    def answer(self, message: str, user_id: int | None = None, history: list[dict] | None = None,
               k: int = 5) -> dict:
        cands, intent = self.retrieve(message, user_id, k)
        reply, used_llm, llm_error = self.write(message, cands, history)
        return {"reply": reply, "candidates": cands, "intent": intent, "used_llm": used_llm, "llm_error": llm_error}


_DEVANAGARI = re.compile("[\u0900-\u0963\u0966-\u097f]")  # not the danda (।/॥), which Bengali shares
_NUMBERED = re.compile(r"\s*(?<![\d০-৯])([০-৯\d]{1,2})[.)।]\s+")


def tidy_reply(text: str) -> str:
    """Clean small LLM slips: Hindi (Devanagari) letters inside Bengali words, and numbered items
    written on one line ("১. ... ২. ...") -> a markdown list."""
    text = _DEVANAGARI.sub(lambda m: chr(ord(m.group()) + 0x80), text)  # same letter, Bengali block
    if "\n" not in text.strip() and len(_NUMBERED.findall(text)) >= 2:
        parts = [p.strip() for p in _NUMBERED.split(text)]
        intro, items = parts[0], parts[2::2]
        text = (intro + "\n\n" if intro else "") + "\n".join(f"- {it}" for it in items if it)
    return text


_ZW = dict.fromkeys(map(ord, "\u200c\u200d\ufeff"), None)
_VOWEL_FOLD = str.maketrans({"ী": "ি", "ূ": "ু", "ৈ": "ে"})


def _fold(text: str) -> str:
    """Loose form for matching titles: case, zero-width characters, long/short vowel signs, spaces."""
    t = unicodedata.normalize("NFC", str(text)).translate(_ZW).translate(_VOWEL_FOLD).lower()
    return re.sub(r"[\s*_]+", "", t)


def _bn_digits(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))


def _rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = np.argsort(np.argsort(np.where(np.isfinite(x), x, -1e9)))
    return r / max(len(x) - 1, 1)
