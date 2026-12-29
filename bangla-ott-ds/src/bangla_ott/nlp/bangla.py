"""Light-weight Bangla text utilities (no heavy model needed).

* Unicode normalisation (NFC, zero-width characters, Bengali digits)
* tokenisation for mixed Bengali / English / romanised text
* a small stop-word list and a conservative suffix stripper (light stemmer)
"""
from __future__ import annotations

import re
import unicodedata

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200c\u200d\ufeff"), None)
_TOKEN = re.compile(r"[\u0980-\u09ff]+|[a-z0-9]+")

STOPWORDS: set[str] = {
    # Bengali
    "এবং", "ও", "আর", "এই", "সেই", "ওই", "একটি", "একটা", "এক", "যে", "যা", "কে", "কি", "কী",
    "না", "নয়", "তার", "তাঁর", "তাদের", "তিনি", "সে", "করে", "করেন", "হয়", "হয়ে", "ছিল",
    "থেকে", "জন্য", "সঙ্গে", "নিয়ে", "কিন্তু", "তবে", "এর", "এ", "প্রতিটি", "সব", "আছে",
    "গিয়ে", "দিয়ে", "পর", "মধ্যে", "উপর", "হলো", "হল", "নিজের", "এখানে", "কখনও",
    # English
    "a", "an", "the", "of", "in", "on", "and", "or", "to", "for", "with", "his", "her",
    "their", "is", "are", "as", "at", "by", "from", "into", "every", "one", "two",
}

# longest first; only stripped if at least two characters remain
_SUFFIXES = sorted([
    "গুলোর", "গুলির", "গুলো", "গুলি", "দেরকে", "দের", "টির", "টার", "টিকে", "টাকে",
    "টি", "টা", "য়ের", "েরা", "ের", "এর", "কে", "তে", "েই", "য়ে", "রা",
], key=len, reverse=True)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).translate(_ZERO_WIDTH).translate(_BN_DIGITS)
    text = text.lower().replace("।", " ")
    return re.sub(r"\s+", " ", text).strip()


def stem(token: str) -> str:
    if not re.match(r"[\u0980-\u09ff]", token):
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 2:
            return token[: -len(suf)]
    return token


def tokenize(text: str, remove_stopwords: bool = True, stemming: bool = True) -> list[str]:
    toks = _TOKEN.findall(normalize(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    if stemming:
        toks = [stem(t) for t in toks]
    return toks


def is_bengali(text: str) -> bool:
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return False
    return sum("\u0980" <= c <= "\u09ff" for c in letters) / len(letters) > 0.5
