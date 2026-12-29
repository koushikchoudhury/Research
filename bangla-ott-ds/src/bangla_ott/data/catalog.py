"""Build the title catalogue.

Real hoichoi titles from public listings (``data/seed``) are mixed with
synthetic titles so the catalogue has a realistic size (hundreds of titles).
Synthetic titles are flagged with ``is_synthetic=True`` and get generated
Bengali + English synopses, which the Bangla NLP module embeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import GENRES, SEED_CATALOG

# romanised word -> Bengali script, used to make plausible synthetic titles
_WORDS: dict[str, str] = {
    "Raater": "রাতের", "Mukhosh": "মুখোশ", "Chhaya": "ছায়া", "Shohor": "শহর",
    "Golpo": "গল্প", "Rahasya": "রহস্য", "Nodir": "নদীর", "Opare": "ওপারে",
    "Lal": "লাল", "Neel": "নীল", "Bari": "বাড়ি", "Jaal": "জাল",
    "Shikar": "শিকার", "Chithi": "চিঠি", "Khela": "খেলা", "Shesh": "শেষ",
    "Prothom": "প্রথম", "Prem": "প্রেম", "Andhar": "আঁধার", "Ghum": "ঘুম",
    "Bhoot": "ভূত", "Haveli": "হাভেলি", "Sondhan": "সন্ধান", "Bondhu": "বন্ধু",
    "Pother": "পথের", "Baul": "বাউল", "Gaan": "গান", "Mohona": "মোহনা",
    "Kolkatar": "কলকাতার", "Dhakar": "ঢাকার", "Paharer": "পাহাড়ের",
    "Sundarbaner": "সুন্দরবনের", "Purono": "পুরনো", "Notun": "নতুন",
    "Megh": "মেঘ", "Brishti": "বৃষ্টি", "Thana": "থানা", "Ghor": "ঘর",
    "Tasher": "তাসের", "Dorja": "দরজা", "Kotha": "কথা", "Swapno": "স্বপ্ন",
}
_FIRST = ["Raater", "Nodir", "Lal", "Neel", "Purono", "Notun", "Kolkatar", "Dhakar",
          "Paharer", "Sundarbaner", "Pother", "Prothom", "Tasher", "Megh", "Brishti",
          "Shesh", "Andhar", "Swapno", "Baul", "Golpo", "Haveli", "Chhaya", "Ghum"]
_SECOND = ["Mukhosh", "Chhaya", "Shohor", "Golpo", "Rahasya", "Opare", "Bari", "Jaal",
           "Shikar", "Chithi", "Khela", "Shesh", "Prem", "Andhar", "Bhoot", "Haveli",
           "Sondhan", "Bondhu", "Gaan", "Mohona", "Thana", "Ghor", "Dorja", "Kotha", "Swapno"]

_PLACES_IN = ["কলকাতা", "শান্তিনিকেতন", "দার্জিলিং", "পুরুলিয়া", "সুন্দরবন", "মুর্শিদাবাদ", "দিঘা"]
_PLACES_BD = ["ঢাকা", "চট্টগ্রাম", "সিলেট", "খুলনা", "কক্সবাজার", "রাজশাহী"]
# (locative, genitive) forms so the generated Bangla reads naturally
_PLACE_FORMS = {"কলকাতা": ("কলকাতায়", "কলকাতার"), "শান্তিনিকেতন": ("শান্তিনিকেতনে", "শান্তিনিকেতনের"),
                "দার্জিলিং": ("দার্জিলিংয়ে", "দার্জিলিংয়ের"), "পুরুলিয়া": ("পুরুলিয়ায়", "পুরুলিয়ার"),
                "সুন্দরবন": ("সুন্দরবনে", "সুন্দরবনের"), "মুর্শিদাবাদ": ("মুর্শিদাবাদে", "মুর্শিদাবাদের"),
                "দিঘা": ("দিঘায়", "দিঘার"), "ঢাকা": ("ঢাকায়", "ঢাকার"), "চট্টগ্রাম": ("চট্টগ্রামে", "চট্টগ্রামের"),
                "সিলেট": ("সিলেটে", "সিলেটের"), "খুলনা": ("খুলনায়", "খুলনার"),
                "কক্সবাজার": ("কক্সবাজারে", "কক্সবাজারের"), "রাজশাহী": ("রাজশাহীতে", "রাজশাহীর")}
_PLACES_EN = {"কলকাতা": "Kolkata", "শান্তিনিকেতন": "Santiniketan", "দার্জিলিং": "Darjeeling",
              "পুরুলিয়া": "Purulia", "সুন্দরবন": "the Sundarbans", "মুর্শিদাবাদ": "Murshidabad",
              "দিঘা": "Digha", "ঢাকা": "Dhaka", "চট্টগ্রাম": "Chattogram", "সিলেট": "Sylhet",
              "খুলনা": "Khulna", "কক্সবাজার": "Cox's Bazar", "রাজশাহী": "Rajshahi"}

# genre -> (Bengali template, English template); {loc}/{gen} = Bengali place forms, {p} = English place
_TEMPLATES: dict[str, tuple[str, str]] = {
    "detective": ("{loc} এক খুনের তদন্তে নামেন এক খামখেয়ালি গোয়েন্দা; প্রতিটি সূত্র নতুন রহস্যের দিকে নিয়ে যায়।",
                  "An eccentric detective investigates a murder in {p}; every clue opens a new mystery."),
    "mystery": ("{gen} এক পুরনো বাড়িতে হারিয়ে যাওয়া মানুষের রহস্য।",
                "The mystery of a missing person in an old house in {p}."),
    "thriller": ("{gen} অন্ধকার জগতে এক সাধারণ মানুষ বিপজ্জনক চক্রান্তে জড়িয়ে পড়ে।",
                 "An ordinary man in {p} gets caught in a dangerous conspiracy."),
    "crime": ("{gen} অপরাধ জগতে ক্ষমতা আর টাকার লড়াই।",
              "A fight for power and money in the underworld of {p}."),
    "horror": ("{gen} এক পোড়ো বাড়িতে রাত কাটাতে গিয়ে ভৌতিক অভিজ্ঞতা।",
               "A night in an abandoned house in {p} turns supernatural."),
    "comedy": ("{gen} এক পাড়ায় হাসি আর হুল্লোড়ের গল্প।",
               "Laughs and chaos in a neighbourhood of {p}."),
    "romance": ("{loc} দুই অচেনা মানুষের প্রেমের গল্প।",
                "Two strangers fall in love in {p}."),
    "drama": ("{gen} এক মধ্যবিত্ত পরিবারের স্বপ্ন আর সংগ্রামের গল্প।",
              "The dreams and struggles of a middle-class family in {p}."),
    "family": ("{loc} তিন প্রজন্মের এক যৌথ পরিবারের উষ্ণ গল্প।",
               "A warm story of a three-generation joint family in {p}."),
    "adventure": ("{loc} গুপ্তধনের খোঁজে এক রোমাঞ্চকর অভিযান।",
                  "A thrilling treasure hunt in {p}."),
    "musical": ("{gen} এক তরুণ গায়কের স্বপ্ন আর গানের গল্প।",
                "A young singer's dream and music in {p}."),
    "literary_adaptation": ("বাংলা সাহিত্যের এক বিখ্যাত গল্প অবলম্বনে, {gen} প্রেক্ষাপটে।",
                            "Adapted from a classic of Bengali literature, set in {p}."),
    "kids": ("{loc} ছোটদের এক মজার অভিযান।",
             "A fun adventure for children in {p}."),
    "historical": ("ইতিহাসের এক অধ্যায়ে {gen} মানুষের লড়াই।",
                   "People of {p} in a turbulent chapter of history."),
}

# how often each genre appears as primary genre in synthetic titles
_GENRE_WEIGHTS = np.array([0.10, 0.08, 0.14, 0.09, 0.06, 0.10, 0.09, 0.13, 0.06,
                           0.04, 0.03, 0.04, 0.02, 0.02])


def load_seed() -> pd.DataFrame:
    seed = pd.read_csv(SEED_CATALOG)
    seed["is_synthetic"] = False
    seed["is_original"] = seed["kind"].eq("series")
    return seed


def build_catalog(n_items: int, start_date: str, end_date: str, seed: int = 7) -> pd.DataFrame:
    """Return the catalogue with genre one-hot columns and release dates."""
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    real = load_seed()
    n_syn = max(0, n_items - len(real))

    rows = []
    used: set[str] = set(real["title"])
    for _ in range(n_syn):
        origin = "BD" if rng.random() < 0.3 else "IN"
        kind = "series" if rng.random() < 0.55 else "film"
        n_g = rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20])
        genres = list(rng.choice(GENRES, size=n_g, replace=False, p=_GENRE_WEIGHTS))
        for _try in range(30):
            a, b = rng.choice(_FIRST), rng.choice(_SECOND)
            title, title_bn = f"{a} {b}", f"{_WORDS[a]} {_WORDS[b]}"
            if a != b and title not in used:
                break
        else:  # catalogue is bigger than the vocabulary: make it a sequel
            n = 2
            while f"{a} {b} {n}" in used:
                n += 1
            title = f"{a} {b} {n}"
            title_bn = f"{_WORDS[a]} {_WORDS[b]} " + str(n).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
        used.add(title)
        place = rng.choice(_PLACES_BD if origin == "BD" else _PLACES_IN)
        bn_t, en_t = _TEMPLATES[genres[0]]
        loc, gen = _PLACE_FORMS[place]
        extra_bn = "" if len(genres) == 1 else " " + _TEMPLATES[genres[1]][0].format(loc=loc, gen=gen)
        rows.append({
            "title": title,
            "title_bn": title_bn,
            "kind": kind,
            "origin": origin,
            "genres": "|".join(genres),
            "description_bn": bn_t.format(loc=loc, gen=gen) + extra_bn,
            "description_en": en_t.format(p=_PLACES_EN[place]),
            "is_synthetic": True,
            "is_original": kind == "series" and rng.random() < 0.8,
        })
    cat = pd.concat([real, pd.DataFrame(rows)], ignore_index=True)
    n = len(cat)
    cat.insert(0, "item_id", np.arange(n))

    # Quality is latent (the simulator uses it; models must discover it).
    quality = rng.normal(0, 1, n)
    quality[~cat["is_synthetic"].to_numpy()] += 0.9  # known hits are known for a reason
    cat["quality_latent"] = quality.round(3)

    series = cat["kind"].eq("series").to_numpy()
    cat["n_episodes"] = np.where(series, rng.integers(5, 13, n), 1)
    cat["episode_minutes"] = np.where(series, rng.integers(20, 36, n), rng.integers(95, 145, n))

    # ~78 % back catalogue, the rest released during the window on Fridays
    is_new = cat["is_synthetic"].to_numpy() & (rng.random(n) < 0.28)
    fridays = pd.date_range(start + pd.Timedelta(days=7), end - pd.Timedelta(days=3), freq="W-FRI")
    back = start - pd.to_timedelta(rng.integers(30, 365 * 7, n), unit="D")
    new = fridays[rng.integers(0, len(fridays), n)]
    cat["release_date"] = np.where(is_new, new, back)
    cat["release_date"] = pd.to_datetime(cat["release_date"]).dt.normalize()
    cat["released_in_window"] = is_new

    for g in GENRES:
        cat[f"g_{g}"] = cat["genres"].str.split("|").apply(lambda gs, g=g: g in gs).astype(np.int8)
    cat["primary_genre"] = cat["genres"].str.split("|").str[0]
    return cat


def genre_matrix(cat: pd.DataFrame) -> np.ndarray:
    """(items x genres) matrix, rows L2-normalised."""
    g = cat[[f"g_{x}" for x in GENRES]].to_numpy(dtype=np.float32)
    return g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-9)
