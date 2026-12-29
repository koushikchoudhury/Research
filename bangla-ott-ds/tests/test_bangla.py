from bangla_ott.nlp.bangla import is_bengali, normalize, stem, tokenize
from bangla_ott.nlp.embed import TextEmbedder


def test_normalize_digits_and_zero_width():
    assert normalize("পর্ব ১২\u200c।") == "পর্ব 12"


def test_tokenize_drops_stopwords_and_stems():
    toks = tokenize("কলকাতার এক পুরনো বাড়ির রহস্য এবং Byomkesh")
    assert "এবং" not in toks and "এক" not in toks
    assert "byomkesh" in toks
    assert stem("গোয়েন্দাদের") == "গোয়েন্দা"


def test_is_bengali():
    assert is_bengali("ভূতের গল্প") and not is_bengali("ghost story")


def test_tfidf_search_finds_relevant_title():
    docs = ["পুরনো বাড়িতে ভূতের গল্প horror", "ঢাকার থানায় এক রাতের অপরাধ crime", "দুই বন্ধুর প্রেমের গল্প romance"]
    emb = TextEmbedder().fit(docs)  # tiny corpus -> plain TF-IDF space
    top, _ = emb.search("ভূত", emb.transform(docs), k=1)
    assert top[0] == 0
