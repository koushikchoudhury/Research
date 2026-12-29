"""Text embeddings for titles: TF-IDF (default, offline) or a multilingual
sentence-transformer that understands Bengali (optional).

    emb = TextEmbedder(backend="tfidf").fit(item_texts)
    vecs = emb.transform(item_texts)          # (n, d), rows L2-normalised
    hits = emb.search("ভূতের গল্প", vecs, k=5)

The ``sbert`` backend needs ``pip install sentence-transformers`` and downloads
``intfloat/multilingual-e5-small`` (covers Bengali) on first use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize as l2

from .bangla import normalize, tokenize


def item_text(cat: pd.DataFrame) -> list[str]:
    """Text used to represent a title: Bengali + English title/synopsis + genres."""
    g = cat["genres"].str.replace("|", " ", regex=False).str.replace("_", " ", regex=False)
    return (cat["title_bn"] + " । " + cat["title"] + " । " + cat["description_bn"] + " । "
            + cat["description_en"] + " । " + g + " " + cat["origin"].map({"IN": "kolkata india", "BD": "bangladesh dhaka"})
            ).tolist()


class TextEmbedder:
    def __init__(self, backend: str = "tfidf", dim: int = 96, model_name: str = "intfloat/multilingual-e5-small"):
        self.backend = backend
        self.dim = dim
        self.model_name = model_name
        self._vec = None
        self._svd = None
        self._model = None

    # -- tfidf ---------------------------------------------------------------
    def _fit_tfidf(self, docs: list[str]):
        self._vec = FeatureUnion([
            ("word", TfidfVectorizer(tokenizer=tokenize, preprocessor=None, lowercase=False,
                                     token_pattern=None, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 4),
                                     min_df=2, sublinear_tf=True)),
        ])
        X = self._vec.fit_transform(docs)
        k = min(self.dim, X.shape[1] - 1, X.shape[0] - 1)
        # tiny corpora: keep the sparse TF-IDF space instead of a lossy SVD
        self._svd = TruncatedSVD(n_components=k, random_state=0).fit(X) if k >= self.dim else None

    def fit(self, docs: list[str]) -> "TextEmbedder":
        if self.backend == "tfidf":
            self._fit_tfidf(docs)
        elif self.backend == "sbert":
            from sentence_transformers import SentenceTransformer  # optional dependency
            self._model = SentenceTransformer(self.model_name)
        else:
            raise ValueError(f"unknown backend {self.backend!r}")
        return self

    def transform(self, docs: list[str], is_query: bool = False) -> np.ndarray:
        if self.backend == "tfidf":
            X = self._vec.transform(docs)
            Z = self._svd.transform(X) if self._svd is not None else X.toarray()
            return l2(Z).astype(np.float32)
        prefix = "query: " if is_query else "passage: "
        return self._model.encode([prefix + d for d in docs], normalize_embeddings=True).astype(np.float32)

    def search(self, query: str, item_vecs: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        q = self.transform([query], is_query=True)[0]
        sims = item_vecs @ q
        top = np.argsort(-sims)[:k]
        return top, sims[top]
