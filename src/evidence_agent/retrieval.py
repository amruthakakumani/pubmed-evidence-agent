"""Three retrievers with one interface: score every passage, rank documents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import snowballstemmer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import Passage


class Retriever(Protocol):
    passages: list[Passage]

    def scores(self, query: str) -> np.ndarray: ...


Splitter = Callable[[str], list[str]]
split_words: Splitter = CountVectorizer(stop_words="english").build_analyzer()


def split_stems(text: str) -> list[str]:
    """Like split_words, but "predict" and "prediction" become the same word."""
    return snowballstemmer.stemmer("english").stemWords(split_words(text))


class BM25:
    def __init__(
        self,
        passages: list[Passage],
        k1: float = 1.5,
        b: float = 0.75,
        splitter: Splitter = split_words,
    ):
        self.passages = passages
        self.splitter = splitter
        self._vectorizer = CountVectorizer(analyzer=splitter)
        tf = self._vectorizer.fit_transform([p.text for p in passages]).tocsr().astype(float)
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (len(passages) - df + 0.5) / (df + 0.5))
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        # Precompute each term's contribution so a query is one sparse product.
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm[rows])
        self._weights = tf

    def words(self, text: str) -> set[str]:
        """The distinct words BM25 sees: lower case, with common words removed."""
        return set(self.splitter(text))

    def scores(self, query: str) -> np.ndarray:
        q = self._vectorizer.transform([query])
        q.data[:] = 1
        return np.asarray((self._weights @ q.T).todense()).ravel()


class LSA:
    """Dense retrieval from a truncated SVD of TF-IDF. Runs on a CPU, no model download."""

    def __init__(self, passages: list[Passage], dims: int = 256, seed: int = 0):
        self.passages = passages
        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        tfidf = self._vectorizer.fit_transform([p.text for p in passages])
        dims = min(dims, min(tfidf.shape) - 1)
        self._svd = TruncatedSVD(dims, random_state=seed)
        self._vectors = normalize(self._svd.fit_transform(tfidf))

    def scores(self, query: str) -> np.ndarray:
        q = normalize(self._svd.transform(self._vectorizer.transform([query])))
        return self._vectors @ q.ravel()


class TfIdf:
    """What LSA starts from: the same weights and cosine score, with nothing squeezed."""

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._vectors = self._vectorizer.fit_transform([p.text for p in passages])

    def scores(self, query: str) -> np.ndarray:
        q = self._vectorizer.transform([query])
        return np.asarray((self._vectors @ q.T).todense()).ravel()


class Hybrid:
    """Reciprocal rank fusion. k=60 is the value from the original paper, not tuned here."""

    def __init__(self, *retrievers: Retriever, k: int = 60):
        self.passages = retrievers[0].passages
        self._retrievers = retrievers
        self._k = k

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.passages))
        for retriever in self._retrievers:
            order = np.argsort(-retriever.scores(query), kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            fused += 1 / (self._k + ranks)
        return fused


def search(retriever: Retriever, query: str, k: int = 5) -> list[tuple[Passage, float]]:
    scores = retriever.scores(query)
    order = np.argsort(-scores, kind="stable")[:k]
    return [(retriever.passages[i], float(scores[i])) for i in order]


def rank_documents(retriever: Retriever, query: str) -> list[str]:
    """PMIDs ordered by their best passage."""
    order = np.argsort(-retriever.scores(query), kind="stable")
    return list(dict.fromkeys(retriever.passages[i].pmid for i in order))
