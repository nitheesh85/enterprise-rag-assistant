"""Hybrid retrieval: BM25 + vector search, fused with reciprocal rank fusion, then reranked."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .loader import Chunk

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been do does did i my me we our you your "
    "it its what which who how when where why many much can could should would will may must at by "
    "with from as that this these those there get each per any than then if not no about into after "
    "before during "
    # generic question words that say nothing about the topic
    "long length amount often quickly far keep kept take takes last lasts paid own".split()
)


def stem(word: str) -> str:
    """Very light suffix stripping so 'days' matches 'day' and 'reported' matches 'report'."""
    if word.isdigit() or len(word) <= 3:
        return word
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(1, self.n)
        self.tf = [Counter(d) for d in docs]
        self.df: Counter[str] = Counter()
        for doc in docs:
            self.df.update(set(doc))

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.n - n + 0.5) / (n + 0.5))

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for i, (tf, doc) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
            for term in set(query):
                freq = tf.get(term, 0)
                if freq:
                    out[i] += self.idf(term) * freq * (self.k1 + 1) / (freq + norm)
        return out


class Embedder(Protocol):
    """Anything that can turn text into vectors. Swap in a neural embedding model here."""

    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]): ...


class TfidfEmbedder:
    """Character n-gram TF-IDF vectors. A stand-in for a neural embedding model:
    it tolerates spelling and word-form differences but has no real semantic knowledge."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def encode(self, texts: list[str]):
        return self.vectorizer.transform(texts)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (k + rank + 1)
    return dict(fused)


def _rank(scores: np.ndarray) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order if scores[i] > 0]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    coverage: float  # share of the question's (idf-weighted) terms found in this chunk, 0..1


class HybridRetriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        candidates: int = 10,
    ):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.index_text = [f"{c.section}. {c.text}" for c in chunks]
        self.tokens = [tokenize(t) for t in self.index_text]
        self.token_sets = [set(t) for t in self.tokens]
        self.bm25 = BM25(self.tokens)
        self.embedder = embedder or TfidfEmbedder()
        self.embedder.fit(self.index_text)
        self.doc_matrix = self.embedder.encode(self.index_text)

    def _dense_scores(self, query: str) -> np.ndarray:
        sims = self.embedder.encode([query]) @ self.doc_matrix.T
        sims = sims.toarray() if hasattr(sims, "toarray") else np.asarray(sims)
        return np.asarray(sims)[0]

    def coverage(self, query_tokens: list[str], idx: int) -> float:
        terms = set(query_tokens)
        total = sum(self.bm25.idf(t) for t in terms)
        if not total:
            return 0.0
        found = sum(self.bm25.idf(t) for t in terms if t in self.token_sets[idx])
        return found / total

    def _rerank_score(self, query_tokens: list[str], idx: int) -> float:
        """Cross-scoring heuristic: weighted term coverage + phrase overlap + heading match."""
        doc = self.tokens[idx]
        q_bigrams, d_bigrams = set(zip(query_tokens, query_tokens[1:])), set(zip(doc, doc[1:]))
        bigram = len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
        heading = set(tokenize(self.chunks[idx].section))
        heading_cov = len(heading & set(query_tokens)) / len(heading) if heading else 0.0
        return self.coverage(query_tokens, idx) + 0.5 * bigram + 0.3 * heading_cov

    def search(self, query: str, k: int = 4, mode: str = "hybrid_rerank") -> list[Hit]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        q = tokenize(query)
        bm, de = self.bm25.scores(q), self._dense_scores(query)
        bm_rank, de_rank = _rank(bm), _rank(de)

        if mode == "bm25":
            ranked = [(i, float(bm[i])) for i in bm_rank[:k]]
        elif mode == "dense":
            ranked = [(i, float(de[i])) for i in de_rank[:k]]
        else:
            fused = reciprocal_rank_fusion([bm_rank, de_rank], self.rrf_k)
            ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
            if mode == "hybrid":
                ranked = ordered[:k]
            else:
                pool = [i for i, _ in ordered[: self.candidates]]
                rescored = [(i, self._rerank_score(q, i)) for i in pool]
                ranked = sorted(rescored, key=lambda x: x[1], reverse=True)[:k]
        return [Hit(self.chunks[i], score, self.coverage(q, i)) for i, score in ranked]
