"""Search in the chunks of one document, in three ways that can be compared.

vector  the chunks whose meaning is closest to the question
hybrid  vector search and word search (BM25), merged by rank
rerank  the best 20 of the hybrid search, sorted by a model that reads question and chunk together
"""

import re
from collections import defaultdict

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from . import models

MODES = ("vector", "hybrid", "rerank")
CANDIDATES = 20


class DocumentIndex:
    """The index of one document. It lives in memory only and belongs to one session."""

    def __init__(self, chunks: list[Document], embeddings: Embeddings | None = None, reranker=None):
        self.chunks = chunks
        self._reranker = reranker
        self._words = BM25Okapi([_words(chunk.page_content) for chunk in chunks])
        self._embeddings = embeddings or models.get_embeddings_model()
        vectors = _normalised(self._embeddings.embed_documents([chunk.page_content for chunk in chunks]))
        self._vectors = faiss.IndexFlatIP(vectors.shape[1])  # exact search: one document has few chunks
        self._vectors.add(vectors)

    def search(self, query: str, mode: str = "vector", k: int = 4) -> list[Document]:
        if mode not in MODES:
            raise ValueError(f"Unknown search mode '{mode}'. Use one of: {', '.join(MODES)}")
        if mode == "vector":
            numbers = self._by_vector(query, k)
        else:
            numbers = reciprocal_rank_fusion([self._by_vector(query, CANDIDATES), self._by_words(query, CANDIDATES)])
        if mode == "rerank":
            numbers = self._reranked(query, numbers[:CANDIDATES])
        return [self.chunks[number] for number in numbers[:k]]

    def _by_vector(self, query: str, k: int) -> list[int]:
        _, numbers = self._vectors.search(_normalised([self._embeddings.embed_query(query)]), min(k, len(self.chunks)))
        return numbers[0].tolist()

    def _by_words(self, query: str, k: int) -> list[int]:
        scores = self._words.get_scores(_words(query))
        best = sorted(range(len(scores)), key=lambda number: -scores[number])[:k]
        return [number for number in best if scores[number] > 0]

    def _reranked(self, query: str, numbers: list[int]) -> list[int]:
        reranker = self._reranker or models.get_reranker()
        scores = reranker.predict([(query, self.chunks[number].page_content) for number in numbers])
        return [number for _, number in sorted(zip(scores, numbers, strict=True), key=lambda pair: -pair[0])]


def reciprocal_rank_fusion(rankings: list[list[int]], constant: int = 60) -> list[int]:
    """Merge rankings by position, because the scores of the two searches can't be compared."""
    points = defaultdict(float)
    for ranking in rankings:
        for position, number in enumerate(ranking, start=1):
            points[number] += 1 / (constant + position)
    return sorted(points, key=lambda number: -points[number])


def _normalised(vectors: list[list[float]]) -> np.ndarray:
    """With length 1, the inner product is the cosine similarity."""
    array = np.array(vectors, dtype="float32")
    faiss.normalize_L2(array)
    return array


def _words(text: str) -> list[str]:
    return re.findall(r"\w+(?:-\w+)*", text.lower())
