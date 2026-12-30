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
from rank_bm25 import BM25Plus

from . import models

MODES = models.SEARCH_MODES
CANDIDATES = 20


class DocumentIndex:
    """The index of one document. It lives in memory only and belongs to one session."""

    def __init__(self, chunks: list[Document], embeddings: Embeddings | None = None, reranker=None):
        self.chunks = chunks
        self._reranker = reranker
        words = [_words(chunk.page_content) for chunk in chunks]
        self._words = BM25Plus(words)
        self._vocabulary = [set(chunk_words) for chunk_words in words]
        self._embeddings = embeddings or models.get_embeddings_model()
        vectors = _normalised(self._embeddings.embed_documents([chunk.page_content for chunk in chunks]))
        self._vectors = faiss.IndexFlatIP(vectors.shape[1])  # exact search: one document has few chunks
        self._vectors.add(vectors)

    def search(self, query: str, mode: str = models.DEFAULT_SEARCH_MODE, k: int = 8) -> list[Document]:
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
        chunks_with = {word: sum(word in vocabulary for vocabulary in self._vocabulary) for word in _words(query)}
        # A word in more than half of the chunks, like "the", says nothing about the content.
        words = [word for word, count in chunks_with.items() if 0 < count <= len(self.chunks) / 2]
        scores = self._words.get_scores(words)
        shared = [number for number, vocabulary in enumerate(self._vocabulary) if vocabulary.intersection(words)]
        return sorted(shared, key=lambda number: -scores[number])[:k]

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


_LETTER = r"[\w\u0900-\u0963\u0966-\u0dff]"  # \w leaves out the vowel signs of Hindi and other Indian scripts
_WORD = re.compile(rf"{_LETTER}+(?:[-.]{_LETTER}+)*")


def _words(text: str) -> list[str]:
    """Lower-case words. "covid-19" and "0.30" count as a whole and in parts."""
    words = []
    for word in _WORD.findall(text.lower()):
        parts = re.split(r"[-.]", word)
        words += [word, *parts] if len(parts) > 1 else [word]
    return words
