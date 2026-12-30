import pytest
from conftest import WordEmbeddings
from langchain_core.documents import Document

from src.ingestion import process_uploaded_pdf
from src.search import MODES, DocumentIndex, reciprocal_rank_fusion


def chunk(text, page=1):
    return Document(page_content=text, metadata={"source": "a.pdf", "page": page})


class ReverseReranker:
    """Scores the texts by their number, so that the test knows the order it must see."""

    def predict(self, pairs):
        return [int(text.split()[-1]) for _, text in pairs]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_the_best_page_comes_first(handbook, mode):
    index = DocumentIndex(process_uploaded_pdf(handbook, "handbook.pdf"), WordEmbeddings())
    assert index.search("how many days of paid leave per year", mode, k=2)[0].metadata["page"] == 1
    assert len(index.search("hotels per night", mode, k=2)) == 2


def test_hybrid_search_finds_an_exact_code_that_the_vectors_miss():
    """Vectors blur rare codes. Here every vector is the same, so only the word search can find it."""

    class Blind(WordEmbeddings):
        def embed_query(self, text):
            return [1.0, 0.0]

    chunks = [chunk(f"Section {n} about pumps and valves", n) for n in range(1, 30)]
    index = DocumentIndex([*chunks, chunk("Error E-4711: replace the seal", 30)], Blind())
    found = {mode: [c.metadata["page"] for c in index.search("What does E-4711 mean?", mode, k=3)] for mode in MODES[:2]}
    assert 30 in found["hybrid"] and 30 not in found["vector"]


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("COVID-19 rules", "covid"),
        ("The rate is 0.30 euros", "0.30"),
        ("Read-only access", "read-only"),
        ("यात्रा नीति", "यात्रा"),
    ],
)
def test_the_word_search_finds_words_with_parts_and_in_hindi(text, query):
    index = DocumentIndex([chunk("Something else 30", 1), chunk(text, 2)], WordEmbeddings())
    assert index._by_words(query, 1) == [1]


def test_words_that_are_everywhere_do_not_count():
    """Otherwise a chunk with many small words beats the one with the rare word."""
    chunks = [chunk(f"the so that we can the so that {n}", n) for n in range(1, 9)] + [chunk("the pump", 9)]
    index = DocumentIndex(chunks, WordEmbeddings())
    assert index._by_words("so that we can see the pump", 5) == [8]


def test_the_reranker_decides_the_final_order():
    index = DocumentIndex([chunk(f"part {n}", n) for n in range(1, 9)], WordEmbeddings(), ReverseReranker())
    assert [found.metadata["page"] for found in index.search("part", "rerank", k=3)] == [8, 7, 6]


def test_rank_fusion_prefers_what_both_lists_like():
    assert reciprocal_rank_fusion([[1, 2, 3], [4, 2, 5]])[0] == 2
    assert sorted(reciprocal_rank_fusion([[1, 2], [3]])) == [1, 2, 3]


def test_an_unknown_mode_is_an_error(handbook):
    index = DocumentIndex(process_uploaded_pdf(handbook, "handbook.pdf"), WordEmbeddings())
    with pytest.raises(ValueError, match="vector, hybrid, rerank"):
        index.search("x", "magic")
    assert MODES == ("vector", "hybrid", "rerank")
