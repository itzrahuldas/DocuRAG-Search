import json

from conftest import WordEmbeddings

from evals import evaluate
from src.ingestion import process_uploaded_pdf
from src.search import DocumentIndex


class KeepOrder:
    def predict(self, pairs):
        return list(range(len(pairs), 0, -1))


def test_the_score_counts_positions():
    found = [[3, 1, 1], [2, 2, 5], [9, 9, 9, 9, 4], [7, 7, 7]]
    result = evaluate.score(found, [[3], [5], [4], [1]])
    assert result == {
        "right_page_first": 1 / 4,
        "right_page_in_top_k": 2 / 4,
        "mean_reciprocal_rank": round((1 + 1 / 3 + 1 / 5 + 0) / 4, 3),
    }


def test_the_sample_asks_about_every_page():
    pages = (evaluate.FOLDER / "sample" / "handbook.txt").read_text(encoding="utf-8").split("\n=====\n")
    questions = evaluate.read_questions()
    assert len({question["id"] for question in questions}) == len(questions) == 16
    assert {page for question in questions for page in question["pages"]} == set(range(1, len(pages) + 1))


def test_the_check_fails_when_the_search_gets_worse(monkeypatch, capsys):
    """Page numbers that are off by one are a typical mistake. The check must notice it."""
    reader = process_uploaded_pdf
    monkeypatch.setattr("src.models.get_reranker", KeepOrder)
    monkeypatch.setattr(evaluate, "FLOORS", {"vector": 0.5, "hybrid": 0.5, "rerank": 0.5})
    assert evaluate.main(["check"]) == 0

    def off_by_one(*args):
        chunks = reader(*args)
        for chunk in chunks:
            chunk.metadata["page"] -= 1
        return chunks

    monkeypatch.setattr(evaluate, "process_uploaded_pdf", off_by_one)
    assert evaluate.main(["check"]) == 1
    assert "Below the floor" in capsys.readouterr().out


def test_a_reranker_that_does_nothing_is_below_its_floor():
    """Without re-ranking, the third search is the second one. Its floor must be higher than that result."""
    measured = json.loads((evaluate.FOLDER / "results" / "sample.json").read_text(encoding="utf-8"))
    assert evaluate.FLOORS["rerank"] > measured["hybrid"]["mean_reciprocal_rank"]
    for mode, floor in evaluate.FLOORS.items():
        assert measured[mode]["mean_reciprocal_rank"] - 0.05 <= floor <= measured[mode]["mean_reciprocal_rank"]


def test_the_evaluation_uses_a_real_pdf():
    chunks = process_uploaded_pdf(evaluate.sample_pdf(), "handbook.pdf", evaluate.CHUNK_SIZE, evaluate.CHUNK_OVERLAP)
    index = DocumentIndex(chunks, WordEmbeddings())
    assert index.search("E-44 brake", "hybrid", k=1)[0].metadata["page"] == 4
