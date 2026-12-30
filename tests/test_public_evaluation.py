"""The comparison on public documents. These tests need neither the documents nor a key."""

import inspect
import json
import re

import groq
import httpx
import pytest
from conftest import FakeModel, make_pdf
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from evals import answers, public
from src.chain import NOT_FOUND, ask_question
from src.ingestion import process_uploaded_pdf


def chunk(page, text):
    return Document(page_content=text, metadata={"source": "a.pdf", "page": page})


def test_there_are_fifty_complete_questions():
    questions = public.read_questions()
    assert len({question["id"] for question in questions}) == len(questions) == 50
    for question in questions:
        assert question["document"] in public.SOURCES
        assert len(question["pages"]) == len(question["evidence"]) > 0
        assert answers.states(question["answer"], question["facts"]), question["id"]


def test_the_fact_check_can_say_no():
    """A pattern that accepts everything would make every answer look right."""
    for question in public.read_questions():
        assert not answers.states(NOT_FOUND.replace("don't", "do not") if question["id"] != "z11" else "", question["facts"])
    for question in public.read_questions():
        others = [other for other in public.read_questions() if other["document"] != question["document"]]
        wrong = sum(answers.states(other["answer"], question["facts"]) for other in others)
        assert wrong <= 4, question["id"]


def test_every_setting_sends_the_same_amount_of_text():
    assert {setting.chunk_size * setting.passages for setting in public.SETTINGS} == {4000}


def test_the_app_uses_the_setting_that_was_measured():
    reading, asking = inspect.signature(process_uploaded_pdf).parameters, inspect.signature(ask_question).parameters
    app = (reading["chunk_size"].default, reading["chunk_overlap"].default, asking["k"].default)
    assert app == tuple(public.SETTINGS[0])


def test_verify_finds_a_wrong_page():
    documents = {"a": make_pdf(["Nothing here.", "The review takes place in 2028."])}
    question = {"id": "x", "document": "a", "pages": [2], "evidence": ["takes place in 2028"]}
    assert public.verify(documents, [question]) == []
    assert public.verify(documents, [{**question, "pages": [1]}]) == ["x: 'takes place in 2028' is not on page 1"]


def test_words_split_at_the_end_of_a_line_are_put_together():
    assert public.plain("The organi-\nzation  reviews\nit") == "the organization reviews it"


def test_a_right_page_without_the_answer_does_not_count_as_answered():
    question = {"pages": [7], "evidence": ["no later than 2028"]}
    found = [chunk(3, "x"), chunk(7, "The start of the page."), chunk(7, "It ends no later than 2028.")]
    assert public.judge(question, found, passages=2) == {"position": 2, "answered": False}
    assert public.judge(question, found, passages=3) == {"position": 2, "answered": True}
    assert public.judge(question, [chunk(3, "no later than 2028")], passages=1) == {"position": None, "answered": False}


def test_the_summary_counts():
    judged = [{"position": 1, "answered": True}, {"position": 4, "answered": False}, {"position": None, "answered": False}]
    result = public.summarise([{"id": name} for name in "abc"], judged, [1.0, 5.0, 3.0])
    assert result == {
        "right_page_first": 1,
        "answer_in_passages": 1,
        "mean_reciprocal_rank": round(1.25 / 3, 3),
        "median_ms": 3.0,
        "missed": ["b", "c"],
    }


# --- Answers of the language model ------------------------------------------------------------------------


class PaidModel(FakeModel):
    def invoke(self, messages):
        message = super().invoke(messages)
        usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
        return AIMessage(message.content, usage_metadata=usage)


@pytest.fixture
def small_evaluation(monkeypatch, tmp_path):
    """Two questions about a two-page document instead of 56 about three."""
    known = {"id": "q1", "document": "a", "question": "How many days of leave?", "pages": [1], "facts": [r"\b24\b"]}
    questions = {"questions": [known], "unanswerable": [{"id": "n1", "document": "a", "question": "Who won?"}]}
    monkeypatch.setattr(answers, "read_questions", lambda name="questions": questions[name])
    monkeypatch.setattr(answers, "load_documents", lambda: {"a": make_pdf(["24 days of leave.", "Hotels cost 90 euros."])})
    monkeypatch.setattr(answers, "ANSWERS", tmp_path / "answers.jsonl")
    monkeypatch.setattr(answers, "MODES", ("vector", "hybrid"))
    model = PaidModel(*["24 days [page 1].", NOT_FOUND] * 2)
    monkeypatch.setattr("src.models.get_chat_model", lambda: model)
    return model


def test_a_run_saves_every_answer_and_continues_where_it_stopped(small_evaluation):
    price = answers.cost("openai/gpt-oss-120b", 1000, 100)
    with pytest.raises(SystemExit, match="limit is"):
        answers.run(limit=0.01 + 2.5 * price)
    assert len(answers.read_answers()) == 3
    answers.run(limit=1)
    assert [(entry["mode"], entry["id"]) for entry in answers.read_answers()] == [
        ("vector", "q1"), ("vector", "n1"), ("hybrid", "q1"), ("hybrid", "n1")
    ]
    assert len(small_evaluation.prompts) == 4
    assert answers.read_answers()[0]["cost"] == pytest.approx(price)
    assert "24 days of leave" in "".join(answers.read_answers()[0]["context"])


def test_the_table_counts_facts_pages_and_refusals(small_evaluation):
    answers.run(limit=1)
    rows = answers.read_answers()
    rows[2]["answer"], rows[0]["faithfulness"] = "30 days [page 1].", 0.5
    answers.write_answers(rows)
    vector, hybrid = answers.table().splitlines()[2:]
    assert vector.startswith("| vector | 1 of 1 | 1 of 1 | 0.50 (1 judged) | 1 of 1 |")
    assert hybrid.startswith("| hybrid | 0 of 1 | 1 of 1 | not judged | 1 of 1 |")


def test_judging_skips_refusals_and_continues_after_an_error(small_evaluation, monkeypatch):
    answers.run(limit=1)
    values, seen = [1.0, RuntimeError("limit of the day"), float("nan")], []

    def fake_ragas(judge_model, budget):
        async def faithfulness(question, answer, passages):
            seen.append(answer)
            value = values.pop(0)
            if isinstance(value, Exception):
                raise value
            return value

        return faithfulness

    monkeypatch.setattr(answers, "ragas_faithfulness", fake_ragas)
    with pytest.raises(SystemExit, match="RuntimeError. Progress is saved"):
        answers.judge(limit=1)
    assert [entry.get("faithfulness") for entry in answers.read_answers()] == [1.0, None, None, None]
    answers.judge(limit=1)
    assert seen == ["24 days [page 1]."] * 3
    assert "0.00" not in answers.table() and "1.00 (1 judged)" in answers.table()


def test_an_unknown_price_stops_before_the_first_call(small_evaluation, monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "some/new-model")
    with pytest.raises(SystemExit, match="Add the price"):
        answers.run(limit=1)
    assert small_evaluation.prompts == []


@pytest.mark.parametrize(("seconds", "stops"), [("7", False), ("600", True)])
def test_a_short_limit_is_waited_out_and_a_long_one_stops_the_run(small_evaluation, monkeypatch, seconds, stops):
    slept = []
    monkeypatch.setattr(answers.time, "sleep", slept.append)
    invoke, calls = small_evaluation.invoke, []

    def limited(messages):
        calls.append(1)
        if len(calls) == 1:
            response = httpx.Response(429, headers={"retry-after": seconds}, request=httpx.Request("POST", "https://x.org"))
            raise groq.RateLimitError("slow down", response=response, body=None)
        return invoke(messages)

    small_evaluation.invoke = limited
    if stops:
        with pytest.raises(SystemExit, match="10 minutes"):
            answers.run(limit=1)
    else:
        answers.run(limit=1)
        assert slept == [7.0] and len(answers.read_answers()) == 4


def test_spending_needs_a_limit_and_a_key(capsys):
    with pytest.raises(SystemExit):
        answers.main(["run"])
    assert "--limit" in capsys.readouterr().err
    with pytest.raises(Exception, match="GROQ_API_KEY"):
        answers.main(["run", "--limit", "1"])


def test_saved_results_belong_to_the_current_questions():
    """If someone changes the questions or settings, the table in the README is out of date."""
    path = public.FOLDER / "results" / "public_search.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    ids = {question["id"] for question in public.read_questions()}
    assert set(results) == {str(setting.chunk_size) for setting in public.SETTINGS}
    readme = (public.FOLDER.parent / "README.md").read_text(encoding="utf-8")
    for modes in results.values():
        for result in modes.values():
            assert set(result["missed"]) <= ids and result["answer_in_passages"] == 50 - len(result["missed"])
    for mode, result in results["500"].items():
        assert re.search(rf"\| [^|]*`{mode}`[^|]*\| {result['answer_in_passages']} of 50 \|", readme), mode
    for size, modes in results.items():
        found = " | ".join(str(result["answer_in_passages"]) for result in modes.values())
        assert f"| {int(size):,} | {found} |" in readme


