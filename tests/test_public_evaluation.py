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
from src import models
from src.chain import NOT_FOUND, ask_question
from src.ingestion import process_uploaded_pdf


def chunk(page, text):
    return Document(page_content=text, metadata={"source": "a.pdf", "page": page})


def test_there_are_fifty_complete_questions():
    questions = public.read_questions()
    assert len({question["id"] for question in questions}) == len(questions) == 50
    for question in questions:
        assert question["document"] in public.SOURCES
        assert question["evidence"] and all(question["evidence"].values())
        assert answers.states(question["answer"], question), question["id"]


def test_the_fact_check_can_say_no():
    """A pattern that accepts everything would make every answer look right."""
    questions = public.read_questions()
    for question in questions:
        assert not answers.states(NOT_FOUND, question), question["id"]
        others = [other for other in questions if other["document"] != question["document"]]
        assert sum(answers.states(other["answer"], question) for other in others) <= 4, question["id"]


@pytest.mark.parametrize(
    ("name", "answer", "right"),
    [
        ("z11", "They don\u2019t have to [page 31].", True),
        ("z11", "Yes. They must use the VPN, not another way.", False),
        ("a05", "The framework doesn\u2019t prescribe a level.", True),
        ("a05", "The document does not say anything about it.", False),
        ("a14", "No, this should be carried out by others.", True),
        ("a13", "There is no difference between the Current and the Target Profile.", False),
        ("u01", "By 8\u202f% [page 103].", True),
        ("u08", "18% more.", True),
        ("u08", "18% less.", False),
        ("u08", "25% more [page 18].", False),
        ("u10", "The 5th Assessment Report, over 100 years.", True),
        ("u13", "8 hours [page 10].", False),
        ("u16", "Since 1 April 2019 [page 125].", True),
        ("z06", "An agent must be installed on every device.", False),
        ("z06", "Client devices don't need any software.", True),
        ("z13", "Traffic is blocked.", False),
    ],
)
def test_the_fact_check_on_single_answers(name, answer, right):
    question = next(question for question in public.read_questions() if question["id"] == name)
    assert answers.states(answer, question) is right


def test_a_partly_found_answer_is_no_refusal():
    assert answers.is_refusal(NOT_FOUND.replace("'", "\u2019"))
    assert not answers.is_refusal(f"At most 90 euros [page 2]. Breakfast: {NOT_FOUND}")


def test_every_setting_sends_the_same_amount_of_text():
    assert {setting.chunk_size * setting.passages for setting in public.SETTINGS} == {4000}


def test_the_app_uses_the_setting_that_was_measured():
    reading, asking = inspect.signature(process_uploaded_pdf).parameters, inspect.signature(ask_question).parameters
    app = (reading["chunk_size"].default, reading["chunk_overlap"].default, asking["k"].default)
    assert app == tuple(public.SETTINGS[0])


def test_verify_finds_a_wrong_page():
    documents = {"a": make_pdf(["Nothing here.", "The review takes place in 2028."])}
    question = {"id": "x", "document": "a", "evidence": {2: ["review takes", "takes place in 2028"]}}
    assert public.verify(documents, [question]) == []
    wrong = {**question, "evidence": {1: ["takes place in 2028"]}}
    assert public.verify(documents, [wrong]) == ["x: 'takes place in 2028' is not on page 1"]


def test_words_split_at_the_end_of_a_line_are_put_together():
    assert public.plain("The organi-\nzation  reviews\nit") == "the organization reviews it"


def test_a_right_page_without_the_answer_does_not_count_as_answered():
    question = {"evidence": {7: ["no later than 2028", "another way to say it"]}}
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


def test_the_comparison_uses_every_mode_and_the_given_setting(monkeypatch):
    calls = []

    class Index:
        def __init__(self, chunks):
            pass

        def search(self, query, mode, k=8):
            calls.append((query, mode, k))
            # The right page is always second, the answer only in the third passage.
            return [chunk(1, "x"), chunk(2, "nothing"), chunk(2, "the answer")]

    monkeypatch.setattr(public, "DocumentIndex", Index)
    monkeypatch.setattr(public, "process_uploaded_pdf", lambda *args: calls.append(args[1:]) or [])
    questions = [{"id": "q", "document": "a", "question": "Why?", "evidence": {2: ["the answer"]}}]
    results = public.compare({"a": b""}, questions, public.Setting(700, 70, 2))
    assert calls[0] == ("a", 700, 70)
    assert [call[1] for call in calls[1:] if call[0] == "Why?"] == ["vector", "hybrid", "rerank"]
    assert {call[2] for call in calls[1:] if call[0] == "Why?"} == {10}
    assert [result["answer_in_passages"] for result in results.values()] == [0, 0, 0]
    assert [result["mean_reciprocal_rank"] for result in results.values()] == [0.5, 0.5, 0.5]
    results = public.compare({"a": b""}, questions, public.Setting(700, 70, 3))
    assert all(result["answer_in_passages"] == 1 for result in results.values())


# --- Answers of the language model ------------------------------------------------------------------------


class PaidModel(FakeModel):
    def invoke(self, messages):
        message = super().invoke(messages)
        usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
        return AIMessage(message.content, usage_metadata=usage)


@pytest.fixture
def small_evaluation(monkeypatch, tmp_path):
    """Two questions about a two-page document instead of 56 about three."""
    known = {"id": "q1", "document": "a", "question": "How many days of leave?"}
    known |= {"evidence": {1: ["24"]}, "facts": [r"\b24\b"]}
    questions = {"questions": [known], "unanswerable": [{"id": "n1", "document": "a", "question": "Who won?"}]}
    monkeypatch.setattr(answers, "read_questions", lambda name="questions": questions[name])
    monkeypatch.setattr(answers, "load_documents", lambda: {"a": make_pdf(["24 days of leave.", "Hotels cost 90 euros."])})
    monkeypatch.setattr(answers, "ANSWERS", tmp_path / "answers.jsonl")
    monkeypatch.setattr(answers, "MODES", ("vector", "hybrid"))
    model = PaidModel(*["24 days [page 1].", NOT_FOUND] * 2)
    monkeypatch.setattr("src.models.get_chat_model", lambda timeout, max_retries: model if max_retries == 0 else None)
    return model


def test_the_price_is_right():
    assert answers.cost("openai/gpt-oss-120b", 1_000_000, 0) == 0.33
    assert answers.cost("openai/gpt-oss-120b", 0, 1_000_000) == 0.71
    assert answers.cost("openai/gpt-oss-120b", 6_000, models.MAX_ANSWER_TOKENS) < answers.RESERVE


def test_a_local_model_costs_nothing_and_needs_no_limit(small_evaluation, monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    assert answers.main(["run"]) == 0
    assert {(row["model"], row["cost"]) for row in answers.read_answers()} == {("qwen3.5:4b", 0.0)}


def test_a_run_saves_every_answer_and_continues_where_it_stopped(small_evaluation):
    price = answers.cost("openai/gpt-oss-120b", 1000, 100)
    with pytest.raises(SystemExit, match="limit is"):
        answers.run(limit=answers.RESERVE + 2.5 * price)
    assert len(answers.read_answers()) == 3
    with pytest.raises(SystemExit, match="limit is"):  # the limit counts all runs together
        answers.run(limit=answers.RESERVE + 2.5 * price)
    assert len(small_evaluation.prompts) == 3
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
    rows[0] |= {"faithfulness": 0.5, "judge": "some/judge"}
    rows[2] |= {"answer": "30 days.", "cited": False}
    answers.write_answers(rows)
    lines = answers.table().splitlines()
    assert lines[2].startswith("| vector | 1 of 1 | 1 of 1 | 0.50 (1 judged) | 1 of 1 |")
    assert lines[3].startswith("| hybrid | 0 of 1 | 0 of 1 | not judged | 1 of 1 |")
    assert "judged by some/judge" in lines[-1]


def test_a_lost_answer_is_saved_as_lost_and_does_not_stop_the_run(small_evaluation):
    small_evaluation.answers[0] = "  "
    answers.run(limit=1)
    rows = answers.read_answers()
    assert len(rows) == 4 and rows[0]["error"] == "NoAnswer" and rows[0]["cost"] > 0
    assert "| vector | 0 of 1 | 0 of 1 |" in answers.table() and "vector: 0 refusals" in answers.table()
    assert "1 lost answers" in answers.table()


def test_three_failures_in_a_row_stop_the_run_without_leaving_traces(small_evaluation):
    invoke, broken = small_evaluation.invoke, [False, True, True, True]

    def sometimes(messages):
        if broken and broken.pop(0):
            raise groq.APITimeoutError(request=httpx.Request("POST", "https://x.org"))
        return invoke(messages)

    small_evaluation.invoke = sometimes
    with pytest.raises(SystemExit, match="APITimeoutError"):
        answers.run(limit=1)
    assert [row["id"] for row in answers.read_answers()] == ["q1"]
    small_evaluation.answers = [NOT_FOUND, "24 days [page 1].", NOT_FOUND]
    answers.run(limit=1)
    assert len(answers.read_answers()) == 4


def test_answers_of_two_models_are_not_mixed(small_evaluation, monkeypatch):
    answers.run(limit=1)
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    with pytest.raises(SystemExit, match="another model"):
        answers.run(limit=1)


def test_judging_skips_refusals_and_survives_an_error(small_evaluation, monkeypatch):
    small_evaluation.answers = ["24 days [page 1].", "Team A won.", "24 days [page 1].", NOT_FOUND]
    answers.run(limit=1)
    values, seen = [RuntimeError("no valid JSON"), 1.0], []

    def fake_ragas(judge_model, budget):
        async def faithfulness(question, answer, passages):
            seen.append(passages)
            budget.spent += 0.001
            value = values.pop(0)
            if isinstance(value, Exception):
                raise value
            return value

        return faithfulness

    monkeypatch.setattr(answers, "ragas_faithfulness", fake_ragas)
    answers.judge(limit=1, searches=("rerank",))
    assert not seen  # there are only answers of the two other searches
    answers.judge(limit=1)
    answers.judge(limit=1)  # nothing is judged twice
    rows = answers.read_answers()
    assert [row.get("faithfulness", "not judged") for row in rows] == [None, "not judged", 1.0, "not judged"]
    assert rows[0]["judge_error"] == "RuntimeError" and rows[2]["judge_cost"] == pytest.approx(0.001)
    assert all("Page 1" in "".join(passages) and "Page 2" in "".join(passages) for passages in seen)
    assert "1.00 (1 judged)" in answers.table()
    monkeypatch.setenv("JUDGE_MODEL", "other:1b")
    with pytest.raises(SystemExit, match="another judge"):
        answers.judge(limit=1)


def test_the_judge_is_checked_with_right_and_wrong_answers(small_evaluation, monkeypatch, tmp_path):
    names = {"wrong_answers": [{"id": "q1", "answer": "30 days."}]}
    read = answers.read_questions
    monkeypatch.setattr(answers, "read_questions", lambda name="questions": names.get(name) or read(name))
    monkeypatch.setattr(answers, "JUDGE_CHECK", tmp_path / "check.json")
    known = answers.read_questions()[0]
    known["answer"] = "24 days."
    seen = []

    def fake_ragas(model, budget):
        async def faithfulness(question, answer, passages):
            seen.append(answer)
            assert "24 days of leave" in passages[0]
            return 1.0  # a judge that likes everything

        return faithfulness

    monkeypatch.setattr(answers, "ragas_faithfulness", fake_ragas)
    answers.check_judge(limit=1)
    answers.check_judge(limit=1)  # nothing is asked twice
    assert seen == ["24 days.", "30 days."]
    rows = json.loads((tmp_path / "check.json").read_text(encoding="utf-8"))
    assert "accepts 1 of 1 right answers and rejects 0 of 1 wrong ones" in answers.judge_quality(rows, rows[0]["judge"])


def test_the_published_table_can_be_repeated_without_own_answers(tmp_path, monkeypatch, capsys):
    """On a fresh clone there are only the published answers, and they must survive the command."""
    monkeypatch.setattr(answers, "ANSWERS", tmp_path / "none.jsonl")
    before = answers.PUBLISHED.read_bytes()
    assert answers.main(["table"]) == 0
    assert answers.PUBLISHED.read_bytes() == before
    readme = (public.FOLDER.parent / "README.md").read_text(encoding="utf-8")
    table = [line for line in capsys.readouterr().out.splitlines() if line.startswith(("| vector", "| hybrid", "| rerank"))]
    assert len(table) == 3
    for line in table:
        name, facts, pages, _, refused, seconds, _ = (cell.strip() for cell in line.strip("|").split("|"))
        (row,) = [row for row in readme.splitlines() if f"`{name}`" in row and refused in row and row.startswith("|")]
        assert [cell.strip(" *") for cell in row.strip("|").split("|")][1:5] == [facts, pages, refused, seconds]


def test_a_judge_without_a_verdict_gets_no_credit():
    rows = [{"judge": "j", "right": right, "score": None} for right in (True, False)]
    assert "accepts 0 of 1 right answers and rejects 0 of 1 wrong ones" in answers.judge_quality(rows, "j")


def test_a_judge_at_groq_needs_a_groq_key(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("OPENAI_API_KEY", "for another company")
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        answers.main(["judge", "--limit", "1"])


def test_every_wrong_answer_is_really_wrong():
    questions = {question["id"]: question for question in public.read_questions()}
    wrong = public.read_questions("wrong_answers")
    assert len(wrong) == 20
    assert not [entry["id"] for entry in wrong if answers.states(entry["answer"], questions[entry["id"]])]


def test_an_unknown_price_stops_before_the_first_call(small_evaluation, monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "some/new-model")
    with pytest.raises(SystemExit, match="Add the price"):
        answers.run(limit=1)
    assert small_evaluation.prompts == []


@pytest.mark.parametrize(("seconds", "stops"), [("7", False), ("600", True)])
def test_a_short_limit_is_waited_out_and_a_long_one_stops_the_run(small_evaluation, monkeypatch, seconds, stops):
    slept, clock = [], [0.0]

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(answers.time, "sleep", sleep)
    monkeypatch.setattr(answers.time, "perf_counter", lambda: clock[0])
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
        assert {row["seconds"] for row in answers.read_answers()} == {0}  # the pause is not answer time


def test_spending_needs_a_limit_and_a_key(capsys):
    with pytest.raises(SystemExit):
        answers.main(["run"])
    assert "--limit" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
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


