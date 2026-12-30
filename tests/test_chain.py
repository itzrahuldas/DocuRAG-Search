import pytest
from conftest import FakeModel, WordEmbeddings

from src import models
from src.chain import NOT_FOUND, ask_question
from src.ingestion import process_uploaded_pdf
from src.search import DocumentIndex


@pytest.fixture
def index(handbook):
    return DocumentIndex(process_uploaded_pdf(handbook, "handbook.pdf"), WordEmbeddings())


def text_of(prompt):
    return "\n".join(message.content for message in prompt)


@pytest.mark.parametrize(
    ("answer", "pages"),
    [
        ("24 days [page 1].", [1]),
        ("Hotels 90 euros [Page 2], laptops 4 hours [page 3].", [2, 3]),
        ("Both [pages 1 and 3].", [1, 3]),
        ("24 days [page 1, page 1].", [1]),
    ],
)
def test_the_answer_shows_the_pages_that_the_model_names(index, answer, pages):
    result = ask_question(index, "What are the policies?", model=FakeModel(answer), k=3)
    assert result["answer"] == answer
    assert result["pages"] == pages and result["cited"]
    assert {source.metadata["page"] for source in result["sources"]} == set(pages)


def test_a_page_that_the_model_made_up_is_not_shown(index):
    result = ask_question(index, "How many days of paid leave?", model=FakeModel("24 days [page 1] [page 99]."), k=3)
    assert result["pages"] == [1]


@pytest.mark.parametrize("answer", ["24 days.", "24 days [page 99]."])
def test_without_a_usable_page_all_searched_pages_are_shown(index, answer):
    result = ask_question(index, "What are the policies?", model=FakeModel(answer), k=3)
    assert result["pages"] == [1, 2, 3] and not result["cited"]


def test_the_model_sees_the_found_text_with_page_numbers(index):
    model = FakeModel("24 days.")
    ask_question(index, "How many days of paid leave?", model=model, k=1)
    prompt = text_of(model.prompts[0])
    assert "[Page 1]" in prompt and "24 days of paid leave" in prompt
    assert "lost laptop" not in prompt


def test_pages_are_listed_once_and_in_order(index):
    index.search = lambda *args, **kwargs: [index.chunks[2], index.chunks[0], index.chunks[2]]
    assert ask_question(index, "x", model=FakeModel("y"))["pages"] == [1, 3]


@pytest.mark.parametrize("answer", [NOT_FOUND, NOT_FOUND.replace("'", "\u2019")])
def test_an_answer_that_was_not_found_shows_no_pages(index, answer):
    result = ask_question(index, "Who won the world cup?", model=FakeModel(answer))
    assert result["pages"] == [] and result["sources"] == [] and not result["cited"]


def test_a_first_question_needs_one_call(index):
    model = FakeModel("24 days.")
    result = ask_question(index, "How many days of paid leave?", model=model)
    assert len(model.prompts) == 1
    assert result["search_query"] == "How many days of paid leave?"


def test_a_follow_up_uses_the_earlier_messages(index):
    """"And in a hotel?" alone finds nothing. The model first turns it into a full question."""
    model = FakeModel("What may a hotel cost per night?", "At most 90 euros.")
    history = [
        {"role": "user", "content": "Which train class is paid?"},
        {"role": "assistant", "content": "Second class."},
    ]
    result = ask_question(index, "And in a hotel?", history, model=model, k=1)
    assert result["search_query"] == "What may a hotel cost per night?"
    assert result["pages"] == [2]
    for prompt in model.prompts:
        assert "Which train class is paid?" in text_of(prompt) and "Second class." in text_of(prompt)
    assert model.prompts[1][-1].content == "And in a hotel?"


def test_only_the_last_messages_are_sent(index):
    history = [{"role": "user", "content": f"message {n}"} for n in range(20)]
    model = FakeModel("a question", "an answer")
    ask_question(index, "x", history, model=model)
    assert "message 19" in text_of(model.prompts[1]) and "message 13" not in text_of(model.prompts[1])


def test_the_search_mode_comes_from_the_environment(index, monkeypatch):
    used = []
    index.search = lambda query, mode, k: used.append(mode) or index.chunks[:1]
    ask_question(index, "x", model=FakeModel("y"))
    monkeypatch.setenv("SEARCH_MODE", "rerank")
    ask_question(index, "x", model=FakeModel("y"))
    assert used == [models.DEFAULT_SEARCH_MODE, "rerank"]


def test_the_model_name_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-value")
    assert models.get_chat_model().model_name == "openai/gpt-oss-120b"
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    model = models.get_chat_model()
    assert model.model_name == "openai/gpt-oss-20b"
    assert model.request_timeout == 20 and model.max_retries == 1


@pytest.mark.parametrize("key", [None, "", "your_groq_api_key_here"])
def test_a_missing_key_gets_a_clear_message(monkeypatch, key):
    if key is not None:
        monkeypatch.setenv("GROQ_API_KEY", key)
    with pytest.raises(models.MissingKey, match="GROQ_API_KEY"):
        models.get_chat_model()
