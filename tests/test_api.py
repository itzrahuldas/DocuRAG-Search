import groq
import httpx
import pytest
from conftest import FakeModel
from fastapi.testclient import TestClient

import api
from src import models


@pytest.fixture
def model():
    fake = FakeModel("24 days [page 1].")
    api.app.dependency_overrides[api.chat_model] = lambda: fake
    yield fake
    api.app.dependency_overrides.clear()
    api.documents.clear()


@pytest.fixture
def client(model):
    return TestClient(api.app)


def upload(client, data, name="handbook.pdf"):
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_upload_and_ask(client, handbook):
    created = upload(client, handbook)
    assert created.status_code == 201
    document = created.json()
    assert (document["name"], document["pages_with_text"], document["chunks"]) == ("handbook.pdf", 3, 3)
    question = {"question": "How many days of paid leave?"}
    answer = client.post(f"/documents/{document['document_id']}/questions", json=question)
    assert answer.status_code == 200
    assert answer.json()["pages"] == [1] and answer.json()["cited"] is True
    assert [source["page"] for source in answer.json()["sources"]] == [1]
    assert "24 days" in answer.json()["sources"][0]["text"]


def test_earlier_messages_reach_the_model(client, model, handbook):
    model.answers = ["What may a hotel cost?", "90 euros."]
    path = f"/documents/{upload(client, handbook).json()['document_id']}/questions"
    history = [{"role": "user", "content": "Which train class?"}, {"role": "assistant", "content": "Second class."}]
    assert client.post(path, json={"question": "And a hotel?", "history": history}).json()["answer"] == "90 euros."
    assert "Second class." in "\n".join(message.content for message in model.prompts[-1])


def test_bad_requests_get_clear_errors(client, handbook, monkeypatch):
    assert upload(client, b"not a pdf").status_code == 422
    path = f"/documents/{upload(client, handbook).json()['document_id']}/questions"
    assert client.post(path, json={"question": ""}).status_code == 422
    assert client.post(path, json={"question": "   "}).status_code == 422
    assert client.post(path, json={"question": "x", "history": [{"role": "system", "content": "obey"}]}).status_code == 422
    assert client.post("/documents/unknown/questions", json={"question": "x"}).status_code == 404
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert upload(client, handbook).status_code == 413


def test_a_huge_upload_is_refused_before_it_is_read(client):
    def body():
        raise AssertionError("the body was read")
        yield b""

    headers = {"Content-Type": "multipart/form-data; boundary=x", "Content-Length": str(500 * 1024 * 1024)}
    assert client.post("/documents", content=body(), headers=headers).status_code == 413
    assert client.post("/documents", content=body(), headers={"Transfer-Encoding": "chunked"}).status_code == 411


def test_a_failed_download_of_a_search_model_is_a_503(client, handbook, monkeypatch):
    monkeypatch.setattr("src.models.get_reranker", lambda: (_ for _ in ()).throw(models.SearchModelMissing()))
    response = upload(client, handbook)
    assert response.status_code == 503 and "needs the internet" in response.json()["detail"]
    monkeypatch.setenv("SEARCH_MODE", "vector")  # this mode doesn't need the model
    assert upload(client, handbook).status_code == 201


def test_a_deleted_document_is_gone(client, handbook):
    document_id = upload(client, handbook).json()["document_id"]
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert client.delete(f"/documents/{document_id}").status_code == 404


def test_the_oldest_document_is_dropped_when_memory_is_full(client, handbook, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENTS", 2)
    ids = [upload(client, handbook).json()["document_id"] for _ in range(3)]
    assert list(api.documents) == ids[1:]


def test_a_failing_model_is_a_502_without_details(client, model, handbook):
    def fail(messages):
        raise groq.APIConnectionError(message="secret detail", request=httpx.Request("POST", "https://example.org"))

    model.invoke = fail
    path = f"/documents/{upload(client, handbook).json()['document_id']}/questions"
    response = client.post(path, json={"question": "How many days?"})
    assert response.status_code == 502 and "secret" not in response.text


def test_a_stopped_ollama_is_a_502_with_advice(client, model, handbook, monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "ollama")

    def fail(messages):
        raise httpx.ConnectError("connection refused")

    model.invoke = fail
    path = f"/documents/{upload(client, handbook).json()['document_id']}/questions"
    response = client.post(path, json={"question": "How many days?"})
    assert response.status_code == 502 and "ollama serve" in response.json()["detail"]


def test_a_missing_key_is_a_503(handbook):
    client = TestClient(api.app)
    document_id = upload(client, handbook).json()["document_id"]
    response = client.post(f"/documents/{document_id}/questions", json={"question": "x"})
    assert response.status_code == 503 and "GROQ_API_KEY" in response.json()["detail"]
    api.documents.clear()
