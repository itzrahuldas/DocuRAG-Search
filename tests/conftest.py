"""Fakes, so that the tests need no key, no network and no model download."""

import hashlib
import re
import sys
from pathlib import Path

import pytest
from fpdf import FPDF
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PAGES = [
    "Holiday policy. Every employee gets 24 days of paid leave per year.",
    "Travel policy. Train tickets are paid in second class. Hotels cost at most 90 euros per night.",
    "Security policy. Report a lost laptop to the help desk within 4 hours.",
]


class WordEmbeddings(Embeddings):
    """Texts that share words get similar vectors. Good enough to test a search."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
        length = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / length for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class WordReranker:
    """The more words of the question a text holds, the better."""

    def predict(self, pairs):
        return [len(set(re.findall(r"\w+", query.lower())) & set(re.findall(r"\w+", text.lower()))) for query, text in pairs]


class FakeModel:
    """Gives the prepared answers in order and remembers every prompt."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(self.answers.pop(0))


def make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


@pytest.fixture
def handbook() -> bytes:
    return make_pdf(PAGES)


@pytest.fixture(autouse=True)
def no_real_models(monkeypatch):
    """No test may call Groq or download a model."""
    monkeypatch.setattr("src.models.get_embeddings_model", WordEmbeddings)
    monkeypatch.setattr("src.models.get_reranker", WordReranker)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    for name in ("GROQ_MODEL", "CHAT_PROVIDER", "OLLAMA_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SEARCH_MODE", raising=False)
