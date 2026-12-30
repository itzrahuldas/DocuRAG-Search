"""Compare the searches on 50 questions about three public documents.

    python -m evals.public verify    download the documents, check that every answer is on the named pages
    python -m evals.public search    compare chunk sizes and searches, save evals/results/public_search.json

No key is needed. The questions were written from reading the documents, before any search ran on them. Each
question is asked about its own document, as in the app.
"""

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import NamedTuple

from src.ingestion import process_uploaded_pdf, read_pages
from src.search import MODES, DocumentIndex

FOLDER = Path(__file__).resolve().parent


class Source(NamedTuple):
    title: str
    url: str
    sha256: str


SOURCES = {
    "nist-ai-rmf": Source(
        "NIST AI 100-1, Artificial Intelligence Risk Management Framework (2023)",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
        "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1",
    ),
    "nist-zero-trust": Source(
        "NIST SP 800-207, Zero Trust Architecture (2020)",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf",
        "0290d6ece24874287316f4bf430fef770aa4ec08a2227c8f2c1e5b2ff975e03d",
    ),
    "uk-ghg-method": Source(
        "UK Government GHG Conversion Factors 2023, methodology paper (Open Government Licence v3.0)",
        "https://assets.publishing.service.gov.uk/media/647f50dd103ca60013039a8a/2023-ghg-cf-methodology-paper.pdf",
        "4e9902733031245f187e66e97a44353d2f30f053a23e4c56c146b3374804f0d6",
    ),
}


class Setting(NamedTuple):
    """The model always gets about 4,000 characters, so that no setting wins by sending more text."""

    chunk_size: int
    chunk_overlap: int
    passages: int


SETTINGS = (Setting(500, 100, 8), Setting(1000, 200, 4), Setting(2000, 400, 2))  # the app uses the first one


def load_documents() -> dict[str, bytes]:
    """Download each document once. A changed file is refused, because the page numbers may no longer fit."""
    folder = FOLDER / "public" / "documents"
    folder.mkdir(exist_ok=True)
    documents = {}
    for name, source in SOURCES.items():
        path = folder / f"{name}.pdf"
        if not path.exists():
            request = urllib.request.Request(source.url, headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
        documents[name] = path.read_bytes()
        if hashlib.sha256(documents[name]).hexdigest() != source.sha256:
            raise SystemExit(f"{path} is not the file that the questions were written for.")
    return documents


def read_questions(name: str = "questions") -> list[dict]:
    """"evidence" maps every page that holds the answer to the phrases that give it."""
    lines = (FOLDER / "public" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    for question in questions:
        question["evidence"] = {int(page): phrases for page, phrases in question.get("evidence", {}).items()}
    return questions


def plain(text: str) -> str:
    """Lower case, one space between words, and words that were split at the end of a line put together."""
    return " ".join(re.sub(r"-\s*\n\s*(?=[a-z])", "", text).split()).lower()


def verify(documents: dict[str, bytes], questions: list[dict]) -> list[str]:
    """Every page that counts as right must hold the text that answers the question."""
    pages = {name: [plain(text) for text in read_pages(data)] for name, data in documents.items()}
    return [
        f"{question['id']}: '{phrase}' is not on page {page}"
        for question in questions
        for page, phrases in question["evidence"].items()
        for phrase in phrases
        if plain(phrase) not in pages[question["document"]][page - 1]
    ]


def judge(question: dict, chunks: list, passages: int) -> dict:
    """Where the first right page is, and whether the answer is in the passages that the model gets."""
    evidence = question["evidence"]
    pages = [chunk.metadata["page"] for chunk in chunks]
    return {
        "position": next((position for position, page in enumerate(pages, start=1) if page in evidence), None),
        "answered": any(
            plain(phrase) in plain(chunk.page_content)
            for chunk in chunks[:passages]
            for phrase in evidence.get(chunk.metadata["page"], [])
        ),
    }


def summarise(questions: list[dict], judged: list[dict], milliseconds: list[float]) -> dict:
    positions = [entry["position"] for entry in judged]
    return {
        "right_page_first": sum(position == 1 for position in positions),
        "answer_in_passages": sum(entry["answered"] for entry in judged),
        "mean_reciprocal_rank": round(sum(1 / position for position in positions if position) / len(positions), 3),
        "median_ms": round(statistics.median(milliseconds), 1),
        "missed": [question["id"] for question, entry in zip(questions, judged, strict=True) if not entry["answered"]],
    }


def compare(documents: dict[str, bytes], questions: list[dict], setting: Setting) -> dict[str, dict]:
    indexes = {
        name: DocumentIndex(process_uploaded_pdf(data, name, setting.chunk_size, setting.chunk_overlap))
        for name, data in documents.items()
    }
    results = {}
    for mode in MODES:
        indexes[questions[0]["document"]].search("warm up", mode)  # loading the models doesn't count as search time
        judged, milliseconds = [], []
        for question in questions:
            start = time.perf_counter()
            chunks = indexes[question["document"]].search(question["question"], mode, k=10)
            milliseconds.append((time.perf_counter() - start) * 1000)
            judged.append(judge(question, chunks, setting.passages))
        results[mode] = summarise(questions, judged, milliseconds)
    return results


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["verify", "search"])
    command = parser.parse_args(arguments).command
    documents, questions = load_documents(), read_questions()

    if command == "verify":
        problems = verify(documents, questions)
        print("\n".join(problems) or f"The answers to all {len(questions)} questions are on the named pages.")
        return 1 if problems else 0

    results = {}
    print("| Chunk size | Search | Right page first | Answer in the passages | Mean reciprocal rank | Median time |")
    print("|---:|---|---:|---:|---:|---:|")
    for setting in SETTINGS:
        results[str(setting.chunk_size)] = compare(documents, questions, setting)
        for mode, result in results[str(setting.chunk_size)].items():
            counts = f"{result['right_page_first']} of {len(questions)} | {result['answer_in_passages']} of {len(questions)}"
            numbers = f"{result['mean_reciprocal_rank']:.2f} | {result['median_ms']:.0f} ms"
            print(f"| {setting.chunk_size} | {mode} | {counts} | {numbers} |", flush=True)
    path = FOLDER / "results" / "public_search.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
