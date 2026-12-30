"""Compare the three kinds of search on questions whose right pages are known.

    python -m evals.evaluate run      search every question, save evals/results/sample.json
    python -m evals.evaluate check    compare a new run with the floors below (used in CI)

No key is needed: embeddings and re-ranking run on this computer. The document is an invented handbook
(evals/sample/handbook.txt), which is turned into a real PDF first, so that reading PDFs is tested too.
The time is that of the search alone, without reading the PDF and without the language model.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from fpdf import FPDF

from src.ingestion import process_uploaded_pdf
from src.search import MODES, DocumentIndex

FOLDER = Path(__file__).resolve().parent
K = 4  # passages that the language model gets
CHUNK_SIZE, CHUNK_OVERLAP = 350, 50  # smaller than in the app, because the pages of the sample are short
# Mean reciprocal rank, a little below the measured values. The floor of rerank is above the result of hybrid,
# so that a re-ranking step that does nothing is noticed.
FLOORS = {"vector": 0.85, "hybrid": 0.92, "rerank": 0.98}


def sample_pdf() -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for page in (FOLDER / "sample" / "handbook.txt").read_text(encoding="utf-8").split("\n=====\n"):
        pdf.add_page()
        pdf.multi_cell(0, 6, page.strip())
    return bytes(pdf.output())


def read_questions() -> list[dict]:
    lines = (FOLDER / "sample" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def score(ranked_pages: list[list[int]], right_pages: list[list[int]]) -> dict[str, float]:
    """ranked_pages holds, for every question, the pages of the found chunks, best first."""
    positions = [
        next((position for position, page in enumerate(found, start=1) if page in right), None)
        for found, right in zip(ranked_pages, right_pages, strict=True)
    ]
    count = len(positions)
    return {
        "right_page_first": sum(position == 1 for position in positions) / count,
        "right_page_in_top_k": sum(position is not None and position <= K for position in positions) / count,
        "mean_reciprocal_rank": round(sum(1 / position for position in positions if position) / count, 3),
    }


def evaluate(index: DocumentIndex, questions: list[dict]) -> dict[str, dict]:
    results = {}
    for mode in MODES:
        index.search("warm up", mode, k=K)  # loads the models, so that this doesn't count as search time
        ranked, times = [], []
        for question in questions:
            start = time.perf_counter()
            found = index.search(question["question"], mode, k=10)
            times.append((time.perf_counter() - start) * 1000)
            ranked.append([chunk.metadata["page"] for chunk in found])
        results[mode] = {
            **score(ranked, [question["pages"] for question in questions]),
            "median_ms": round(statistics.median(times), 1),
            "missed": [q["id"] for q, pages in zip(questions, ranked, strict=True) if not set(q["pages"]) & set(pages[:K])],
        }
    return results


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "check"])
    command = parser.parse_args(arguments).command

    questions = read_questions()
    index = DocumentIndex(process_uploaded_pdf(sample_pdf(), "handbook.pdf", CHUNK_SIZE, CHUNK_OVERLAP))
    results = evaluate(index, questions)

    print(f"{len(questions)} questions, {len(index.chunks)} chunks of at most {CHUNK_SIZE} characters\n")
    print(f"| Search | Right page first | Right page in the top {K} | Mean reciprocal rank | Median time |")
    print("|---|---:|---:|---:|---:|")
    for mode, result in results.items():
        shares = f"{result['right_page_first']:.0%} | {result['right_page_in_top_k']:.0%}"
        print(f"| {mode} | {shares} | {result['mean_reciprocal_rank']:.2f} | {result['median_ms']:.0f} ms |")
        if result["missed"]:
            print(f"|  | missed: {', '.join(result['missed'])} | | | |")

    if command == "run":
        path = FOLDER / "results" / "sample.json"
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
        return 0
    low = [mode for mode in MODES if results[mode]["mean_reciprocal_rank"] < FLOORS[mode]]
    print(f"\nBelow the floor: {', '.join(low)}" if low else "\nEvery search is at or above its floor.")
    return 1 if low else 0


if __name__ == "__main__":
    sys.exit(main())
