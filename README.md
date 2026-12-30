# DocuRAG-Search

[![CI](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml)

Ask questions about a PDF and get short answers that name the page they come from.

It works in two ways: as a chat in the browser (Streamlit) and as an HTTP API (FastAPI). The search runs on your computer. Only the question, the earlier messages and the passages that were found go to a language model at [Groq](https://groq.com).

## Which search finds the answer?

I compared three searches on 50 questions about three public documents with 260 pages: two NIST guides and a UK methodology paper on emission factors.

| Search | Answer found | Right page first | Median search time |
|---|---:|---:|---:|
| Vectors (`vector`) | 41 of 50 | 33 of 50 | 10 ms |
| Vectors and words (`hybrid`) | 45 of 50 | 31 of 50 | 13 ms |
| The same, then sorted by a second model (`rerank`) | 47 of 50 | 39 of 50 | 353 ms |

"Answer found" means that the text with the answer is among the passages that the language model gets. The time is that of the search alone, on the processor of a laptop, without a graphics card. Re-ranking found the most answers at every chunk size I tried, so the app uses it. That is a good sign, not proof: see [how it was measured](#how-the-searches-were-compared).

## What it does

- **Names the page.** The model is told to name a page for each fact. The app shows only pages that the model really received, so an invented page number never appears as a source. If the model names none, the app says so and lists the pages it searched.
- **Says when it doesn't know.** If the passages don't hold the answer, it says so and shows no pages.
- **Understands follow-ups.** "And in a hotel?" is first turned into a full question, then searched.
- **Keeps documents apart.** Each session has its own index in memory. Nothing is kept on disk, and nobody else can ask about your file.

## How it works

```
PDF → text per page → chunks with page numbers → search index (in memory)
                                                        ↓
question + earlier messages → full question → the 8 best chunks → Groq → answer with pages
```

The search has three modes, set with `SEARCH_MODE`:

| Mode | How it searches |
|---|---|
| `vector` | Finds passages with a similar meaning, with the MiniLM model and FAISS |
| `hybrid` | Adds a word search (BM25), which finds codes and names, and merges both by rank |
| `rerank` (default) | Takes the best 20 of the hybrid search and lets a second model sort them |

## How the searches were compared

```
python -m evals.public verify
python -m evals.public search
```

The first command downloads the documents and checks that every answer is on the named pages. The second runs the comparison (about 5 minutes). Neither needs a key.

**Documents:** [NIST AI Risk Management Framework](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf), [NIST Zero Trust Architecture](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf) and [UK methodology paper for the 2023 conversion factors](https://assets.publishing.service.gov.uk/media/647f50dd103ca60013039a8a/2023-ghg-cf-methodology-paper.pdf). The questions quote short phrases from them. The UK paper is public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

**Questions:** written from reading the documents, before any search ran on them. After the first run I reread the passages behind every miss of every search and corrected what counts as an answer for six questions. That changed the row for 500 characters from 40, 45, 48 to 41, 45, 47.

**Chunk size:** the model always gets about 4,000 characters, so no setting wins by sending more text. Answers found, out of 50:

| Characters per chunk | `vector` | `hybrid` | `rerank` |
|---:|---:|---:|---:|
| 500 | 41 | 45 | 47 |
| 1,000 | 39 | 43 | 45 |
| 2,000 | 33 | 39 | 44 |

The vector model reads only the first 256 tokens of a chunk, which holds back the large chunks.

**How sure is this?**

- At 500 characters, re-ranking finds 7 answers that vectors alone miss, and misses 1 that they find (sign test: p = 0.07). At 1,000 characters it is 8 to 2 (p = 0.11), at 2,000 it is 13 to 2 (p = 0.007).
- The lead over `hybrid` (3 to 1) and the choice of 500 over 1,000 characters (2 to 0) could be chance.
- Nine settings were compared on the same 50 questions, so expect a little less on other documents.

**Not measured yet:** the answers of the language model. `evals/answers.py` is ready for that. It checks key facts, pages, faithfulness (with RAGAS), time and cost, but it needs a Groq key.

A second, small set runs in CI on every change: 16 questions about an invented handbook (`python -m evals.evaluate check`). It is there to notice mistakes, not to compare.

## Run it

You need Python 3.11 and a free [Groq key](https://console.groq.com/keys).

```
git clone https://github.com/itzrahuldas/DocuRAG-Search.git
cd DocuRAG-Search
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Then put your key into `.env`. On macOS or Linux use `source .venv/bin/activate` and `cp .env.example .env`. On Linux, this avoids several gigabytes of GPU files:

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

**Chat:** `streamlit run app.py`, then open http://localhost:8501. The first upload downloads the two search models (90 MB each).

**API:** `uvicorn api:app`, then open http://localhost:8000/docs to try it. Or from Python:

```python
import httpx

api = "http://localhost:8000"
with open("your.pdf", "rb") as file:
    document = httpx.post(f"{api}/documents", files={"file": file}, timeout=600).json()
answer = httpx.post(
    f"{api}/documents/{document['document_id']}/questions",
    json={"question": "What is this document about?"},
    timeout=60,
)
print(answer.json())
```

| Setting in `.env` | Meaning | Default |
|---|---|---|
| `GROQ_API_KEY` | your key | none |
| `GROQ_MODEL` | any [current Groq model](https://console.groq.com/docs/models) | `openai/gpt-oss-120b` |
| `SEARCH_MODE` | `vector`, `hybrid` or `rerank` | `rerank` |

## Tests

```
pip install -r requirements-dev.txt
pytest
python -m evals.evaluate check
```

The tests use a fake language model, so they need no key and no network. The second command needs no key either, but it downloads two small models.

## What is in the repo

- `app.py`: the chat
- `api.py`: the HTTP API
- `src/ingestion.py`: from PDF to chunks with page numbers
- `src/search.py`: the three searches
- `src/chain.py`: the prompts, the follow-up questions and the page numbers
- `src/models.py`: the models and their settings
- `evals/`: the questions, the comparisons and their results
- `tests/`: tests for all of it

## Limits

- PDFs need real text, at most 500 pages and 50 MB. Scanned pages would need text recognition first.
- Tables and pictures are read as plain text or not at all.
- It works best with English, because the search models were trained on English text.
- An answer that needs facts from many pages can miss some, because the model sees only 8 short passages.
- There is no login. The chat and the API are only reachable from your own computer. Put a login in front before you change that.
- The API keeps the last 20 documents in memory. They are gone after a restart.
- Your question and the found passages are sent to Groq. Don't use it for documents that must not leave your computer.
- A PDF can hold hidden instructions for the model. The prompt tells the model to ignore them, and the chat loads no pictures from answers and shows every link with its full address. Neither is a guarantee.
