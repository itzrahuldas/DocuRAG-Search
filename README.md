# DocuRAG-Search

[![CI](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml)

Ask questions about a PDF and get short answers that name the page they come from.

It works in two ways: as a chat in the browser (Streamlit) and as an HTTP API (FastAPI). The search runs on your computer. Only the question, the earlier messages and the passages that were found go to a language model at [Groq](https://groq.com).

## What it does

- **Names the page.** The model is told to name a page for each fact. The app shows only pages that the model really received, so an invented page number never appears as a source. If the model names none, the app says so and lists the pages it searched.
- **Says when it doesn't know.** If the passages don't hold the answer, it says so and shows no pages.
- **Understands follow-ups.** "And in a hotel?" is first turned into a full question, then searched.
- **Keeps documents apart.** Each session has its own index in memory. Nothing is kept on disk, and nobody else can ask about your file.

## How it works

```
PDF → text per page → chunks with page numbers → search index (in memory)
                                                        ↓
question + earlier messages → full question → the 4 best chunks → Groq → answer with pages
```

The search has three modes, set with `SEARCH_MODE`:

| Mode | How it searches |
|---|---|
| `vector` (default) | Finds passages with a similar meaning, with the MiniLM model and FAISS |
| `hybrid` | Adds a word search (BM25), which finds codes and names, and merges both by rank |
| `rerank` | Takes the best 20 of the hybrid search and lets a second model sort them |

## Comparison of the searches

`python -m evals.evaluate run` asks 16 questions about an invented 8-page handbook and checks whether the right page is found. The handbook has short pages, so it is split into 23 chunks of at most 350 characters (the app uses 1,000). The time is the search alone on one laptop, without the language model.

| Search | Right page first | Right page in the top 4 | Mean reciprocal rank | Median time |
|---|---:|---:|---:|---:|
| vector | 75% | 100% | 0.88 | 16 ms |
| hybrid | 94% | 94% | 0.95 | 15 ms |
| rerank | 100% | 100% | 1.00 | 224 ms |

This set is small and was written for this project. It protects against mistakes, and CI runs it on every change, but it can't show which search is best. It does show a weakness of the word search: in one question, everyday words push the right page out of the top 4. A comparison on public documents with 50 questions is the next step.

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

**Chat:** `streamlit run app.py`, then open http://localhost:8501. The first upload downloads the search model (90 MB).

**API:** `uvicorn api:app`, then open http://localhost:8000/docs to try it. Or from Python:

```python
import httpx

api = "http://localhost:8000"
with open("your.pdf", "rb") as file:
    document = httpx.post(f"{api}/documents", files={"file": file}, timeout=120).json()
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
| `SEARCH_MODE` | `vector`, `hybrid` or `rerank` | `vector` |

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
- `evals/`: the comparison of the searches
- `tests/`: tests for all of it

## Limits

- PDFs need real text, at most 500 pages and 50 MB. Scanned pages would need text recognition first.
- Tables and pictures are read as plain text or not at all.
- It works best with English. The search model reads only the first 256 tokens of a chunk, and other languages need more tokens for the same text.
- An answer that needs facts from many pages can miss some, because the model sees only 4 passages.
- There is no login. The chat and the API are only reachable from your own computer. Put a login in front before you change that.
- The API keeps the last 20 documents in memory. They are gone after a restart.
- Your question and the found passages are sent to Groq. Don't use it for documents that must not leave your computer.
- A PDF can hold hidden instructions for the model. The prompt tells the model to ignore them, and the chat loads no pictures from answers and shows every link with its full address. Neither is a guarantee.
