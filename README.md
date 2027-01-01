# DocuRAG-Search

[![CI](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml/badge.svg)](https://github.com/itzrahuldas/DocuRAG-Search/actions/workflows/ci.yml)

Ask questions about a PDF and get short answers that name the page they come from.

It works in two ways: as a chat in the browser (Streamlit) and as an HTTP API (FastAPI). The answers come from a language model of your choice: a free one on your own computer ([Ollama](https://ollama.com)), so that your document never leaves it, or a larger one in the cloud ([Groq](https://groq.com)).

![A chat about a NIST guide, answered by a model on the same laptop](assets/demo.jpg)

## How good are the answers?

I asked 50 questions about three public documents, and 6 more that the documents can't answer. The answers come from `qwen3.5:4b`, a free model that runs on a laptop graphics card with 6 GB:

| Search | Right facts | Names a right page | Admits it doesn't know | Median time | Cost |
|---|---:|---:|---:|---:|---:|
| Vectors (`vector`) | 41 of 50 | 40 of 50 | 6 of 6 | 1.3 s | $0 |
| Vectors and words (`hybrid`) | 46 of 50 | 44 of 50 | 6 of 6 | 1.4 s | $0 |
| The same, then sorted by a second model (`rerank`, used by the app) | **46 of 50** | **47 of 50** | 6 of 6 | 1.8 s | $0 |

`python -m evals.answers table` prints these numbers.

- **Right facts:** the answer holds the key facts of the reference answer. This is a simple pattern check. Reading the 50 answers of the last row confirms it, with three doubtful cases: two count as right although a part of the answer is wrong (`a14`, `z02`), and one counts as wrong although it can be defended (`a05`).
- **Supported by the document:** for 49 of the 50 answers of the last row, the passages support every statement (RAGAS faithfulness, 0.995 on average). The judge is another local model, `granite4.1:8b`. I tested it first: it accepted 20 of 20 right answers and rejected 20 of 20 wrong ones.
- **That score is too kind.** It only asks whether a statement stands in the passages, not whether it answers the question. The wrong answer in the next point got full marks.
- **Mistakes look confident.** Asked about regular taxis, the model gives the number for black cabs, with a page. Check the page before you rely on an answer.

All answers are in [`evals/results/answers.json`](evals/results/answers.json). [How the searches were compared](#how-the-searches-were-compared) describes the questions and the limits.

## Which search finds the answer?

The same 50 questions, without a language model. The documents have 260 pages: two NIST guides and a UK methodology paper on emission factors.

| Search | Answer found | Right page first | Median search time |
|---|---:|---:|---:|
| Vectors (`vector`) | 41 of 50 | 33 of 50 | 10 ms |
| Vectors and words (`hybrid`) | 45 of 50 | 31 of 50 | 13 ms |
| The same, then sorted by a second model (`rerank`) | 47 of 50 | 39 of 50 | 353 ms |

"Answer found" means that the text with the answer is among the passages that the language model gets. The time is that of the search alone, on the processor of a laptop, without using its graphics card. Re-ranking found the most answers at every chunk size I tried, so the app uses it. That is a good sign, not proof: see [how it was measured](#how-the-searches-were-compared).

## What it does

- **Names the page.** The model is told to name a page for each fact. The app shows only pages that the model really received, so an invented page number never appears as a source. If the model names none, the app says so and lists the pages it searched.
- **Says when it doesn't know.** If the passages don't hold the answer, it says so and shows no pages.
- **Understands follow-ups.** "And in a hotel?" is first turned into a full question, then searched.
- **Keeps documents apart.** Each session has its own index in memory. Nothing is kept on disk, and nobody else can ask about your file.

## How it works

```
PDF → text per page → chunks with page numbers → search index (in memory)
                                                        ↓
question + earlier messages → full question → the 8 best chunks → language model → answer with pages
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

**The answers** are measured with these commands. With Ollama they cost nothing. For Groq, add a spending limit, for example `--limit 2`.

```
python -m evals.answers run
pip install -r requirements-eval.txt
ollama pull granite4.1:8b
python -m evals.answers check-judge
python -m evals.answers judge --search rerank
python -m evals.answers table
```

Start Ollama with the setting `OLLAMA_CONTEXT_LENGTH=8192`, otherwise long passages may be cut off for the judge (`granite4.1:8b`, 5.3 GB). `check-judge` keeps finished verdicts, so delete `evals/results/judge_check.json` first if you want to repeat it.

A second, small set runs in CI on every change: 16 questions about an invented handbook (`python -m evals.evaluate check`). It is there to notice mistakes, not to compare.

## Run it

You need Python 3.11.

```
git clone https://github.com/itzrahuldas/DocuRAG-Search.git
cd DocuRAG-Search
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux use `source .venv/bin/activate` and `cp .env.example .env`. On Linux, this avoids several gigabytes of GPU files:

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Now choose who answers, in the file `.env`:

- **Your own computer:** install [Ollama](https://ollama.com), run `ollama pull qwen3.5:4b` (3.3 GB), and set `CHAT_PROVIDER=ollama`. It needs no key. A graphics card with 6 GB is enough. The first answer can take a minute, because the model has to be loaded.
- **Groq:** put a [Groq key](https://console.groq.com/keys) into `GROQ_API_KEY`.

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
    timeout=240,  # the first answer of a local model is slow
)
print(answer.json())
```

| Setting in `.env` | Meaning | Default |
|---|---|---|
| `CHAT_PROVIDER` | `groq` or `ollama` | `groq` |
| `OLLAMA_MODEL` | any [Ollama model](https://ollama.com/library) that runs on your computer | `qwen3.5:4b` |
| `GROQ_API_KEY` | your key, only for Groq | none |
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
- With Groq, your question and the found passages leave your computer. For confidential documents, use Ollama on your own computer. The chat shows where the model runs.
- A PDF can hold hidden instructions for the model. The prompt tells the model to ignore them, and the chat loads no pictures from answers and shows every link with its full address. Neither is a guarantee.
