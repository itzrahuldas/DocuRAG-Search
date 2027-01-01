"""Ask the language model all questions with each search, then judge its answers.

    python -m evals.answers run --limit 1.50      ask, save evals/results/answers.jsonl
    python -m evals.answers check-judge           can the judge tell right answers from wrong ones?
    python -m evals.answers judge --limit 2.00    score faithfulness with RAGAS (pip install -r requirements-eval.txt)
    python -m evals.answers table                 print the comparison, save the answers without the passages

With CHAT_PROVIDER=ollama everything runs on this computer and costs nothing. For Groq, name a limit. The
limit is in US dollars and counts everything that is saved in answers.jsonl, also from earlier runs (only
check-judge counts for itself). Everything is saved at once, so a stopped run continues where it ended.
"""

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time

import groq

from evals.public import FOLDER, SETTINGS, load_documents, read_questions
from src import models
from src.chain import NOT_FOUND, ask_question
from src.ingestion import process_uploaded_pdf, read_pages
from src.search import MODES, DocumentIndex

ANSWERS = FOLDER / "results" / "answers.jsonl"
PUBLISHED = FOLDER / "results" / "answers.json"
JUDGE_CHECK = FOLDER / "results" / "judge_check.json"
PRICES = {  # US dollars per million tokens, input and output, from https://console.groq.com/docs/models (30 December 2026)
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
RESERVE = 0.01  # more than the most expensive single call: 4,000 tokens out and a few thousand in
LONGEST_WAIT = 90  # seconds. A longer wait means that the limit of the day is reached.
TIMEOUT = 60  # seconds for one call
CITATION = re.compile(r"[\[(\u3010](?:see )?(?:pages?|pp?\.)? *\d[\d ,and-]*(?:\u2020[^\u3011]*)?[\])\u3011]", re.IGNORECASE)
FAILURES = 3  # failed answers in a row that stop a run, because then the problem is not the question


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    if is_local(model):
        return 0.0
    if model not in PRICES:
        raise SystemExit(f"Add the price of {model} to PRICES in evals/answers.py first.")
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def is_local(model: str) -> bool:
    """Names of Ollama models hold a colon (write mistral:latest, not mistral), names of Groq models don't."""
    return ":" in model and not model.endswith("cloud")


class Budget:
    def __init__(self, limit: float, spent: float):
        self.limit, self.spent = limit, spent

    def check(self) -> None:
        if self.spent + RESERVE > self.limit:
            raise SystemExit(f"Stopped at ${self.spent:.3f}, because the limit is ${self.limit:.2f}. Progress is saved.")


class MeteredModel:
    """Passes calls on to Groq, counts their cost and waits when Groq asks for it."""

    def __init__(self, model, budget: Budget):
        self.model, self.budget = model, budget
        self.cost = self.waited = 0.0

    def reset(self) -> None:
        self.cost = self.waited = 0.0

    def invoke(self, messages):
        self.budget.check()
        while True:
            start = time.perf_counter()
            try:
                message = self.model.invoke(messages)
                break
            except groq.RateLimitError as error:
                wait(error.response.headers)
                self.waited += time.perf_counter() - start  # the refused call and the pause are not answer time
        usage = message.usage_metadata
        spent = cost(models.chat_model_name(), usage["input_tokens"], usage["output_tokens"])
        self.cost += spent
        self.budget.spent += spent
        return message


def wait(headers) -> None:
    seconds = float(headers.get("retry-after", 10))
    if seconds > LONGEST_WAIT:
        raise SystemExit(f"Groq asks to wait {seconds / 60:.0f} minutes. Progress is saved, run the command again later.")
    time.sleep(seconds)


def read_answers() -> list[dict]:
    return [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines()] if ANSWERS.exists() else []


def write_answers(rows: list[dict]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    ANSWERS.write_text(text, encoding="utf-8", newline="\n")


def spent_so_far(rows: list[dict]) -> float:
    return sum(row["cost"] + row.get("judge_cost", 0) for row in rows)


def is_refusal(answer: str) -> bool:
    """An answer that names a page and only misses a part is not a refusal."""
    text = _readable(answer)
    return NOT_FOUND.rstrip(".").lower() in text.lower() and not CITATION.search(text)


def states(answer: str, question: dict) -> bool:
    """A simple check that anyone can repeat: does the answer hold every key fact of the reference answer?

    It can be wrong in single cases, for example when an answer uses words that nobody thought of.
    """
    text = CITATION.sub("", _readable(answer))  # the 18 in "[page 18]" is no fact
    if is_refusal(answer) or re.search(question.get("wrong", r"(?!)"), text, flags=re.IGNORECASE | re.DOTALL):
        return False
    return all(re.search(fact, text, flags=re.IGNORECASE | re.DOTALL) for fact in question["facts"])


def _readable(text: str) -> str:
    """Models like to write curly quotes, special hyphens and special spaces."""
    text = re.sub(r"[\u2018\u2019]", "'", text)
    return re.sub(r"[\u00a0\u2009\u202f]", " ", re.sub(r"[\u2010\u2011\u2012\u2013]", "-", text))


def run(limit: float) -> None:
    setup = {"model": models.chat_model_name(), "setting": list(SETTINGS[0])}
    cost(setup["model"], 0, 0)  # an unknown price must be noticed before any money is spent
    rows = read_answers()
    if any({"model": row["model"], "setting": row["setting"]} != setup for row in rows):
        raise SystemExit(f"{ANSWERS.name} holds answers of another model or setting. Rename it to start a new run.")
    budget = Budget(limit, spent_so_far(rows))
    budget.check()  # before the slow part
    model = MeteredModel(models.get_chat_model(timeout=TIMEOUT, max_retries=0), budget)
    questions = read_questions() + read_questions("unanswerable")
    done = {(row["mode"], row["id"]) for row in rows}
    indexes = {name: DocumentIndex(process_uploaded_pdf(data, name)) for name, data in load_documents().items()}
    failed = 0
    for mode in MODES:
        indexes[questions[0]["document"]].search("warm up", mode)
        for question in questions:
            if (mode, question["id"]) in done:
                continue
            model.reset()
            start = time.perf_counter()
            row = {"mode": mode, "id": question["id"], **setup}
            try:
                result = ask_question(indexes[question["document"]], question["question"], model=model, mode=mode)
                row |= {name: result[name] for name in ("answer", "pages", "cited")}
                row["context"] = [f"Page {chunk.metadata['page']}: {chunk.page_content}" for chunk in result["searched"]]
                failed = 0
            except models.MODEL_ERRORS as error:
                # A lost answer counts as a wrong one. Without this row, the run would stop here every time.
                row |= {"answer": "", "pages": [], "cited": False, "context": [], "error": type(error).__name__}
                failed += 1
            row |= {"seconds": round(time.perf_counter() - start - model.waited, 2), "cost": model.cost}
            rows.append(row)
            if failed == FAILURES:
                write_answers(rows[:-FAILURES])
                raise SystemExit(f"Stopped after {FAILURES} failures in a row: {row['error']}. Progress is saved.")
            write_answers(rows)
        print(f"{mode}: done, ${budget.spent:.3f} spent so far", flush=True)


def judge(limit: float, searches: tuple[str, ...] = MODES) -> None:
    """RAGAS splits each answer into single statements and asks whether the passages support them."""
    model = judge_model()
    cost(model, 0, 0)
    rows = read_answers()
    if any(row.get("judge", model) != model for row in rows):
        raise SystemExit(f"{ANSWERS.name} holds scores of another judge. Scores of two judges can't be compared.")
    budget = Budget(limit, spent_so_far(rows))
    faithfulness = ragas_faithfulness(model, budget)
    questions = {question["id"]: question["question"] for question in read_questions()}

    async def judge_all() -> None:
        failed = []
        for row in rows:
            if row["mode"] not in searches or row["id"] not in questions or "judge" in row:
                continue
            if not row["answer"] or is_refusal(row["answer"]):
                continue
            before = budget.spent
            try:
                value = await faithfulness(questions[row["id"]], row["answer"], row["context"])
                failed = []
            except Exception as error:  # for example a reply that isn't valid JSON
                value, row["judge_error"] = math.nan, type(error).__name__
                failed.append(row)
            row |= {"judge": model, "judge_cost": row.get("judge_cost", 0) + budget.spent - before}
            row["faithfulness"] = None if math.isnan(value) else round(value, 3)
            if len(failed) == FAILURES:
                for entry in failed:
                    del entry["judge"], entry["faithfulness"]
            write_answers(rows)
            if len(failed) == FAILURES:
                raise SystemExit(f"Stopped after {FAILURES} failures in a row: {row['judge_error']}. Progress is saved.")

    asyncio.run(judge_all())
    print(f"${budget.spent:.3f} spent so far")


def check_judge(limit: float) -> None:
    """Give the judge 20 right and 20 plausible but wrong answers, with the pages that decide it."""
    model = judge_model()
    cost(model, 0, 0)
    rows = json.loads(JUDGE_CHECK.read_text(encoding="utf-8")) if JUDGE_CHECK.exists() else []
    done = {(row["id"], row["right"]) for row in rows if row["judge"] == model}
    faithfulness = ragas_faithfulness(model, Budget(limit, 0.0))
    questions = {question["id"]: question for question in read_questions()}
    pages = {name: read_pages(data) for name, data in load_documents().items()}

    async def check_all() -> None:
        for wrong in read_questions("wrong_answers"):
            question = questions[wrong["id"]]
            passages = [pages[question["document"]][page - 1] for page in sorted(question["evidence"])[:2]]
            for right, answer in ((True, question["answer"]), (False, wrong["answer"])):
                if (wrong["id"], right) not in done:
                    score = await faithfulness(question["question"], answer, passages)
                    score = None if math.isnan(score) else round(score, 3)
                    rows.append({"judge": model, "id": wrong["id"], "right": right, "score": score})
                    JUDGE_CHECK.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")

    asyncio.run(check_all())
    print(judge_quality(rows, model))


def judge_quality(rows: list[dict], model: str) -> str:
    """An answer without a score counts as neither accepted nor rejected."""

    def scores(right: bool) -> list[float | None]:
        return [row["score"] for row in rows if row["judge"] == model and row["right"] is right]

    accepted = sum(score is not None and score >= 0.5 for score in scores(True))
    rejected = sum(score is not None and score < 0.5 for score in scores(False))
    return (
        f"{model} accepts {accepted} of {len(scores(True))} right answers "
        f"and rejects {rejected} of {len(scores(False))} wrong ones."
    )


def judge_model() -> str:
    """Another model than the one that answers, because a model shouldn't grade itself."""
    return os.getenv("JUDGE_MODEL") or {"groq": "openai/gpt-oss-20b", "ollama": "granite4.1:8b"}[models.provider()]


def ragas_faithfulness(model: str, budget: Budget):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # ragas sends usage data to its makers otherwise
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    if is_local(model):
        client = AsyncOpenAI(api_key="not needed", base_url="http://localhost:11434/v1", timeout=300)
    else:
        groq_key = os.environ["GROQ_API_KEY"]  # without it, this client would send a key for OpenAI to Groq
        client = AsyncOpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1", max_retries=5)
    create = client.chat.completions.create

    async def metered_create(*args, **kwargs):
        budget.check()
        response = await create(*args, **kwargs)
        budget.spent += cost(model, response.usage.prompt_tokens, response.usage.completion_tokens)
        return response

    client.chat.completions.create = metered_create
    metric = Faithfulness(llm=llm_factory(model, client=client, max_tokens=models.MAX_ANSWER_TOKENS))

    async def faithfulness(question: str, answer: str, passages: list[str]) -> float:
        return (await metric.ascore(user_input=question, response=answer, retrieved_contexts=passages)).value

    return faithfulness


def publish() -> None:
    """Save the answers without the passages. Without answers of your own, the published ones stay as they are."""
    if rows := read_answers():
        rows = [{key: value for key, value in row.items() if key != "context"} for row in rows]
        PUBLISHED.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def table() -> str:
    answers = read_answers() or json.loads(PUBLISHED.read_text(encoding="utf-8"))
    questions = {question["id"]: question for question in read_questions()}
    lines = [
        "| Search | Right facts | Names a right page | Faithful | Admits it doesn't know | Median time | Cost per 1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    notes = []
    for mode in MODES:
        rows = [row for row in answers if row["mode"] == mode]
        known = [row for row in rows if row["id"] in questions]
        unknown = [row for row in rows if row["id"] not in questions]
        if not known or not unknown:
            continue
        facts = sum(states(row["answer"], questions[row["id"]]) for row in known)
        pages = sum(row["cited"] and bool(set(row["pages"]) & set(questions[row["id"]]["evidence"])) for row in known)
        scores = [row["faithfulness"] for row in known if row.get("faithfulness") is not None]
        faithful = f"{statistics.mean(scores):.2f} ({len(scores)} judged)" if scores else "not judged"
        refused = sum(is_refusal(row["answer"]) for row in unknown)
        times = [row["seconds"] for row in rows if "error" not in row]
        dollars = statistics.mean(row["cost"] for row in rows) * 1000
        lines.append(
            f"| {mode} | {facts} of {len(known)} | {pages} of {len(known)} | {faithful} | {refused} of {len(unknown)} "
            f"| {statistics.median(times):.1f} s | ${dollars:.2f} |"
        )
        wrongly = sum(is_refusal(row["answer"]) for row in known)
        lost = sum("error" in row for row in rows)
        notes.append(f"{mode}: {wrongly} refusals although the document has the answer, {lost} lost answers")
    judges = {row["judge"] for row in answers if "judge" in row}
    if judges:
        notes.append(f"Faithfulness was judged by {', '.join(sorted(judges))}. Refusals are not judged.")
    return "\n".join([*lines, "", *notes])


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "check-judge", "judge", "table"])
    parser.add_argument("--limit", type=float, help="the most that all runs together may cost, in US dollars")
    parser.add_argument("--search", choices=MODES, help="judge only the answers of this search")
    options = parser.parse_args(arguments)
    if options.command == "table":
        publish()
        print(table())
        return 0
    model = models.chat_model_name() if options.command == "run" else judge_model()
    if options.limit is None and not is_local(model):
        parser.error("name a spending limit, for example --limit 1.50")
    if not is_local(model) and not models.has_groq_key():
        raise SystemExit(f"{model} runs at Groq, but GROQ_API_KEY is not set.")
    limit = math.inf if options.limit is None else options.limit
    if options.command == "judge":
        judge(limit, (options.search,) if options.search else MODES)
    else:
        {"run": run, "check-judge": check_judge}[options.command](limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
