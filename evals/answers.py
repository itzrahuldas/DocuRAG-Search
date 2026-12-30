"""Ask the language model all questions with each search, then judge its answers. This part costs money.

    python -m evals.answers run --limit 1.50      ask, save evals/results/answers.jsonl
    python -m evals.answers judge --limit 0.50    score faithfulness with RAGAS (pip install -r requirements-eval.txt)
    python -m evals.answers table                 print the comparison

"run" and "judge" need GROQ_API_KEY and stop before they spend more than the limit (US dollars). They save every
answer at once, so a stopped run continues where it ended.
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

from evals.public import FOLDER, load_documents, read_questions
from src import models
from src.chain import ask_question
from src.ingestion import process_uploaded_pdf
from src.search import MODES, DocumentIndex

ANSWERS = FOLDER / "results" / "answers.jsonl"
PRICES = {  # US dollars per million tokens, input and output, from https://console.groq.com/docs/models (30 December 2026)
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
LONGEST_WAIT = 90  # seconds. A longer wait means that the limit of the day is reached.


def cost(model: str, tokens_in: int, tokens_out: int) -> float:
    if model not in PRICES:
        raise SystemExit(f"Add the price of {model} to PRICES in evals/answers.py first.")
    price_in, price_out = PRICES[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


class Budget:
    def __init__(self, limit: float):
        self.limit, self.spent, self.largest = limit, 0.0, 0.01

    def check(self) -> None:
        """Stop while there is still room for one more call as expensive as the most expensive one so far."""
        if self.spent + self.largest > self.limit:
            raise SystemExit(f"Stopped at ${self.spent:.2f}, because the limit is ${self.limit:.2f}. Progress is saved.")

    def add(self, amount: float) -> None:
        self.spent += amount
        self.largest = max(self.largest, amount)


class MeteredModel:
    """Passes calls on to Groq, counts tokens and waits when Groq asks for it."""

    def __init__(self, model, budget: Budget):
        self.model, self.budget = model, budget
        self.reset()

    def reset(self) -> None:
        self.tokens_in = self.tokens_out = 0
        self.waited = 0.0

    def invoke(self, messages):
        self.budget.check()
        while True:
            try:
                message = self.model.invoke(messages)
                break
            except groq.RateLimitError as error:
                self.waited += wait_for(error.response.headers)
        usage = message.usage_metadata
        self.tokens_in += usage["input_tokens"]
        self.tokens_out += usage["output_tokens"]
        self.budget.add(cost(models.chat_model_name(), usage["input_tokens"], usage["output_tokens"]))
        return message


def wait_for(headers) -> float:
    seconds = float(headers.get("retry-after", 10))
    if seconds > LONGEST_WAIT:
        raise SystemExit(f"Groq asks to wait {seconds / 60:.0f} minutes. Progress is saved, run the command again later.")
    time.sleep(seconds)
    return seconds


def read_answers() -> list[dict]:
    return [json.loads(line) for line in ANSWERS.read_text(encoding="utf-8").splitlines()] if ANSWERS.exists() else []


def write_answers(answers: list[dict]) -> None:
    text = "".join(json.dumps(answer, ensure_ascii=False) + "\n" for answer in answers)
    ANSWERS.write_text(text, encoding="utf-8", newline="\n")


def states(answer: str, facts: list[str]) -> bool:
    """A simple check that anyone can repeat: does the answer hold every key fact of the reference answer?"""
    return all(re.search(fact, answer, flags=re.IGNORECASE) for fact in facts)


def run(limit: float) -> None:
    cost(models.chat_model_name(), 0, 0)  # an unknown price must be noticed before any money is spent
    budget = Budget(limit)
    model = MeteredModel(models.get_chat_model(), budget)
    questions = read_questions() + read_questions("unanswerable")
    answers = read_answers()
    done = {(answer["mode"], answer["id"]) for answer in answers}
    indexes = {name: DocumentIndex(process_uploaded_pdf(data, name)) for name, data in load_documents().items()}
    for mode in MODES:
        indexes[questions[0]["document"]].search("warm up", mode)
        for question in questions:
            if (mode, question["id"]) in done:
                continue
            model.reset()
            start = time.perf_counter()
            result = ask_question(indexes[question["document"]], question["question"], model=model, mode=mode)
            seconds = time.perf_counter() - start - model.waited
            answers.append(
                {
                    "mode": mode,
                    "id": question["id"],
                    "model": models.chat_model_name(),
                    "answer": result["answer"],
                    "pages": result["pages"],
                    "cited": result["cited"],
                    "seconds": round(seconds, 2),
                    "cost": cost(models.chat_model_name(), model.tokens_in, model.tokens_out),
                    "context": [f"Page {chunk.metadata['page']}: {chunk.page_content}" for chunk in result["searched"]],
                }
            )
            write_answers(answers)
        print(f"{mode}: done, ${budget.spent:.3f} spent in this run", flush=True)


def judge(limit: float) -> None:
    """RAGAS splits each answer into single statements and asks whether the passages support them."""
    judge_model = os.getenv("JUDGE_MODEL") or models.DEFAULT_CHAT_MODEL
    cost(judge_model, 0, 0)
    budget = Budget(limit)
    faithfulness = ragas_faithfulness(judge_model, budget)
    questions = {question["id"]: question["question"] for question in read_questions()}

    async def judge_all() -> None:
        answers = read_answers()
        for answer in answers:
            if answer["id"] not in questions or "faithfulness" in answer or not answer["pages"]:
                continue
            try:
                value = await faithfulness(questions[answer["id"]], answer["answer"], answer["context"])
            except Exception as error:  # for example the limit of the day
                raise SystemExit(f"Stopped by {type(error).__name__}. Progress is saved, run the command again.") from error
            # An answer without any statement can't be judged.
            answer["faithfulness"] = None if math.isnan(value) else round(value, 3)
            answer["judge"] = judge_model
            write_answers(answers)

    asyncio.run(judge_all())
    print(f"${budget.spent:.3f} spent on judging")


def ragas_faithfulness(judge_model: str, budget: Budget):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # ragas sends usage data to its makers otherwise
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    base_url = os.getenv("JUDGE_BASE_URL", "https://api.groq.com/openai/v1")
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=base_url, max_retries=5)
    create = client.chat.completions.create

    async def metered_create(*args, **kwargs):
        budget.check()
        response = await create(*args, **kwargs)
        budget.add(cost(judge_model, response.usage.prompt_tokens, response.usage.completion_tokens))
        return response

    client.chat.completions.create = metered_create
    metric = Faithfulness(llm=llm_factory(judge_model, client=client, max_tokens=4000))

    async def faithfulness(question: str, answer: str, passages: list[str]) -> float:
        return (await metric.ascore(user_input=question, response=answer, retrieved_contexts=passages)).value

    return faithfulness


def table() -> str:
    questions = {question["id"]: question for question in read_questions()}
    lines = [
        "| Search | Right facts | Names a right page | Faithful | Admits it doesn't know | Median time | Cost per 1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        answers = [answer for answer in read_answers() if answer["mode"] == mode]
        known = [answer for answer in answers if answer["id"] in questions]
        unknown = [answer for answer in answers if answer["id"] not in questions]
        if not known or not unknown:
            continue
        facts = sum(states(answer["answer"], questions[answer["id"]]["facts"]) for answer in known)
        right = [set(answer["pages"]) & set(questions[answer["id"]]["pages"]) for answer in known if answer["cited"]]
        pages = sum(map(bool, right))
        scores = [answer["faithfulness"] for answer in known if answer.get("faithfulness") is not None]
        faithful = f"{statistics.mean(scores):.2f} ({len(scores)} judged)" if scores else "not judged"
        refused = sum(not answer["pages"] for answer in unknown)
        seconds = statistics.median(answer["seconds"] for answer in answers)
        dollars = statistics.mean(answer["cost"] for answer in answers) * 1000
        lines.append(
            f"| {mode} | {facts} of {len(known)} | {pages} of {len(known)} | {faithful} | {refused} of {len(unknown)} "
            f"| {seconds:.1f} s | ${dollars:.2f} |"
        )
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "judge", "table"])
    parser.add_argument("--limit", type=float, help="the most that this command may spend, in US dollars")
    options = parser.parse_args(arguments)
    if options.command == "table":
        print(table())
        return 0
    if options.limit is None:
        parser.error("name a spending limit, for example --limit 1.50")
    if not models.has_key():
        raise models.MissingKey("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    run(options.limit) if options.command == "run" else judge(options.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
