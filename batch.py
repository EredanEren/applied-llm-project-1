"""Batch mode: answers every question in a CSV file and writes answers.jsonl.

Each question starts a fresh conversation. The full message history of every question
is also saved to answers_trace.jsonl for failure analysis. At the end it prints the
token totals and the estimated cost at commercial prices.

    uv run python batch.py data/questions.csv
"""

import asyncio
import csv
import json
import sys
import time

from pydantic import BaseModel

import config
from assistant import Assistant, messages_to_dicts

TRACE_FILE = config.ROOT / "answers_trace.jsonl"


class Source(BaseModel):
    document: str
    page: int


class Answer(BaseModel):
    question_id: str
    answer: str
    sources: list[Source]
    tools_used: list[str]
    tool_calls: int
    rounds: int
    input_tokens: int
    output_tokens: int


def cost_estimate(input_tokens: int, output_tokens: int) -> tuple[str, float]:
    prices = json.loads(config.PRICES_FILE.read_text(encoding="utf-8"))
    name = config.PRICE_MODEL or prices["default"]
    p = prices["models"][name]
    return name, input_tokens / 1e6 * p["input"] + output_tokens / 1e6 * p["output"]


async def main(csv_path: str):
    with open(csv_path, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    total_in = total_out = total_calls = 0
    start = time.time()
    async with Assistant() as assistant:
        with open(config.ANSWERS_FILE, "w", encoding="utf-8") as out, open(TRACE_FILE, "w", encoding="utf-8") as trace:
            for i, row in enumerate(questions, 1):
                qid, question = row["question_id"], row["question"]
                print(f"[{i}/{len(questions)}] {qid}: {question}")
                result = await assistant.ask(question)  # each question starts a fresh conversation
                record = Answer(
                    question_id=qid,
                    answer=result.answer,
                    sources=[Source(document=d, page=p) for d, p in result.sources],
                    tools_used=result.tools_used,
                    tool_calls=result.tool_calls,
                    rounds=result.rounds,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
                out.write(record.model_dump_json() + "\n")
                out.flush()
                trace.write(json.dumps({"question_id": qid, "messages": messages_to_dicts(result.messages)},
                                       ensure_ascii=False) + "\n")
                print(f"    tools: {', '.join(result.tools_used) or 'none'} | "
                      f"tokens in/out: {result.input_tokens}/{result.output_tokens}")
                total_in += result.input_tokens
                total_out += result.output_tokens
                total_calls += result.tool_calls

    model, cost = cost_estimate(total_in, total_out)
    print()
    print(f"Answered {len(questions)} questions in {time.time() - start:.0f} s -> {config.ANSWERS_FILE.name}")
    print(f"Tool calls: {total_calls}")
    print(f"Tokens: {total_in} input, {total_out} output ({total_in + total_out} total)")
    print(f"Estimated cost at {model} prices: ${cost:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python batch.py <questions.csv>")
    asyncio.run(main(sys.argv[1]))