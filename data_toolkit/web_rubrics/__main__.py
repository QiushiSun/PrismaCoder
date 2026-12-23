"""Run a Web Rubrics stage on a JSONL manifest."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

from .pipeline import evaluate, generate_rubrics


def _records(stream):
    seen = set()
    line_no = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        line_no += 1
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            uid = row["uid"]
            if not isinstance(uid, str) or not uid.strip() or uid in seen:
                raise ValueError("Expected a unique non-empty string uid")
            seen.add(uid)
            yield offset, row
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{stream.name}, line {line_no}: {exc}") from exc


def _pending(source, done, cached):
    # Keep only byte offsets in memory. The candidate manifest can be reordered.
    offsets = {row["uid"]: offset for offset, row in _records(cached)} if cached else {}
    for _, row in _records(source):
        uid = row["uid"]
        if uid in done:
            if row["task"] != done[uid]:
                raise ValueError(f"Task mismatch for completed uid {uid!r}")
            continue
        rubrics = None
        if cached:
            if uid not in offsets:
                raise ValueError(f"Missing rubrics for uid {uid!r}")
            cached.seek(offsets[uid])
            rubrics = json.loads(cached.readline())
            if row["task"] != rubrics["task"]:
                raise ValueError(f"Task mismatch for rubric uid {uid!r}")
        yield row, rubrics


def run_batch(args, complete):
    def process(item):
        row, rubrics = item
        result = {"uid": row["uid"], "task": row["task"], "stage": args.stage}
        try:
            if args.stage == "generate":
                result.update(generate_rubrics(row, complete, base_dir=args.input.parent))
            else:
                result.update(evaluate(row, complete, rubrics=rubrics, base_dir=args.input.parent))
                result["judge_model"] = args.model
            result["rubric_model"] = rubrics.get("rubric_model") if rubrics else args.model
        except Exception as exc:
            raise RuntimeError(f"Failed {args.stage} for uid {row['uid']!r}") from exc
        return result

    if args.output.resolve() in {p.resolve() for p in (args.input, args.rubrics) if p}:
        raise ValueError("Use an output path separate from the inputs")

    done = {}
    if args.resume and args.output.exists():
        with args.output.open("rb") as previous:
            for _, row in _records(previous):
                if (
                    row.get("stage") != args.stage
                    or row.get("judge_model", row.get("rubric_model")) != args.model
                ):
                    raise ValueError("Cannot resume a different stage or model")
                done[row["uid"]] = row["task"]
            if previous.tell():
                previous.seek(-1, 2)
                if previous.read(1) != b"\n":
                    raise ValueError(
                        "Output is missing its final newline. Check the last record before resuming."
                    )

    with ExitStack() as stack:
        source = stack.enter_context(args.input.open("rb"))
        cached = stack.enter_context(args.rubrics.open("rb")) if args.rubrics else None
        pending = _pending(source, done, cached)
        output = stack.enter_context(
            args.output.open("a" if args.resume else "x", encoding="utf-8")
        )
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        # Bound the number of in-flight samples, including large inline HTML.
        while batch := list(islice(pending, args.workers)):
            for result in pool.map(process, batch):
                print(
                    json.dumps(result, ensure_ascii=False, allow_nan=False), file=output, flush=True
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "judge", "run"))
    parser.add_argument("--input", type=Path, required=True, help="JSONL task manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file")
    parser.add_argument(
        "--rubrics", type=Path, help="Rubric JSONL from generate, required for judge"
    )
    parser.add_argument("--model", required=True, help="Vision-capable chat model")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent samples (default 1)")
    parser.add_argument("--resume", action="store_true", help="Skip completed UIDs and append")
    args = parser.parse_args()
    if (args.stage == "judge") != bool(args.rubrics):
        parser.error("Supply --rubrics only for the judge stage, where it is required")
    if args.workers < 1:
        parser.error("--workers must be positive")

    from openai import OpenAI

    with OpenAI() as client:

        def complete(messages):
            response = client.chat.completions.create(model=args.model, messages=messages)
            return response.choices[0].message.content

        run_batch(args, complete)


if __name__ == "__main__":
    main()
