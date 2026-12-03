"""Score a hosted model on built dev rows, beside the trained ones: Meta's Muse Wonder over its Model API.

    uv run --no-project --env-file .env --with pillow python -m hoops.hosted_eval \\
        --rows <bard>/rows/even8/dev.jsonl --bard <bard> --out <answers>.jsonl --mask-score --max-usd 40

Reads ``META_MODEL_API_KEY``. The answers are scored and never become training data, which Meta's terms forbid. A row
already in ``--out`` is not asked again, and the run stops once the file's answers have cost ``--max-usd``.
"""

import argparse
import base64
import io
import json
import logging
import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from PIL import Image

from hoops.hosted_teacher import ask
from hoops.job import BARD
from hoops.score_mask import mask_score
from hoops.scoring import evaluate, rebound_rule

ENDPOINT = "https://api.meta.ai/v1/chat/completions"
MODEL = "muse-wonder-1.0"
# List prices on Dec 3, per million tokens; reasoning is billed as output.
USD_INPUT, USD_CACHED, USD_OUTPUT = 4.00, 0.20, 20.00
# Reasoning counts towards it and cannot be turned off.
MAX_TOKENS = 4096
JPEG_QUALITY = 95

logger = logging.getLogger(__name__)


def frame_bytes(row: dict[str, Any], bard: Path, *, masked: bool) -> list[bytes]:
    """The row's frames as JPEGs; the rows name them under the folder the job built them in."""
    paths = [bard / Path(image).relative_to(BARD) for image in row["images"]]
    if not masked:
        return [path.read_bytes() for path in paths]
    jpegs = []
    for path in paths:
        buffer = io.BytesIO()
        with Image.open(path) as image:
            mask_score(image.convert("RGB"), row["game"]).save(buffer, "JPEG", quality=JPEG_QUALITY)
        jpegs.append(buffer.getvalue())
    return jpegs


def request_body(row: dict[str, Any], bard: Path, *, masked: bool, effort: str) -> dict[str, Any]:
    images = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"}}
        for jpeg in frame_bytes(row, bard, masked=masked)
    ]
    question = [part for part in json.loads(row["messages"])[0]["content"] if part["type"] == "text"]
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": [*images, *question]}],
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": effort,
    }


def cost_usd(usage: dict[str, Any]) -> float:
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    fresh = usage["prompt_tokens"] - cached
    return (fresh * USD_INPUT + cached * USD_CACHED + usage["completion_tokens"] * USD_OUTPUT) / 1e6


def _read(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []


def run(
    rows: list[dict[str, Any]],
    bard: Path,
    out: Path,
    answer: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    masked: bool,
    effort: str,
    max_usd: float,
    workers: int,
) -> list[dict[str, Any]]:
    """Ask every row not yet in ``out``, a batch of ``workers`` at a time; every record, in the order of ``rows``.

    Raises ``SystemExit`` once the spending limit is reached, which a batch can pass by its own cost."""
    settings = {"model": MODEL, "effort": effort, "score_masked": masked}
    records = _read(out)
    if any({key: record[key] for key in settings} != settings for record in records):
        raise ValueError(f"{out} holds answers under other settings than {settings}: give this run its own file")
    done = {(record["clip"], record["task"]) for record in records}
    todo = [row for row in rows if (row["clip"], row["task"]) not in done]
    spent = sum(record["usd"] for record in records)

    def record_of(row: dict[str, Any]) -> dict[str, Any]:
        reply = answer(request_body(row, bard, masked=masked, effort=effort))
        kept = {key: row[key] for key in ("clip", "task", "answer", "stratum")}
        text = reply["choices"][0]["message"].get("content") or ""
        return {**settings, **kept, "output": text, "usage": reply["usage"], "usd": cost_usd(reply["usage"])}

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as handle, ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), workers):
            if spent >= max_usd:
                raise SystemExit(
                    f"stopped at the ${max_usd:.2f} limit: ${spent:.2f} spent, {len(todo) - start} rows left"
                )
            for record in pool.map(record_of, todo[start : start + workers]):
                handle.write(json.dumps(record) + "\n")
                records.append(record)
                spent += record["usd"]
            handle.flush()
            logger.info("%d / %d rows, $%.2f", len(records), len(rows), spent)
    by_question = {(record["clip"], record["task"]): record for record in records}
    return [by_question[row["clip"], row["task"]] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--bard", type=Path, required=True, help="the folder holding the unpacked frames")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mask-score", action="store_true", help="cover the score graphic")
    parser.add_argument("--reasoning-effort", default="minimal", choices=("minimal", "low", "medium", "high"))
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--limit", type=int, help="first N rows, to measure the price")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.rows.name != "dev.jsonl":
        raise SystemExit("a hosted model is compared on the dev games only")

    rows = [json.loads(line) for line in args.rows.read_text().splitlines()][: args.limit]
    records = run(
        rows,
        args.bard,
        args.out,
        partial(ask, key=os.environ["META_MODEL_API_KEY"], endpoint=ENDPOINT),
        masked=args.mask_score,
        effort=args.reasoning_effort,
        max_usd=args.max_usd,
        workers=args.workers,
    )
    report = {
        "model": MODEL,
        "rows": str(args.rows),
        "reasoning_effort": args.reasoning_effort,
        "score_masked": args.mask_score,
        "usd": sum(record["usd"] for record in records),
        "tasks": evaluate(rows, [record["output"] for record in records]),
        "rebound_rule": rebound_rule(rows),
    }
    text = json.dumps(report, indent=2) + "\n"
    args.out.with_suffix(".report.json").write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
