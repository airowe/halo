"""Replay rows: general text questions from public sets the guard does not score, answered by the base model and
mixed into the training rows, so the adapter is also trained to answer them as the base does."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hoops.guard_items import CHOICE_LETTERS, sample
from hoops.tasks import chat_messages

REPLAY_TASK = "replay"
# What a mixed training file keeps of a row: the two columns Halo reads, and the task.
MIXED_COLUMNS = ("task", "messages", "images")
MAX_PROMPT_CHARS = 4000
# Taken in turn, the first leaving the model to answer as it likes.
_LETTER_REQUESTS = (
    "",
    "Reply with only the letter of the best option.",
    "Which option is correct? Give just its letter.",
    "Choose one option and answer with its letter alone.",
)


def choice_prompt(question: str, options: list[str], variant: int) -> str:
    listed = "\n".join(f"{letter}. {option}" for letter, option in zip(CHOICE_LETTERS, options, strict=False))
    return f"{question}\n{listed}\n{_LETTER_REQUESTS[variant % len(_LETTER_REQUESTS)]}".rstrip()


def _labelled_choices(row: dict[str, Any], variant: int) -> str:
    return choice_prompt(row["question"], row["choices"]["text"], variant)


def _medmcqa(row: dict[str, Any], variant: int) -> str:
    return choice_prompt(row["question"], [row[key] for key in ("opa", "opb", "opc", "opd")], variant)


def _dolly(row: dict[str, Any], variant: int) -> str:
    return f"{row['instruction']}\n\n{row['context']}".rstrip()


@dataclass(frozen=True)
class Source:
    """A file of a public dataset at a pinned revision, the rows to draw from it and how a row is asked."""

    repo: str
    revision: str
    filename: str
    key: str
    rows: int
    prompt: Callable[[dict[str, Any], int], str]


SOURCES = {
    "arc": Source(
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge/train-00000-of-00001.parquet",
        key="id",
        rows=400,
        prompt=_labelled_choices,
    ),
    "commonsense_qa": Source(
        "tau/commonsense_qa",
        "94630fe30dad47192a8546eb75f094926d47e155",
        "data/train-00000-of-00001.parquet",
        key="id",
        rows=400,
        prompt=_labelled_choices,
    ),
    "medmcqa": Source(
        "openlifescienceai/medmcqa",
        "91c6572c454088bf71b679ad90aa8dffcd0d5868",
        "data/train-00000-of-00001.parquet",
        key="id",
        rows=400,
        prompt=_medmcqa,
    ),
    # The file gives its rows no id: the reader numbers them.
    "dolly": Source(
        "databricks/databricks-dolly-15k",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "databricks-dolly-15k.jsonl",
        key="index",
        rows=1200,
        prompt=_dolly,
    ),
}


def prompts(name: str, rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """``{"source", "id", "prompt"}`` for the source's fixed draw from ``rows``, none over ``MAX_PROMPT_CHARS``."""
    source = SOURCES[name]
    usable = [row for row in rows if len(source.prompt(row, 0)) <= MAX_PROMPT_CHARS]
    drawn = sample(usable, source.rows, seed, key=source.key)
    return [
        {"source": name, "id": row[source.key], "prompt": source.prompt(row, variant)}
        for variant, row in enumerate(drawn)
    ]


def usable_answer(text: str, finish_reason: str | None) -> str | None:
    """The answer to train on, or ``None`` for an empty one or one the token limit cut."""
    return (text.strip() or None) if finish_reason == "stop" else None


def replay_row(item: dict[str, Any], answer: str) -> dict[str, Any]:
    """A training row with no image, ``messages`` as JSON text like the clip rows'."""
    return {
        "task": REPLAY_TASK,
        "messages": json.dumps(chat_messages(item["prompt"], answer, n_images=0)),
        "images": [],
        "source": item["source"],
        "id": item["id"],
    }


def mixed(clip_lines: list[str], replay_lines: list[str]) -> list[str]:
    """Both files' rows as one, cut to ``MIXED_COLUMNS``, the replay rows spread evenly through the clip rows."""
    placed = [
        ((position + 1) / (len(lines) + 1), kind, json.loads(line))
        for kind, lines in enumerate((clip_lines, replay_lines))
        for position, line in enumerate(lines)
    ]
    return [json.dumps({key: row[key] for key in MIXED_COLUMNS}) for _, _, row in sorted(placed, key=lambda p: p[:2])]
