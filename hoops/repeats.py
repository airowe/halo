"""Which training rows a run shows more than once. A row is chosen by its own question and BARD label, never by a
model's answer."""

import collections
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from typing import Any

from hoops.tasks import EVENT, EVENT_LETTERS, RESULT

_BLOCK, _TURNOVER = EVENT_LETTERS["Block"][0], EVENT_LETTERS["Turnover"][0]


@dataclass(frozen=True)
class Repeat:
    """Rows of ``task`` that ``matches`` appear ``times`` times each. A fraction gives the extra copy to every nth
    such row in file order: 3/2 repeats every second one."""

    name: str
    task: str
    matches: Callable[[dict[str, Any]], bool]
    times: Fraction


def _lists(letter: str) -> Callable[[dict[str, Any]], bool]:
    return lambda row: letter in row["answer"].split(",")


def _in_stratum(stratum: str) -> Callable[[dict[str, Any]], bool]:
    return lambda row: row["stratum"] == stratum


# A row takes the first repeat that matches it. Every steal clip lists a turnover, so the turnover repeat covers steals.
MIXES = {
    "rare": (
        Repeat("block", EVENT.name, _lists(_BLOCK), Fraction(3)),
        Repeat("turnover", EVENT.name, _lists(_TURNOVER), Fraction(2)),
        Repeat("missed_no_rebound", RESULT.name, _in_stratum("missed_no_rebound"), Fraction(2)),
        Repeat("made", RESULT.name, _in_stratum("made"), Fraction(3, 2)),
    )
}


def repeated(lines: Iterable[str], mix: tuple[Repeat, ...]) -> list[str]:
    """The row file's lines in order, each followed by its extra copies."""
    seen: collections.Counter[str] = collections.Counter()
    out = []
    for line in lines:
        row = json.loads(line)
        repeat = next((r for r in mix if r.task == row["task"] and r.matches(row)), None)
        copies = 1
        if repeat is not None:
            nth = seen[repeat.name]
            copies = floor((nth + 1) * repeat.times) - floor(nth * repeat.times)
            seen[repeat.name] += 1
        out.extend([line] * copies)
    return out


def shares(lines: Iterable[str]) -> dict[str, dict[str, int]]:
    """Counts a mix is judged by: rows a task, event rows listing each letter and result rows in each stratum."""
    counts: dict[str, collections.Counter[str]] = {key: collections.Counter() for key in ("rows", "event", "result")}
    for row in map(json.loads, lines):
        counts["rows"][row["task"]] += 1
        if row["task"] == EVENT.name:
            counts["event"].update(row["answer"].split(","))
        elif row["task"] == RESULT.name:
            counts["result"][row["stratum"]] += 1
    return {key: dict(counter) for key, counter in counts.items()}
