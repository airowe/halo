"""The questions the model answers about a clip: each task's prompt, label rule, answer parser and classes.

Training rows, the eval and the teacher all read a task from here, so a prompt or answer format has one home.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hoops.bard import Clip
from hoops.frames import FRAMES_PER_ROW

FRAMES_INTRO = f"These are {FRAMES_PER_ROW} frames, in order, from one basketball broadcast clip."
FIELD_GOALS = frozenset({"2PT Shot", "3PT Shot"})
EVENT_LETTERS = {
    "2PT Shot": ("A", "2-point shot"),
    "3PT Shot": ("B", "3-point shot"),
    "Free Throw": ("C", "free throw"),
    "Rebound": ("D", "rebound"),
    "Foul": ("E", "foul"),
    "Turnover": ("F", "turnover"),
    "Steal": ("G", "steal"),
    "Block": ("H", "block"),
    "Violation": ("I", "violation"),
}


@dataclass(frozen=True)
class Task:
    name: str
    prompt: Callable[[Clip], str]
    label: Callable[[Clip], str | None]
    parse: Callable[[str], str | None]
    classes: tuple[str, ...]
    multilabel: bool = False


def chat_messages(prompt: str, answer: str | None, n_images: int) -> list[dict[str, Any]]:
    """Image placeholders lead the user turn, the order Halo fills an ``images`` column into; no answer is a prompt."""
    user = {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": prompt}]}
    return [user] if answer is None else [user, {"role": "assistant", "content": answer}]


def _letters(allowed: str) -> Callable[[str], str | None]:
    pattern = re.compile(rf"\b([{allowed}])\b")

    def parse(text: str) -> str | None:
        found = sorted(set(pattern.findall(text)))
        return ",".join(found) or None

    return parse


def _one_letter(allowed: str) -> Callable[[str], str | None]:
    pattern = re.compile(rf"\b([{allowed}])\b")

    def parse(text: str) -> str | None:
        match = pattern.search(text)
        return match.group(1) if match else None

    return parse


_EVENT_MENU = ", ".join(f"{letter} {name}" for letter, name in EVENT_LETTERS.values())
EVENT = Task(
    name="event",
    prompt=lambda clip: (
        f"{FRAMES_INTRO} Which of these actions happen in the clip? {_EVENT_MENU}. Answer with every letter that "
        "applies, in alphabetical order, separated by commas, and nothing else."
    ),
    label=lambda clip: ",".join(sorted({EVENT_LETTERS[a.action][0] for a in clip.actions})),
    parse=_letters("A-I"),
    classes=tuple(letter for letter, _ in EVENT_LETTERS.values()),
    multilabel=True,
)


def _result_label(clip: Clip) -> str | None:
    shots = [a for a in clip.actions if a.action in FIELD_GOALS]
    if len(shots) != 1 or any(a.action == "Free Throw" for a in clip.actions):
        return None
    return "M" if shots[0].result else "X"


RESULT = Task(
    name="result",
    prompt=lambda clip: (
        f"{FRAMES_INTRO} The clip has one field-goal attempt. Was it made or missed? Answer M for made or X for "
        "missed, and nothing else."
    ),
    label=_result_label,
    parse=_one_letter("MX"),
    classes=("M", "X"),
)

_ACTOR_ANSWER = re.compile(r"#?(\d{1,2})\s+([a-z]+)")


def _actor_parse(text: str) -> str | None:
    match = _ACTOR_ANSWER.search(text.lower())
    return f"{match.group(1)} {match.group(2)}" if match else None


ACTOR = Task(
    name="actor",
    prompt=lambda clip: (
        f"{FRAMES_INTRO} One player makes a {EVENT_LETTERS[clip.actions[0].action][1]} in this clip. Give that "
        "player's jersey number and jersey colour as '<number> <colour>', for example '23 white', and nothing else."
    ),
    label=lambda clip: f"{clip.actions[0].player} {clip.actions[0].color}" if len(clip.actions) == 1 else None,
    parse=_actor_parse,
    classes=(),
)

TASKS = (EVENT, RESULT, ACTOR)
TASKS_BY_NAME = {task.name: task for task in TASKS}
