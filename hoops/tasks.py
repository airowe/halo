"""The questions the model answers about a clip: each task's prompt, label rule, answer parser and classes.

Training rows, the eval and the teacher all read a task from here, so a prompt or answer format has one home.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hoops.bard import Clip

# Adam's definition (2026-11-25), quoted verbatim wherever a contest label is asked for: teacher, gold page, training.
CONTEST_DEFINITION = (
    "contested = a defender is holding a hand up with a real chance to disrupt or change the shot; otherwise open."
)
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
}
# BARD's jersey colours, most frequent first.
JERSEY_COLOURS = ("white", "blue", "black", "red", "purple", "green", "gray", "orange")
# Violation (28 clips in all, 10 in the eval games) is too rare to score, so its clips ask no event or actor question.


@dataclass(frozen=True)
class Task:
    name: str
    prompt: Callable[[Clip], str]
    label: Callable[[Clip], str | None]
    parse: Callable[[str], str | None]
    answer_regex: str
    classes: tuple[str, ...]
    multilabel: bool = False
    stratum: Callable[[Clip], str | None] = lambda clip: None


def chat_messages(prompt: str, answer: str | None, n_images: int) -> list[dict[str, Any]]:
    """Image placeholders lead the user turn, the order Halo fills an ``images`` column into; no answer is a prompt."""
    user = {"role": "user", "content": [{"type": "image"}] * n_images + [{"type": "text", "text": prompt}]}
    return [user] if answer is None else [user, {"role": "assistant", "content": answer}]


def ask(task: "Task", clip: Clip | None, answer: str, n_images: int) -> list[dict[str, Any]]:
    """The task's question about a row of ``n_images`` frames, and its answer."""
    intro = f"These are {n_images} frames, in order, from one basketball broadcast clip."
    return chat_messages(f"{intro} {task.prompt(clip)}", answer, n_images)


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


def _event_label(clip: Clip) -> str | None:
    if any(a.action not in EVENT_LETTERS for a in clip.actions):
        return None
    return ",".join(sorted({EVENT_LETTERS[a.action][0] for a in clip.actions}))


_EVENT_MENU = ", ".join(f"{letter} {name}" for letter, name in EVENT_LETTERS.values())
EVENT = Task(
    name="event",
    prompt=lambda clip: (
        f"Which of these actions happen in the clip? {_EVENT_MENU}. Answer with every letter that "
        "applies, in alphabetical order, separated by commas, and nothing else."
    ),
    label=_event_label,
    parse=_letters("A-H"),
    answer_regex="[A-H](,[A-H])*",
    classes=tuple(letter for letter, _ in EVENT_LETTERS.values()),
    multilabel=True,
)


def single_field_goal(clip: Clip) -> bool:
    """One 2- or 3-point attempt and no free throw, so 'the shot' names one moment."""
    shots = [a for a in clip.actions if a.action in FIELD_GOALS]
    return len(shots) == 1 and not any(a.action == "Free Throw" for a in clip.actions)


def _result_label(clip: Clip) -> str | None:
    if not single_field_goal(clip):
        return None
    return "M" if next(a for a in clip.actions if a.action in FIELD_GOALS).result else "X"


def _result_stratum(clip: Clip) -> str | None:
    """A listed rebound gives a miss away (that rule alone scores 90.8% on train), so misses without one score apart."""
    if (label := _result_label(clip)) is None:
        return None
    if label == "M":
        return "made"
    return "missed_rebound" if any(a.action == "Rebound" for a in clip.actions) else "missed_no_rebound"


RESULT = Task(
    name="result",
    prompt=lambda clip: (
        "The clip has one field-goal attempt. Was it made or missed? Answer M for made or X for "
        "missed, and nothing else."
    ),
    label=_result_label,
    parse=_one_letter("MX"),
    answer_regex="[MX]",
    classes=("M", "X"),
    stratum=_result_stratum,
)

_ACTOR_ANSWER = re.compile(r"#?(\d{1,2})\s+([a-z]+)")


def _actor_parse(text: str) -> str | None:
    match = _ACTOR_ANSWER.search(text.lower())
    return f"{match.group(1)} {match.group(2)}" if match else None


def _actor_label(clip: Clip) -> str | None:
    if len(clip.actions) != 1 or clip.actions[0].action not in EVENT_LETTERS:
        return None
    return f"{clip.actions[0].player} {clip.actions[0].color}"


ACTOR = Task(
    name="actor",
    prompt=lambda clip: (
        f"One player makes a {EVENT_LETTERS[clip.actions[0].action][1]} in this clip. Give that "
        "player's jersey number and jersey colour as '<number> <colour>', for example '23 white', with the colour "
        f"one of {', '.join(JERSEY_COLOURS)}, and nothing else."
    ),
    label=_actor_label,
    parse=_actor_parse,
    answer_regex=rf"\d{{1,2}} ({'|'.join(JERSEY_COLOURS)})",
    classes=(),
)

# Every training row asks one of these, and BARD labels all three.
TASKS = (EVENT, RESULT, ACTOR)

CATCH = Task(
    name="catch",
    prompt=lambda clip: (
        "The clip has one field-goal attempt. Did the shooter shoot straight off a catch, or off the dribble? Answer A "
        "if the shooter caught the ball and shot without dribbling, or B if the shooter dribbled before the shot, and "
        "nothing else."
    ),
    label=lambda clip: None,
    parse=_one_letter("AB"),
    answer_regex="[AB]",
    classes=("A", "B"),
)
CONTEST = Task(
    name="contest",
    prompt=lambda clip: (
        f"The clip has one field-goal attempt. Was the shot contested or open? Definition: {CONTEST_DEFINITION} Answer C "
        "if contested or O if open, and nothing else."
    ),
    label=lambda clip: None,
    parse=_one_letter("CO"),
    answer_regex="[CO]",
    classes=("C", "O"),
)
# Test questions only: BARD labels neither, and the hand labels of the eval games score the final model once.
HAND_TASKS = (CATCH, CONTEST)
TASKS_BY_NAME = {task.name: task for task in (*TASKS, *HAND_TASKS)}


@dataclass(frozen=True)
class TeacherQuestion:
    """A question for the teacher, which watches the whole clip, about its single field-goal attempt."""

    name: str
    text: str
    parse: Callable[[str], str | None]
    classes: tuple[str, ...]


TEACHER_QUESTIONS = {
    "catch": TeacherQuestion(
        name="catch",
        text=(
            "Watch the field-goal attempt in this clip. Did the shooter shoot straight off a catch, or off the "
            "dribble? Answer A if the shooter caught the ball and shot without dribbling, or B if the shooter "
            "dribbled before the shot. Answer with one letter."
        ),
        parse=_one_letter("AB"),
        classes=("A", "B"),
    ),
    "contest": TeacherQuestion(
        name="contest",
        text=(
            "Watch the field-goal attempt in this clip. Was the shot contested or open? Definition: "
            f"{CONTEST_DEFINITION} Answer C if contested or O if open. Answer with one letter."
        ),
        parse=_one_letter("CO"),
        classes=("C", "O"),
    ),
}
