# Design: labels for catch/dribble and contested/open

Status: proposed Dec 2, not approved, nothing built. The sketch below is a design, not code in `hoops/`.

## Why

BARD labels neither question, and no hosted model was good enough to label them ([PLAN.md](PLAN.md)). Adam wants all five
tasks in one model, with misses tracked as well as makes.

- **Goal:** training labels for both questions that hold up on makes and on misses, each checked by hand.
- **Not a goal:** labelling every shot. A shot the method cannot read gets no label.
- **Would be a failure:** a good overall score that hides a poor one on misses or on open shots.

## Approaches

| | Covers | Trade-off |
|---|---|---|
| **Video up to the release (proposed)** | makes and misses, both questions | needs a release finder, which is unproven: the last one got 33 of 50 |
| BARD's shot titles | 2,599 makes, 138 misses; catch/dribble only | free, right on 23 of the 24 labelled clips it covers |
| NBA play-by-play | makes and misses, catch/dribble only | the NBA's terms limit downloads to personal, noncommercial use |
| Adam labels | both questions | an hour or more for 400 shots |

Titles label the makes and test the video method on them. Adam's labels are the check and the fallback. Play-by-play is out
unless the NBA's permission is in hand.

## The model

1. **A shot has a before and an after, split at the release.** Both answers are settled before the ball goes in or out. The
   release finder may watch the whole clip. The judges get an `Approach`, which ends at the release and holds no outcome,
   title or later frame, so a judge cannot treat a miss differently from a make.
2. **Not seen is not the same as did not happen.** A hidden ball is `None`, never "no bounce". A judge that cannot tell
   returns `Unknown` with a reason. Otherwise every hidden dribble would become a catch.
3. **The unit of balance is a cell: outcome and answer together.** Makes and misses are two values in the same table, not a
   main case and an exception. Training draws the same number from all four cells of a question.
4. **A label cannot train until its method is admitted.** `admit` is the only way to get `Admitted` labels, and it needs
   both outcomes to pass.

```python
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Outcome = Literal["made", "missed"]
Answer = Literal["catch", "dribble", "contested", "open"]
Source = Literal["title", "video", "adam"]
ANSWERS: dict[str, tuple[Answer, Answer]] = {"creation": ("catch", "dribble"), "contest": ("contested", "open")}
OUTCOMES: tuple[Outcome, Outcome] = ("made", "missed")
Cell = tuple[Outcome, Answer]


@dataclass(frozen=True)
class Known:
    answer: Answer
    source: Source


@dataclass(frozen=True)
class Unknown:
    reason: str


Verdict = Known | Unknown


@dataclass(frozen=True)
class Moment:
    """One frame: wrists and ball in pixels. ``None`` is not seen."""

    frame: int
    ball: tuple[float, float] | None
    shooter_wrists: tuple[tuple[float, float], ...]
    defender_wrists: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Approach:
    """The shot up to its release. ``gained`` is the shooter's first touch, ``None`` if the clip starts after it."""

    gained: int | None
    release: int
    moments: tuple[Moment, ...]

    def __post_init__(self) -> None:
        if any(moment.frame > self.release for moment in self.moments):
            raise ValueError("an approach ends at the release")


def agree(first: Verdict, second: Verdict) -> Verdict:
    """Two judges' shared answer; a disagreement is unknown, never a vote."""
    if isinstance(first, Unknown):
        return first
    if isinstance(second, Unknown):
        return second
    return first if first.answer == second.answer else Unknown("the judges disagree")


@dataclass(frozen=True)
class Admitted:
    question: str
    labels: Mapping[str, Known]


def admit(
    question: str, labels: Mapping[str, Known], checked: Sequence[tuple[Outcome, Answer, Answer]]
) -> Admitted:
    """``checked`` holds (outcome, method's answer, Adam's answer). Raises unless makes and misses each reach 85%
    overall and 75% on each answer the method gives."""
    for outcome in OUTCOMES:
        rates = []
        for answer in ANSWERS[question]:
            hits = [said == truth for o, said, truth in checked if (o, said) == (outcome, answer)]
            if not hits or sum(hits) / len(hits) < 0.75:
                raise ValueError(f"{question}: {outcome} shots called {answer} fail the check")
            rates += hits
        if sum(rates) / len(rates) < 0.85:
            raise ValueError(f"{question}: {outcome} shots fail the check")
    return Admitted(question, labels)


def balanced(admitted: Admitted, outcome_of: Mapping[str, Outcome]) -> dict[str, Known]:
    """The same number of clips from each of the question's four cells, first by clip id."""
    cells: dict[Cell, list[str]] = defaultdict(list)
    for clip in sorted(admitted.labels):
        cells[outcome_of[clip], admitted.labels[clip].answer].append(clip)
    size = min(len(cells[outcome, answer]) for outcome in OUTCOMES for answer in ANSWERS[admitted.question])
    return {clip: admitted.labels[clip] for clips in cells.values() for clip in clips[:size]}
```

`balanced` takes the first clips by id to keep the sketch short. The real one draws with a seed, so no game is favoured.

### How each judge reads an approach

| Question | Rule | Unknown when |
|---|---|---|
| creation | a bounce between `gained` and `release` is a dribble; no bounce is a catch | the ball is hidden long enough to miss a bounce, or `gained` is `None` and no bounce is seen |
| contest, by pose | a defender's wrist is up and close to the ball or the shooter's shooting hand at the release | the shooter's or nearest defender's wrists are not seen |
| contest, by close-up | a vision model answers Adam's definition from full-resolution crops | its answer does not parse |

Contest labels are `agree(pose, close-up)`. On a make with a title, creation is `agree(title, video)`; where the video is
unknown the title stands alone, and where they disagree the shot gets no label. A miss has only the video, or Adam.

### What it replaces in `hoops/`

- `hoops/shots.py`: `find_shot` returns the strongest pose even when it is wrong. The new finder returns an `Approach` or an
  `Unknown`.
- `hoops/tasks.py`: catch and contest become ordinary `Task`s. A label file is joined onto the clips as they load, the way
  `SWAPPED_COLORS` is, so `rows_for_clip` does not change. The letters A/B and C/O stay in the prompt and its parser.
- `hoops/gold.py`: its docstring says the gold set may admit teacher labels. That rule has changed; fix the sentence.

### What stays plain

No state machine, label-source registry or judge base class. There are two questions, three sources and one path through
them, so unions and functions are enough.

## Order and stopping points

1. **Release finder**, on the 50 development clips, on Adam's Mac. Pass: the release within 0.5 s and the right player on
   80% of makes and 80% of misses.
2. **Judges**, tuned on the same 50 clips and, for creation, on the titled makes. Then the rules are frozen.
3. **Fresh check.** Adam labels about 50 new makes and 100 new misses without seeing the method's answers, each group half
   and half by the method's answer. Contest gets extra clips if a cell is short. These clips never train.
4. **Admit, balance, train.** Results are reported by cell.

**Stop** at the end of Dec 5 if step 1 or 2 has not passed. Adam then labels about 500 shots, half of them misses, and those
train directly. A question whose misses still fail is not trained or claimed.

## Limits

- The 50 development clips hold 19 misses and 12 open shots, so they can show that a rule fails but not that it works.
- The check measures the shots the method answers. Shots it finds unknown may be harder, so its coverage is reported by
  cell beside its accuracy.
- With about 25 checked makes per answer, 75% is a rough bar, not a precise one.
- The flat image cannot tell a close hand from one a few feet behind it. That is why contest needs two judges.
