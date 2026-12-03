# Design: labels for catch/dribble and contested/open

Status: **stopped Dec 3.** Adam kept the model to BARD's three questions ([PLAN.md](PLAN.md#goal)), so nothing here trains and
none of the steps below go on. The results stay, for the writeup. The second set of human marks is not being waited for; what
Adam has saved is kept. The design was never built.

## Why

BARD labels neither question, and no hosted model was good enough to label them ([PLAN.md](PLAN.md)). At the time Adam
wanted all five tasks in one model, with misses tracked as well as makes.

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

## What the 50 clips show so far

Everything here compares AI readers with Adam's first answers on `hoops/shot_clips.json`. The second set of human marks is
still to come, so none of it shows yet how far people agree. Reader answers are for this check only and never train.

Frame readers saw the shot at our model's 672x384 resolution. Markers stepped through the 720p video and recorded first
touch, bounces, release, shooter and nearest defender. 15 clips were marked twice; the table counts the first marker.

| Seen | Catch/dribble | Makes | Misses | Contest | Makes | Misses |
|---|---|---|---|---|---|---|
| 8 even frames | 44/50 | 25/31 | 19/19 | 43/50 | 26/31 | 17/19 |
| 12 even frames | 49/50 | 30/31 | 19/19 | 43/50 | 27/31 | 16/19 |
| 16 even frames | 47/50 | 29/31 | 18/19 | 45/50 | 27/31 | 18/19 |
| Whole video, frame by frame | 47/50 | 29/31 | 18/19 | 41/50 | 26/31 | 15/19 |

- **The answer is mostly visible at our resolution.** The hosted models got 30 to 39 of 50 on catch/dribble. Missing pixels
  do not explain that.
- **Even frames often miss the shot.** First touch to release takes a median of 1.3 s. With 8 even frames, 28 of 50 clips
  have at most one frame in that stretch; with 16, 16 clips do. No even frame falls within 0.25 s of the release in 32 clips
  with 8 frames, 22 with 12 and 8 with 16.
- **Some 8-frame answers were worked out from the play around the shot.** The reader saw no frame of the shot in 12 clips. A
  model trained that way may learn to guess. Frames that end at the release are the next thing to test.
- **Contest is the weaker question.** The marker's kappa against Adam is 0.52, against 0.88 for catch/dribble. Two markers
  agreed on all 15 contests they shared, but markers of the same kind can share a mistake. The definition does not say
  when the hand must be up (at the release or during the motion), how high, or how close.
- **Releases can be marked closely.** On the 15 shared clips the two release marks were never more than 2 frames apart at 60
  frames a second. The old detector was within 0.5 s of the marked release in 36 of 50.
- **A clip can hold more than one attempt.** At least one does and four more may, so a label has to say which shot it means.

The pass marks in `admit` were written before this. They are set again once the human marks are in, before any method is
scored.

### Do we need keypoint data?

Not for now. Two ready-made pose models, ViTPose+ huge and RTMPose-x, ran on a Mac on the frame each marker chose as the
release, inside the marker's boxes for the shooter and the nearest defender. The wrist checked is the one that matters for a
contest: the shooter's hand on the ball and the defender's higher visible hand. It counts as right if it lies within a hand's
length of the real one.

| Wrist right | ViTPose+ | Makes | Misses | RTMPose | Makes | Misses |
|---|---|---|---|---|---|---|
| Shooter | 48/50 | 31/31 | 17/19 | 46/50 | 30/31 | 16/19 |
| Nearest defender | 45/48 | 28/29 | 17/19 | 43/48 | 27/29 | 16/19 |

Two clips have no nearest defender. A wrist that could not be judged counts as not right. One AI checker judged the drawings
once, with the skeletons visible, so the counts are a first look.

- **The errors are mostly overlapping bodies.** The usual mistake is giving one player the other's arm. Hidden arms and heavy
  blur account for the rest.
- **A simple check catches them.** Answer "unknown" when the two models disagree, the score is low, or both players get the
  same wrist. On these clips that leaves no wrong wrist, but it keeps only 44 of 50 shooters and 32 of 48 defenders. The
  limits were chosen after seeing these clips, so they need new ones.
- **Finding the player matters more than the pose.** A general person detector missed the shooter in at least 6 of 50 clips,
  mostly players in the air. The basketball detector already used here found 50 of 50 shooters and 47 of 48 defenders.

This says the hands can be located. It does not say that their position gives the contest answer, or that the release can be
found automatically. If new clips show more errors, the first data to add is TrackID3x3 (CC BY 4.0, 3x3 basketball with 10
body points) with hand-marked BARD wrists.

### Close-up test of hosted models

Fixed on Dec 3, before any answer was compared with Adam's. The earlier hosted runs spread 40 half-size frames over the whole
clip. This one gives the model only the shot, at 1280x720, and ends at the release.

- **Catch or dribble:** about 8 frames a second (10 to 32 frames) from 0.4 s before the first touch to the release, at most 6 s.
  If the shooter already has the ball when the clip starts, the window is the last 6 s before the release.
- **Contested or open:** 10 frames over the last 1.2 s, then 4 close-ups of the shooter over the last 0.2 s.
- **Prompt:** the questions in `hoops/tasks.py`, after a sentence saying what the frames are and that the last one is the
  release. One request per question, reasoning on high, temperature 0, the answer held to a JSON schema.
- **Models:** GLM-5.3 Flash (MIT), Qwen3.8-27B, Qwen3.5-397B-A17B and Inkling 2 Small (all Apache 2.0). Each has published
  weights. GLM-5.4 has none, so it is out. MiniMax-M3.1 Flash is licensed for noncommercial use, so it is out too.
- **Pass mark for each question:** 85% overall and 75% on each of Adam's answers. Makes and misses must also each reach 85%.
  An answer that is cut short or breaks the format counts as wrong.
- **Control:** a rule that sees no picture and calls a shot a catch when first touch to release is 1.0 s or less. The windows
  come from marked times, and a short window could give the answer away.

The first-touch and release times, and the shooter's box for the close-ups, come from the AI markers. They place the frames and
never train anything. A real pipeline would not have them. These 50 clips have already been used for development, so a pass
means only that a model is worth checking on fresh clips.

**Result: no model passes both questions, and the one pass does not hold up.** All runs together cost $3.59 at list price.

| | Catch/dribble | catch / dribble | Makes | Misses | Contest | contested / open | Makes | Misses | Cost |
|---|---|---|---|---|---|---|---|---|---|
| GLM-5.3 Flash | **45/50** | 20/24, 25/26 | 28/31 | 17/19 | 42/50 | 35/38, 7/12 | 27/31 | 15/19 | $0.31 |
| Qwen3.8-27B | 36/50 | 17/24, 19/26 | 22/31 | 14/19 | 40/50 | 32/38, 8/12 | 25/31 | 15/19 | $0.50 |
| Qwen3.5-397B-A17B | 40/50 | 17/24, 23/26 | 22/31 | 18/19 | 40/50 | 32/38, 8/12 | 25/31 | 15/19 | $1.90 |
| Inkling 2 Small | 39/50 | 18/24, 21/26 | 25/31 | 14/19 | 41/50 | 33/38, 8/12 | 26/31 | 15/19 | $0.60 |
| Control: window length, no picture | 45/50 | 19/24, 26/26 | 28/31 | 17/19 | | | | | |
| Always the commoner answer | 26/50 | 0/24, 26/26 | 16/31 | 10/19 | 38/50 | 38/38, 0/12 | 22/31 | 16/19 | |
| Earlier whole-clip run, GLM-5.3 Flash | 39/50 | 20/24, 19/26 | | | 38/50 | 33/38, 5/12 | | | $0.21 |

- **The control ties GLM.** Calling a shot a catch when first touch to release is 1.0 s or less also gets 45 of 50. The window
  itself carries the answer, so GLM's pass does not show that it saw the dribble.
- **Without that hint GLM falls below the mark.** Added after seeing the table: GLM watched the last 4 s before the release of
  every clip, whenever the first touch was. It got 42 of 50 (22/24 catches, 20/26 dribbles), 29 of 31 makes but 13 of 19 misses,
  for another $0.28.
- **Contest fails for every model.** Each gets 7 or 8 of the 12 open shots. Of the 3 open misses, none gets more than one.
- **What is worth a fresh-clip check:** GLM-5.3 Flash on catch or dribble only, beside the timing rule, with release times found
  automatically. Nothing is worth one for contest.

These scores use Adam's first labels and the AI markers' timing. They are checked again when Adam's own marks are in.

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
- `hoops/gold.py`: its docstring says the gold set may admit teacher labels. That rule changed, and the
  sentence is fixed.

### What stays plain

No state machine, label-source registry or judge base class. There are two questions, three sources and one path through
them, so unions and functions are enough.

## Order and stopping points

Each step runs only if the one before it passes. All of it uses the 50 development clips, on Adam's Mac and up to $5 of
Baseten credit.

1. **Do people agree?** Adam marks the clips again without seeing the first marks. Agreement and kappa are reported for each
   question, for makes and misses apart. Adam rules on the borderline contests, and the pass marks are set. With one person
   marking twice and AI markers as the other side, this shows whether Adam's answers are steady, not whether two people agree.
2. **Can our model see it?** Compare 8, 12 and 16 even frames with 8 frames that end at the release, then choose a frame plan.
3. **Can a judge do it with perfect timing?** Give the hand-marked releases to the pose rule, to the close-ups and to both.
4. **Can the release be found automatically?** Only then build the finder. Report its timing error, whether it has the right
   player, and the accuracy lost against hand-marked releases.

After that, with Adam's approval: freeze the rules, then have Adam label about 50 new makes and 100 new misses without seeing
the method's answers. Those clips never train. Then admit, balance and train, with results reported by cell.

**Stop** at the end of Dec 5 and report, even if the answer is no. The fallback is that Adam labels about 500
shots, half of them misses, and those train directly. A question whose misses still fail is not trained or claimed.

## Limits

- The 50 development clips hold 19 misses and 12 open shots, so they can show that a rule fails but not that it works.
- The check measures the shots the method answers. Shots it finds unknown may be harder, so its coverage is reported by
  cell beside its accuracy.
- With about 25 checked makes per answer, 75% is a rough bar, not a precise one.
- The flat image cannot tell a close hand from one a few feet behind it. That is why contest needs two judges.
