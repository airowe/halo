"""BARD clips: the pinned dataset revision, its per-clip action labels and the frozen game split."""

import ast
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

BARD_REPO = "GabrieleGiudici/BARD"
BARD_REVISION = "d98a075d42c46518cf5b3c7255cb4c6d207adeef"
LABELS_FILE = "dataset_paths.csv"
SPLIT_PATH = Path(__file__).with_name("split.json")
# Games whose two team colours BARD has the wrong way round: here the Warriors wear navy and Memphis red.
SWAPPED_COLORS = {"gsw-vs-mem-0022400366": {"red": "blue", "blue": "red"}}

Split = Literal["train", "dev", "eval"]


@dataclass(frozen=True)
class Action:
    player: str
    action: str
    result: bool | None
    assisted: bool | None
    other_player: str | None
    color: str


@dataclass(frozen=True)
class Clip:
    path: str
    actions: tuple[Action, ...]

    @property
    def game(self) -> str:
        return self.path.split("/")[0]

    @property
    def clip_id(self) -> str:
        return self.path.removesuffix(".mp4")


@dataclass(frozen=True)
class GameSplit:
    eval_games: frozenset[str]
    dev_games: frozenset[str]
    train_games: frozenset[str]
    dropped_clips: frozenset[str]

    @property
    def games(self) -> frozenset[str]:
        return self.eval_games | self.dev_games | self.train_games

    def split_of(self, clip: Clip) -> Split:
        for split, games in (("eval", self.eval_games), ("dev", self.dev_games), ("train", self.train_games)):
            if clip.game in games:
                return split
        raise KeyError(f"{clip.game} is in no split of {SPLIT_PATH.name}")


def parse_actions(cell: str) -> tuple[Action, ...]:
    """BARD stores each clip's actions as a Python-literal list of dicts, in the order they happen."""
    return tuple(Action(**entry) for entry in ast.literal_eval(cell))


def _fix_colors(clip: Clip) -> Clip:
    if clip.game not in SWAPPED_COLORS:
        return clip
    swap = SWAPPED_COLORS[clip.game]
    return replace(clip, actions=tuple(replace(action, color=swap[action.color]) for action in clip.actions))


def load_clips(labels_csv: Path) -> list[Clip]:
    """Every labelled clip, its team colours corrected where ``SWAPPED_COLORS`` names its game."""
    with labels_csv.open(newline="") as handle:
        rows = csv.DictReader(handle, delimiter=";")
        return [_fix_colors(Clip(row["urls"], parse_actions(row["actions"]))) for row in rows]


def load_split(path: Path = SPLIT_PATH) -> GameSplit:
    data = json.loads(path.read_text())
    if data["bard_revision"] != BARD_REVISION:
        raise ValueError(f"{path} was frozen at BARD {data['bard_revision']}, not the pinned {BARD_REVISION}")
    return GameSplit(
        frozenset(data["eval_games"]),
        frozenset(data["dev_games"]),
        frozenset(data["train_games"]),
        frozenset(data["dropped_clips"]),
    )
