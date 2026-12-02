"""The blind gold set: a seeded draw of eval-game shot clips, frozen in ``gold_clips.json`` before anyone labels it.

It is used once, to admit or reject the teacher's labels and to score the final model; nothing is tuned on it.
"""

from pathlib import Path

from hoops.bard import Clip, GameSplit
from hoops.shots import sample_shot_clips

GOLD_SEED = 2026
GOLD_SIZE = 200
GOLD_CLIPS_PATH = Path(__file__).with_name("gold_clips.json")


def gold_sample(clips: list[Clip], split: GameSplit, n: int = GOLD_SIZE, seed: int = GOLD_SEED) -> list[Clip]:
    """``n`` eval-game clips with one field-goal attempt and no free throw, dropped clips excluded, drawn with ``seed``
    from the eligible clips sorted by id, in draw order."""
    return sample_shot_clips(clips, split.eval_games, split.dropped_clips, n, seed)
