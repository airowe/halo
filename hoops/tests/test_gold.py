import json

import pytest

from hoops.bard import Action, Clip, load_split
from hoops.gold import GOLD_CLIPS_PATH, GOLD_SEED, GOLD_SIZE, gold_sample

EVAL_GAME = "det-vs-gsw-0022400919"
TRAIN_GAME = sorted(load_split().train_games)[0]
DROPPED = "det-vs-gsw-0022400919/41"
SHOT = Action("8", "2PT Shot", True, None, None, "white")
FREE_THROW = Action("8", "Free Throw", True, None, None, "white")


def _clips():
    eval_shots = [Clip(f"{EVAL_GAME}/{i}.mp4", (SHOT,)) for i in range(100, 130)]
    return [
        *eval_shots,
        Clip(f"{DROPPED}.mp4", (SHOT,)),
        Clip(f"{EVAL_GAME}/7.mp4", (SHOT, FREE_THROW)),
        Clip(f"{TRAIN_GAME}/1.mp4", (SHOT,)),
    ]


def test_gold_sample_keeps_only_eval_single_field_goals():
    picked = gold_sample(_clips(), load_split(), n=30, seed=GOLD_SEED)
    assert {clip.game for clip in picked} == {EVAL_GAME}
    assert all(clip.clip_id != DROPPED and len(clip.actions) == 1 for clip in picked)


def test_gold_sample_ignores_input_order():
    clips = _clips()
    split = load_split()
    assert gold_sample(clips, split, n=10, seed=GOLD_SEED) == gold_sample(clips[::-1], split, n=10, seed=GOLD_SEED)


def test_gold_sample_refuses_more_than_eligible():
    with pytest.raises(ValueError, match="only 30"):
        gold_sample(_clips(), load_split(), n=31, seed=GOLD_SEED)


def test_frozen_gold_clips_are_unique_eval_clips():
    frozen = json.loads(GOLD_CLIPS_PATH.read_text())
    split = load_split()
    assert len(frozen["clips"]) == len(set(frozen["clips"])) == GOLD_SIZE
    assert all(clip.split("/")[0] in split.eval_games for clip in frozen["clips"])
    assert not set(frozen["clips"]) & split.dropped_clips
