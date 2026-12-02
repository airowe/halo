import json

import pytest

from hoops.bard import Action, Clip, load_split
from hoops.gold import GOLD_CLIPS_PATH
from hoops.shots import (
    SHOT_CLIPS_PATH,
    SHOT_SAMPLE_SEED,
    SHOT_SAMPLE_SIZE,
    Detection,
    find_shot,
    sample_shot_clips,
    scan_indices,
)

SHOT = Action("8", "2PT Shot", True, None, None, "white")
REBOUND = Action("8", "Rebound", None, None, None, "white")
NOTHING = ()
BOX = (10.0, 20.0, 60.0, 140.0)
OTHER_BOX = (300.0, 20.0, 360.0, 140.0)


def _pose(confidence, name="player-jump-shot", box=BOX):
    return (Detection(name, confidence, box),)


def test_scan_indices_cover_the_clip_at_the_scan_rate():
    assert scan_indices(n_frames=60, fps=60.0, scan_fps=10.0) == tuple(range(0, 60, 6))
    assert scan_indices(n_frames=31, fps=30.0, scan_fps=10.0) == tuple(range(0, 31, 3))


def test_scan_indices_never_skip_below_one_frame():
    assert scan_indices(n_frames=4, fps=5.0, scan_fps=10.0) == (0, 1, 2, 3)


def test_find_shot_takes_a_held_pose_over_a_stronger_single_frame_flicker():
    frames = {0: NOTHING, 6: _pose(0.9, box=OTHER_BOX), 12: NOTHING, 18: _pose(0.6), 24: _pose(0.7), 30: _pose(0.6)}
    shot = find_shot(frames)
    assert (shot.frame, shot.box) == (24, BOX)
    assert shot.score == pytest.approx((0.6 + 0.7 + 0.6) / 3)


def test_find_shot_counts_layups_and_ignores_other_classes():
    frames = {0: _pose(0.99, "player"), 6: _pose(0.4, "player-layup-dunk"), 12: _pose(0.95, "player-shot-block")}
    assert find_shot(frames).frame == 6


def test_find_shot_reports_a_frame_that_holds_the_pose():
    frames = {0: _pose(0.5), 6: NOTHING, 12: _pose(0.5)}
    assert find_shot(frames).frame == 0


def test_find_shot_scores_clip_ends_over_the_full_window():
    frames = {0: _pose(0.8), 6: NOTHING, 12: _pose(0.5), 18: _pose(0.5), 24: _pose(0.5)}
    assert find_shot(frames).frame == 18


def test_find_shot_returns_none_without_a_shooting_pose():
    assert find_shot({0: NOTHING, 6: _pose(0.9, "player")}) is None


def _clips(game, n):
    return [Clip(f"{game}/{i}.mp4", (SHOT,)) for i in range(n)]


def test_sample_shot_clips_keeps_single_field_goals_of_the_named_games():
    clips = [*_clips("a", 5), *_clips("b", 5), Clip("a/9.mp4", (REBOUND,)), Clip("a/8.mp4", (SHOT, SHOT))]
    picked = sample_shot_clips(clips, frozenset({"a"}), frozenset({"a/0"}), n=4, seed=1)
    assert {clip.clip_id for clip in picked} == {"a/1", "a/2", "a/3", "a/4"}


def test_frozen_shot_clips_are_unique_training_clips_outside_the_gold_set():
    frozen = json.loads(SHOT_CLIPS_PATH.read_text())["clips"]
    split = load_split()
    assert len(frozen) == len(set(frozen)) == SHOT_SAMPLE_SIZE
    assert {clip.split("/")[0] for clip in frozen} <= split.train_games
    assert not set(frozen) & (split.dropped_clips | set(json.loads(GOLD_CLIPS_PATH.read_text())["clips"]))
    assert json.loads(SHOT_CLIPS_PATH.read_text())["seed"] == SHOT_SAMPLE_SEED
