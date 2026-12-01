import random

import pytest

from hoops.bard import Action, Clip, load_split, parse_actions

NVIDIA_SEED = 42
NVIDIA_UNSEEN_GAMES = 9
DEV_SEED = 42
DEV_GAMES = 5
CONFLICTING_DUPLICATE_PAIRS = 6


def test_split_reproduces_nvidia_unseen_games():
    split = load_split()
    games = sorted(split.games)
    shuffled = list(games)
    random.Random(NVIDIA_SEED).shuffle(shuffled)
    assert split.eval_games == frozenset(shuffled[:NVIDIA_UNSEEN_GAMES])


def test_split_partitions_sixty_games():
    split = load_split()
    assert len(split.eval_games) == NVIDIA_UNSEEN_GAMES
    assert len(split.dev_games) == DEV_GAMES
    assert len(split.games) == 60
    assert len(split.eval_games) + len(split.dev_games) + len(split.train_games) == 60


def test_dev_games_are_seeded_sample_of_non_eval_games():
    split = load_split()
    assert split.dev_games == frozenset(
        random.Random(DEV_SEED).sample(sorted(split.games - split.eval_games), DEV_GAMES)
    )


def test_split_of_dev_clip_is_dev():
    split = load_split()
    assert {split.split_of(Clip(f"{game}/1.mp4", ())) for game in split.dev_games} == {"dev"}


def test_dropped_clips_are_conflicting_pairs_within_one_game():
    dropped = load_split().dropped_clips
    assert len(dropped) == 2 * CONFLICTING_DUPLICATE_PAIRS
    assert len({clip.split("/")[0] for clip in dropped}) == CONFLICTING_DUPLICATE_PAIRS
    assert "bkn-vs-det-0022400861/282" in dropped


@pytest.mark.parametrize("game", ["det-vs-gsw-0022400919", "was-vs-cha-0022400860"])
def test_split_of_held_out_clip_is_eval(game):
    assert load_split().split_of(Clip(f"{game}/7.mp4", ())) == "eval"


def test_split_refuses_unknown_game():
    with pytest.raises(KeyError, match="not-a-game"):
        load_split().split_of(Clip("not-a-game/1.mp4", ()))


def test_parse_actions_reads_bard_cell():
    cell = (
        "[{'player': '0', 'action': 'Turnover', 'result': None, 'assisted': None, 'other_player': None, "
        "'color': 'black'}, {'player': '8', 'action': '2PT Shot', 'result': True, 'assisted': True, "
        "'other_player': '45', 'color': 'white'}]"
    )
    assert parse_actions(cell) == (
        Action("0", "Turnover", None, None, None, "black"),
        Action("8", "2PT Shot", True, True, "45", "white"),
    )


def test_clip_ids():
    clip = Clip("bkn-vs-det-0022400861/13.mp4", ())
    assert (clip.game, clip.clip_id) == ("bkn-vs-det-0022400861", "bkn-vs-det-0022400861/13")
