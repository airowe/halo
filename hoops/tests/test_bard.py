import random

import pytest

from hoops.bard import Action, Clip, load_split, parse_actions

NVIDIA_SEED = 42
NVIDIA_UNSEEN_GAMES = 9


def test_split_reproduces_nvidia_unseen_games():
    split = load_split()
    games = sorted(split.eval_games | split.train_games)
    shuffled = list(games)
    random.Random(NVIDIA_SEED).shuffle(shuffled)
    assert split.eval_games == frozenset(shuffled[:NVIDIA_UNSEEN_GAMES])


def test_split_partitions_sixty_games():
    split = load_split()
    assert len(split.eval_games) == NVIDIA_UNSEEN_GAMES
    assert len(split.eval_games | split.train_games) == 60
    assert not split.eval_games & split.train_games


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
