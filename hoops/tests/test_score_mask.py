import pytest
from PIL import Image

from hoops.bard import load_split
from hoops.frames import fit_size
from hoops.score_mask import FILL, SCORE_BOXES, mask_score

DEV_GAME = "bos-vs-was-0022401217"
TWO_GRAPHICS = "tor-vs-orl-0022400870"
WHITE = (255, 255, 255)


def _frame(size=(672, 384)):
    return Image.new("RGB", size, WHITE)


def test_every_dev_and_eval_game_has_a_box_and_no_train_game_does():
    split = load_split()
    assert set(SCORE_BOXES) == split.dev_games | split.eval_games


def test_boxes_lie_inside_the_frame_the_rows_use():
    width, height = fit_size(1280, 720)
    for boxes in SCORE_BOXES.values():
        for left, top, right, bottom in boxes:
            assert 0 <= left < right <= width
            assert 0 <= top < bottom <= height


@pytest.mark.parametrize("game", [DEV_GAME, TWO_GRAPHICS])
def test_mask_fills_the_boxes_and_nothing_else(game):
    masked = mask_score(_frame(), game)
    inside = {
        (x, y)
        for left, top, right, bottom in SCORE_BOXES[game]
        for x in range(left, right)
        for y in range(top, bottom)
    }
    pixels = masked.load()
    assert all((pixels[x, y] == FILL) == ((x, y) in inside) for x in range(672) for y in range(384))


def test_mask_leaves_its_input_alone():
    frame = _frame()
    mask_score(frame, DEV_GAME)
    assert frame.getcolors() == [(672 * 384, WHITE)]


def test_a_game_without_a_box_is_refused():
    with pytest.raises(KeyError):
        mask_score(_frame(), sorted(load_split().train_games)[0])


def test_a_frame_of_another_size_is_refused():
    with pytest.raises(ValueError, match="640x384"):
        mask_score(_frame((640, 384)), DEV_GAME)
