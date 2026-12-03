"""Cover the broadcast's score graphic: after a make it often changes, so a model can answer made or missed by reading it.

``score_boxes.json`` holds each dev and eval game's boxes in frame pixels, drawn by eye with room for the banners that
pop up beside the score and checked on 5 clips a game. The arena's own clocks and boards stay visible.
"""

import json
from pathlib import Path

from PIL import Image

_DATA = json.loads(Path(__file__).with_name("score_boxes.json").read_text())
FRAME_SIZE = tuple(_DATA["frame_size"])
SCORE_BOXES = {game: tuple(tuple(box) for box in boxes) for game, boxes in _DATA["boxes"].items()}
FILL = (128, 128, 128)


def mask_score(frame: Image.Image, game: str) -> Image.Image:
    """A copy of ``frame`` with the game's boxes filled gray; raises on a game without boxes or another frame size."""
    boxes = SCORE_BOXES[game]
    if frame.size != FRAME_SIZE:
        raise ValueError(f"{game}: the boxes are for {FRAME_SIZE} frames, not {frame.width}x{frame.height}")
    masked = frame.copy()
    for box in boxes:
        masked.paste(FILL, box)
    return masked
