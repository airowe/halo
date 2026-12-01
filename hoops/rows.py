"""A clip's training rows, one per task that labels it, and the forms a row is written in."""

import json
from pathlib import Path
from typing import Any

from hoops.bard import BARD_REVISION, Clip, Split
from hoops.tasks import TASKS, chat_messages


def rows_for_clip(
    clip: Clip, split: Split, frame_indices: tuple[int, ...], frames: list[Path]
) -> list[dict[str, Any]]:
    """Halo SFT rows: ``messages`` with one image placeholder per frame, and ``images`` the frame files in order."""
    rows = []
    for task in TASKS:
        answer = task.label(clip)
        if answer is None:
            continue
        rows.append(
            {
                "clip": clip.clip_id,
                "game": clip.game,
                "split": split,
                "task": task.name,
                "answer": answer,
                "stratum": task.stratum(clip),
                "frame_indices": list(frame_indices),
                "bard_revision": BARD_REVISION,
                "messages": chat_messages(task.prompt(clip), answer, n_images=len(frames)),
                "images": [str(path) for path in frames],
            }
        )
    return rows


def public_reference(row: dict[str, Any]) -> dict[str, Any]:
    """The published row: BARD's clip and frame indices instead of the frames, which BARD itself hosts."""
    return {key: value for key, value in row.items() if key != "images"}


def halo_row(row: dict[str, Any]) -> dict[str, Any]:
    """The training file's row: ``messages`` as JSON text, which Halo parses per row, so Arrow's struct inference
    never pads a text part with the ``image`` key a Qwen template reads as an image."""
    return {**row, "messages": json.dumps(row["messages"])}
