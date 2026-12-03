"""A clip's training rows, one per task that labels it, and the forms a row is written in."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from hoops.bard import BARD_REVISION, Clip, Split
from hoops.tasks import TASKS, ask


def rows_for_clip(
    clip: Clip, split: Split, layout: str, frame_indices: tuple[int, ...], frames: list[Path]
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
                "layout": layout,
                "frame_indices": list(frame_indices),
                "bard_revision": BARD_REVISION,
                "messages": ask(task, clip, answer, n_images=len(frames)),
                "images": [str(path) for path in frames],
            }
        )
    return rows


def require_training_rows(rows: Iterable[dict[str, Any]]) -> None:
    """Raises unless every row asks a ``TASKS`` question about a train-game clip."""
    allowed = {task.name for task in TASKS}
    found = {(row["task"], row["split"]) for row in rows}
    if wrong := sorted(pair for pair in found if pair[0] not in allowed or pair[1] != "train"):
        raise ValueError(f"a training file holds only {sorted(allowed)} rows from train games, not {wrong}")


def public_reference(row: dict[str, Any]) -> dict[str, Any]:
    """The published row: BARD's clip and frame indices instead of the frames, which BARD itself hosts."""
    return {key: value for key, value in row.items() if key != "images"}


def halo_row(row: dict[str, Any]) -> dict[str, Any]:
    """The training file's row: ``messages`` as JSON text, which Halo parses per row, so Arrow's struct inference
    never pads a text part with the ``image`` key a Qwen template reads as an image."""
    return {**row, "messages": json.dumps(row["messages"])}
