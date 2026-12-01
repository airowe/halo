import json
from pathlib import Path

from hoops.bard import Action, Clip
from hoops.rows import halo_row, public_reference, rows_for_clip
from hoops.tasks import TASKS

GAME = "bkn-vs-det-0022400861"
INDICES = (34, 104, 173, 242, 312, 381, 450, 520)
FRAME_DIR = Path("/mnt/frames")

MISSED_THREE = Action("8", "3PT Shot", False, False, None, "black")
REBOUND = Action("45", "Rebound", None, None, None, "white")


def _rows(*actions):
    clip = Clip(f"{GAME}/2.mp4", actions)
    return rows_for_clip(clip, "train", INDICES, [FRAME_DIR / f"{i}.jpg" for i in INDICES])


def test_one_row_per_task_with_a_label():
    assert [row["task"] for row in _rows(MISSED_THREE, REBOUND)] == ["event", "result"]
    assert [row["task"] for row in _rows(REBOUND)] == ["event", "actor"]


def test_row_pairs_images_with_placeholders():
    for row in _rows(MISSED_THREE, REBOUND):
        placeholders = [part for part in row["messages"][0]["content"] if part["type"] == "image"]
        assert len(placeholders) == len(row["images"]) == len(INDICES)
        assert row["images"] == [str(FRAME_DIR / f"{i}.jpg") for i in INDICES]


def test_row_answer_is_the_task_label():
    row = _rows(MISSED_THREE, REBOUND)[1]
    assert row["messages"][-1] == {"role": "assistant", "content": "X"}
    assert row["answer"] == "X"


def test_public_reference_drops_local_paths_and_keeps_frame_indices():
    reference = public_reference(_rows(MISSED_THREE, REBOUND)[0])
    assert "images" not in reference
    assert reference["clip"] == f"{GAME}/2"
    assert reference["frame_indices"] == list(INDICES)


def test_tasks_cover_every_row():
    names = {task.name for task in TASKS}
    assert {row["task"] for row in _rows(REBOUND) + _rows(MISSED_THREE, REBOUND)} <= names


def test_halo_row_carries_messages_as_json_text():
    row = _rows(MISSED_THREE, REBOUND)[0]
    halo = halo_row(row)
    assert isinstance(halo["messages"], str)
    assert json.loads(halo["messages"]) == row["messages"]
    assert halo["images"] == row["images"]


def test_result_row_carries_its_stratum():
    clip = Clip("bkn-vs-det-0022400861/1.mp4", (Action("8", "3PT Shot", False, None, None, "white"),))
    rows = rows_for_clip(clip, "train", (1, 2), [Path("a.jpg"), Path("b.jpg")])
    assert {row["task"]: row["stratum"] for row in rows}["result"] == "missed_no_rebound"
