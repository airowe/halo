import json
from pathlib import Path

import pytest

from hoops.bard import Action, Clip
from hoops.gold_rows import gold_rows
from hoops.rows import halo_row, require_training_rows, rows_for_clip
from hoops.scoring import evaluate

GAME = "det-vs-gsw-0022400919"
SHOT = Action("8", "2PT Shot", True, None, None, "white")
LABELS = {
    f"{GAME}/1": {"catch_or_dribble": "catch", "contested_or_open": "open"},
    f"{GAME}/2": {"catch_or_dribble": "dribble", "contested_or_open": "contested"},
}


def _built(split="eval"):
    return [
        halo_row(row)
        for number in (1, 2, 3)
        for row in rows_for_clip(
            Clip(f"{GAME}/{number}.mp4", (SHOT,)),
            split,
            "even8",
            (4, 9),
            [Path(f"{number}/4.jpg"), Path(f"{number}/9.jpg")],
        )
    ]


def test_each_labelled_clip_gives_one_catch_and_one_contest_row():
    rows = gold_rows(_built(), LABELS)
    assert [(row["clip"], row["task"], row["answer"]) for row in rows] == [
        (f"{GAME}/1", "catch", "A"),
        (f"{GAME}/1", "contest", "O"),
        (f"{GAME}/2", "catch", "B"),
        (f"{GAME}/2", "contest", "C"),
    ]


def test_gold_rows_keep_the_built_frames_and_drop_the_result_question():
    row = gold_rows(_built(), LABELS)[0]
    assert row["images"] == ["1/4.jpg", "1/9.jpg"]
    text = json.loads(row["messages"])[0]["content"][-1]["text"]
    assert text.startswith("These are 2 frames") and "dribble" in text and "made or missed" not in text
    assert row["stratum"] is None


def test_gold_rows_score_with_the_same_scorer():
    report = evaluate(gold_rows(_built(), LABELS), ["A", "C", "B", "C"])
    assert report["catch"]["balanced"] == 1.0
    assert report["contest"]["balanced"] == 0.5


def test_a_labelled_clip_without_a_built_row_is_refused():
    with pytest.raises(ValueError, match=f"{GAME}/9"):
        gold_rows(_built(), {**LABELS, f"{GAME}/9": LABELS[f"{GAME}/1"]})


def test_gold_rows_come_from_eval_games_only():
    with pytest.raises(ValueError, match="dev"):
        gold_rows(_built(split="dev"), LABELS)


def test_gold_rows_can_never_be_training_rows():
    with pytest.raises(ValueError, match="catch"):
        require_training_rows(gold_rows(_built(), LABELS))


def test_a_clip_labelled_no_shot_asks_neither_question():
    labels = {**LABELS, f"{GAME}/3": {"catch_or_dribble": "no_shot", "contested_or_open": "no_shot"}}
    assert {row["clip"] for row in gold_rows(_built(), labels)} == {f"{GAME}/1", f"{GAME}/2"}
