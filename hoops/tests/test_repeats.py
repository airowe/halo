import json
from fractions import Fraction

import pytest

from hoops.bard import Action, Clip
from hoops.repeats import MIXES, Repeat, repeated, shares
from hoops.rows import rows_for_clip
from hoops.tasks import TASKS_BY_NAME

GAME = "bkn-vs-det-0022400861"
MADE = Action("8", "2PT Shot", True, False, None, "black")
MISSED = Action("8", "2PT Shot", False, False, None, "black")
REBOUND = Action("45", "Rebound", None, None, None, "white")
BLOCK = Action("45", "Block", None, None, None, "white")
TURNOVER = Action("8", "Turnover", None, None, None, "black")
STEAL = Action("45", "Steal", None, None, None, "white")
FOUL = Action("45", "Foul", None, None, None, "white")


def _lines(*clips):
    return [
        json.dumps(row)
        for number, actions in enumerate(clips)
        for row in rows_for_clip(Clip(f"{GAME}/{number}.mp4", actions), "train", "late15", (0,), [])
    ]


def _copies(lines, mix="rare"):
    """How often each (clip, task) row appears in the repeated file."""
    counts = {}
    for line in repeated(lines, MIXES[mix]):
        row = json.loads(line)
        counts[row["clip"], row["task"]] = counts.get((row["clip"], row["task"]), 0) + 1
    return counts


@pytest.mark.parametrize(
    ("actions", "task", "copies"),
    [
        ((MISSED, BLOCK), "event", 3),
        ((TURNOVER, STEAL), "event", 2),
        ((TURNOVER,), "event", 2),
        ((MISSED, BLOCK, TURNOVER, STEAL), "event", 3),
        ((MISSED,), "result", 2),
        ((MISSED, REBOUND), "result", 1),
        ((MISSED, REBOUND), "event", 1),
        ((FOUL,), "event", 1),
        ((FOUL,), "actor", 1),
    ],
)
def test_the_rare_mix_repeats_a_row_by_its_own_question_and_label(actions, task, copies):
    assert _copies(_lines(actions))[f"{GAME}/0", task] == copies


def test_a_block_clips_result_row_and_a_turnover_clips_actor_row_are_not_repeated_for_the_event():
    counts = _copies(_lines((MISSED, REBOUND, BLOCK), (TURNOVER,)))
    assert counts[f"{GAME}/0", "result"] == 1
    assert counts[f"{GAME}/1", "actor"] == 1


def test_every_second_made_shot_is_repeated_once():
    counts = _copies(_lines(*[(MADE,)] * 5))
    assert [counts[f"{GAME}/{number}", "result"] for number in range(5)] == [1, 2, 1, 2, 1]
    assert all(counts[f"{GAME}/{number}", "event"] == 1 for number in range(5))


def test_copies_follow_their_row_and_no_row_is_lost_or_changed():
    lines = _lines((MISSED, BLOCK), (FOUL,), (MADE,), (MADE,))
    out = repeated(lines, MIXES["rare"])
    assert [line for index, line in enumerate(out) if index == 0 or line != out[index - 1]] == lines


def test_a_mix_names_real_tasks_and_repeats_nothing_less_than_once():
    for mix in MIXES.values():
        assert {repeat.task for repeat in mix} <= set(TASKS_BY_NAME)
        assert all(repeat.times >= 1 for repeat in mix)


def test_shares_count_each_event_letter_and_each_result_stratum():
    lines = _lines((MISSED, BLOCK), (MADE,), (FOUL,))
    before, after = shares(lines), shares(repeated(lines, MIXES["rare"]))
    assert before["rows"] == {"event": 3, "result": 2, "actor": 2}
    assert before["event"] == {"A": 2, "E": 1, "H": 1}
    assert before["result"] == {"made": 1, "missed_no_rebound": 1}
    assert after["event"] == {"A": 4, "E": 1, "H": 3}
    assert after["result"] == {"made": 1, "missed_no_rebound": 2}


def test_a_fraction_gives_the_extra_copy_to_every_nth_match():
    repeat = Repeat("made", "result", lambda row: True, Fraction(4, 3))
    lines = [line for line in _lines(*[(MADE,)] * 6) if json.loads(line)["task"] == "result"]
    counts = {}
    for line in repeated(lines, (repeat,)):
        counts[line] = counts.get(line, 0) + 1
    assert [counts[line] for line in lines] == [1, 1, 2, 1, 1, 2]
