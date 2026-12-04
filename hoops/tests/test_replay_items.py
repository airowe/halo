import json

import pytest

from hoops import guard_items
from hoops.replay_items import (
    EXCLUDED,
    MAX_PROMPT_CHARS,
    MIXED_COLUMNS,
    REPLAY_TASK,
    SOURCES,
    Source,
    choice_prompt,
    mixed,
    prompts,
    replay_row,
    usable_answer,
)

SEED = 0
QUESTION = {"id": "q1", "question": "Which is a mammal?", "choices": {"label": ["1", "2"], "text": ["Trout", "Otter"]}}


def test_a_choice_prompt_letters_its_options_whatever_the_set_calls_them():
    assert (
        choice_prompt("Which is a mammal?", ["Trout", "Otter"], variant=0) == "Which is a mammal?\nA. Trout\nB. Otter"
    )
    assert SOURCES["arc"].prompt(QUESTION, 0) == "Which is a mammal?\nA. Trout\nB. Otter"


def test_choice_prompts_take_turns_asking_for_a_letter_and_never_in_the_guards_words():
    asked = {choice_prompt("Q", ["x", "y"], variant).removeprefix("Q\nA. x\nB. y").strip() for variant in range(8)}
    assert len(asked) == 4
    assert "" in asked
    assert guard_items._ANSWER_ONLY not in asked


def test_an_open_question_carries_its_context_only_when_it_has_one():
    dolly = SOURCES["dolly"].prompt
    assert dolly({"instruction": "Name a river.", "context": ""}, 0) == "Name a river."
    assert dolly({"instruction": "Sum it up.", "context": "A long tale."}, 0) == "Sum it up.\n\nA long tale."


def test_prompts_are_a_fixed_draw_that_skips_an_over_long_question(monkeypatch):
    source = Source("repo", "revision", "file", key="id", rows=3, prompt=lambda row, variant: row["text"])
    monkeypatch.setitem(SOURCES, "short", source)
    rows = [{"id": i, "text": f"question {i}"} for i in range(6)] + [{"id": 6, "text": "x" * (MAX_PROMPT_CHARS + 1)}]
    first = prompts("short", rows, SEED)
    assert first == prompts("short", list(reversed(rows)), SEED)
    assert [set(item) for item in first] == [{"source", "id", "prompt"}] * 3
    assert all(item["prompt"].startswith("question") for item in prompts("short", rows[3:], SEED))
    monkeypatch.setitem(EXCLUDED, "short", frozenset({first[1]["id"]}))
    assert prompts("short", rows, SEED) == [first[0], first[2]]


@pytest.mark.parametrize(
    ("text", "finish", "kept"),
    [(" B\n", "stop", "B"), ("An answer cut", "length", None), ("  ", "stop", None)],
)
def test_only_a_finished_answer_is_kept(text, finish, kept):
    assert usable_answer(text, finish) == kept


def test_a_replay_row_is_a_question_with_no_image_and_the_base_models_answer():
    row = replay_row({"source": "arc", "id": "q1", "prompt": "Which?"}, "B")
    assert (row["task"], row["images"], row["source"], row["id"]) == (REPLAY_TASK, [], "arc", "q1")
    assert json.loads(row["messages"]) == [
        {"role": "user", "content": [{"type": "text", "text": "Which?"}]},
        {"role": "assistant", "content": "B"},
    ]


def test_mixing_spreads_the_replay_rows_through_the_training_rows_and_keeps_every_row():
    bard = [json.dumps({"task": "event", "messages": f"m{i}", "images": ["f.jpg"], "clip": "c"}) for i in range(20)]
    replay = [json.dumps(replay_row({"source": "arc", "id": i, "prompt": "Q"}, "A")) for i in range(4)]
    rows = [json.loads(line) for line in mixed(bard, replay)]
    assert all(tuple(row) == MIXED_COLUMNS for row in rows)
    assert [row["messages"] for row in rows if row["task"] == "event"] == [f"m{i}" for i in range(20)]
    assert [i for i, row in enumerate(rows) if row["task"] == REPLAY_TASK] == [4, 9, 14, 19]
