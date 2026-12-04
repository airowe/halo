import re

import pytest

from hoops.guard_items import (
    choice_accuracy,
    choice_correct,
    choice_regex,
    mmlu_pro_prompt,
    mmstar_prompt,
    paired_change,
    sample,
)

SEED = 0


def test_sample_is_deterministic_and_order_free():
    rows = [{"id": str(i)} for i in range(50)]
    first = sample(rows, 10, SEED, key="id")
    assert first == sample(list(reversed(rows)), 10, SEED, key="id")
    assert len({row["id"] for row in first}) == 10


def test_sample_refuses_more_than_available():
    with pytest.raises(ValueError, match="only 3"):
        sample([{"id": "a"}, {"id": "b"}, {"id": "c"}], 4, SEED, key="id")


def test_mmlu_pro_prompt_letters_every_option():
    row = {"question": "2 + 2?", "options": ["3", "4", "5"]}
    prompt = mmlu_pro_prompt(row)
    assert "A. 3" in prompt and "B. 4" in prompt and "C. 5" in prompt
    assert prompt.startswith("2 + 2?")


def test_mmstar_prompt_keeps_the_inline_options():
    row = {"question": "Which?\nOptions: A: x, B: y, C: z, D: w"}
    assert mmstar_prompt(row).startswith(row["question"])


@pytest.mark.parametrize(("n_options", "allowed", "refused"), [(4, "D", "E"), (10, "J", "K")])
def test_choice_regex_spans_exactly_the_options(n_options, allowed, refused):
    pattern = choice_regex(n_options)
    assert re.fullmatch(pattern, allowed) and re.fullmatch(pattern, "A")
    assert re.fullmatch(pattern, refused) is None


def test_choice_accuracy_counts_unparsed_as_wrong():
    assert choice_accuracy(["A", "B", "C", "D"], ["A", "B ", "", "x"]) == pytest.approx(0.5)


def test_choice_accuracy_refuses_mismatched_lengths():
    with pytest.raises(ValueError, match="2 golds but 1 outputs"):
        choice_accuracy(["A", "B"], ["A"])


def test_choice_correct_marks_each_item():
    assert choice_correct(["A", "B", "C"], ["A", " B", "D"]) == [True, True, False]


def test_an_adapter_that_answers_as_the_base_does_has_no_change():
    base = [True, False] * 50
    assert paired_change(base, list(base), resamples=200, seed=SEED) == {"change": 0.0, "interval": (0.0, 0.0)}


def test_the_change_is_paired_by_item():
    base = [True] * 100
    adapter = [False] * 10 + [True] * 90
    report = paired_change(base, adapter, resamples=500, seed=SEED)
    low, high = report["interval"]
    assert report["change"] == pytest.approx(-0.10)
    assert -0.20 < low < -0.10 < high < 0.0


def test_the_change_refuses_different_item_counts():
    with pytest.raises(ValueError, match="2 base items but 1 adapter items"):
        paired_change([True, False], [True], resamples=10, seed=SEED)
