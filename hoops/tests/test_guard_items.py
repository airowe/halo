import re

import pytest

from hoops.guard_items import choice_accuracy, choice_regex, mmlu_pro_prompt, mmstar_prompt, sample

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
