import pytest

pytest.importorskip("pyarrow")

from hoops.replay_overlap import RUN_WORDS, repeated  # noqa: E402

GUARD = ["Which type of research method is designed to elicit responses to standard questions from many people?"]


@pytest.mark.parametrize(
    ("question", "found"),
    [
        (GUARD[0], True),
        (f"Please consider this: {GUARD[0].upper()} Thanks.", True),
        ("Which type of research method draws long answers from one person?", False),
        ("Why is the sky blue?", False),
    ],
)
def test_a_question_repeats_a_guard_question_when_they_share_a_run_of_words(question, found):
    assert len(GUARD[0].split()) > RUN_WORDS
    assert repeated({"q": question}, GUARD) == (["q"] if found else [])


def test_a_short_question_is_matched_whole():
    assert repeated({"q": "why is the SKY blue"}, ["Why is the sky blue?"]) == ["q"]
