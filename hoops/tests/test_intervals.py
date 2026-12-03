import pytest

from hoops.intervals import task_intervals


def _rows(right: int, wrong: int) -> list[dict]:
    answers = ["M"] * right + ["X"] * wrong
    return [
        {"clip": f"c{i}", "task": "result", "answer": "M", "stratum": "made", "output": output}
        for i, output in enumerate(answers)
    ]


def test_an_interval_holds_the_score_and_narrows_with_more_clips():
    few = task_intervals(_rows(8, 2), resamples=400)["result"]
    many = task_intervals(_rows(160, 40), resamples=400)["result"]
    for report in (few, many):
        assert report["score"] == pytest.approx(0.8)
        assert report["interval"][0] < 0.8 < report["interval"][1]
    assert many["interval"][1] - many["interval"][0] < (few["interval"][1] - few["interval"][0]) / 2


def test_a_clips_rows_are_drawn_together():
    """Ten copies of one clip's question carry no more evidence than one."""
    rows = [row for row in _rows(8, 2) for _ in range(10)]
    assert task_intervals(rows, resamples=400) == task_intervals(_rows(8, 2), resamples=400)


def test_a_perfect_model_has_no_spread():
    assert task_intervals(_rows(10, 0), resamples=50)["result"]["interval"] == (1.0, 1.0)
