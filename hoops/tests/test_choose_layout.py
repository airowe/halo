import json
import random
from functools import partial

import pytest

from hoops import choose_layout
from hoops.choose_layout import MIN_GAIN, headline, load_report

CLIPS = 300
choose = partial(choose_layout.choose, resamples=200)
EVENTS = ("A", "B", "D")


def _outputs(accuracy: dict[str, float], seed: int = 0) -> list[dict]:
    """A dev set on which each task's answers are right at ``accuracy``; every seed holds the same questions."""
    rng = random.Random(seed)
    rows = []
    for i in range(CLIPS):
        made = i % 2 == 0
        gold = {"event": EVENTS[i % 3], "result": "M" if made else "X", "actor": f"{i % 40} white"}
        wrong = {"event": EVENTS[(i + 1) % 3], "result": "X" if made else "M", "actor": "99 blue"}
        stratum = "made" if made else ("missed_rebound" if i % 4 == 1 else "missed_no_rebound")
        for task, answer in gold.items():
            rows.append(
                {
                    "clip": f"g/{i}",
                    "task": task,
                    "answer": answer,
                    "stratum": stratum if task == "result" else None,
                    "output": answer if rng.random() < accuracy[task] else wrong[task],
                }
            )
    return rows


def _flat(accuracy, seed=0):
    return _outputs(dict.fromkeys(("event", "result", "actor"), accuracy), seed)


def test_headline_averages_the_three_tasks():
    score = headline(_flat(1.0))
    assert score == {"event": 1.0, "result": 1.0, "actor": 1.0, "mean": 1.0}


def test_a_clear_gain_takes_the_place():
    decision = choose({"even8": _flat(0.5), "late12": _flat(0.8, 1), "late15": _flat(0.8, 1)})
    assert decision["chosen"] == "late12"
    assert [step["passed"] for step in decision["steps"]] == [True, False]


def test_the_denser_layout_must_beat_the_one_in_place():
    decision = choose({"even8": _flat(0.5), "late12": _flat(0.5, 1), "late15": _flat(0.9, 2)})
    assert decision["chosen"] == "late15"
    assert [(step["holder"], step["challenger"]) for step in decision["steps"]] == [
        ("even8", "late12"),
        ("even8", "late15"),
    ]


def test_no_gain_keeps_even8():
    same = _flat(0.6)
    decision = choose({"even8": same, "late12": same, "late15": same})
    assert decision["chosen"] == "even8"


def test_a_gain_under_the_bar_keeps_even8():
    base = _flat(1.0)
    worse = [dict(row) for row in base]
    misses = [row for row in worse if row["task"] == "actor"][: round(3 * CLIPS * MIN_GAIN / 2)]
    for row in misses:
        row["output"] = "99 blue"
    step = choose({"even8": worse, "late12": base, "late15": base})["steps"][0]
    assert 0 < step["gain"] < MIN_GAIN
    assert step["interval"][0] > 0
    assert not step["passed"]


def test_a_task_that_falls_blocks_the_change():
    better = _outputs({"event": 0.95, "result": 0.95, "actor": 0.3}, 1)
    step = choose({"even8": _flat(0.6), "late12": better, "late15": better})["steps"][0]
    assert step["gain"] > MIN_GAIN
    assert step["fell"] == ["actor"]
    assert not step["passed"]


def test_layouts_scored_on_different_questions_are_refused():
    with pytest.raises(ValueError, match="late12"):
        choose({"even8": _flat(0.5), "late12": _flat(0.5)[:-1], "late15": _flat(0.5)})


@pytest.mark.parametrize(
    ("rows", "masked", "accepted"),
    [("dev.jsonl", True, True), ("dev.jsonl", False, False), ("eval.jsonl", True, False)],
)
def test_the_rule_reads_only_covered_dev_reports(tmp_path, rows, masked, accepted):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"rows": f"/work/bard/rows/late12/{rows}", "score_masked": masked}))
    path.with_suffix(".outputs.jsonl").write_text('{"clip": "a"}\n')
    if accepted:
        assert load_report(path) == ("late12", [{"clip": "a"}])
    else:
        with pytest.raises(ValueError, match="covered dev"):
            load_report(path)
