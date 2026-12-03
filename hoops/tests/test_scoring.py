import pytest

from hoops.scoring import evaluate, rebound_rule, score
from hoops.tasks import EVENT, RESULT


def test_single_label_balanced_accuracy_ignores_class_skew():
    always_missed = [("X", "X")] * 9 + [("M", "X")]
    report = score(RESULT, always_missed)
    assert report["exact"] == pytest.approx(0.9)
    assert report["per_class"] == {"M": 0.0, "X": 1.0}
    assert report["balanced"] == pytest.approx(0.5)


def test_unparsed_prediction_counts_wrong():
    report = score(RESULT, [("M", None), ("M", "M")])
    assert report["exact"] == pytest.approx(0.5)
    assert report["unparsed"] == pytest.approx(0.5)


def test_multilabel_per_class_is_binary_balanced_accuracy():
    pairs = [("A,D", "A"), ("A", "A"), ("D", "D,A")]
    report = score(EVENT, pairs)
    assert report["exact"] == pytest.approx(1 / 3)
    # A: positives 2/2 hit, negatives 0/1 rejected -> (1 + 0) / 2. D: positives 1/2, negatives 1/1 -> 0.75.
    assert report["per_class"]["A"] == pytest.approx(0.5)
    assert report["per_class"]["D"] == pytest.approx(0.75)
    assert report["balanced"] == pytest.approx((0.5 + 0.75) / 2)


def test_classes_absent_from_gold_are_not_scored():
    assert set(score(EVENT, [("A", "A,B")])["per_class"]) == {"A"}


def test_empty_pairs_refused():
    with pytest.raises(ValueError, match="no rows"):
        score(RESULT, [])


def test_evaluate_groups_rows_by_task_and_parses_outputs():
    rows = [
        {"task": "result", "answer": "M"},
        {"task": "result", "answer": "X"},
        {"task": "event", "answer": "A,D"},
    ]
    report = evaluate(rows, ["M", "I think M", "D, A"])
    assert report["result"]["exact"] == pytest.approx(0.5)
    assert report["event"]["exact"] == pytest.approx(1.0)


def test_evaluate_refuses_mismatched_lengths():
    with pytest.raises(ValueError, match="outputs"):
        evaluate([{"task": "result", "answer": "M"}], [])


def test_evaluate_reports_each_stratum_and_their_mean():
    rows = [
        {"task": "result", "answer": "M", "stratum": "made"},
        {"task": "result", "answer": "X", "stratum": "missed_rebound"},
        {"task": "result", "answer": "X", "stratum": "missed_no_rebound"},
        {"task": "result", "answer": "X", "stratum": "missed_no_rebound"},
    ]
    report = evaluate(rows, ["M", "X", "M", "X"])["result"]
    assert report["per_stratum"] == {"made": 1.0, "missed_no_rebound": 0.5, "missed_rebound": 1.0}
    assert report["stratified"] == pytest.approx(2.5 / 3)


def test_evaluate_omits_strata_for_rows_without_one():
    report = evaluate([{"task": "result", "answer": "M"}], ["M"])["result"]
    assert "per_stratum" not in report


def test_rebound_rule_reads_only_the_event_answer():
    rows = [
        {"clip": "g/1", "task": "event", "answer": "B,D"},
        {"clip": "g/1", "task": "result", "answer": "X", "stratum": "missed_rebound"},
        {"clip": "g/2", "task": "event", "answer": "A"},
        {"clip": "g/2", "task": "result", "answer": "M", "stratum": "made"},
        {"clip": "g/3", "task": "event", "answer": "B"},
        {"clip": "g/3", "task": "result", "answer": "X", "stratum": "missed_no_rebound"},
        {"clip": "g/4", "task": "event", "answer": "A,D"},
        {"clip": "g/4", "task": "result", "answer": "M", "stratum": "made"},
    ]
    rule = rebound_rule(rows)
    assert rule["n"] == 4
    assert rule["exact"] == pytest.approx(0.5)
    assert rule["per_stratum"] == {"made": 0.5, "missed_no_rebound": 0.0, "missed_rebound": 1.0}


def test_rebound_rule_skips_a_clip_with_no_event_answer():
    rows = [
        {"clip": "g/1", "task": "event", "answer": "A"},
        {"clip": "g/1", "task": "result", "answer": "M", "stratum": "made"},
        {"clip": "g/2", "task": "result", "answer": "M", "stratum": "made"},
    ]
    assert rebound_rule(rows)["n"] == 1


def test_rebound_rule_is_none_without_shots():
    assert rebound_rule([{"clip": "g/1", "task": "event", "answer": "D"}]) is None
