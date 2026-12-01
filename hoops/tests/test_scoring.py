import pytest

from hoops.scoring import score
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
