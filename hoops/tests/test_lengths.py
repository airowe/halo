import pytest

from hoops.lengths import over_length

MAX_LENGTH = 4096


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"a": MAX_LENGTH, "b": 2000}, []),
        ({"a": MAX_LENGTH + 1, "b": 2000}, ["a"]),
        ({"b": MAX_LENGTH + 5, "a": MAX_LENGTH + 9}, ["a", "b"]),
    ],
)
def test_over_length_names_rows_past_the_limit(counts, expected):
    assert over_length(counts, MAX_LENGTH) == expected


def test_over_length_refuses_no_rows():
    with pytest.raises(ValueError, match="no rows"):
        over_length({}, MAX_LENGTH)
