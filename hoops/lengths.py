"""Which built rows a Halo run would refuse: an image row past ``max_length`` stops training, never truncates."""

from collections.abc import Mapping


def over_length(counts: Mapping[str, int], max_length: int) -> list[str]:
    """The row ids whose token count passes ``max_length``, sorted; raises on an empty count."""
    if not counts:
        raise ValueError("no rows to check")
    return sorted(row_id for row_id, count in counts.items() if count > max_length)
