"""The frame layouts the 4B comparison chooses between: which frames of a clip one row shows.

BARD times no action. On the 50 marked training clips the release is 2.4 to 7.6 s before the clip ends in 48, so a late
layout packs its frames there and keeps two before, for the play, and two after, for the result.
"""

from dataclasses import dataclass

from hoops.frames import sample_indices

# Every BARD clip checked (110 of 110) is 60 frames a second.
BARD_FPS = 60
# Seconds before the clip ends, far edge first. Both shrink in proportion in a clip shorter than FULL_WINDOW_SECONDS.
RELEASE_WINDOW = (7.5, 2.0)
FULL_WINDOW_SECONDS = 10


@dataclass(frozen=True)
class Layout:
    """``counts``: evenly spaced frames over the whole clip, or before, inside and after ``RELEASE_WINDOW``."""

    name: str
    counts: tuple[int] | tuple[int, int, int]

    @property
    def n_frames(self) -> int:
        return sum(self.counts)

    def indices(self, n_frames: int) -> tuple[int, ...]:
        if len(self.counts) == 1:
            return sample_indices(n_frames, self.n_frames)
        shrink = min(1.0, n_frames / (FULL_WINDOW_SECONDS * BARD_FPS))
        edges = [0, *(round(n_frames - seconds * shrink * BARD_FPS) for seconds in RELEASE_WINDOW), n_frames]
        return tuple(
            start + index
            for count, start, end in zip(self.counts, edges, edges[1:], strict=False)
            for index in sample_indices(end - start, count)
        )


# 15 is the most frames that fit the recipe's max_length of 4096; 16 would pass it.
LAYOUTS = {
    layout.name: layout
    for layout in (Layout("even8", (8,)), Layout("late12", (2, 8, 2)), Layout("late15", (2, 11, 2)))
}
