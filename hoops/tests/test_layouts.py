import pytest

from hoops.frames import sample_indices
from hoops.layouts import BARD_FPS, LAYOUTS, RELEASE_WINDOW

# BARD's clips run 2.7 to 38.3 s; the median is 9.4 s.
SHORTEST, MEDIAN, LONGEST = (round(seconds * BARD_FPS) for seconds in (2.7, 9.4, 38.3))
LATE = [name for name in LAYOUTS if name.startswith("late")]


def _seconds_before_end(indices, n_frames):
    return [(n_frames - index) / BARD_FPS for index in indices]


def test_the_comparison_has_three_layouts():
    assert {name: layout.n_frames for name, layout in LAYOUTS.items()} == {"even8": 8, "late12": 12, "late15": 15}


def test_even8_is_the_layout_run_1_trained_on():
    assert LAYOUTS["even8"].indices(555) == (34, 104, 173, 242, 312, 381, 450, 520) == sample_indices(555, 8)


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("n_frames", [SHORTEST, MEDIAN, LONGEST])
def test_every_layout_gives_distinct_frames_in_order(name, n_frames):
    layout = LAYOUTS[name]
    indices = layout.indices(n_frames)
    assert len(indices) == layout.n_frames
    assert list(indices) == sorted(set(indices))
    assert indices[0] >= 0
    assert indices[-1] < n_frames


@pytest.mark.parametrize("name", LATE)
def test_late_layouts_put_most_frames_where_releases_are(name):
    far, near = RELEASE_WINDOW
    seconds = _seconds_before_end(LAYOUTS[name].indices(LONGEST), LONGEST)
    in_window = [s for s in seconds if near <= s <= far]
    assert len(in_window) == LAYOUTS[name].n_frames - 4
    assert sum(s > far for s in seconds) == sum(s < near for s in seconds) == 2


@pytest.mark.parametrize("name", LATE)
def test_late_layouts_shrink_the_window_with_a_short_clip(name):
    n_frames = 5 * BARD_FPS
    seconds = _seconds_before_end(LAYOUTS[name].indices(n_frames), n_frames)
    far, near = RELEASE_WINDOW
    assert sum(near / 2 <= s <= far / 2 for s in seconds) == LAYOUTS[name].n_frames - 4


@pytest.mark.parametrize("name", LAYOUTS)
def test_every_layout_shows_frames_after_the_latest_marked_release(name):
    # Of the 50 marked training clips, the latest release is 2.4 s before the end, in a clip of median length.
    seconds = _seconds_before_end(LAYOUTS[name].indices(MEDIAN), MEDIAN)
    assert sum(s < 2.4 for s in seconds) >= 2


@pytest.mark.parametrize("name", LAYOUTS)
def test_a_clip_too_short_for_the_layout_is_refused(name):
    with pytest.raises(ValueError, match="distinct frames"):
        LAYOUTS[name].indices(LAYOUTS[name].n_frames - 1)
