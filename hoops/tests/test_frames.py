import pytest

from hoops.frames import FRAMES_PER_ROW, MAX_PIXELS, PATCH_PIXELS, fit_size, sample_indices

BARD_CLIP_FRAMES = 555


def test_sample_indices_takes_segment_centres():
    assert sample_indices(80, 8) == (5, 15, 25, 35, 45, 55, 65, 75)


def test_sample_indices_spans_a_bard_clip():
    indices = sample_indices(BARD_CLIP_FRAMES)
    assert len(indices) == FRAMES_PER_ROW
    assert list(indices) == sorted(set(indices))
    assert indices[0] < BARD_CLIP_FRAMES / FRAMES_PER_ROW < indices[1]
    assert indices[-1] < BARD_CLIP_FRAMES


@pytest.mark.parametrize("n_frames", [0, FRAMES_PER_ROW - 1])
def test_sample_indices_refuses_short_clip(n_frames):
    with pytest.raises(ValueError, match="frames"):
        sample_indices(n_frames)


def test_fit_size_bard_720p():
    assert fit_size(1280, 720) == (672, 384)


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (1920, 1080), (640, 480), (3000, 200)])
def test_fit_size_stays_in_budget_on_patch_grid(width, height):
    w, h = fit_size(width, height)
    assert w * h <= MAX_PIXELS
    assert w % PATCH_PIXELS == 0 and h % PATCH_PIXELS == 0
    assert w >= PATCH_PIXELS and h >= PATCH_PIXELS


def test_fit_size_never_upscales():
    assert fit_size(320, 192) == (320, 192)
