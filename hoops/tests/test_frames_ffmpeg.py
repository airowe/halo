"""Integration: probe and extract against a synthetic video whose frame n has limited-range luma 16 + 2n."""

import shutil
import subprocess

import pytest
from PIL import Image, ImageStat

from hoops.frames import extract_frames, probe_video, sample_indices

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

N_FRAMES = 100
WIDTH, HEIGHT = 128, 64
BRIGHTNESS_PER_FRAME = 2
# Limited-range luma 16..235 maps to full-range 0..255 in the JPEG.
FULL_RANGE_GAIN = 255 / 219


@pytest.fixture(scope="module")
def ramp_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "ramp.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=black:s={WIDTH}x{HEIGHT}:r=60:d={N_FRAMES / 60}",
            "-vf",
            f"geq=lum='16+{BRIGHTNESS_PER_FRAME}*N':cb=128:cr=128",
            "-frames:v",
            str(N_FRAMES),
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_probe_counts_decoded_frames(ramp_video):
    assert probe_video(ramp_video) == (N_FRAMES, WIDTH, HEIGHT)


def test_extract_returns_the_requested_frames(ramp_video, tmp_path):
    indices = sample_indices(N_FRAMES, 8)
    paths = extract_frames(ramp_video, indices, (64, 32), tmp_path)
    assert [p.name for p in paths] == [f"{i}.jpg" for i in indices]
    for path, index in zip(paths, indices, strict=True):
        with Image.open(path) as image:
            assert image.size == (64, 32)
            brightness = ImageStat.Stat(image.convert("L")).mean[0]
        assert brightness == pytest.approx(BRIGHTNESS_PER_FRAME * index * FULL_RANGE_GAIN, abs=3)


def test_extract_ignores_frames_left_by_an_earlier_run(ramp_video, tmp_path):
    (tmp_path / "520.jpg").write_bytes(b"left by a run on a 555-frame clip")
    indices = sample_indices(N_FRAMES, 8)
    paths = extract_frames(ramp_video, indices, (64, 32), tmp_path)
    assert [p.name for p in paths] == [f"{i}.jpg" for i in indices]
