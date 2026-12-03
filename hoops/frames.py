"""Which frames a row shows and at what size, and their extraction from a clip with ffmpeg.

Frames are saved already at their final size, so training and eval feed the model identical pixels whatever
each processor's own resize settings are; ``MAX_PIXELS`` is only passed on as a cap they never hit.
"""

import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

# Qwen3.5 merges 2x2 patches of 16 px into one vision token, so a frame costs (w/32)*(h/32) tokens.
PATCH_PIXELS = 32
# 672x384 on BARD's 720p: 252 tokens a frame.
MAX_PIXELS = 672 * 384
JPEG_QUALITY = 2
# Clips are cut many at a time, and ffmpeg otherwise starts a thread for every processor of the host.
ONE_THREAD = ("-threads", "1")
# Debian's ffmpeg refuses a sum nested past about 100 terms.
SELECT_GROUP = 50
# Frames sit on a network volume, where one read costs tens of milliseconds: read many at once.
LOAD_WORKERS = 32


def sample_indices(n_frames: int, k: int) -> tuple[int, ...]:
    """The centre frame of each of ``k`` equal segments: BARD labels a whole clip, with no time for its actions."""
    if n_frames < k:
        raise ValueError(f"a clip of {n_frames} frames cannot give {k} distinct frames")
    return tuple(int((i + 0.5) * n_frames / k) for i in range(k))


def fit_size(width: int, height: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """The largest patch-grid size near the source aspect within ``max_pixels``, never above the source."""
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))

    def snap(side: float) -> int:
        return max(PATCH_PIXELS, round(side / PATCH_PIXELS) * PATCH_PIXELS)

    w, h = snap(width * scale), snap(height * scale)
    while w * h > max_pixels or w > width or h > height:
        if w >= h:
            w -= PATCH_PIXELS
        else:
            h -= PATCH_PIXELS
    return w, h


def probe_video(video: Path) -> tuple[int, int, int]:
    """(decoded frame count, width, height) of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets,width,height",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    width, height, n_frames = (int(value) for value in out.split(","))
    return n_frames, width, height


def select_expression(indices: tuple[int, ...]) -> str:
    """ffmpeg's ``select`` expression for exactly ``indices``."""
    terms = [f"eq(n\\,{i})" for i in indices]
    return "+".join(f"({'+'.join(terms[k : k + SELECT_GROUP])})" for k in range(0, len(terms), SELECT_GROUP))


def extract_frames(video: Path, indices: tuple[int, ...], size: tuple[int, int], out_dir: Path) -> list[Path]:
    """Decode exactly ``indices`` (0-based, decode order) at ``size`` into ``out_dir/<index>.jpg``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *ONE_THREAD,
            "-i",
            str(video),
            *ONE_THREAD,
            "-vf",
            f"select='{select_expression(indices)}',scale={size[0]}:{size[1]}:flags=bicubic",
            "-fps_mode",
            "passthrough",
            "-q:v",
            str(JPEG_QUALITY),
            str(out_dir / "_%03d.jpg"),
        ],
        check=True,
    )
    numbered = sorted(out_dir.glob("_[0-9][0-9][0-9].jpg"))
    if len(numbered) != len(indices):
        raise RuntimeError(f"{video}: ffmpeg wrote {len(numbered)} frames for {len(indices)} indices")
    return [path.rename(out_dir / f"{index}.jpg") for path, index in zip(numbered, indices, strict=True)]


def _load(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def load_rows(rows: list[list[str]], workers: int = LOAD_WORKERS) -> list[list[Image.Image]]:
    """Each row's frames decoded to RGB, rows and frames in their given order."""
    with ThreadPoolExecutor(workers) as pool:
        flat = list(pool.map(_load, [path for row in rows for path in row]))
    loaded, start = [], 0
    for row in rows:
        loaded.append(flat[start : start + len(row)])
        start += len(row)
    return loaded
