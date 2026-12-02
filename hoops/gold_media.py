"""The gold clips, re-encoded small enough for the labeling page: whole clip, no audio, fixed height and frame rate.

    python -m hoops.gold_media --root /mnt/halo/bard --out /mnt/halo/gold --height 360 --fps 15 --crf 30

Reads the BARD videos the row build downloaded; writes ``<out>/<game>__<n>.mp4``, named apart from BARD's paths.
"""

import argparse
import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hoops.gold import GOLD_CLIPS_PATH

logger = logging.getLogger(__name__)


def media_name(clip_id: str) -> str:
    return clip_id.replace("/", "__") + ".mp4"


def _encode(source: Path, target: Path, height: int, fps: int, crf: int) -> int:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(source), "-an",
            "-vf", f"scale=-2:{height},fps={fps}", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
        ],
        check=True,
    )  # fmt: skip
    return target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--crf", type=int, required=True)
    parser.add_argument("--limit", type=int, help="first N clips, to size a setting")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    clips = json.loads(GOLD_CLIPS_PATH.read_text())["clips"][: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        sizes = list(
            pool.map(
                lambda clip: _encode(
                    args.root / "bard" / f"{clip}.mp4", args.out / media_name(clip), args.height, args.fps, args.crf
                ),
                clips,
            )
        )
    logger.info("%d clips, %.1f MB in all, largest %.0f KB", len(sizes), sum(sizes) / 1e6, max(sizes) / 1e3)


if __name__ == "__main__":
    main()
