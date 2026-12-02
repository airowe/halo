"""Run the public basketball detector over the frozen shot clips and pick each clip's shot.

    python -m hoops.detect_shots --root /mnt/halo/bard --out /mnt/halo/shots

Writes ``<out>/shots.jsonl`` (the pick and every detection) and ``<out>/sheets/<clip>.jpg``: the whole clip at 2 frames
a second above the picked frame, its box drawn, and the frames 0.25 s and 0.5 s either side. Needs ROBOFLOW_API_KEY to
fetch the weights; the detector is roboflow-jvuqo/basketball-player-detection-3-ycjdo, CC BY 4.0.
"""

import argparse
import json
import logging
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from inference import get_model
from PIL import Image, ImageDraw

from hoops.frames import extract_frames, probe_video
from hoops.gold_media import media_name
from hoops.shots import SHOT_CLIPS_PATH, Detection, Shot, find_shot, scan_indices

logger = logging.getLogger(__name__)

DETECTOR = "basketball-player-detection-3-ycjdo/13"
VIDEO_FPS = 60.0
# Low enough to keep weak poses: the pick compares them with each other, not with a cutoff.
MIN_CONFIDENCE = 0.05
BATCH = 16
REVIEW_OFFSETS = (-30, -15, 0, 15, 30)
OVERVIEW_STEP = 30
OVERVIEW_COLUMNS = 8
SHEET_WIDTH = 2400


def _detections(response) -> tuple[Detection, ...]:
    return tuple(
        Detection(
            p.class_name, p.confidence, (p.x - p.width / 2, p.y - p.height / 2, p.x + p.width / 2, p.y + p.height / 2)
        )
        for p in response.predictions
    )


def _tiles(frames: list[tuple[int, Image.Image]], columns: int) -> Image.Image:
    width = SHEET_WIDTH // columns
    height = round(width * frames[0][1].height / frames[0][1].width)
    sheet = Image.new("RGB", (SHEET_WIDTH, height * -(-len(frames) // columns)))
    for k, (index, image) in enumerate(frames):
        tile = image.resize((width, height))
        ImageDraw.Draw(tile).text((6, 6), f"{index / VIDEO_FPS:.2f}s", fill="yellow", font_size=22)
        sheet.paste(tile, (k % columns * width, k // columns * height))
    return sheet


def _review_sheet(video: Path, n_frames: int, size: tuple[int, int], shot: Shot, tmp: Path) -> Image.Image:
    near = tuple(sorted({min(max(shot.frame + o, 0), n_frames - 1) for o in REVIEW_OFFSETS}))
    overview = tuple(range(0, n_frames, OVERVIEW_STEP))
    wanted = tuple(sorted({*near, *overview}))
    paths = extract_frames(video, wanted, size, tmp / "review")
    images = {i: Image.open(p).convert("RGB") for i, p in zip(wanted, paths, strict=True)}
    top = _tiles([(i, images[i].copy()) for i in overview], OVERVIEW_COLUMNS)
    ImageDraw.Draw(images[shot.frame]).rectangle(shot.box, outline="red", width=4)
    bottom = _tiles([(i, images[i]) for i in near], len(near))
    sheet = Image.new("RGB", (SHEET_WIDTH, top.height + bottom.height))
    sheet.paste(top, (0, 0))
    sheet.paste(bottom, (0, top.height))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    model = get_model(DETECTOR, api_key=os.environ["ROBOFLOW_API_KEY"])
    (args.out / "sheets").mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with (args.out / "shots.jsonl").open("w") as out:
        for clip in json.loads(SHOT_CLIPS_PATH.read_text())["clips"][: args.limit]:
            video = args.root / "bard" / f"{clip}.mp4"
            n_frames, width, height = probe_video(video)
            scan = scan_indices(n_frames, VIDEO_FPS)
            with tempfile.TemporaryDirectory() as tmp:
                paths = extract_frames(video, scan, (width, height), Path(tmp) / "scan")
                # inference reads numpy images as BGR.
                arrays = [np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1].copy() for path in paths]
                responses = [
                    response
                    for k in range(0, len(arrays), BATCH)
                    for response in model.infer(arrays[k : k + BATCH], confidence=MIN_CONFIDENCE)
                ]
                frames = {i: _detections(response) for i, response in zip(scan, responses, strict=True)}
                shot = find_shot(frames)
                if shot:
                    sheet = _review_sheet(video, n_frames, (width, height), shot, Path(tmp))
                    sheet.save(args.out / "sheets" / media_name(clip).replace(".mp4", ".jpg"), quality=85)
            row = {
                "clip": clip,
                "n_frames": n_frames,
                "shot": asdict(shot) if shot else None,
                "frames": {i: [asdict(d) for d in found] for i, found in frames.items()},
            }
            out.write(json.dumps(row) + "\n")
            logger.info("%s: %s", clip, f"frame {shot.frame}, score {shot.score:.2f}" if shot else "no shooting pose")
    logger.info("%.1f min for the clips", (time.monotonic() - start) / 60)


if __name__ == "__main__":
    main()
