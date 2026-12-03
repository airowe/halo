"""Build Halo SFT rows from BARD: download a game's labelled clips, cut their frames, write rows and references.

    python -m hoops.build_rows build --root /mnt/bard --games bkn-vs-det-0022400861 [--layouts even8] [--limit 20]
    python -m hoops.build_rows build --root /mnt/bard --games train dev --layouts even8 late12 late15
    python -m hoops.build_rows merge --root /mnt/bard

``build`` writes, per layout of ``hoops/layouts.py``, ``rows/<layout>/<game>.jsonl`` (frame paths, for training here) and
``references/<layout>/<game>.jsonl`` (clip and frame indices, for publishing); the layouts share one frame directory.
``merge`` joins each layout's games into ``{train,dev,eval}.jsonl``. ``--games`` also takes a split's name for its games.
A clip that fails is listed in ``failed/<game>.jsonl`` and fails the build.
"""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import get_args

from huggingface_hub import hf_hub_download

from hoops.bard import BARD_REPO, BARD_REVISION, LABELS_FILE, Clip, Split, load_clips, load_split
from hoops.frames import extract_frames, fit_size, probe_video
from hoops.layouts import LAYOUTS
from hoops.rows import halo_row, public_reference, rows_for_clip

logger = logging.getLogger(__name__)

ATTEMPTS = 3
RETRY_SECONDS = 5


def _download(filename: str, root: Path) -> Path:
    return Path(
        hf_hub_download(BARD_REPO, filename, repo_type="dataset", revision=BARD_REVISION, local_dir=root / "bard")
    )


def _clip_rows(clip: Clip, root: Path, layouts: list[str], discard_video: bool) -> list[dict]:
    """The clip's rows under every layout, all cut in one decode."""
    video = _download(clip.path, root)
    n_frames, width, height = probe_video(video)
    chosen = {layout: LAYOUTS[layout].indices(n_frames) for layout in layouts}
    union = tuple(sorted({index for indices in chosen.values() for index in indices}))
    paths = extract_frames(video, union, fit_size(width, height), root / "frames" / clip.clip_id)
    if discard_video:
        video.unlink()
    frame = dict(zip(union, paths, strict=True))
    split = load_split().split_of(clip)
    return [
        row
        for layout, indices in chosen.items()
        for row in rows_for_clip(clip, split, layout, indices, [frame[index] for index in indices])
    ]


def _clip_rows_retrying(clip: Clip, root: Path, layouts: list[str], discard_video: bool) -> list[dict]:
    """One failed download among thousands must not cost the whole build."""
    for attempt in range(1, ATTEMPTS):
        try:
            return _clip_rows(clip, root, layouts, discard_video)
        except Exception as error:  # noqa: BLE001 - the last attempt raises
            logger.warning("%s failed on attempt %d: %r", clip.clip_id, attempt, error)
            time.sleep(RETRY_SECONDS)
    return _clip_rows(clip, root, layouts, discard_video)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def build(
    root: Path, games: list[str], layouts: list[str], limit: int | None, workers: int, discard_videos: bool = False
) -> None:
    dropped = load_split().dropped_clips
    clips = [clip for clip in load_clips(_download(LABELS_FILE, root)) if clip.clip_id not in dropped]
    known = {clip.game for clip in clips}
    if unknown := sorted(set(games) - known):
        raise SystemExit(f"not BARD games: {unknown}")
    failures = 0
    for game in games:
        game_clips = [clip for clip in clips if clip.game == game][:limit]
        rows, failed = [], []
        # Each clip's work is a download and an ffmpeg process.
        with ThreadPoolExecutor(workers) as pool:
            futures = {
                clip: pool.submit(_clip_rows_retrying, clip, root, layouts, discard_videos) for clip in game_clips
            }
            for clip, future in futures.items():
                try:
                    rows.extend(future.result())
                except Exception as error:  # noqa: BLE001 - recorded per clip, and the build fails below
                    failed.append(
                        {"clip": clip.clip_id, "error": repr(error), "file": getattr(error, "filename", None)}
                    )
        for layout in layouts:
            own = [row for row in rows if row["layout"] == layout]
            _write_jsonl(root / "rows" / layout / f"{game}.jsonl", [halo_row(row) for row in own])
            _write_jsonl(root / "references" / layout / f"{game}.jsonl", [public_reference(row) for row in own])
        for failure in failed:
            logger.error("FAILED %s", failure)
        _write_jsonl(root / "failed" / f"{game}.jsonl", failed)
        failures += len(failed)
        logger.info("%s: %d clips, %d rows, %d failed", game, len(game_clips), len(rows), len(failed))
    if failures:
        raise SystemExit(f"{failures} clips failed; see {root / 'failed'}")


def merge(root: Path) -> None:
    for directory in sorted(
        path for kind in ("rows", "references") for path in (root / kind).iterdir() if path.is_dir()
    ):
        by_split: dict[str, list[str]] = {split: [] for split in get_args(Split)}
        for path in sorted(directory.glob("*-*-*.jsonl")):
            for line in path.read_text().splitlines():
                by_split[json.loads(line)["split"]].append(line)
        for split, lines in by_split.items():
            (directory / f"{split}.jsonl").write_text("".join(line + "\n" for line in lines))
            logger.info("%s/%s.jsonl: %d rows", directory.relative_to(root), split, len(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--root", type=Path, required=True)
    build_parser.add_argument("--games", nargs="+", required=True)
    build_parser.add_argument("--layouts", nargs="+", choices=list(LAYOUTS), default=list(LAYOUTS))
    build_parser.add_argument("--limit", type=int, help="first N labelled clips per game, for a quick run")
    build_parser.add_argument("--workers", type=int, default=8)
    build_parser.add_argument(
        "--discard-videos", action="store_true", help="delete each clip once its frames are cut; they total 105 GB"
    )
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "build":
        split = load_split()
        named = {"train": split.train_games, "dev": split.dev_games, "eval": split.eval_games}
        games = sorted({game for name in args.games for game in named.get(name, [name])})
        build(args.root, games, args.layouts, args.limit, args.workers, args.discard_videos)
    else:
        merge(args.root)


if __name__ == "__main__":
    main()
