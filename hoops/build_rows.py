"""Build Halo SFT rows from BARD: download a game's labelled clips, cut their frames, write rows and references.

    python -m hoops.build_rows build --root /mnt/bard --games bkn-vs-det-0022400861 [--limit 20]
    python -m hoops.build_rows merge --root /mnt/bard

``build`` writes ``rows/<game>.jsonl`` (frame paths, for training here) and ``references/<game>.jsonl`` (clip and
frame indices, for publishing); ``merge`` joins them per split into ``rows/{train,eval}.jsonl`` and
``references/{train,eval}.jsonl``. A clip that fails is listed in ``failed/<game>.jsonl`` and fails the build.
"""

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import get_args

from huggingface_hub import hf_hub_download

from hoops.bard import BARD_REPO, BARD_REVISION, LABELS_FILE, Clip, Split, load_clips, load_split
from hoops.frames import extract_frames, fit_size, probe_video, sample_indices
from hoops.rows import halo_row, public_reference, rows_for_clip

logger = logging.getLogger(__name__)


def _download(filename: str, root: Path) -> Path:
    return Path(
        hf_hub_download(BARD_REPO, filename, repo_type="dataset", revision=BARD_REVISION, local_dir=root / "bard")
    )


def _clip_rows(clip: Clip, root: Path) -> list[dict]:
    video = _download(clip.path, root)
    n_frames, width, height = probe_video(video)
    indices = sample_indices(n_frames)
    frames = extract_frames(video, indices, fit_size(width, height), root / "frames" / clip.clip_id)
    return rows_for_clip(clip, load_split().split_of(clip), indices, frames)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def build(root: Path, games: list[str], limit: int | None, workers: int) -> None:
    dropped = load_split().dropped_clips
    clips = [clip for clip in load_clips(_download(LABELS_FILE, root)) if clip.clip_id not in dropped]
    known = {clip.game for clip in clips}
    if unknown := sorted(set(games) - known):
        raise SystemExit(f"not BARD games: {unknown}")
    failures = 0
    for game in games:
        game_clips = [clip for clip in clips if clip.game == game][:limit]
        rows, failed = [], []
        with ProcessPoolExecutor(workers) as pool:
            futures = {clip: pool.submit(_clip_rows, clip, root) for clip in game_clips}
            for clip, future in futures.items():
                try:
                    rows.extend(future.result())
                except Exception as error:  # noqa: BLE001 - recorded per clip, and the build fails below
                    failed.append(
                        {"clip": clip.clip_id, "error": repr(error), "file": getattr(error, "filename", None)}
                    )
        _write_jsonl(root / "rows" / f"{game}.jsonl", [halo_row(row) for row in rows])
        _write_jsonl(root / "references" / f"{game}.jsonl", [public_reference(row) for row in rows])
        _write_jsonl(root / "failed" / f"{game}.jsonl", failed)
        failures += len(failed)
        logger.info("%s: %d clips, %d rows, %d failed", game, len(game_clips), len(rows), len(failed))
    if failures:
        raise SystemExit(f"{failures} clips failed; see {root / 'failed'}")


def merge(root: Path) -> None:
    for kind in ("rows", "references"):
        by_split: dict[str, list[str]] = {split: [] for split in get_args(Split)}
        for path in sorted((root / kind).glob("*-*-*.jsonl")):
            for line in path.read_text().splitlines():
                by_split[json.loads(line)["split"]].append(line)
        for split, lines in by_split.items():
            (root / kind / f"{split}.jsonl").write_text("".join(line + "\n" for line in lines))
            logger.info("%s/%s.jsonl: %d rows", kind, split, len(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--root", type=Path, required=True)
    build_parser.add_argument("--games", nargs="+", required=True)
    build_parser.add_argument("--limit", type=int, help="first N labelled clips per game, for a quick run")
    build_parser.add_argument("--workers", type=int, default=8)
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "build":
        build(args.root, args.games, args.limit, args.workers)
    else:
        merge(args.root)


if __name__ == "__main__":
    main()
