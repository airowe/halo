"""Score a model on the 9 held-out BARD games in one command: cut the frames, ask every question, print the scores.

    python3 -m hoops.judge --model Qwen/Qwen3.5-9B
    python3 -m hoops.judge --model Qwen/Qwen3.5-9B --adapter NAMESPACE/ADAPTER-REPOSITORY --seed 1

Runs in the public ``halo:vllm-0.32.0-1.3.0`` image on one GPU, needs no token and installs nothing: BARD is public and
the image has ffmpeg. The headline covers the score graphic; ``--visible`` leaves it on.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

from hoops.choose_layout import headline

logger = logging.getLogger(__name__)

# The layout the submitted adapter was trained on.
LAYOUT = "late12"
SPLIT = "eval"
# Half of a clip's time is its download, so two workers a processor.
MAX_WORKERS = 32


def rows_file(work: Path, limit: int | None) -> Path:
    """The held-out rows under ``work``; a build of each game's first ``limit`` clips has a folder of its own."""
    return work / (f"bard-first{limit}" if limit else "bard") / "rows" / LAYOUT / f"{SPLIT}.jsonl"


def adapter_folder(adapter: str | None) -> Path | None:
    """``adapter`` if it is a folder, else that Hub repository's files."""
    if adapter is None or Path(adapter).is_dir():
        return Path(adapter) if adapter else None
    return Path(snapshot_download(adapter))


def report_file(work: Path, model: str, adapter: Path | None, seed: int, limit: int | None, visible: bool) -> Path:
    name = f"{adapter.name if adapter else Path(model).name}-seed{seed}" + (f"-first{limit}" if limit else "")
    return work / "results" / f"{name}{'' if visible else '-masked'}.json"


def commands(
    model: str, adapter: Path | None, *, seed: int, work: Path, limit: int | None, visible: bool, workers: int
) -> list[list[str]]:
    """The steps still to run: the frame build and its merge unless the rows are there, then one scoring."""
    rows = rows_file(work, limit)
    root = rows.parents[2]
    build = [
        [sys.executable, "-m", "hoops.build_rows", "build", "--root", str(root), "--games", SPLIT, "--layouts", LAYOUT]
        + ["--workers", str(workers), "--discard-videos"]
        + (["--limit", str(limit)] if limit else []),
        [sys.executable, "-m", "hoops.build_rows", "merge", "--root", str(root)],
    ]
    score = [sys.executable, "-m", "hoops.eval", "--model", model, "--rows", str(rows), "--seed", str(seed)]
    score += ["--out", str(report_file(work, model, adapter, seed, limit, visible))]
    score += ["--adapter", str(adapter)] if adapter else []
    score += [] if visible else ["--mask-score"]
    return [*([] if rows.exists() else build), score]


def headline_of(report: Path) -> dict[str, float]:
    """Event balanced accuracy, result accuracy over its strata, actor exact match, and their mean."""
    return headline([json.loads(line) for line in report.with_suffix(".outputs.jsonl").read_text().splitlines()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the base model's Hub ID")
    parser.add_argument("--adapter", help="a LoRA adapter: a folder or a Hub repository; the base model without it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "hoops-judge")
    parser.add_argument("--limit", type=int, help="only each game's first N clips, to try the path")
    parser.add_argument("--visible", action="store_true", help="leave the score graphic on")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    adapter = adapter_folder(args.adapter)
    workers = min(MAX_WORKERS, 2 * (os.cpu_count() or 1))
    steps = commands(
        args.model, adapter, seed=args.seed, work=args.work, limit=args.limit, visible=args.visible, workers=workers
    )
    for step in steps:
        logger.info("running %s", " ".join(step[2:6]))
        subprocess.run(step, check=True, cwd=Path(__file__).resolve().parent.parent)
    report = report_file(args.work, args.model, adapter, args.seed, args.limit, args.visible)
    scores = {name: round(score, 4) for name, score in headline_of(report).items()}
    sys.stdout.write(json.dumps({"model": args.model, "adapter": args.adapter, "seed": args.seed, **scores}) + "\n")


if __name__ == "__main__":
    main()
