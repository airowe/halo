"""The steps of a training run, each one command inside a container on any host. ``hoops/launch.py`` prints the
commands that start them.

    python -m hoops.job build --split train
    python -m hoops.job resume-check --model Qwen/Qwen3.5-4B
    python -m hoops.job train --model Qwen/Qwen3.5-4B --layout late12 --run 4b-late12
    python -m hoops.job replay --model Qwen/Qwen3.5-4B
    python -m hoops.job score --model Qwen/Qwen3.5-4B --layout late12 --run 4b-late12 --split dev
    python -m hoops.job guard --model Qwen/Qwen3.5-4B --run 4b-late12

``/mnt/halo`` is the store that outlives a job (a bucket or a host folder): tars of rows and frames per split, the
checkpoints, results and logs. ``/work`` is local disk, where frames, Halo's row cache and the running job's
checkpoints live. Each step prints its wall time.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import get_args

from hoops.bard import Split
from hoops.checkpoints import (
    Publisher,
    complete_checkpoints,
    finished_checkpoint,
    publish_newest,
    restore_newest,
    resume_differences,
)
from hoops.layouts import LAYOUTS
from hoops.recipe import RECIPE, recipe_on
from hoops.repeats import MIXES, repeated, shares
from hoops.replay_items import mixed
from hoops.rows import require_training_rows

logger = logging.getLogger(__name__)

STORE = Path("/mnt/halo")
WORK = Path("/work")
CODE = Path(__file__).resolve().parent.parent
BARD = WORK / "bard"
# Written after every part of a split, with each part's size.
MANIFEST = "manifest.json"
# The row preparation and the training run must agree on it: the cache is one file per worker. A worker peaks at about
# 4 GB, so 16 fit a 128 GB host.
ROW_WORKERS = 16
# Two per processor of an 8-processor machine: half of a clip's time is its download.
BUILD_WORKERS = 16
CHECK_STEPS = 20
CHECK_ROWS = CHECK_STEPS * 16
CHECK_MAX_LOSS_GAP = 0.02


def _run(command: list[str], log: Path, env: dict[str, str] | None = None) -> None:
    """Run ``command`` from the code folder, its output on screen and, once it ends, in the store; raises on failure."""
    local = WORK / "logs" / log
    local.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with local.open("w") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=CODE,
            env={**os.environ, **(env or {})},
        )
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
    failed = process.wait()
    minutes = (time.monotonic() - start) / 60
    stored = STORE / "logs" / log.with_name(f"{log.stem}-{int(time.time())}{log.suffix}")
    stored.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, stored)
    if failed:
        raise SystemExit(f"{command[:4]} exited {failed} after {minutes:.1f} min; log {stored}")
    logger.info("WALL_MINUTES %.2f %s", minutes, log.stem)


def _module(name: str, *args: object) -> list[str]:
    return [sys.executable, "-m", name, *map(str, args)]


def _pack_one(bard: Path, paths: list[Path], archive: Path) -> None:
    with tarfile.open(archive, "w|") as tar:
        for path in paths:
            tar.add(path, arcname=str(path.relative_to(bard)))


def pack(bard: Path, split: str, stored: Path) -> None:
    """The split's row files in one tar and each game's frames in its own, with paths relative to ``bard``, then the
    manifest. A bucket mount drops a file that is still uploading about 45 seconds after the job ends, so no tar may be
    large."""
    row_files = sorted((bard / "rows").glob(f"*/{split}.jsonl"))
    frames = {
        image for path in row_files for line in path.read_text().splitlines() for image in json.loads(line)["images"]
    }
    if not frames:
        raise ValueError(f"no {split} rows under {bard / 'rows'}")
    parts = {"rows": [*row_files, *sorted((bard / "references").glob(f"*/{split}.jsonl"))]}
    for frame in map(Path, sorted(frames)):
        parts.setdefault(frame.relative_to(bard / "frames").parts[0], []).append(frame)
    stored.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, paths in parts.items():
        archive = stored / f"{name}.tar"
        _pack_one(bard, paths, archive)
        sizes[archive.name] = archive.stat().st_size
    (stored / MANIFEST).write_text(json.dumps(sizes, indent=2) + "\n")


def _unpack_one(archive: Path, bard: Path) -> None:
    with tarfile.open(archive, "r|") as tar:
        tar.extractall(bard, filter="data")


def unpack(stored: Path, bard: Path) -> None:
    """The rows name their frames by absolute path, so ``bard`` must be the folder they were built in. Raises before
    extracting anything if a part is missing or short."""
    manifest = stored / MANIFEST
    if not manifest.exists():
        raise FileNotFoundError(f"{stored} is incomplete: no {MANIFEST}; build the split again")
    sizes = json.loads(manifest.read_text())
    bad = [n for n, size in sizes.items() if not (stored / n).exists() or (stored / n).stat().st_size != size]
    if bad:
        raise FileNotFoundError(f"{stored} is incomplete: {bad} missing or short; build the split again")
    bard.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(ROW_WORKERS) as pool:
        list(pool.map(_unpack_one, [stored / name for name in sizes], [bard] * len(sizes)))
    logger.info("WALL_MINUTES %.2f unpack %s", (time.monotonic() - start) / 60, stored.name)


def build(split: str, workers: int, limit: int | None = None) -> None:
    """Cut a split's clips into every layout's frames. A build of each game's first ``limit`` clips is stored under its
    own name, so it never takes the full one's place."""
    command = _module(
        "hoops.build_rows", "build", "--root", BARD, "--games", split, "--workers", workers, "--discard-videos"
    )
    if limit:
        command += ["--limit", str(limit)]
    _run(command, Path("build", f"{split}.log"))
    _run(_module("hoops.build_rows", "merge", "--root", BARD), Path("build", f"{split}-merge.log"))
    pack(BARD, split, STORE / "bard" / (f"{split}-first{limit}" if limit else split))


def _halo_env() -> dict[str, str]:
    return {
        # This checkout's Halo, ahead of the release the image installed.
        "PYTHONPATH": str(CODE),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HALO_DATASET_NUM_PROC": str(ROW_WORKERS),
        "HF_HOME": str(WORK / "hf"),
        "HF_DATASETS_CACHE": str(WORK / "hf" / "datasets"),
        "TMPDIR": str(WORK / "tmp"),
    }


def _require_own_halo(env: dict[str, str]) -> None:
    """Raises if a training run would use the image's own Halo, which lacks this checkout's changes."""
    located = subprocess.run(
        [sys.executable, "-c", "import halo.cli; print(halo.cli.__file__)"],
        check=True, capture_output=True, text=True, cwd=WORK, env={**os.environ, **env},
    ).stdout.strip()  # fmt: skip
    if Path(located) != CODE / "halo" / "cli.py":
        raise RuntimeError(f"halo imports from {located}, not from {CODE}")


def _replay_rows(model: str) -> Path:
    return STORE / "replay" / f"{Path(model).name}.jsonl"


def _prepare(
    model: str, layout: str, name: str, limit: int | None = None, replay: bool = False, repeat: str | None = None
) -> tuple[Path, dict[str, str]]:
    """Unpack the training rows, check them, write the run's recipe and decode the frames into Halo's row cache.
    ``repeat`` names the ``MIXES`` entry whose rows appear more than once; ``replay`` mixes in the answers the
    ``replay`` step stored for this model."""
    env = _halo_env()
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    _require_own_halo(env)
    unpack(STORE / "bard" / "train", BARD)
    rows = BARD / "rows" / layout / "train.jsonl"
    lines = rows.read_text().splitlines()
    require_training_rows(json.loads(line) for line in lines)
    if limit:
        lines = lines[:limit]
    if repeat:
        lines = repeated(lines, MIXES[repeat])
        logger.info("REPEATED %s %d rows %s", repeat, len(lines), shares(lines))
    if replay:
        lines = mixed(lines, _replay_rows(model).read_text().splitlines())
    if limit or replay or repeat:
        rows = rows.with_name(f"{name}.jsonl")
        rows.write_text("\n".join(lines) + "\n")
    recipe = WORK / "recipes" / f"{name}.yaml"
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text(recipe_on((CODE / RECIPE).read_text(), rows))
    _run(_module("hoops.prepare_rows", "--recipe", recipe, "--model", model), Path("prepare", f"{name}.log"), env)
    return recipe, env


def halo_command(model: str, recipe: Path, output: Path, **fields: object) -> list[str]:
    """Halo picks up at ``output``'s newest complete checkpoint, or starts from the base model where there is none."""
    return [
        "halo", "launch", "sft", str(recipe), "-n", "1", "--enable_efficiency_metrics=true",
        f"--model_name_or_path={model}", f"--output_dir={output}", "--resume_from_checkpoint=true",
        *(f"--{key}={value}" for key, value in fields.items()),
    ]  # fmt: skip


def train(model: str, layout: str, run: str, replay: bool = False, repeat: str | None = None) -> None:
    """One epoch. Run the same command again after a stop: it goes on from the last checkpoint in the store."""
    recipe, env = _prepare(model, layout, run, replay=replay, repeat=repeat)
    output, store = WORK / "checkpoints" / run, STORE / "checkpoints" / run
    logger.info("starting from %s", restore_newest(store, output) or "the base model")
    with Publisher(output, store):
        _run(halo_command(model, recipe, output), Path("train", f"{run}.log"), env)
    logger.info("finished: %s", finished_checkpoint(store))


def resume_check(model: str, layout: str) -> None:
    """Prove a resumed run repeats the steps the whole run took, before a long run relies on it: train 20 steps, then
    train the last 10 again from the checkpoint at step 10."""
    recipe, env = _prepare(model, layout, "resume-check", CHECK_ROWS)
    whole, resumed = WORK / "checkpoints" / "check-whole", WORK / "checkpoints" / "check-resumed"
    for path in (whole, resumed):
        shutil.rmtree(path, ignore_errors=True)
    half = CHECK_STEPS // 2
    fields = {"max_steps": CHECK_STEPS, "save_steps": half}
    _run(halo_command(model, recipe, whole, **fields), Path("resume-check", "whole.log"), env)
    shutil.copytree(whole / f"checkpoint-{half}", resumed / f"checkpoint-{half}")
    _run(halo_command(model, recipe, resumed, **fields), Path("resume-check", "resumed.log"), env)
    gaps = resume_differences(complete_checkpoints(whole)[-1], complete_checkpoints(resumed)[-1], after_step=half)
    logger.info("RESUME_GAPS %s", gaps)
    # Stored so that `score --run resume-check` can try the scoring path on a real adapter.
    store = STORE / "checkpoints" / "resume-check"
    shutil.rmtree(store, ignore_errors=True)
    publish_newest(whole, store)
    if gaps["learning_rate"] or gaps["loss"] > CHECK_MAX_LOSS_GAP:
        raise SystemExit(f"the resumed run does not repeat the whole one: {gaps}")


def _adapter(run: str) -> Path:
    """The finished run's adapter, copied to local disk."""
    adapter = WORK / "adapters" / run
    adapter.mkdir(parents=True, exist_ok=True)
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(finished_checkpoint(STORE / "checkpoints" / run) / file, adapter / file)
    return adapter


def score(
    model: str, layout: str, run: str | None, split: str, limit: int | None = None, seeds: tuple[int, ...] = (0,)
) -> None:
    """Score a run, or the base model, twice a seed: on the frames as they are, and with the score graphic covered.
    Seed 0's reports carry no seed in their name."""
    unpack(STORE / "bard" / split, BARD)
    env = {"HF_HOME": str(WORK / "hf")}
    base = f"{run or Path(model).name}-{layout}-{split}" + (f"-first{limit}" if limit else "")
    command = _module("hoops.eval", "--model", model, "--rows", BARD / "rows" / layout / f"{split}.jsonl")
    if limit:
        command += ["--limit", str(limit)]
    if run:
        command += ["--adapter", str(_adapter(run))]
    for seed, (suffix, extra) in product(seeds, (("", []), ("-masked", ["--mask-score"]))):
        name = base + (f"-seed{seed}" if seed else "") + suffix
        out = WORK / "results" / f"{name}.json"
        _run([*command, "--seed", str(seed), "--out", str(out), *extra], Path("score", f"{name}.log"), env)
        (STORE / "results").mkdir(parents=True, exist_ok=True)
        for path in (out, out.with_suffix(".outputs.jsonl")):
            shutil.copyfile(path, STORE / "results" / path.name)


def guard(model: str, run: str) -> None:
    """Score the base model and the run's adapter on the same general-skills items."""
    out = WORK / "results" / f"guard-{run}.json"
    command = _module("hoops.guard", "--model", model, "--adapter", _adapter(run), "--out", out)
    _run(command, Path("guard", f"{run}.log"), {"HF_HOME": str(WORK / "hf")})
    (STORE / "results").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, STORE / "results" / out.name)


def replay(model: str) -> None:
    """Store the model's own answers to the replay questions, for ``train --replay``."""
    out = WORK / "replay" / _replay_rows(model).name
    _run(
        _module("hoops.replay", "--model", model, "--out", out),
        Path("replay", f"{out.stem}.log"),
        {"HF_HOME": str(WORK / "hf")},
    )
    _replay_rows(model).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, _replay_rows(model))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = root.add_subparsers(dest="step", required=True)
    step = steps.add_parser("build")
    step.add_argument("--split", choices=get_args(Split), required=True)
    step.add_argument("--workers", type=int, default=BUILD_WORKERS)
    step.add_argument("--limit", type=int, help="only each game's first N clips, to try the path")
    step = steps.add_parser("resume-check")
    step.add_argument("--model", required=True)
    step.add_argument("--layout", choices=list(LAYOUTS), default="even8")
    step = steps.add_parser("train")
    step.add_argument("--model", required=True)
    step.add_argument("--layout", choices=list(LAYOUTS), required=True)
    step.add_argument("--run", required=True)
    step.add_argument("--replay", action="store_true", help="mix in the model's stored replay answers")
    step.add_argument("--repeat", choices=list(MIXES), help="show the rows of this mix more than once")
    step = steps.add_parser("score")
    step.add_argument("--model", required=True)
    step.add_argument("--layout", choices=list(LAYOUTS), required=True)
    step.add_argument("--run", help="the run whose adapter to score; the base model without it")
    step.add_argument("--split", choices=("dev", "eval"), required=True)
    step.add_argument("--limit", type=int, help="only the first N rows, to try the path")
    step.add_argument("--seeds", type=int, nargs="+", default=[0], help="one pair of reports a seed")
    step = steps.add_parser("guard")
    step.add_argument("--model", required=True)
    step.add_argument("--run", required=True)
    step = steps.add_parser("replay")
    step.add_argument("--model", required=True)
    return root


def main() -> None:
    options = vars(parser().parse_args())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    steps = {
        "build": build,
        "resume-check": resume_check,
        "train": train,
        "score": score,
        "guard": guard,
        "replay": replay,
    }
    steps[options.pop("step")](**options)


if __name__ == "__main__":
    main()
