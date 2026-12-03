"""Copies of a run's checkpoints between a job's local disk, where Halo writes them, and the store that outlives the job.

A bucket mount takes whole files written once, in order, so the run never writes to it directly.
"""

import json
import logging
import shutil
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# Halo writes it last, so a step directory holding it is complete.
COMPLETE_MARK = "trainer_state.json"
KEPT = 2
POLL_SECONDS = 20


def complete_checkpoints(run: Path) -> list[Path]:
    """The run's complete step directories, oldest first."""
    found = [path.parent for path in run.glob(f"checkpoint-*/{COMPLETE_MARK}")]
    return sorted(found, key=lambda path: int(path.name.removeprefix("checkpoint-")))


def _copy_checkpoint(source: Path, target: Path) -> None:
    """The completeness mark goes last, so a copy cut short never looks complete."""
    shutil.copytree(
        source,
        target,
        ignore=lambda directory, _: [COMPLETE_MARK] if Path(directory) == source else [],
        dirs_exist_ok=True,
        copy_function=shutil.copyfile,
    )
    shutil.copyfile(source / COMPLETE_MARK, target / COMPLETE_MARK)


def publish_newest(run: Path, store: Path) -> None:
    """Copy the run's newest complete checkpoint to the store, unless it is there, then drop all but ``KEPT``."""
    if not (local := complete_checkpoints(run)):
        return
    target = store / local[-1].name
    if not (target / COMPLETE_MARK).exists():
        _copy_checkpoint(local[-1], target)
        logger.info("%s is in %s", target.name, store)
    for old in complete_checkpoints(store)[:-KEPT]:
        (old / COMPLETE_MARK).unlink()
        shutil.rmtree(old)


def restore_newest(store: Path, run: Path) -> str | None:
    """Make ``run`` hold the store's newest complete checkpoint and nothing else; its name, or None for a fresh run."""
    if run.exists():
        shutil.rmtree(run)
    if not (stored := complete_checkpoints(store)):
        return None
    _copy_checkpoint(stored[-1], run / stored[-1].name)
    return stored[-1].name


def finished_checkpoint(store: Path) -> Path:
    """The checkpoint Halo saved at the run's last step, which holds the trained adapter: it writes none beside the step
    directories. Raises if the run stopped early."""
    if not (stored := complete_checkpoints(store)):
        raise FileNotFoundError(f"no complete checkpoint in {store}")
    state = json.loads((stored[-1] / COMPLETE_MARK).read_text())
    if state["global_step"] != state["max_steps"]:
        raise ValueError(f"{stored[-1]} is step {state['global_step']} of {state['max_steps']}: finish the run first")
    return stored[-1]


class Publisher:
    """Publishes each new checkpoint while the block runs; a failed copy raises when the block ends."""

    def __init__(self, run: Path, store: Path, poll_seconds: float = POLL_SECONDS) -> None:
        self._run, self._store, self._poll_seconds = run, store, poll_seconds
        self._done = threading.Event()
        self._failure: Exception | None = None
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self) -> "Publisher":
        self._store.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        self._thread.join()
        publish_newest(self._run, self._store)
        if self._failure is not None:
            logger.warning("an earlier checkpoint copy failed and a later one succeeded: %r", self._failure)

    def _watch(self) -> None:
        while not self._done.wait(self._poll_seconds):
            try:
                publish_newest(self._run, self._store)
            except OSError as error:
                self._failure = error
                logger.warning("copying a checkpoint failed, trying again: %r", error)


def resume_differences(whole: Path, resumed: Path, after_step: int) -> dict[str, float]:
    """The largest gap in loss and learning rate between a run and its resumed copy, over the steps both trained after
    ``after_step``. Each argument is a checkpoint directory."""
    logs = []
    for checkpoint in (whole, resumed):
        history = json.loads((checkpoint / COMPLETE_MARK).read_text())["log_history"]
        logs.append({entry["step"]: entry for entry in history if "loss" in entry and entry["step"] > after_step})
    first, second = logs
    if not first or set(first) != set(second):
        raise ValueError(f"the runs logged steps {sorted(first)} and {sorted(second)} after {after_step}")
    return {key: max(abs(first[step][key] - second[step][key]) for step in first) for key in ("loss", "learning_rate")}
