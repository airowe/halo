import json

import pytest

from hoops import checkpoints
from hoops.checkpoints import (
    COMPLETE_MARK,
    KEPT,
    Publisher,
    complete_checkpoints,
    finished_checkpoint,
    publish_newest,
    restore_newest,
    resume_differences,
)

FILES = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth")


def save(run, step, complete=True, log=()):
    path = run / f"checkpoint-{step}"
    path.mkdir(parents=True)
    for name in FILES:
        (path / name).write_text(f"{name} at {step}")
    if complete:
        (path / COMPLETE_MARK).write_text(json.dumps({"log_history": list(log)}))
    return path


def names(run):
    return [path.name for path in complete_checkpoints(run)]


def test_a_stopped_run_restores_its_newest_complete_checkpoint(tmp_path):
    run, store = tmp_path / "run", tmp_path / "store"
    for step in (900, 1000):
        save(run, step)
        publish_newest(run, store)
    save(store, 1100, complete=False)
    (run / "left-over").write_text("from the stopped run")

    assert restore_newest(store, run) == "checkpoint-1000"
    assert sorted(path.name for path in run.iterdir()) == ["checkpoint-1000"]
    assert (run / "checkpoint-1000" / "optimizer.pt").read_text() == "optimizer.pt at 1000"


def test_a_run_with_nothing_stored_starts_clean(tmp_path):
    run = tmp_path / "run"
    save(run, 100, complete=False)
    assert restore_newest(tmp_path / "store", run) is None
    assert not run.exists()


def test_the_store_keeps_the_newest_checkpoints(tmp_path):
    run, store = tmp_path / "run", tmp_path / "store"
    for step in (100, 200, 300, 1000):
        save(run, step)
        publish_newest(run, store)
    assert names(store) == ["checkpoint-300", "checkpoint-1000"]
    assert len(names(store)) == KEPT


def test_an_unfinished_save_is_not_published(tmp_path):
    run, store = tmp_path / "run", tmp_path / "store"
    save(run, 100, complete=False)
    publish_newest(run, store)
    assert not store.exists()


def test_a_copy_cut_short_does_not_look_complete(tmp_path, monkeypatch):
    run, store = tmp_path / "run", tmp_path / "store"
    save(run, 100)
    real = checkpoints.shutil.copyfile

    def cut_short(source, target, **kwargs):
        if str(source).endswith("scheduler.pt"):
            raise OSError("the store went away")
        return real(source, target, **kwargs)

    monkeypatch.setattr(checkpoints.shutil, "copyfile", cut_short)
    with pytest.raises(OSError, match="went away"):
        publish_newest(run, store)
    assert names(store) == []
    monkeypatch.setattr(checkpoints.shutil, "copyfile", real)
    publish_newest(run, store)
    assert names(store) == ["checkpoint-100"]


def test_the_publisher_copies_while_the_run_goes_on(tmp_path):
    run, store = tmp_path / "run", tmp_path / "store"
    with Publisher(run, store, poll_seconds=0.01):
        save(run, 100)
        for _ in range(500):
            if names(store):
                break
            checkpoints.threading.Event().wait(0.01)
        assert names(store) == ["checkpoint-100"]
        save(run, 200)
    assert names(store) == ["checkpoint-100", "checkpoint-200"]


def test_a_publisher_that_never_copies_fails_the_job(tmp_path, monkeypatch):
    run = tmp_path / "run"
    save(run, 100)

    def refuse(*_):
        raise OSError("read-only store")

    monkeypatch.setattr(checkpoints, "_copy_checkpoint", refuse)
    with pytest.raises(OSError, match="read-only store"), Publisher(run, tmp_path / "store", poll_seconds=0.01):
        pass


@pytest.mark.parametrize(("step", "finished"), [(1527, True), (1500, False)])
def test_only_a_run_that_reached_its_last_step_can_be_scored(tmp_path, step, finished):
    for saved in (1400, step):
        (save(tmp_path, saved) / COMPLETE_MARK).write_text(json.dumps({"global_step": saved, "max_steps": 1527}))
    if finished:
        assert finished_checkpoint(tmp_path).name == "checkpoint-1527"
    else:
        with pytest.raises(ValueError, match="step 1500 of 1527"):
            finished_checkpoint(tmp_path)


def test_a_run_without_checkpoints_cannot_be_scored(tmp_path):
    with pytest.raises(FileNotFoundError, match="no complete checkpoint"):
        finished_checkpoint(tmp_path)


def log(losses, start=1):
    return [{"step": start + i, "loss": loss, "learning_rate": 1e-4 * (start + i)} for i, loss in enumerate(losses)]


def test_resume_differences_compare_only_the_steps_after_the_resume(tmp_path):
    whole = save(tmp_path / "whole", 4, log=log([9.0, 8.0, 7.0, 6.0]))
    resumed = save(tmp_path / "resumed", 4, log=log([1.0, 1.0, 7.0, 6.25]))
    assert resume_differences(whole, resumed, after_step=2) == {"loss": 0.25, "learning_rate": 0.0}


def test_runs_that_logged_different_steps_cannot_be_compared(tmp_path):
    whole = save(tmp_path / "whole", 4, log=log([9.0, 8.0, 7.0, 6.0]))
    resumed = save(tmp_path / "resumed", 4, log=log([9.0, 8.0, 7.0]))
    with pytest.raises(ValueError, match="logged steps"):
        resume_differences(whole, resumed, after_step=2)
