import json
from pathlib import Path

import pytest

from hoops import job


def build_split(bard, split, layouts=("even8", "late15")):
    frames = []
    for number in range(4):
        frame = bard / "frames" / f"{split}-game-{number % 2}" / "7" / f"{number}.jpg"
        frame.parent.mkdir(parents=True, exist_ok=True)
        frame.write_text(f"{split} frame {number}")
        frames.append(str(frame))
    for layout in layouts:
        for kind in ("rows", "references"):
            path = bard / kind / layout / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"clip": f"clip-{split}", "images": frames}) + "\n")


def test_a_split_unpacks_to_its_rows_and_frames_and_no_other_split(tmp_path):
    bard, stored = tmp_path / "bard", tmp_path / "store" / "train"
    build_split(bard, "train")
    build_split(bard, "eval")
    job.pack(bard, "train", stored)
    assert {path.stem for path in stored.glob("*.tar")} == {"rows", "train-game-0", "train-game-1"}
    before = {path.relative_to(bard): path.read_text() for path in bard.rglob("*") if path.is_file()}
    bard.rename(tmp_path / "gone")

    job.unpack(stored, bard)
    after = {path.relative_to(bard): path.read_text() for path in bard.rglob("*") if path.is_file()}
    assert after == {path: text for path, text in before.items() if "train" in str(path)}
    row = json.loads((bard / "rows" / "late15" / "train.jsonl").read_text())
    assert all(Path(image).exists() for image in row["images"])


@pytest.mark.parametrize("damage", ["missing", "short", "no manifest"])
def test_a_split_whose_upload_was_cut_short_is_refused(tmp_path, damage):
    # Hugging Face's bucket mount reports success for a file it then fails to upload.
    stored = tmp_path / "store"
    build_split(tmp_path / "bard", "train")
    job.pack(tmp_path / "bard", "train", stored)
    if damage == "missing":
        (stored / "train-game-1.tar").unlink()
    elif damage == "short":
        (stored / "train-game-1.tar").write_bytes(b"")
    else:
        (stored / job.MANIFEST).unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        job.unpack(stored, tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


def test_a_split_without_rows_is_not_packed(tmp_path):
    build_split(tmp_path, "train")
    with pytest.raises(ValueError, match="no dev rows"):
        job.pack(tmp_path, "dev", tmp_path / "dev")


def test_the_build_is_not_sized_by_the_hosts_processors(monkeypatch):
    # A container on a shared host sees all of the host's processors, not its own share.
    monkeypatch.setattr(job.os, "cpu_count", lambda: 192)
    assert job.parser().parse_args(["build", "--split", "dev"]).workers == job.BUILD_WORKERS


@pytest.mark.parametrize(("limit", "archive"), [(None, "train"), (2, "train-first2")])
def test_a_limited_build_never_takes_the_full_builds_place(tmp_path, monkeypatch, limit, archive):
    bard = tmp_path / "bard"
    build_split(bard, "train")
    commands = []
    monkeypatch.setattr(job, "BARD", bard)
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    monkeypatch.setattr(job, "_run", lambda command, log: commands.append(command))
    job.build("train", workers=1, limit=limit)
    assert [path.name for path in (tmp_path / "store" / "bard").iterdir()] == [archive]
    assert ("--limit" in commands[0]) == (limit is not None)


@pytest.mark.parametrize(
    ("task", "split"), [("catch", "train"), ("contest", "train"), ("event", "eval"), ("event", "dev")]
)
def test_training_refuses_rows_outside_the_three_questions_and_the_train_games(tmp_path, monkeypatch, task, split):
    bard = tmp_path / "bard"
    path = bard / "rows" / "even8" / "train.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"task": task, "split": split}) + "\n")
    monkeypatch.setattr(job, "BARD", bard)
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "_require_own_halo", lambda env: None)
    monkeypatch.setattr(job, "unpack", lambda archive, bard: None)
    monkeypatch.setattr(job, "_run", lambda *args: pytest.fail("the run went on"))
    with pytest.raises(ValueError, match="a training file holds only"):
        job.train("base", "even8", "run")


def test_every_training_launch_resumes_from_its_own_output(tmp_path):
    command = job.halo_command("base", Path("recipe.yaml"), tmp_path, max_steps=20)
    assert command[:4] == ["halo", "launch", "sft", "recipe.yaml"]
    assert {"--resume_from_checkpoint=true", f"--output_dir={tmp_path}", "--max_steps=20"} <= set(command)


def fake_training(monkeypatch, tmp_path, resumed_losses):
    """Stands in for Halo: writes step 10 and step 20, the second run with ``resumed_losses``."""
    monkeypatch.setattr(job, "WORK", tmp_path)
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    monkeypatch.setattr(job, "_prepare", lambda *args: (Path("recipe.yaml"), {}))

    def run(command, log, env):
        output = tmp_path / "checkpoints" / f"check-{log.stem}"
        if log.stem == "resumed":
            assert (output / "checkpoint-10" / "optimizer.pt").exists()
        losses = resumed_losses if log.stem == "resumed" else [1.0] * 20
        for step in (10, 20):
            checkpoint = output / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "optimizer.pt").write_text("")
            history = [{"step": i + 1, "loss": loss, "learning_rate": 1e-4} for i, loss in enumerate(losses[:step])]
            state = {"log_history": history, "global_step": step, "max_steps": 20}
            (checkpoint / "trainer_state.json").write_text(json.dumps(state))

    monkeypatch.setattr(job, "_run", run)


def test_the_resume_check_passes_when_the_steps_repeat_and_stores_this_checks_adapter(tmp_path, monkeypatch):
    fake_training(monkeypatch, tmp_path, [1.0] * 20)
    earlier = tmp_path / "store" / "checkpoints" / "resume-check" / "checkpoint-20"
    earlier.mkdir(parents=True)
    (earlier / "trainer_state.json").write_text("{}")
    job.resume_check("base", "even8")
    assert (job.finished_checkpoint(earlier.parent) / "optimizer.pt").exists()


def test_the_resume_check_fails_when_they_do_not(tmp_path, monkeypatch):
    fake_training(monkeypatch, tmp_path, [1.0] * 15 + [1.5] * 5)
    with pytest.raises(SystemExit, match="does not repeat"):
        job.resume_check("base", "even8")


def test_a_failed_step_fails_the_job_and_still_stores_its_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    with pytest.raises(SystemExit, match="exited 3"):
        job._run([job.sys.executable, "-c", "print('half way'); raise SystemExit(3)"], Path("train", "run.log"))
    (log,) = (tmp_path / "store" / "logs" / "train").iterdir()
    assert log.read_text() == "half way\n"


@pytest.mark.parametrize(("limit", "suffix"), [(None, ""), (64, "-first64")])
def test_scoring_reads_the_adapter_from_the_last_checkpoint(tmp_path, monkeypatch, limit, suffix):
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    monkeypatch.setattr(job, "unpack", lambda archive, bard: None)
    checkpoint = tmp_path / "store" / "checkpoints" / "run" / "checkpoint-20"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "adapter_model.safetensors").write_text("trained")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 20, "max_steps": 20}))
    masked = []

    def evaluate(command, log, env):
        options = dict(zip(command, command[1:], strict=False))
        assert (Path(options["--adapter"]) / "adapter_model.safetensors").read_text() == "trained"
        out = Path(options["--out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("{}")
        out.with_suffix(".outputs.jsonl").write_text("")
        masked.append("--mask-score" in command)
        assert options.get("--limit") == (limit and str(limit))

    monkeypatch.setattr(job, "_run", evaluate)
    job.score("base", "even8", "run", "dev", limit)
    assert masked == [False, True]
    assert {path.name for path in (tmp_path / "store" / "results").iterdir()} == {
        f"run-even8-dev{suffix}{end}" for end in (".json", ".outputs.jsonl", "-masked.json", "-masked.outputs.jsonl")
    }


def test_scoring_the_base_model_at_several_seeds_stores_one_report_a_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    monkeypatch.setattr(job, "unpack", lambda archive, bard: None)
    seeds = []

    def evaluate(command, log, env):
        options = dict(zip(command, command[1:], strict=False))
        assert "--adapter" not in options
        out = Path(options["--out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("{}")
        out.with_suffix(".outputs.jsonl").write_text("")
        seeds.append(options["--seed"])

    monkeypatch.setattr(job, "_run", evaluate)
    job.score("org/base", "late12", None, "eval", seeds=(0, 2))
    assert seeds == ["0", "0", "2", "2"]
    assert {path.name for path in (tmp_path / "store" / "results").iterdir()} == {
        f"base-late12-eval{seed}{end}"
        for seed in ("", "-seed2")
        for end in (".json", ".outputs.jsonl", "-masked.json", "-masked.outputs.jsonl")
    }


def test_the_guard_reads_the_adapter_from_the_last_checkpoint_and_stores_its_report(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", tmp_path / "store")
    checkpoint = tmp_path / "store" / "checkpoints" / "run" / "checkpoint-20"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "adapter_model.safetensors").write_text("trained")
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 20, "max_steps": 20}))

    def guard(command, log, env):
        options = dict(zip(command, command[1:], strict=False))
        assert options["--model"] == "base"
        assert (Path(options["--adapter"]) / "adapter_model.safetensors").read_text() == "trained"
        Path(options["--out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(options["--out"]).write_text("scored")

    monkeypatch.setattr(job, "_run", guard)
    job.guard("base", "run")
    assert (tmp_path / "store" / "results" / "guard-run.json").read_text() == "scored"


def test_training_with_replay_mixes_the_models_stored_answers_into_the_runs_rows(tmp_path, monkeypatch):
    bard, store = tmp_path / "bard", tmp_path / "store"
    path = bard / "rows" / "even8" / "train.jsonl"
    path.parent.mkdir(parents=True)
    row = {"task": "event", "split": "train", "messages": "[]", "images": ["frame.jpg"]}
    path.write_text((json.dumps(row) + "\n") * 4)
    (store / "replay").mkdir(parents=True)
    replayed = {"task": "replay", "messages": "[]", "images": [], "source": "arc", "id": "q1"}
    (store / "replay" / "base-9B.jsonl").write_text(json.dumps(replayed) + "\n")
    monkeypatch.setattr(job, "BARD", bard)
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", store)
    monkeypatch.setattr(job, "CODE", Path(__file__).resolve().parents[2])
    monkeypatch.setattr(job, "_require_own_halo", lambda env: None)
    monkeypatch.setattr(job, "unpack", lambda archive, bard: None)
    monkeypatch.setattr(job, "_run", lambda *args: None)

    recipe, _ = job._prepare("org/base-9B", "even8", "run", replay=True)
    rows = bard / "rows" / "even8" / "run.jsonl"
    assert f"- {rows}\n" in recipe.read_text()
    assert [json.loads(line)["task"] for line in rows.read_text().splitlines()].count("replay") == 1
    assert len(rows.read_text().splitlines()) == 5
    with pytest.raises(FileNotFoundError):
        job._prepare("org/other", "even8", "run", replay=True)


def test_the_replay_step_stores_the_answers_under_the_models_name(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", tmp_path / "store")

    def answer(command, log, env):
        options = dict(zip(command, command[1:], strict=False))
        assert options["--model"] == "org/base-9B"
        Path(options["--out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(options["--out"]).write_text("answers")

    monkeypatch.setattr(job, "_run", answer)
    job.replay("org/base-9B")
    assert (tmp_path / "store" / "replay" / "base-9B.jsonl").read_text() == "answers"


def test_training_with_a_mix_repeats_its_rows_before_the_replay_rows_go_in(tmp_path, monkeypatch):
    bard, store = tmp_path / "bard", tmp_path / "store"
    path = bard / "rows" / "late15" / "train.jsonl"
    path.parent.mkdir(parents=True)
    block = {
        "task": "event",
        "split": "train",
        "answer": "A,H",
        "stratum": None,
        "messages": "[]",
        "images": ["f.jpg"],
    }
    plain = {**block, "answer": "A"}
    path.write_text(json.dumps(block) + "\n" + json.dumps(plain) + "\n")
    (store / "replay").mkdir(parents=True)
    replayed = {"task": "replay", "messages": "[]", "images": [], "source": "arc", "id": "q1"}
    (store / "replay" / "base-9B.jsonl").write_text(json.dumps(replayed) + "\n")
    monkeypatch.setattr(job, "BARD", bard)
    monkeypatch.setattr(job, "WORK", tmp_path / "work")
    monkeypatch.setattr(job, "STORE", store)
    monkeypatch.setattr(job, "CODE", Path(__file__).resolve().parents[2])
    monkeypatch.setattr(job, "_require_own_halo", lambda env: None)
    monkeypatch.setattr(job, "unpack", lambda archive, bard: None)
    monkeypatch.setattr(job, "_run", lambda *args: None)

    recipe, _ = job._prepare("org/base-9B", "late15", "run", replay=True, repeat="rare")
    rows = bard / "rows" / "late15" / "run.jsonl"
    assert f"- {rows}\n" in recipe.read_text()
    tasks = [json.loads(line)["task"] for line in rows.read_text().splitlines()]
    assert sorted(tasks) == ["event"] * 4 + ["replay"]
    assert len(path.read_text().splitlines()) == 2


def test_the_train_step_takes_only_a_known_mix():
    options = job.parser().parse_args(
        ["train", "--model", "m", "--layout", "late15", "--run", "r", "--repeat", "rare"]
    )
    assert options.repeat == "rare"
    with pytest.raises(SystemExit):
        job.parser().parse_args(["train", "--model", "m", "--layout", "late15", "--run", "r", "--repeat", "other"])
