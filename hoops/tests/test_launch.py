import subprocess
from pathlib import Path

import pytest

from hoops import job, launch

CODE = Path("/code")
TRAIN = ["--model", "Qwen/Qwen3.5-4B", "--layout", "late12", "--run", "4b-late12"]


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t", *args], check=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    for name in launch.SHIPPED:
        path = repo / name if name.endswith(".yaml") else repo / name / "file.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("committed")
    (repo / ".gitignore").write_text(".env\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "first")
    return repo


def test_only_committed_shipped_files_travel(repo, tmp_path):
    (repo / ".env").write_text("HF_TOKEN=secret")
    (repo / "private-labels.json").write_text("{}")
    target = launch.export_code(repo, tmp_path / "bundles")
    files = {str(path.relative_to(target)) for path in target.rglob("*") if path.is_file()}
    assert files == {name if name.endswith(".yaml") else f"{name}/file.py" for name in launch.SHIPPED}
    assert launch.export_code(repo, tmp_path / "bundles") == target


def test_uncommitted_code_is_refused(repo, tmp_path):
    (repo / "hoops" / "file.py").write_text("changed")
    with pytest.raises(SystemExit, match="commit these first"):
        launch.export_code(repo, tmp_path / "bundles")


@pytest.mark.parametrize("gpu", list(launch.HALO_IMAGES))
def test_the_training_image_matches_the_gpu(gpu):
    command = launch.docker_command(CODE, gpu, Path("/s"), Path("/w"), "train", TRAIN)
    assert (f"{launch.REGISTRY}:blackwell-1.3.0" in command) == (gpu == "B200")
    assert (f"{launch.REGISTRY}:hopper-1.3.0" in command) == (gpu != "B200")


def test_scoring_runs_on_vllm_and_building_needs_no_gpu():
    score = launch.hf_command(CODE, "me/hoops", "score", TRAIN)
    build = launch.hf_command(CODE, "me/hoops", "build", ["--split", "dev"])
    assert launch.VLLM_IMAGE in score
    assert score[score.index("--flavor") + 1] == "h200"
    assert build[build.index("--flavor") + 1] == "cpu-upgrade"
    assert "--gpus" not in launch.docker_command(CODE, "H200", Path("/s"), Path("/w"), "build", ["--split", "dev"])


def test_the_code_travels_through_the_one_named_bucket():
    # A local folder passed to ``-v`` would make Hugging Face create a second bucket.
    command = launch.hf_command(CODE, "me/hoops", "train", TRAIN)
    mounts = [value for flag, value in zip(command, command[1:], strict=False) if flag == "-v"]
    assert mounts == [f"hf://buckets/me/hoops/code/code:{launch.CODE}:ro", f"hf://buckets/me/hoops:{job.STORE}"]
    assert launch.hf_code_command(CODE, "me/hoops")[-2:] == ["/code", "hf://buckets/me/hoops/code/code"]


def test_every_hugging_face_step_sets_its_timeout():
    steps = job.parser()._subparsers._group_actions[0].choices
    assert set(launch.HF_TIMEOUTS) == set(steps)


def test_a_bad_step_is_refused_before_a_command_is_printed(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv", ["launch", "hf", "--bucket", "me/b", "--code", "/code", "train", "--layout", "even9"]
    )
    with pytest.raises(SystemExit):
        launch.main()
    assert capsys.readouterr().out == ""


def test_the_guard_runs_on_vllm_and_installs_its_checker_first():
    command = launch.hf_command(CODE, "me/hoops", "guard", ["--model", "m", "--run", "r"])
    assert launch.VLLM_IMAGE in command
    assert command[command.index("--flavor") + 1] == "h200"
    assert command[-1].startswith(launch.GUARD_SETUP)
    assert command[-1].endswith("python3 -m hoops.job guard --model m --run r")


def test_the_replay_answers_come_from_vllm_on_a_gpu_once_it_can_read_parquet():
    command = launch.hf_command(CODE, "me/hoops", "replay", ["--model", "m"])
    assert launch.VLLM_IMAGE in command
    assert command[command.index("--flavor") + 1] == "h200"
    assert command[-1] == f"{launch.REPLAY_SETUP} && cd {launch.CODE} && python3 -m hoops.job replay --model m"


def test_a_given_timeout_replaces_the_steps_own():
    command = launch.hf_command(CODE, "me/hoops", "train", TRAIN, timeout="6h30m")
    assert command[command.index("--timeout") + 1] == "6h30m"
