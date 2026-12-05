"""Print the commands that run one ``hoops.job`` step on Hugging Face Jobs or on a Docker host. It starts nothing.

    python3 -m hoops.launch hf --bucket NAME/halo-hoops build --split train
    python3 -m hoops.launch docker --gpu B200 --store /data/store --work /data/work train --model ... --layout ... --run ...

The job runs the committed code: the files it needs are copied from HEAD into a folder outside the repository, so no
uncommitted file, ``.env`` or private label can go along.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from hoops import job

REPO = Path(__file__).resolve().parent.parent
CODE = "/opt/halo"
SHIPPED = ("halo", "scripts", "jinja-templates", "launcher-configs", "hoops", str(job.RECIPE))
BUNDLES = Path.home() / ".cache" / "halo-hoops"

BUILD_IMAGE = "python:3.12-bookworm"
BUILD_SETUP = "apt-get update -q && apt-get install -yq ffmpeg && pip install -q 'huggingface_hub>=0.34' pillow"
# IFEval's checker. lm-eval goes in without its dependencies, which would replace the image's torch; the rest are held
# to the versions the image already has.
GUARD_SETUP = (
    "python3 -m pip freeze | grep -vE '\\+|@ ' > /tmp/image-constraints.txt"
    " && python3 -m pip install -q --no-deps lm-eval==0.4.13"
    " && python3 -m pip install -q -c /tmp/image-constraints.txt evaluate jsonlines numexpr pybind11 pytablewriter"
    " rouge-score sacrebleu scikit-learn sqlitedict tqdm-multiprocess zstandard dill word2number more_itertools"
    " langdetect immutabledict nltk"
)
# The vLLM image has no parquet reader of its own.
REPLAY_SETUP = "python3 -m pip install -q pyarrow"
SETUPS = {"build": BUILD_SETUP, "guard": GUARD_SETUP, "replay": REPLAY_SETUP}
REGISTRY = "public.ecr.aws/whitecircle/halo"
VLLM_IMAGE = f"{REGISTRY}:vllm-0.32.0-1.3.0"
# The image follows the GPU's generation: no Halo image runs on both.
HALO_IMAGES = {
    "H100": f"{REGISTRY}:hopper-1.3.0",
    "H200": f"{REGISTRY}:hopper-1.3.0",
    "B200": f"{REGISTRY}:blackwell-1.3.0",
}

# Hugging Face Jobs stops a job at its timeout, 30 minutes unless set, and bills by the minute.
HF_CPU, HF_GPU = "cpu-upgrade", "h200"
HF_TIMEOUTS = {"build": "6h", "resume-check": "40m", "train": "6h", "score": "2h", "guard": "1h", "replay": "30m"}


def export_code(repo: Path, bundles: Path) -> Path:
    """The shipped files at HEAD, in a folder named by the commit; raises if any of them has uncommitted changes."""
    git = ["git", "-C", str(repo)]
    if dirty := subprocess.run(
        [*git, "status", "--porcelain", "--", *SHIPPED], check=True, capture_output=True, text=True
    ).stdout:
        raise SystemExit(f"commit these first, the job runs HEAD:\n{dirty}")
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    target = bundles / commit
    if not target.exists():
        partial = bundles / f"{commit}.partial"
        partial.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run([*git, "archive", "HEAD", "--", *SHIPPED], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(partial)], input=archive, check=True)
        partial.rename(target)
    return target


def _inside(step: str, step_args: list[str]) -> str:
    command = f"cd {CODE} && python3 -m hoops.job {shlex.join([step, *step_args])}"
    return f"{SETUPS[step]} && {command}" if step in SETUPS else command


def _image(step: str, gpu: str) -> str:
    return {"build": BUILD_IMAGE, "score": VLLM_IMAGE, "guard": VLLM_IMAGE, "replay": VLLM_IMAGE}.get(
        step, HALO_IMAGES[gpu]
    )


def _bucket_code(code: Path, bucket: str) -> str:
    return f"hf://buckets/{bucket}/code/{code.name}"


def hf_code_command(code: Path, bucket: str) -> list[str]:
    """Puts the code in the bucket the job already uses: ``-v`` on a local folder would create a second bucket."""
    return ["hf", "buckets", "sync", str(code), _bucket_code(code, bucket)]


def hf_command(code: Path, bucket: str, step: str, step_args: list[str], timeout: str | None = None) -> list[str]:
    """``timeout`` replaces the step's own; the job is billed to it at most."""
    return [
        "hf", "jobs", "run", "--detach", "--name", f"hoops-{step}",
        "--flavor", HF_CPU if step == "build" else HF_GPU, "--timeout", timeout or HF_TIMEOUTS[step],
        "--secrets", "HF_TOKEN", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{_bucket_code(code, bucket)}:{CODE}:ro", "-v", f"hf://buckets/{bucket}:{job.STORE}",
        _image(step, "H200"), "bash", "-c", _inside(step, step_args),
    ]  # fmt: skip


def docker_command(code: Path, gpu: str, store: Path, work: Path, step: str, step_args: list[str]) -> list[str]:
    gpus = [] if step == "build" else ["--gpus", "device=0", "--ipc=host", "--ulimit", "memlock=-1"]
    return [
        "docker", "run", "--detach", "--rm", "--name", f"hoops-{step}", *gpus,
        "--env", "HF_TOKEN", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{code}:{CODE}:ro", "-v", f"{store}:{job.STORE}", "-v", f"{work}:{job.WORK}",
        "--entrypoint", "bash", _image(step, gpu), "-c", _inside(step, step_args),
    ]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hosts = parser.add_subparsers(dest="host", required=True)
    hf = hosts.add_parser("hf")
    hf.add_argument("--bucket", required=True, help="a private storage bucket, NAMESPACE/NAME")
    hf.add_argument("--timeout", help="stop the job after this long, such as 390m (one unit), instead of the step's own limit")
    docker = hosts.add_parser("docker")
    docker.add_argument("--gpu", choices=list(HALO_IMAGES), required=True)
    docker.add_argument("--store", type=Path, required=True, help="a folder that outlives the machine's jobs")
    docker.add_argument("--work", type=Path, required=True, help="a folder on fast local disk, about 600 GB free")
    for host in (hf, docker):
        host.add_argument("--code", type=Path, help="the code folder on the Docker host, if it is not this machine")
        host.add_argument("step", nargs=argparse.REMAINDER, help="a hoops.job step and its options")
    args = parser.parse_args()
    job.parser().parse_args(args.step)
    step, *step_args = args.step
    code = args.code or export_code(REPO, BUNDLES)
    if args.host == "hf":
        commands = [hf_code_command(code, args.bucket), hf_command(code, args.bucket, step, step_args, args.timeout)]
    else:
        commands = [docker_command(code, args.gpu, args.store, args.work, step, step_args)]
    sys.stdout.write("".join(shlex.join(command) + "\n" for command in commands))


if __name__ == "__main__":
    main()
