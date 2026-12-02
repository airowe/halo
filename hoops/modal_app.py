"""Modal jobs for the BARD entry: build rows on CPU, train with Halo on one B200, score with vLLM on one H100.

    modal run hoops/modal_app.py::build --games bkn-vs-det-0022400861 --limit 30
    modal run hoops/modal_app.py::prepare
    modal run hoops/modal_app.py::train --model Qwen/Qwen3.5-4B --run smoke-4b --max-steps 20
    modal run hoops/modal_app.py::train_h100 --model Qwen/Qwen3.5-4B --run smoke-4b-h100 --max-steps 20
    modal run hoops/modal_app.py::score --model Qwen/Qwen3.5-4B --adapter smoke-4b --name smoke-4b --limit 64
    modal run hoops/modal_app.py::teacher --games det-vs-gsw-0022400919 --limit 5 --name probe

Everything lives on the Modal Volume ``halo-hoops`` at /mnt/halo: BARD clips and frames under ``bard/``, adapters
under ``checkpoints/``, eval reports under ``results/``. Each job prints its wall time for the GPU-hours ledger.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

from hoops.bard import load_split

REPO = Path(__file__).resolve().parent.parent
RECIPE = "examples/sft/qwen3_5/qwen3.5-bard-lora.yaml"
TRAIN_ROWS = "bard/rows/train.jsonl"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# This checkout's Halo, beside the image's own 1.3.0 copy in /workspace rather than over it, so no stale file mixes in.
HALO_ROOT = "/opt/halo"
HALO_DIRS = ("halo", "scripts", "jinja-templates", "launcher-configs")
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEACHER_IMAGE = "nvcr.io/nvidia/nemo-automodel:26.06.00"
ROOT = Path("/mnt/halo")
# One worker count for the CPU job and the training run, which reads the shards the CPU job wrote.
ROW_WORKERS = 48
# The package ships its data files (split.json); add_local_python_source copies .py files only.
HOOPS_IGNORE = ["tests", "**/__pycache__"]
CACHE_ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp"}

app = modal.App("halo-hoops")
volume = modal.Volume.from_name("halo-hoops", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("hf-credentials")

build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("huggingface_hub>=0.34", "pillow")
    .add_local_dir(REPO / "hoops", "/root/hoops", ignore=HOOPS_IGNORE)
)


def _halo_image(tag: str) -> modal.Image:
    """``tag`` running this checkout's ``halo/``: first on PYTHONPATH, and the cwd of every ``python -m``."""
    env = {
        **CACHE_ENV,
        "PYTHONPATH": HALO_ROOT,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HALO_DATASET_NUM_PROC": str(ROW_WORKERS),
    }
    image = modal.Image.from_registry(tag).entrypoint([]).env(env).workdir(HALO_ROOT)
    for name in HALO_DIRS:
        image = image.add_local_dir(REPO / name, f"{HALO_ROOT}/{name}", ignore=["**/__pycache__"])
    return image.add_local_file(REPO / RECIPE, f"{HALO_ROOT}/{RECIPE}").add_local_dir(
        REPO / "hoops", "/root/hoops", ignore=HOOPS_IGNORE
    )


halo_image = _halo_image(HALO_IMAGE)
halo_hopper_image = _halo_image(HALO_HOPPER_IMAGE)
# The vLLM image ships python3 only, and its PYTHONPATH sitecustomize (vLLM patches) shadows Modal's, which is what
# puts Modal's mounted client dependencies (/__modal/deps) on sys.path; append them from the image's own copy.
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        "echo \"import sys; sys.path.append('/__modal/deps')\" >> /opt/vllm_patches/sitecustomize.py",
        # The guard's IFEval checker. lm-eval goes in without dependencies: resolving its torch requirement replaces
        # the image's torch+cu130 build. The rest install pinned to the image's own versions.
        "python3 -m pip freeze | grep -vE '\\+|@ ' > /opt/image-constraints.txt",
        "python3 -m pip install --no-deps lm-eval==0.4.13",
        "python3 -m pip install -c /opt/image-constraints.txt evaluate jsonlines numexpr pybind11 pytablewriter"
        " rouge-score sacrebleu scikit-learn sqlitedict tqdm-multiprocess zstandard dill word2number more_itertools"
        " langdetect immutabledict nltk",
        "python3 -c 'import torch, vllm; assert torch.__version__.startswith(\"2.13.0\"), torch.__version__'",
        "python3 -c 'import lm_eval.tasks.ifeval.utils'",
    )
    .env(CACHE_ENV)
    .add_local_dir(REPO / "hoops", "/root/hoops", ignore=HOOPS_IGNORE)
)
# get_model downloads the detector through Roboflow's API, which wants a key even for a public model.
detector_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("inference==1.9.1", "pillow")
    .add_local_dir(REPO / "hoops", "/root/hoops", ignore=HOOPS_IGNORE)
)
teacher_image = (
    modal.Image.from_registry(TEACHER_IMAGE)
    .entrypoint([])
    .pip_install("decord", "librosa", "imageio-ffmpeg")
    .env(CACHE_ENV)
    .add_local_dir(REPO / "hoops", "/root/hoops", ignore=HOOPS_IGNORE)
)


def _run(command: list[str], log: Path) -> float:
    """Run ``command``, teeing its output to ``log`` on the volume; returns wall minutes, raises on failure."""
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("w") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
    minutes = (time.monotonic() - start) / 60
    volume.commit()
    if process.wait():
        raise RuntimeError(f"{command[0]} exited {process.returncode} after {minutes:.1f} min; log {log}")
    sys.stdout.write(f"WALL_MINUTES {minutes:.2f}\n")
    return minutes


@app.function(image=build_image, volumes={ROOT: volume}, secrets=[hf_secret], cpu=8, timeout=3 * 3600)
def build_game(game: str, limit: int | None) -> None:
    command = ["python", "-m", "hoops.build_rows", "build", "--root", f"{ROOT}/bard", "--games", game]
    _run([*command, *(["--limit", str(limit)] if limit else [])], ROOT / "logs" / "build" / f"{game}.log")


@app.function(image=build_image, volumes={ROOT: volume}, timeout=600)
def merge_rows() -> None:
    volume.reload()
    _run(["python", "-m", "hoops.build_rows", "merge", "--root", f"{ROOT}/bard"], ROOT / "logs" / "merge.log")


@app.function(image=build_image, volumes={ROOT: volume}, cpu=8, timeout=3600)
def gold_media(height: int, fps: int, crf: int, out: str = "gold/media", limit: int = 0) -> None:
    """Re-encode the frozen gold clips for the labeling page; their games' rows must be built (it reads their videos)."""
    volume.reload()
    command = [
        "python", "-m", "hoops.gold_media", "--root", f"{ROOT}/bard", "--out", f"{ROOT}/{out}",
        "--height", str(height), "--fps", str(fps), "--crf", str(crf),
    ]  # fmt: skip
    _run([*command, *(["--limit", str(limit)] if limit else [])], ROOT / "logs" / "gold_media.log")


@app.function(
    image=detector_image,
    volumes={ROOT: volume},
    secrets=[modal.Secret.from_name("roboflow-api")],
    cpu=16,
    timeout=3600,
)
def detect_shots(limit: int = 0) -> None:
    """Pick the shot in each frozen shot clip; their games' rows must be built (it reads their videos)."""
    volume.reload()
    command = ["python", "-m", "hoops.detect_shots", "--root", f"{ROOT}/bard", "--out", f"{ROOT}/shots"]
    _run([*command, *(["--limit", str(limit)] if limit else [])], ROOT / "logs" / "detect_shots.log")


@app.local_entrypoint()
def build(games: str, limit: int = 0) -> None:
    """Space-separated games, or ``all``, ``train`` or ``eval`` for the frozen split's games."""
    split = load_split()
    named = {"all": split.games, "train": split.train_games, "dev": split.dev_games, "eval": split.eval_games}
    chosen = sorted(named.get(games, games.split()))
    list(build_game.map(chosen, kwargs={"limit": limit or None}))
    merge_rows.remote()


@app.function(image=halo_image, volumes={ROOT: volume}, secrets=[hf_secret], cpu=8, timeout=2 * 3600)
def check_lengths(
    shard: int = 0, shards: int = 1, rows: str = "bard/rows/train.jsonl bard/rows/dev.jsonl", model: str = ""
) -> None:
    """Fail if any row would pass the recipe's max_length once Halo expands its images; space-separated row files."""
    volume.reload()
    command = [
        "python", "-m", "hoops.check_lengths", "--recipe", f"{HALO_ROOT}/{RECIPE}",
        "--rows", *(f"{ROOT}/{path}" for path in rows.split()), "--shard", str(shard), "--shards", str(shards),
    ]  # fmt: skip
    if model:
        command += ["--model", model]
    _run(command, ROOT / "logs" / "check_lengths" / f"{shard}-of-{shards}.log")


@app.local_entrypoint()
def check_all_lengths(shards: int = 12) -> None:
    """Every train and dev row, about 200 rows a minute per shard."""
    list(check_lengths.map(range(shards), kwargs={"shards": shards}))


def _recipe_on(rows: str, recipe: Path) -> Path:
    """Halo overrides no list field on the command line, so a run on other rows gets its own copy of the recipe."""
    recipe.parent.mkdir(parents=True, exist_ok=True)
    text = Path(HALO_ROOT, RECIPE).read_text()
    if text.count(f"{ROOT}/{TRAIN_ROWS}") != 1:
        raise RuntimeError(f"{RECIPE} does not name {ROOT}/{TRAIN_ROWS} once")
    recipe.write_text(text.replace(f"{ROOT}/{TRAIN_ROWS}", f"{ROOT}/{rows}"))
    return recipe


# Each worker holds its whole share of the frames until it ends (datasets writes every 1,000 rows), about 7 GB for 509.
@app.function(
    image=halo_image,
    volumes={ROOT: volume},
    secrets=[hf_secret],
    cpu=ROW_WORKERS,
    memory=320 * 1024,
    timeout=3 * 3600,
)
def prepare(rows: str = TRAIN_ROWS, workers: int = ROW_WORKERS) -> None:
    """Decode the rows' frames into Halo's dataset cache before a GPU is rented; run it before ``train``."""
    volume.reload()
    os.environ["HALO_DATASET_NUM_PROC"] = str(workers)
    name = Path(rows).stem
    recipe = _recipe_on(rows, ROOT / "logs" / "prepare" / f"{name}.yaml")
    _run(["python", "-m", "hoops.prepare_rows", "--recipe", str(recipe)], ROOT / "logs" / "prepare" / f"{name}.log")


def _train(model: str, run: str, max_steps: int, rows: str) -> None:
    volume.reload()
    recipe = _recipe_on(rows, ROOT / "logs" / "train" / f"{run}.yaml")
    # The image installs its own Halo in /workspace; a run on that copy would train without this checkout's changes.
    located = subprocess.run(
        ["python", "-c", "import halo.cli; print(halo.cli.__file__)"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if located != f"{HALO_ROOT}/halo/cli.py":
        raise RuntimeError(f"halo imports from {located}, not from {HALO_ROOT}")
    command = [
        "halo", "launch", "sft", str(recipe), "-n", "1", "--enable_efficiency_metrics=true",
        f"--model_name_or_path={model}", f"--output_dir={ROOT}/checkpoints/{run}", f"--max_steps={max_steps}",
    ]  # fmt: skip
    _run(command, ROOT / "logs" / "train" / f"{run}.log")


@app.function(
    image=halo_image,
    gpu="B200",
    volumes={ROOT: volume},
    secrets=[hf_secret],
    cpu=16,
    memory=64 * 1024,
    timeout=6 * 3600,
)
def train(model: str, run: str, max_steps: int = -1, rows: str = TRAIN_ROWS) -> None:
    _train(model, run, max_steps, rows)


@app.function(image=halo_hopper_image, gpu="H100", volumes={ROOT: volume}, secrets=[hf_secret], timeout=6 * 3600)
def train_h100(model: str, run: str, max_steps: int = -1, rows: str = TRAIN_ROWS) -> None:
    """Runs fla's gated delta-rule backward in torch (halo/kernels/gated_delta_backward.py)."""
    _train(model, run, max_steps, rows)


@app.function(image=vllm_image, gpu="H100", volumes={ROOT: volume}, secrets=[hf_secret], timeout=3 * 3600)
def score(
    model: str,
    name: str,
    adapter: str = "",
    rows: str = "bard/rows/eval.jsonl",
    limit: int = 0,
    free: bool = False,
    answer_prefix: str = "",
    processor_kwargs: str = "",
) -> None:
    volume.reload()
    command = [
        "python", "-m", "hoops.eval", "--model", model, "--rows", f"{ROOT}/{rows}",
        "--out", f"{ROOT}/results/{name}.json",
    ]  # fmt: skip
    if adapter:
        command += ["--adapter", f"{ROOT}/checkpoints/{adapter}"]
    if limit:
        command += ["--limit", str(limit)]
    if free:
        command.append("--free")
    if answer_prefix:
        command.append(f"--answer-prefix={answer_prefix}")
    if processor_kwargs:
        command.append(f"--processor-kwargs={processor_kwargs}")
    _run(command, ROOT / "logs" / "score" / f"{name}.log")


@app.function(image=vllm_image, gpu="H100", volumes={ROOT: volume}, secrets=[hf_secret], timeout=3 * 3600)
def guard(model: str, name: str, adapter: str = "") -> None:
    """General-skills guard (MMLU-Pro, MMStar, IFEval) for the base model and, given one, the adapter beside it."""
    volume.reload()
    command = ["python", "-m", "hoops.guard", "--model", model, "--out", f"{ROOT}/results/{name}.json"]
    if adapter:
        command += ["--adapter", f"{ROOT}/checkpoints/{adapter}"]
    _run(command, ROOT / "logs" / "guard" / f"{name}.log")


@app.function(image=teacher_image, gpu="H100", volumes={ROOT: volume}, secrets=[hf_secret], timeout=12 * 3600)
def teacher(games: str, limit: int = 0, name: str = "labels") -> None:
    """Space-separated games, whose rows must be built first (the build downloads their clips)."""
    volume.reload()
    command = [
        "python", "-m", "hoops.teacher", "--root", f"{ROOT}/bard", "--out", f"{ROOT}/teacher/{name}.jsonl",
        "--games", *games.split(),
    ]  # fmt: skip
    if limit:
        command += ["--limit", str(limit)]
    _run(command, ROOT / "logs" / "teacher" / f"{name}.log")
