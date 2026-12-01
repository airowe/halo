"""Label BARD shot clips with NVIDIA's basketball model for the catch/dribble and contested/open questions.

    python -m hoops.teacher --root /mnt/halo/bard --out /mnt/halo/teacher/labels.jsonl --games <game> [--limit N]

The model watches each whole clip (its own sampling: 2 fps, at most 32 frames, with audio) through the
``video_inference.py`` that ships in its pinned snapshot. It was fine-tuned only on questions built from BARD's
own labels, so its catch and contest answers are zero-shot and must be checked against a hand-labelled set before
they train anything. Clips already in ``--out`` are skipped, so a run resumes where it stopped.
"""

import argparse
import importlib.util
import json
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from hoops.bard import LABELS_FILE, load_clips
from hoops.tasks import TEACHER_QUESTIONS, single_field_goal

TEACHER_REPO = "nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball"
TEACHER_REVISION = "632ddf0d709b0d3d550e2567a5745c067d8ee08f"
VIDEO_FPS = 2
MAX_VIDEO_FRAMES = 32
MAX_NEW_TOKENS = 16

logger = logging.getLogger(__name__)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the build_rows root holding bard/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--limit", type=int, help="first N shot clips per game")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    clips = [clip for clip in load_clips(args.root / "bard" / LABELS_FILE) if single_field_goal(clip)]
    chosen = [clip for game in args.games for clip in [c for c in clips if c.game == game][: args.limit]]
    done = {json.loads(line)["clip"] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    todo = [clip for clip in chosen if clip.clip_id not in done]
    logger.info(
        "%d shot clips chosen, %d already labelled, %d to run", len(chosen), len(chosen) - len(todo), len(todo)
    )

    snapshot = Path(snapshot_download(TEACHER_REPO, revision=TEACHER_REVISION))
    inference = _load_module(snapshot / "video_inference.py", "teacher_video_inference")
    video_io = inference.import_checkpoint_video_io(str(snapshot))
    model, processor = inference.load_model_and_processor(TEACHER_REPO, None, TEACHER_REVISION, True)
    inference.ensure_ffmpeg_on_path()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as handle:
        for clip in todo:
            video = args.root / "bard" / clip.path
            if not video.exists():
                raise FileNotFoundError(f"{video}: build the game's rows first, which downloads its clips")
            record = {"clip": clip.clip_id, "teacher": f"{TEACHER_REPO}@{TEACHER_REVISION}"}
            for question in TEACHER_QUESTIONS.values():
                output = inference.run_inference(
                    model, processor, video_io, str(video), question.text,
                    VIDEO_FPS, MAX_VIDEO_FRAMES, MAX_NEW_TOKENS, False, True, False,
                )  # fmt: skip
                record[question.name] = {"output": output, "label": question.parse(output)}
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            logger.info("%s %s", clip.clip_id, {q: record[q]["label"] for q in TEACHER_QUESTIONS})


if __name__ == "__main__":
    main()
