"""Ask a hosted open-weight vision model the teacher questions about BARD shot clips, over Baseten's model API.

    uv run --no-project --env-file .env --with pillow python -m hoops.hosted_teacher --videos <dir> --out <labels.jsonl>

Reads ``BASETEN_API_KEY`` and runs the 50 training clips of ``shot_clips.json``, whose videos ``--videos`` holds as
``<game>__<n>.mp4``. Clips already in ``--out`` are skipped, so a run resumes where it stopped.
"""

import argparse
import base64
import json
import logging
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from hoops.frames import extract_frames, fit_size, probe_video, sample_indices
from hoops.gold_media import media_name
from hoops.shots import SHOT_CLIPS_PATH
from hoops.tasks import TEACHER_QUESTIONS, TeacherQuestion

ENDPOINT = "https://inference.baseten.co/v1/chat/completions"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B"
# About 4 a second on BARD's median 10-second clip, where a dribble takes about half a second.
FRAMES_PER_CLIP = 40
MAX_TOKENS = {"none": 64, "high": 8192}
MAX_TRIES = 8
FIRST_WAIT_S = 4.0
TIMEOUT_S = 300
BUSY_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})

logger = logging.getLogger(__name__)


def request_body(
    model: str, jpegs: Sequence[bytes], seconds: float, question: TeacherQuestion, effort: str
) -> dict[str, Any]:
    """The chat request: frames first, so a clip's second question repeats a prefix the host has cached."""
    images = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"}}
        for jpeg in jpegs
    ]
    intro = f"These are {len(jpegs)} frames, in order, evenly spaced over a {seconds:.1f}-second basketball broadcast clip."
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": list(question.classes)}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    return {
        "model": model,
        "messages": [{"role": "user", "content": [*images, {"type": "text", "text": f"{intro} {question.text}"}]}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS[effort],
        "reasoning_effort": effort,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": schema},
        },
    }


def label_of(reply: dict[str, Any], question: TeacherQuestion) -> str | None:
    """The reply's letter, or ``None`` for an answer that was cut short or breaks the requested format."""
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        return None
    try:
        answer = json.loads(choice["message"]["content"] or "")["answer"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return answer if answer in question.classes else None


def ask(
    body: dict[str, Any],
    key: str,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    endpoint: str = ENDPOINT,
) -> dict[str, Any]:
    """Post ``body`` and return the reply, waiting twice as long after each busy answer; raises on any other error."""
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python"},
    )
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with opener(request, timeout=TIMEOUT_S) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in BUSY_CODES or attempt == MAX_TRIES:
                detail = error.read().decode(errors="replace")[:500]
                raise RuntimeError(f"the host answered {error.code}: {detail}") from error
        sleep(FIRST_WAIT_S * 2 ** (attempt - 1))
    raise AssertionError("unreachable: the last try returns or raises")


def clips_to_run(clips: Sequence[str], out: Path, model: str, effort: str) -> list[str]:
    """``clips`` not yet in ``out``; raises if ``out`` holds another model's or effort's answers."""
    records = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    if others := {(r["teacher"], r["reasoning_effort"]) for r in records} - {(model, effort)}:
        raise ValueError(
            f"{out} holds answers from {sorted(others)}, not {(model, effort)}: give this run its own file"
        )
    done = {record["clip"] for record in records}
    return [clip for clip in clips if clip not in done]


def _clip_frames(video: Path) -> tuple[list[bytes], float]:
    """The clip's evenly spaced frames as JPEG bytes, and its length in seconds."""
    n_frames, width, height = probe_video(video)
    seconds = float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
            check=True, capture_output=True, text=True,
        ).stdout
    )  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        indices = sample_indices(n_frames, FRAMES_PER_CLIP)
        paths = extract_frames(video, indices, fit_size(width, height), Path(folder))
        return [path.read_bytes() for path in paths], seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--reasoning-effort", choices=sorted(MAX_TOKENS), default="none")
    parser.add_argument("--limit", type=int, help="first N clips, for a quick check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    key = os.environ["BASETEN_API_KEY"]
    clips = json.loads(SHOT_CLIPS_PATH.read_text())["clips"][: args.limit]
    todo = clips_to_run(clips, args.out, args.model, args.reasoning_effort)
    logger.info("%d clips chosen, %d to run", len(clips), len(todo))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as handle:
        for clip in todo:
            jpegs, seconds = _clip_frames(args.videos / media_name(clip))
            record = {"clip": clip, "teacher": args.model, "reasoning_effort": args.reasoning_effort}
            for question in TEACHER_QUESTIONS.values():
                reply = ask(request_body(args.model, jpegs, seconds, question, args.reasoning_effort), key)
                record[question.name] = {
                    "output": reply["choices"][0]["message"]["content"],
                    "label": label_of(reply, question),
                    "usage": reply["usage"],
                }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            logger.info("%s %s", clip, {name: record[name]["label"] for name in TEACHER_QUESTIONS})


if __name__ == "__main__":
    main()
