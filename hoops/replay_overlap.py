"""Find replay questions that repeat a guard question: every MMLU-Pro, MMStar and IFEval question, not only the sampled.

    python -m hoops.replay_overlap

Prints each drawn replay question that shares a run of ``RUN_WORDS`` words with a guard question, and exits 1 if one of
them is missing from ``EXCLUDED``. A guard question planted among the replay questions must be found, or it raises.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from hoops import replay_items
from hoops.guard_items import IFEVAL, MMLU_PRO, MMSTAR
from hoops.replay_items import SOURCES, prompts

RUN_WORDS = 8
SEED = 0


def word_runs(text: str) -> set[str]:
    """Every run of ``RUN_WORDS`` words in ``text``, case and punctuation dropped; a shorter text is one run."""
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return {" ".join(words[i : i + RUN_WORDS]) for i in range(max(1, len(words) - RUN_WORDS + 1))}


def repeated(questions: dict[Any, str], guard: list[str]) -> list[Any]:
    """The keys of ``questions`` that share a word run with any of ``guard``."""
    seen = set().union(*map(word_runs, guard))
    return [key for key, text in questions.items() if word_runs(text) & seen]


def _fetch(repo: str, revision: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


def _rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    return [{**json.loads(line), "index": index} for index, line in enumerate(path.read_text().splitlines())]


def main() -> None:
    guard = [row["question"] for source in (MMLU_PRO, MMSTAR) for row in _rows(_fetch(*source))]
    guard += [row["prompt"] for row in _rows(_fetch(*IFEVAL))]
    excluded, replay_items.EXCLUDED = replay_items.EXCLUDED, {}
    questions = {
        (name, item["id"]): item["prompt"]
        for name, source in SOURCES.items()
        for item in prompts(name, _rows(_fetch(source.repo, source.revision, source.filename)), SEED)
    }
    planted = ("planted", 0)
    found = repeated({**questions, planted: f"Consider this. {guard[0]}"}, guard)
    if planted not in found:
        raise RuntimeError("the planted guard question was not found")
    found.remove(planted)
    for name, key in found:
        sys.stdout.write(f"{name}\t{key}\t{questions[name, key][:100]!r}\n")
    missing = [(name, key) for name, key in found if key not in excluded.get(name, ())]
    sys.stdout.write(
        f"{len(questions)} replay questions, {len(found)} repeat a guard question, {len(missing)} not excluded\n"
    )
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
