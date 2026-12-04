"""Answer the replay questions with the base model, greedy and thinking off as the guard is.

    python -m hoops.replay --model Qwen/Qwen3.5-9B --out /work/replay/Qwen3.5-9B.jsonl

Writes one training row per answer the model finished inside the token limit.
"""

import argparse
import collections
import json
import logging
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from vllm import LLM, SamplingParams

from hoops.replay_items import SOURCES, Source, prompts, replay_row, usable_answer
from hoops.tasks import chat_messages

logger = logging.getLogger(__name__)

MAX_MODEL_LEN = 8192
MAX_ANSWER_TOKENS = 1024
MIN_KEPT_SHARE = 0.75


def _rows(source: Source) -> list[dict[str, Any]]:
    path = Path(hf_hub_download(source.repo, source.filename, repo_type="dataset", revision=source.revision))
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    return [{**json.loads(line), "index": index} for index, line in enumerate(path.read_text().splitlines())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    items = [item for name, source in SOURCES.items() for item in prompts(name, _rows(source), args.seed)]
    llm = LLM(model=args.model, max_model_len=MAX_MODEL_LEN, seed=args.seed)
    outputs = llm.chat(
        [chat_messages(item["prompt"], None, n_images=0) for item in items],
        SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS),
        chat_template_kwargs={"enable_thinking": False},
    )
    answers = [usable_answer(output.outputs[0].text, output.outputs[0].finish_reason) for output in outputs]
    rows = [replay_row(item, answer) for item, answer in zip(items, answers, strict=True) if answer]
    kept = collections.Counter(row["source"] for row in rows)
    logger.info("REPLAY_ROWS %d of %d questions %s", len(rows), len(items), dict(kept))
    if len(rows) < MIN_KEPT_SHARE * len(items):
        raise SystemExit(f"the model finished only {len(rows)} of {len(items)} answers in {MAX_ANSWER_TOKENS} tokens")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
