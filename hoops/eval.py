"""Score a model, with or without a LoRA adapter, on built BARD rows with vLLM: greedy, thinking off.

    python -m hoops.eval --model Qwen/Qwen3.5-9B --rows /mnt/halo/bard/rows/eval.jsonl --out results/qwen3.5-9b.json
    python -m hoops.eval --model Qwen/Qwen3.5-9B --adapter /mnt/halo/checkpoints/run --rows ... --out ...

Writes the per-task report to ``--out`` and every row's raw output beside it (``<out>.outputs.jsonl``).
"""

import argparse
import json
import logging
from pathlib import Path

from PIL import Image
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from hoops.frames import FRAMES_PER_ROW, MAX_PIXELS
from hoops.scoring import evaluate

logger = logging.getLogger(__name__)

MAX_MODEL_LEN = 8192
MAX_ANSWER_TOKENS = 32
MAX_LORA_RANK = 64


def _conversation(row: dict) -> list[dict]:
    """The row's user turn, its placeholders filled with its frames in order; the answer turn dropped."""
    frames = iter(row["images"])
    user = json.loads(row["messages"])[0]
    content = [
        {"type": "image_pil", "image_pil": Image.open(next(frames)).convert("RGB")}
        if part["type"] == "image"
        else part
        for part in user["content"]
    ]
    return [{"role": "user", "content": content}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="score only these tasks")
    parser.add_argument("--limit", type=int, help="first N rows, for a quick check")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    rows = [row for row in rows if not args.tasks or row["task"] in args.tasks][: args.limit]
    llm = LLM(
        model=args.model,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": FRAMES_PER_ROW},
        mm_processor_kwargs={"max_pixels": MAX_PIXELS},
        enable_lora=args.adapter is not None,
        max_lora_rank=MAX_LORA_RANK,
        seed=args.seed,
    )
    lora = LoRARequest("adapter", 1, str(args.adapter)) if args.adapter else None
    outputs = llm.chat(
        [_conversation(row) for row in rows],
        SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS),
        chat_template_kwargs={"enable_thinking": False},
        lora_request=lora,
    )
    texts = [output.outputs[0].text for output in outputs]

    report = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "rows": str(args.rows),
        "seed": args.seed,
        "tasks": evaluate(rows, texts),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    with args.out.with_suffix(".outputs.jsonl").open("w") as handle:
        for row, text in zip(rows, texts, strict=True):
            handle.write(
                json.dumps({"clip": row["clip"], "task": row["task"], "answer": row["answer"], "output": text})
            )
            handle.write("\n")
    logger.info("%s", json.dumps(report["tasks"], indent=2))


if __name__ == "__main__":
    main()
