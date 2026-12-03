"""Score a model, with or without a LoRA adapter, on built BARD rows with vLLM: greedy, thinking off, each answer held
to its task's ``answer_regex`` so neither model loses points on format (``--free`` lifts it, to report beside).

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
from vllm.sampling_params import StructuredOutputsParams

from hoops.chat import prefill_answer
from hoops.frames import MAX_PIXELS, load_rows
from hoops.score_mask import mask_score
from hoops.scoring import evaluate, rebound_rule
from hoops.tasks import TASKS_BY_NAME

logger = logging.getLogger(__name__)

MAX_MODEL_LEN = 8192
MAX_ANSWER_TOKENS = 32
MAX_LORA_RANK = 64
# Rows per vLLM call: a row's 15 decoded frames hold about 12 MB, so the whole eval set at once would hold ~55 GB.
CHUNK_ROWS = 512


def _conversation(row: dict, frames: list[Image.Image]) -> list[dict]:
    """The row's user turn, its placeholders filled with its frames in order; the answer turn dropped."""
    frame = iter(frames)
    user = json.loads(row["messages"])[0]
    content = [
        {"type": "image_pil", "image_pil": next(frame)} if part["type"] == "image" else part
        for part in user["content"]
    ]
    return [{"role": "user", "content": content}]


def _sampling(task: str, *, free: bool) -> SamplingParams:
    regex = None if free else StructuredOutputsParams(regex=TASKS_BY_NAME[task].answer_regex)
    return SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, structured_outputs=regex)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="score only these tasks")
    parser.add_argument("--limit", type=int, help="first N rows, for a quick check")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mask-score", action="store_true", help="cover the score graphic, to see how far answers lean on it"
    )
    parser.add_argument("--free", action="store_true", help="decode without the answer patterns")
    parser.add_argument(
        "--answer-prefix",
        default="",
        help="text after the generation prompt, for a model that opens each answer with a channel header: the answer "
        "pattern would otherwise hold the header itself (Muse Glimmer: ' to=user<|message|>')",
    )
    parser.add_argument(
        "--processor-kwargs",
        type=json.loads,
        default={"max_pixels": MAX_PIXELS},
        help="JSON image-processor settings; the engine reserves memory for the largest image they allow "
        "(Muse Glimmer takes none: '{}')",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    rows = [row for row in rows if not args.tasks or row["task"] in args.tasks][: args.limit]
    llm = LLM(
        model=args.model,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": max(len(row["images"]) for row in rows)},
        mm_processor_kwargs=args.processor_kwargs,
        enable_lora=args.adapter is not None,
        max_lora_rank=MAX_LORA_RANK,
        seed=args.seed,
    )
    logger.info("engine ready")
    chat_template = prefill_answer(llm.get_tokenizer().get_chat_template(), args.answer_prefix)
    lora = LoRARequest("adapter", 1, str(args.adapter)) if args.adapter else None
    texts = []
    for start in range(0, len(rows), CHUNK_ROWS):
        chunk = rows[start : start + CHUNK_ROWS]
        frames = load_rows([row["images"] for row in chunk])
        if args.mask_score:
            frames = [
                [mask_score(frame, row["game"]) for frame in row_frames]
                for row, row_frames in zip(chunk, frames, strict=True)
            ]
        outputs = llm.chat(
            [_conversation(row, row_frames) for row, row_frames in zip(chunk, frames, strict=True)],
            [_sampling(row["task"], free=args.free) for row in chunk],
            chat_template=chat_template,
            chat_template_kwargs={"enable_thinking": False},
            lora_request=lora,
            use_tqdm=False,
        )
        texts.extend(output.outputs[0].text for output in outputs)
        logger.info("%d / %d rows generated", len(texts), len(rows))

    report = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "rows": str(args.rows),
        "seed": args.seed,
        "decoding": "free" if args.free else "answer_regex",
        "answer_prefix": args.answer_prefix,
        "score_masked": args.mask_score,
        "tasks": evaluate(rows, texts),
        "rebound_rule": rebound_rule(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    with args.out.with_suffix(".outputs.jsonl").open("w") as handle:
        for row, text in zip(rows, texts, strict=True):
            kept = {key: row[key] for key in ("clip", "task", "answer", "stratum")}
            handle.write(json.dumps({**kept, "output": text}))
            handle.write("\n")
    logger.info("%s", json.dumps(report["tasks"], indent=2))
    logger.info("report and outputs written")


if __name__ == "__main__":
    main()
