"""General-skills guard: score the base model and an adapter on the same fixed MMLU-Pro, MMStar and IFEval items.

    python -m hoops.guard --model Qwen/Qwen3.5-9B --adapter /mnt/halo/checkpoints/run --out results/guard.json

One vLLM engine serves both, greedy and thinking off as the BARD eval is. Choice answers are held to their option
letters; IFEval answers are free and scored by lm-eval's checker, prompt-level strict and loose.
"""

import argparse
import io
import json
import logging
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from lm_eval.tasks.ifeval.utils import (
    InputExample,
    test_instruction_following_loose,
    test_instruction_following_strict,
)
from PIL import Image
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.sampling_params import StructuredOutputsParams

from hoops.guard_items import choice_correct, choice_regex, mmlu_pro_prompt, mmstar_prompt, paired_change, sample

logger = logging.getLogger(__name__)

MMLU_PRO = ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet")
MMSTAR = ("Lin-Chen/MMStar", "bc98d668301da7b14f648724866e57302778ab27", "mmstar.parquet")
IFEVAL = ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl")
CHOICE_ITEMS = 500
SAMPLE_SEED = 0
MAX_MODEL_LEN = 8192
MAX_LORA_RANK = 64
IFEVAL_MAX_TOKENS = 1280
RESAMPLES = 2000


def _fetch(source: tuple[str, str, str]) -> Path:
    repo, revision, filename = source
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))


def _user(text: str, image: Image.Image | None = None) -> list[dict]:
    content = [{"type": "image_pil", "image_pil": image}] if image is not None else []
    return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]


def _choice_params(n_options: int) -> SamplingParams:
    regex = StructuredOutputsParams(regex=choice_regex(n_options))
    return SamplingParams(temperature=0.0, max_tokens=4, structured_outputs=regex)


def _generate(llm: LLM, conversations: list, params: list[SamplingParams], lora: LoRARequest | None) -> list[str]:
    outputs = llm.chat(conversations, params, chat_template_kwargs={"enable_thinking": False}, lora_request=lora)
    return [output.outputs[0].text for output in outputs]


def _score_model(llm: LLM, lora: LoRARequest | None) -> dict[str, list[bool]]:
    """Whether each item was answered right, per benchmark."""
    mmlu = sample(pq.read_table(_fetch(MMLU_PRO)).to_pylist(), CHOICE_ITEMS, SAMPLE_SEED, key="question_id")
    mmstar = sample(pq.read_table(_fetch(MMSTAR)).to_pylist(), CHOICE_ITEMS, SAMPLE_SEED, key="index")
    ifeval = [json.loads(line) for line in _fetch(IFEVAL).read_text().splitlines()]

    mmlu_out = _generate(
        llm, [_user(mmlu_pro_prompt(row)) for row in mmlu], [_choice_params(len(row["options"])) for row in mmlu], lora
    )
    mmstar_out = _generate(
        llm,
        [_user(mmstar_prompt(row), Image.open(io.BytesIO(row["image"])).convert("RGB")) for row in mmstar],
        [_choice_params(4)] * len(mmstar),
        lora,
    )
    ifeval_out = _generate(
        llm,
        [_user(row["prompt"]) for row in ifeval],
        [SamplingParams(temperature=0.0, max_tokens=IFEVAL_MAX_TOKENS)] * len(ifeval),
        lora,
    )
    examples = [InputExample(row["key"], row["instruction_id_list"], row["prompt"], row["kwargs"]) for row in ifeval]
    strict = [
        test_instruction_following_strict(ex, out).follow_all_instructions
        for ex, out in zip(examples, ifeval_out, strict=True)
    ]
    loose = [
        test_instruction_following_loose(ex, out).follow_all_instructions
        for ex, out in zip(examples, ifeval_out, strict=True)
    ]
    return {
        "mmlu_pro": choice_correct([row["answer"] for row in mmlu], mmlu_out),
        "mmstar": choice_correct([row["answer"] for row in mmstar], mmstar_out),
        "ifeval_strict": strict,
        "ifeval_loose": loose,
    }


def _means(items: dict[str, list[bool]]) -> dict[str, float]:
    return {key: sum(correct) / len(correct) for key, correct in items.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    llm = LLM(
        model=args.model,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": 1},
        enable_lora=args.adapter is not None,
        max_lora_rank=MAX_LORA_RANK,
        seed=args.seed,
    )
    report = {"model": args.model, "adapter": str(args.adapter) if args.adapter else None, "seed": args.seed}
    base = _score_model(llm, None)
    report["base"] = _means(base)
    if args.adapter:
        adapter = _score_model(llm, LoRARequest("adapter", 1, str(args.adapter)))
        report["adapter_scores"] = _means(adapter)
        report["change"] = {key: paired_change(base[key], adapter[key], RESAMPLES, args.seed) for key in base}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
