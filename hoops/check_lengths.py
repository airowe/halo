"""Count each built row's tokens the way Halo's VLM collator does, and fail if any passes the recipe's ``max_length``.

    python -m hoops.check_lengths --recipe examples/sft/qwen3_5/qwen3.5-bard-lora.yaml --rows train.jsonl

Runs in the Halo image (it calls Halo's own render and processor). Writes nothing; logs the longest row.
"""

import argparse
import json
import logging
from pathlib import Path

import yaml
from transformers import AutoProcessor

from halo.data.vlm_render import apply_image_pixel_bounds, render_vlm_training_text, run_vlm_processor
from hoops.frames import load_rows
from hoops.lengths import over_length

logger = logging.getLogger(__name__)

CHUNK_ROWS = 512


def _row_id(row: dict) -> str:
    return f"{row['clip']}:{row['task']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--rows", type=Path, nargs="+", required=True)
    parser.add_argument("--model", help="override the recipe's model_name_or_path")
    parser.add_argument("--shard", type=int, default=0, help="check only every ``shards``-th row, from this offset")
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    recipe = yaml.safe_load(args.recipe.read_text())
    processor = AutoProcessor.from_pretrained(args.model or recipe["model_name_or_path"])
    apply_image_pixel_bounds(processor, recipe.get("min_pixels"), recipe.get("max_pixels"))
    tokenizer = processor.tokenizer
    eos_token_ids = frozenset({tokenizer.convert_tokens_to_ids(recipe["eos_token"])})

    rows = [json.loads(line) for path in args.rows for line in path.read_text().splitlines()]
    rows = rows[args.shard :: args.shards]
    counts = {}
    for start in range(0, len(rows), CHUNK_ROWS):
        chunk = rows[start : start + CHUNK_ROWS]
        for row, images in zip(chunk, load_rows([row["images"] for row in chunk]), strict=True):
            text = render_vlm_training_text(processor, tokenizer, json.loads(row["messages"]), eos_token_ids)
            counts[_row_id(row)] = int(run_vlm_processor(processor, [text], [images])["input_ids"].shape[-1])
        logger.info("%d / %d rows counted", len(counts), len(rows))
    longest = max(counts, key=counts.get)
    logger.info(
        "%d rows; longest %s at %d tokens; max_length %d", len(counts), longest, counts[longest], recipe["max_length"]
    )
    if refused := over_length(counts, recipe["max_length"]):
        raise SystemExit(f"{len(refused)} rows over max_length={recipe['max_length']}: {refused[:20]}")


if __name__ == "__main__":
    main()
