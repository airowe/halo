"""Run Halo's own image map over a recipe's rows on a CPU machine, so the training run finds the result in
``HF_DATASETS_CACHE`` instead of decoding every frame while a GPU waits.

    python -m hoops.prepare_rows --recipe examples/sft/qwen3_5/qwen3.5-bard-lora.yaml

Runs in the Halo image the training run uses: the cache is keyed on Halo's source, the recipe's data fields and the row
file. The training run still repeats the text-length filter, which decodes no frame. Logs the cache files written.
"""

import argparse
import dataclasses
import logging
from pathlib import Path

import yaml
from transformers import AutoConfig, AutoProcessor

from halo.configs.sft import SFTScriptArguments
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import DATASET_NUM_PROC, datasets_cache_dir
from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import resolve_eos_token_ids

logger = logging.getLogger(__name__)


def _cache_files() -> set[str]:
    return {path.name for path in Path(datasets_cache_dir()).glob("cache-*.arrow")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    recipe = yaml.safe_load(options.recipe.read_text())
    fields = {field.name for field in dataclasses.fields(SFTScriptArguments) if field.init}
    args = SFTScriptArguments(**{key: value for key, value in recipe.items() if key in fields})
    model = recipe["model_name_or_path"]
    processor = AutoProcessor.from_pretrained(model)
    tokenizer = processor.tokenizer
    tokenizer.pad_token, tokenizer.eos_token = recipe["pad_token"], recipe["eos_token"]

    before = _cache_files()
    rows, _ = load_datasets_auto(
        args.dataset,
        args.test_size,
        args.dataset_ratio,
        conversation_field=args.conversation_field,
        template_columns=template_column_kwargs(args),
    )
    prepared = prepare_vlm_dataset(
        rows,
        args,
        processor,
        tokenizer,
        recipe["max_length"],
        DATASET_NUM_PROC,
        # Qwen3.5 ships no generation config.
        eos_token_ids=resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model)),
        # Part of the cache key: scripts/training/sft.py's own.
        desc="Processing train/eval dataset",
    )
    written = sorted(_cache_files() - before)
    logger.info("prepared %s", {name: len(split) for name, split in prepared.items()})
    logger.info("CACHE_FILES_WRITTEN %d %s", len(written), sorted({name[:14] for name in written}))


if __name__ == "__main__":
    main()
