"""A run's own copy of the training recipe: Halo overrides no list field on the command line, so the row file is
written into the text."""

import re
from pathlib import Path

RECIPE = Path("examples/sft/qwen3_5/qwen3.5-bard-lora.yaml")
_DATASET = re.compile(r"^dataset:\n- (\S+)\n(?!- )", re.MULTILINE)


def recipe_on(text: str, rows: Path) -> str:
    """``text`` with ``rows`` as its one dataset; raises if the recipe names none or several."""
    if len(_DATASET.findall(text)) != 1:
        raise ValueError("the recipe does not name exactly one row file under `dataset:`")
    return _DATASET.sub(lambda _: f"dataset:\n- {rows}\n", text)
