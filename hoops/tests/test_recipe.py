from pathlib import Path

import pytest
import yaml

from hoops.layouts import LAYOUTS
from hoops.recipe import RECIPE, recipe_on

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_the_row_file_changes(layout):
    text = (REPO / RECIPE).read_text()
    rows = Path("/work/bard/rows") / layout / "train.jsonl"
    before, after = yaml.safe_load(text), yaml.safe_load(recipe_on(text, rows))
    assert after.pop("dataset") == [str(rows)]
    before.pop("dataset")
    assert after == before


@pytest.mark.parametrize("text", ["model: x\n", "dataset:\n- a\n- b\nmodel: x\n"])
def test_a_recipe_without_exactly_one_row_file_is_refused(text):
    with pytest.raises(ValueError, match="exactly one row file"):
        recipe_on(text, Path("rows.jsonl"))


def test_a_stopped_run_can_resume_from_its_checkpoints():
    recipe = yaml.safe_load((REPO / RECIPE).read_text())
    assert recipe["save_only_model"] is False
