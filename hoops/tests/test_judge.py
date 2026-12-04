import json
from pathlib import Path

import pytest

from hoops import judge

MODEL = "org/base"


def _options(command: list[str]) -> dict[str, str]:
    return dict(zip(command, command[1:], strict=False))


def test_a_fresh_folder_gets_frames_cut_then_one_covered_scoring(tmp_path):
    build, merge, score = judge.commands(MODEL, None, seed=2, work=tmp_path, limit=None, visible=False, workers=4)
    assert build[2:4] == ["hoops.build_rows", "build"]
    assert _options(build)["--games"] == "eval"
    assert _options(build)["--layouts"] == judge.LAYOUT
    assert merge[2:4] == ["hoops.build_rows", "merge"]
    assert _options(build)["--root"] == _options(merge)["--root"]
    options = _options(score)
    assert score[2] == "hoops.eval"
    assert options["--model"] == MODEL
    assert options["--seed"] == "2"
    assert Path(options["--rows"]) == Path(_options(build)["--root"]) / "rows" / judge.LAYOUT / "eval.jsonl"
    assert "--mask-score" in score
    assert "--adapter" not in score


def test_frames_already_cut_are_not_cut_again(tmp_path):
    rows = judge.rows_file(tmp_path, None)
    rows.parent.mkdir(parents=True)
    rows.write_text("")
    (score,) = judge.commands(MODEL, None, seed=0, work=tmp_path, limit=None, visible=False, workers=4)
    assert score[2] == "hoops.eval"


def test_a_short_run_keeps_its_frames_apart_and_the_graphic_can_stay_visible(tmp_path):
    full = judge.rows_file(tmp_path, None)
    short = judge.rows_file(tmp_path, 5)
    assert full != short
    build, _, score = judge.commands(MODEL, None, seed=0, work=tmp_path, limit=5, visible=True, workers=4)
    assert _options(build)["--limit"] == "5"
    assert Path(_options(score)["--rows"]) == short
    assert "--mask-score" not in score


def test_an_adapter_folder_is_scored_as_it_is(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    *_, score = judge.commands(MODEL, adapter, seed=0, work=tmp_path, limit=None, visible=False, workers=4)
    assert _options(score)["--adapter"] == str(adapter)


def test_an_adapter_named_by_repository_is_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "snapshot_download", lambda repo: str(tmp_path / repo.replace("/", "--")))
    assert judge.adapter_folder("me/adapter") == tmp_path / "me--adapter"
    assert judge.adapter_folder(str(tmp_path)) == tmp_path
    assert judge.adapter_folder(None) is None


def test_the_headline_is_the_three_scores_and_their_mean(tmp_path):
    report = tmp_path / "report.json"
    outputs = [
        {"clip": "g/1", "task": "event", "answer": "A", "stratum": None, "output": "A"},
        {"clip": "g/1", "task": "result", "answer": "M", "stratum": "made", "output": "X"},
        {"clip": "g/1", "task": "actor", "answer": "23 white", "stratum": None, "output": "23 white"},
    ]
    report.with_suffix(".outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in outputs))
    headline = judge.headline_of(report)
    assert headline["actor"] == 1.0
    assert headline["result"] == 0.0
    assert headline["mean"] == pytest.approx((headline["event"] + 1.0) / 3)
