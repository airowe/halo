import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hoops import build_rows
from hoops.bard import Action, Clip, load_split
from hoops.layouts import LAYOUTS

N_FRAMES = 555
SHOT = Action("8", "2PT Shot", True, None, None, "white")
GAMES = {split: sorted(getattr(load_split(), f"{split}_games"))[0] for split in ("train", "dev", "eval")}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A BARD of one clip per split whose videos are never decoded; with the frames each ffmpeg pass was asked for."""
    clips = [Clip(f"{game}/1.mp4", (SHOT,)) for game in GAMES.values()]
    decoded = []

    def extract(video, indices, size, out_dir):
        decoded.append(indices)
        return [out_dir / f"{index}.jpg" for index in indices]

    monkeypatch.setattr(build_rows, "_download", lambda filename, root: root / filename)
    monkeypatch.setattr(build_rows, "load_clips", lambda path: clips)
    monkeypatch.setattr(build_rows, "probe_video", lambda video: (N_FRAMES, 1280, 720))
    monkeypatch.setattr(build_rows, "extract_frames", extract)
    return tmp_path, decoded


def _rows(root, layout, name):
    return [json.loads(line) for line in (root / "rows" / layout / f"{name}.jsonl").read_text().splitlines()]


def test_each_layout_gets_its_own_rows_over_one_decode(root):
    path, decoded = root
    names = ["even8", "late12"]
    build_rows.build(path, [GAMES["train"]], names, limit=None, workers=1)
    wanted = {name: LAYOUTS[name].indices(N_FRAMES) for name in names}
    assert decoded == [tuple(sorted({*wanted["even8"], *wanted["late12"]}))]
    for name in names:
        for row in _rows(path, name, GAMES["train"]):
            assert row["layout"] == name
            assert tuple(row["frame_indices"]) == wanted[name]
            assert [image.split("/")[-1] for image in row["images"]] == [f"{index}.jpg" for index in wanted[name]]


@pytest.mark.parametrize("discard", [True, False])
def test_a_video_is_deleted_once_its_frames_are_cut_only_when_asked(root, discard):
    path, _ = root
    video = path / GAMES["dev"] / "1.mp4"
    video.parent.mkdir(parents=True)
    video.write_text("video")
    build_rows.build(path, [GAMES["dev"]], ["even8"], limit=None, workers=1, discard_videos=discard)
    assert video.exists() != discard
    assert _rows(path, "even8", GAMES["dev"])


def test_merge_joins_each_layout_per_split(root):
    path, _ = root
    build_rows.build(path, list(GAMES.values()), ["even8", "late15"], limit=None, workers=1)
    build_rows.merge(path)
    for layout in ("even8", "late15"):
        for split, game in GAMES.items():
            rows = _rows(path, layout, split)
            assert {(row["layout"], row["split"], row["game"]) for row in rows} == {(layout, split, game)}
            references = (path / "references" / layout / f"{split}.jsonl").read_text()
            assert len(references.splitlines()) == len(rows)
            assert all("images" not in json.loads(line) for line in references.splitlines())


@pytest.mark.parametrize(("failures", "recovers"), [(2, True), (3, False)])
def test_a_failed_download_is_tried_three_times(monkeypatch, failures, recovers):
    calls = []

    def flaky(clip, root, layouts, discard_video):
        calls.append(clip)
        if len(calls) <= failures:
            raise OSError("connection reset")
        return ["row"]

    monkeypatch.setattr(build_rows, "_clip_rows", flaky)
    monkeypatch.setattr(build_rows, "RETRY_SECONDS", 0)
    clip = SimpleNamespace(clip_id="game/1")
    if recovers:
        assert build_rows._clip_rows_retrying(clip, Path(), [], False) == ["row"]
    else:
        with pytest.raises(OSError, match="connection reset"):
            build_rows._clip_rows_retrying(clip, Path(), [], False)
    assert len(calls) == 3
