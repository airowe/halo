import io
import json

import pytest
from PIL import Image

from hoops import hosted_eval
from hoops.score_mask import FILL, FRAME_SIZE, SCORE_BOXES

GAME = sorted(SCORE_BOXES)[0]
MILLION = 1_000_000


def make_row(clip, task, answer, images, stratum=None):
    user = {"role": "user", "content": [{"type": "image"}] * len(images) + [{"type": "text", "text": f"{task}?"}]}
    messages = json.dumps([user, {"role": "assistant", "content": answer}])
    return {
        "clip": clip, "task": task, "answer": answer, "stratum": stratum, "game": GAME, "images": images,
        "messages": messages,
    }  # fmt: skip


@pytest.fixture
def rows(tmp_path):
    for number in range(2):
        path = tmp_path / "bard" / "frames" / GAME / f"{number}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", FRAME_SIZE, (200, 30, 30)).save(path)
    images = [f"/work/bard/frames/{GAME}/{number}.jpg" for number in range(2)]
    return [
        make_row("g/1", "result", "M", images, "made"),
        make_row("g/2", "result", "X", images, "missed_rebound"),
        make_row("g/3", "result", "X", images, "missed_no_rebound"),
    ]


def reply(text, prompt=1000, cached=0, completion=100):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": usage}


def test_the_request_holds_the_frames_and_the_question_but_not_the_answer(rows, tmp_path):
    body = hosted_eval.request_body(rows[0], tmp_path / "bard", masked=False, effort="minimal")
    (message,) = body["messages"]
    assert [part["type"] for part in message["content"]] == ["image_url", "image_url", "text"]
    assert message["content"][-1]["text"] == "result?"
    assert body["reasoning_effort"] == "minimal"


@pytest.mark.parametrize("masked", [True, False])
def test_the_score_graphic_is_covered_only_when_asked(rows, tmp_path, masked):
    (data,) = hosted_eval.frame_bytes({**rows[0], "images": rows[0]["images"][:1]}, tmp_path / "bard", masked=masked)
    left, top, right, bottom = SCORE_BOXES[GAME][0]
    pixel = Image.open(io.BytesIO(data)).convert("RGB").getpixel(((left + right) // 2, (top + bottom) // 2))
    assert (max(abs(a - b) for a, b in zip(pixel, FILL, strict=True)) < 10) == masked


def test_cached_tokens_are_charged_at_their_own_price():
    usage = reply("M", prompt=3 * MILLION, cached=MILLION, completion=MILLION)["usage"]
    assert hosted_eval.cost_usd(usage) == pytest.approx(2 * 4.00 + 0.20 + 20.00)


def test_a_stopped_run_goes_on_without_asking_again(rows, tmp_path):
    out, asked = tmp_path / "out.jsonl", []

    def answer(body):
        asked.append(body)
        return reply("M")

    hosted_eval.run(rows[:2], tmp_path / "bard", out, answer, masked=True, effort="low", max_usd=1.0, workers=1)
    hosted_eval.run(rows, tmp_path / "bard", out, answer, masked=True, effort="low", max_usd=1.0, workers=1)
    assert len(asked) == 3
    assert [json.loads(line)["clip"] for line in out.read_text().splitlines()] == ["g/1", "g/2", "g/3"]


def test_a_run_never_mixes_settings_in_one_file(rows, tmp_path):
    out = tmp_path / "out.jsonl"
    hosted_eval.run(
        rows[:1], tmp_path / "bard", out, lambda body: reply("M"), masked=True, effort="low", max_usd=1.0, workers=1
    )
    with pytest.raises(ValueError, match="its own file"):
        hosted_eval.run(
            rows, tmp_path / "bard", out, lambda body: reply("M"), masked=False, effort="low", max_usd=1.0, workers=1
        )


def test_the_run_stops_at_the_spending_limit_and_counts_what_an_earlier_run_spent(rows, tmp_path):
    out = tmp_path / "out.jsonl"
    settings = {"masked": True, "effort": "low", "max_usd": 30.0, "workers": 1}
    with pytest.raises(SystemExit, match="limit"):
        hosted_eval.run(rows, tmp_path / "bard", out, lambda body: reply("M", completion=MILLION), **settings)
    assert len(out.read_text().splitlines()) == 2
    with pytest.raises(SystemExit, match="limit"):
        hosted_eval.run(rows, tmp_path / "bard", out, lambda body: pytest.fail("asked past the limit"), **settings)


def test_a_reply_without_text_is_an_unparsed_answer(rows, tmp_path):
    out = tmp_path / "out.jsonl"
    hosted_eval.run(
        rows[:1], tmp_path / "bard", out, lambda body: reply(None), masked=True, effort="low", max_usd=1.0, workers=1
    )
    assert json.loads(out.read_text())["output"] == ""
