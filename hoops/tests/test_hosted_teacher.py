import io
import json
import urllib.error

import pytest

from hoops.hosted_teacher import (
    MAX_TRIES,
    ask,
    clips_to_run,
    label_of,
    request_body,
)
from hoops.tasks import TEACHER_QUESTIONS

CATCH = TEACHER_QUESTIONS["catch"]
MODEL = "some/model"
JPEGS = [b"first", b"second"]


def _reply(content='{"answer": "A"}', finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}], "usage": {"prompt_tokens": 7}}


def _http_error(code):
    return urllib.error.HTTPError("https://host", code, "no", {}, io.BytesIO(b"why it failed"))


class _Server:
    """Answers each call with the next outcome, raising the ones that are errors."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return io.BytesIO(json.dumps(outcome).encode())


def test_request_shows_the_frames_in_order_before_the_question():
    body = request_body(MODEL, JPEGS, 9.6, CATCH, "none")
    *images, text = body["messages"][0]["content"]
    assert [part["image_url"]["url"] for part in images] == [
        "data:image/jpeg;base64,Zmlyc3Q=",
        "data:image/jpeg;base64,c2Vjb25k",
    ]
    assert text["text"].startswith("These are 2 frames, in order, evenly spaced over a 9.6-second")
    assert text["text"].endswith(CATCH.text)
    assert (body["model"], body["reasoning_effort"], body["temperature"]) == (MODEL, "none", 0)


@pytest.mark.parametrize("question", TEACHER_QUESTIONS.values(), ids=lambda q: q.name)
def test_request_holds_the_answer_to_the_questions_letters(question):
    schema = request_body(MODEL, JPEGS, 9.6, question, "none")["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["answer"]["enum"] == list(question.classes)
    assert schema["required"] == ["answer"]


def test_both_questions_share_their_frames_as_a_prefix_the_host_can_cache():
    parts = [request_body(MODEL, JPEGS, 9.6, q, "none")["messages"][0]["content"] for q in TEACHER_QUESTIONS.values()]
    assert parts[0][:-1] == parts[1][:-1]


@pytest.mark.parametrize(
    ("output", "label"),
    [('{"answer": "A"}', "A"), ('{ "answer": "B" }\n', "B"), ('{"answer": "C"}', None), ("A", None), ("", None)],
)
def test_a_label_is_the_answer_field_when_it_is_one_of_the_letters(output, label):
    assert label_of(_reply(output), CATCH) == label


def test_an_answer_cut_by_the_token_limit_has_no_label():
    assert label_of(_reply(finish="length"), CATCH) is None


def test_a_reply_with_no_content_has_no_label():
    assert label_of(_reply(None), CATCH) is None


def test_ask_retries_a_busy_host_and_returns_its_reply():
    server, waits = _Server(_http_error(429), _http_error(529), _reply("B")), []
    assert ask({"x": 1}, "key", opener=server, sleep=waits.append) == _reply("B")
    assert len(waits) == 2
    assert waits[1] > waits[0] > 0
    assert server.requests[0].get_header("Authorization") == "Bearer key"
    assert json.loads(server.requests[2].data) == {"x": 1}


def test_ask_gives_up_after_its_last_try():
    server = _Server(*[_http_error(429)] * MAX_TRIES)
    with pytest.raises(RuntimeError, match="429.*why it failed"):
        ask({}, "key", opener=server, sleep=lambda _: None)
    assert not server.outcomes


def test_ask_raises_at_once_on_a_refused_request():
    server = _Server(_http_error(401), _reply())
    with pytest.raises(RuntimeError, match="401.*why it failed"):
        ask({}, "key", opener=server, sleep=lambda _: None)
    assert len(server.requests) == 1


def test_a_rerun_skips_the_clips_already_written(tmp_path):
    out = tmp_path / "labels.jsonl"
    assert clips_to_run(["g/1", "g/2"], out, MODEL, "none") == ["g/1", "g/2"]
    out.write_text(json.dumps({"clip": "g/1", "teacher": MODEL, "reasoning_effort": "none"}) + "\n")
    assert clips_to_run(["g/1", "g/2"], out, MODEL, "none") == ["g/2"]


def test_a_rerun_refuses_another_settings_file(tmp_path):
    out = tmp_path / "labels.jsonl"
    out.write_text(json.dumps({"clip": "g/1", "teacher": MODEL, "reasoning_effort": "none"}) + "\n")
    with pytest.raises(ValueError, match="high"):
        clips_to_run(["g/2"], out, MODEL, "high")
