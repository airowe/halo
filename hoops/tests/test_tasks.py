import pytest

from hoops.bard import Action, Clip
from hoops.tasks import ACTOR, EVENT, RESULT, TASKS, chat_messages

GAME = "bkn-vs-det-0022400861"


def _action(action, result=None, player="8", color="white"):
    return Action(player, action, result, None, None, color)


def _clip(*actions):
    return Clip(f"{GAME}/1.mp4", actions)


MISSED_THREE = _action("3PT Shot", False)
MADE_TWO = _action("2PT Shot", True)
REBOUND = _action("Rebound", player="45", color="black")
FREE_THROW = _action("Free Throw", True)


def test_task_names_unique():
    assert len({task.name for task in TASKS}) == len(TASKS)


@pytest.mark.parametrize(
    ("actions", "answer"),
    [
        ((MISSED_THREE, REBOUND), "B,D"),
        ((REBOUND, MISSED_THREE), "B,D"),
        ((MADE_TWO, FREE_THROW, FREE_THROW), "A,C"),
    ],
)
def test_event_answer_is_sorted_letter_set(actions, answer):
    assert EVENT.label(_clip(*actions)) == answer


@pytest.mark.parametrize(
    ("actions", "answer"),
    [
        ((MISSED_THREE, REBOUND), "X"),
        ((MADE_TWO,), "M"),
        ((MISSED_THREE, REBOUND, MADE_TWO), None),
        ((MADE_TWO, FREE_THROW), None),
        ((REBOUND,), None),
    ],
)
def test_result_needs_exactly_one_field_goal_and_no_free_throw(actions, answer):
    assert RESULT.label(_clip(*actions)) == answer


@pytest.mark.parametrize(
    ("actions", "answer"),
    [((MADE_TWO,), "8 white"), ((REBOUND,), "45 black"), ((MISSED_THREE, REBOUND), None)],
)
def test_actor_only_on_single_action_clips(actions, answer):
    assert ACTOR.label(_clip(*actions)) == answer


def test_actor_prompt_names_the_action():
    assert "rebound" in ACTOR.prompt(_clip(REBOUND)).lower()


@pytest.mark.parametrize(
    ("task", "text", "parsed"),
    [
        (EVENT, "B,D", "B,D"),
        (EVENT, "D, B, B", "B,D"),
        (EVENT, "The answer is B", "B"),
        (EVENT, "none", None),
        (RESULT, "X", "X"),
        (RESULT, "M.", "M"),
        (RESULT, "made", None),
        (ACTOR, "23 White", "23 white"),
        (ACTOR, "#0 black", "0 black"),
        (ACTOR, "white", None),
    ],
)
def test_parse(task, text, parsed):
    assert task.parse(text) == parsed


def test_every_label_parses_to_itself():
    clips = [_clip(MISSED_THREE, REBOUND), _clip(MADE_TWO), _clip(REBOUND)]
    for task in TASKS:
        for clip in clips:
            answer = task.label(clip)
            if answer is not None:
                assert task.parse(answer) == answer


def test_chat_messages_put_placeholders_before_text():
    messages = chat_messages("Q?", "A", n_images=3)
    assert messages == [
        {"role": "user", "content": [{"type": "image"}] * 3 + [{"type": "text", "text": "Q?"}]},
        {"role": "assistant", "content": "A"},
    ]


def test_chat_messages_without_answer_is_a_prompt():
    assert [m["role"] for m in chat_messages("Q?", None, n_images=1)] == ["user"]
