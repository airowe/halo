import re

import pytest

from hoops.bard import Action, Clip
from hoops.tasks import (
    ACTOR,
    CONTEST_DEFINITION,
    EVENT,
    HAND_TASKS,
    JERSEY_COLOURS,
    RESULT,
    TASKS,
    TEACHER_QUESTIONS,
    chat_messages,
    single_field_goal,
)

GAME = "bkn-vs-det-0022400861"


def _action(action, result=None, player="8", color="white"):
    return Action(player, action, result, None, None, color)


def _clip(*actions):
    return Clip(f"{GAME}/1.mp4", actions)


MISSED_THREE = _action("3PT Shot", False)
MADE_TWO = _action("2PT Shot", True)
REBOUND = _action("Rebound", player="45", color="black")
FREE_THROW = _action("Free Throw", True)
VIOLATION = _action("Violation")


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


@pytest.mark.parametrize("actions", [(VIOLATION,), (MADE_TWO, VIOLATION)])
def test_event_skips_clips_with_a_violation(actions):
    assert EVENT.label(_clip(*actions)) is None


def test_event_menu_has_no_violation():
    assert len(EVENT.classes) == len(set(EVENT.classes)) == 8
    assert "violation" not in EVENT.prompt(_clip(MADE_TWO))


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
    [((MADE_TWO,), "8 white"), ((REBOUND,), "45 black"), ((MISSED_THREE, REBOUND), None), ((VIOLATION,), None)],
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


@pytest.mark.parametrize(
    ("actions", "is_shot"),
    [((MISSED_THREE, REBOUND), True), ((MADE_TWO, FREE_THROW), False), ((MISSED_THREE, MADE_TWO), False)],
)
def test_single_field_goal(actions, is_shot):
    assert single_field_goal(_clip(*actions)) is is_shot


@pytest.mark.parametrize(
    ("question", "text", "parsed"),
    [
        (TEACHER_QUESTIONS["catch"], "A", "A"),
        (TEACHER_QUESTIONS["catch"], "B. Off the dribble", "B"),
        (TEACHER_QUESTIONS["catch"], "C", None),
        (TEACHER_QUESTIONS["contest"], "O", "O"),
        (TEACHER_QUESTIONS["contest"], "The shot was C", "C"),
    ],
)
def test_teacher_answers_parse_to_their_letters(question, text, parsed):
    assert question.parse(text) == parsed


@pytest.mark.parametrize(
    ("actions", "stratum"),
    [
        ((MADE_TWO,), "made"),
        ((MISSED_THREE, REBOUND), "missed_rebound"),
        ((MISSED_THREE,), "missed_no_rebound"),
        ((MADE_TWO, FREE_THROW), None),
    ],
)
def test_result_stratum_separates_misses_a_rebound_gives_away(actions, stratum):
    assert RESULT.stratum(_clip(*actions)) == stratum


def test_tasks_without_strata_return_none():
    assert EVENT.stratum(_clip(MADE_TWO)) is None


def test_contest_question_quotes_the_definition_verbatim():
    assert CONTEST_DEFINITION == (
        "contested = a defender is holding a hand up with a real chance to disrupt or change the shot; otherwise open."
    )
    assert CONTEST_DEFINITION in TEACHER_QUESTIONS["contest"].text


LABELLED_CLIPS = [
    (MISSED_THREE, REBOUND),
    (MADE_TWO,),
    (MADE_TWO, FREE_THROW, FREE_THROW),
    (REBOUND,),
    (MISSED_THREE,),
    (_action("Steal", player="0", color="purple"), _action("Turnover", player="12", color="orange")),
]


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_every_gold_label_matches_its_answer_pattern(task):
    labels = [label for actions in LABELLED_CLIPS if (label := task.label(_clip(*actions))) is not None]
    assert labels
    assert all(re.fullmatch(task.answer_regex, label) for label in labels)


@pytest.mark.parametrize(
    ("task", "text"),
    [(EVENT, "I"), (EVENT, "A, B"), (EVENT, "B,A,"), (RESULT, "made"), (ACTOR, "23 teal"), (ACTOR, "#23 white")],
)
def test_answer_pattern_refuses_off_format_text(task, text):
    assert re.fullmatch(task.answer_regex, text) is None


def test_actor_prompt_lists_every_colour():
    prompt = ACTOR.prompt(_clip(MADE_TWO))
    assert all(colour in prompt for colour in JERSEY_COLOURS)


def test_hand_tasks_are_catch_and_contest_and_take_no_label_from_bard():
    assert [task.name for task in HAND_TASKS] == ["catch", "contest"]
    assert not set(HAND_TASKS) & set(TASKS)
    assert all(task.label(_clip(*actions)) is None for task in HAND_TASKS for actions in LABELLED_CLIPS)


def test_the_contest_task_quotes_the_definition_verbatim():
    assert CONTEST_DEFINITION in HAND_TASKS[1].prompt(_clip(MADE_TWO))
