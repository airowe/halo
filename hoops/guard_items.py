"""The general-skills guard's items: fixed samples of MMLU-Pro (text) and MMStar (vision), their prompts and scores.

IFEval items need no prompt work; its checker runs in :mod:`hoops.guard`, beside vLLM.
"""

import random

CHOICE_LETTERS = "ABCDEFGHIJ"
_ANSWER_ONLY = "Answer with the letter of the correct option, and nothing else."


def sample(rows: list[dict], n: int, seed: int, key: str) -> list[dict]:
    """``n`` rows drawn with ``seed`` from the rows sorted by ``key``, so the draw ignores file order."""
    if n > len(rows):
        raise ValueError(f"asked for {n} rows but there are only {len(rows)}")
    return random.Random(seed).sample(sorted(rows, key=lambda row: row[key]), n)


def mmlu_pro_prompt(row: dict) -> str:
    options = "\n".join(f"{letter}. {option}" for letter, option in zip(CHOICE_LETTERS, row["options"], strict=False))
    return f"{row['question']}\n{options}\n{_ANSWER_ONLY}"


def mmstar_prompt(row: dict) -> str:
    """MMStar's question already lists its options A to D."""
    return f"{row['question']}\n{_ANSWER_ONLY}"


def choice_regex(n_options: int) -> str:
    return f"[A-{CHOICE_LETTERS[n_options - 1]}]"


def choice_accuracy(golds: list[str], outputs: list[str]) -> float:
    """Exact letter match after stripping whitespace; anything else, an empty output included, is wrong."""
    if len(golds) != len(outputs):
        raise ValueError(f"{len(golds)} golds but {len(outputs)} outputs")
    return sum(gold == output.strip() for gold, output in zip(golds, outputs, strict=True)) / len(golds)
