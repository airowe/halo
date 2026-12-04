"""The general-skills guard's items: fixed samples of MMLU-Pro (text) and MMStar (vision), their prompts and scores, and an adapter's change from its base.

IFEval items need no prompt work; its checker runs in :mod:`hoops.guard`, beside vLLM.
"""

import random

# Each a dataset, its revision and the file read.
MMLU_PRO = ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet")
MMSTAR = ("Lin-Chen/MMStar", "bc98d668301da7b14f648724866e57302778ab27", "mmstar.parquet")
IFEVAL = ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl")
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


def choice_correct(golds: list[str], outputs: list[str]) -> list[bool]:
    """Exact letter match after stripping whitespace; anything else, an empty output included, is wrong."""
    if len(golds) != len(outputs):
        raise ValueError(f"{len(golds)} golds but {len(outputs)} outputs")
    return [gold == output.strip() for gold, output in zip(golds, outputs, strict=True)]


def choice_accuracy(golds: list[str], outputs: list[str]) -> float:
    correct = choice_correct(golds, outputs)
    return sum(correct) / len(correct)


def paired_change(base: list[bool], adapter: list[bool], resamples: int, seed: int) -> dict:
    """``{"change", "interval"}``: the adapter's score less the base's on the same items, with the 95% interval from
    resampling items; raises unless both answered the same number."""
    if len(base) != len(adapter):
        raise ValueError(f"{len(base)} base items but {len(adapter)} adapter items")
    gaps, rng = [int(a) - int(b) for a, b in zip(adapter, base, strict=True)], random.Random(seed)
    drawn = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(resamples))
    return {
        "change": sum(gaps) / len(gaps),
        "interval": (drawn[int(0.025 * resamples)], drawn[int(0.975 * resamples) - 1]),
    }
