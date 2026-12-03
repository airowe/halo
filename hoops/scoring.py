"""A task's score over (gold, prediction) pairs: exact match, per-class and balanced accuracy, unparsed rate."""

from collections import defaultdict
from statistics import mean

from hoops.tasks import EVENT_LETTERS, TASKS_BY_NAME, Task


def _members(answer: str | None) -> set[str]:
    return set(answer.split(",")) if answer else set()


def _multilabel_class_accuracy(pairs: list[tuple[str, str | None]], cls: str) -> float:
    """Balanced binary accuracy of one letter: mean of its recall and, where any row lacks it, its rejection rate."""
    hits = [cls in _members(pred) for gold, pred in pairs if cls in _members(gold)]
    rejections = [cls not in _members(pred) for gold, pred in pairs if cls not in _members(gold)]
    return mean([mean(hits), *([mean(rejections)] if rejections else [])])


def score(task: Task, pairs: list[tuple[str, str | None]]) -> dict:
    """Classes absent from the gold answers are not scored; a prediction that did not parse counts as wrong."""
    if not pairs:
        raise ValueError(f"{task.name}: no rows to score")
    report = {
        "n": len(pairs),
        "exact": mean(gold == pred for gold, pred in pairs),
        "unparsed": mean(pred is None for _, pred in pairs),
    }
    if not task.classes:
        return report
    if task.multilabel:
        present = [c for c in task.classes if any(c in _members(gold) for gold, _ in pairs)]
        per_class = {c: _multilabel_class_accuracy(pairs, c) for c in present}
    else:
        present = [c for c in task.classes if any(gold == c for gold, _ in pairs)]
        per_class = {c: mean(pred == c for gold, pred in pairs if gold == c) for c in present}
    return {**report, "per_class": per_class, "balanced": mean(per_class.values())}


def evaluate(rows: list[dict], outputs: list[str]) -> dict[str, dict]:
    """Per task, the score of each row's output against its ``answer``, parsed by the row's own task."""
    if len(rows) != len(outputs):
        raise ValueError(f"{len(rows)} rows but {len(outputs)} outputs")
    pairs: dict[str, list[tuple[str, str | None]]] = defaultdict(list)
    hits_by_stratum: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row, output in zip(rows, outputs, strict=True):
        pred = TASKS_BY_NAME[row["task"]].parse(output)
        pairs[row["task"]].append((row["answer"], pred))
        if stratum := row.get("stratum"):
            hits_by_stratum[row["task"]][stratum].append(pred == row["answer"])
    reports = {name: score(TASKS_BY_NAME[name], task_pairs) for name, task_pairs in sorted(pairs.items())}
    for name, strata in hits_by_stratum.items():
        per_stratum = {stratum: mean(hits) for stratum, hits in sorted(strata.items())}
        reports[name] |= {"per_stratum": per_stratum, "stratified": mean(per_stratum.values())}
    return reports


def rebound_rule(rows: list[dict]) -> dict | None:
    """What "a rebound is listed, so it missed" scores on the ``result`` rows, from each clip's ``event`` answer and no
    picture; ``None`` without a shot. A model that only learned which clips hold a rebound scores like this."""
    events = {row["clip"]: row["answer"].split(",") for row in rows if row["task"] == "event"}
    shots = [row for row in rows if row["task"] == "result" and row["clip"] in events]
    if not shots:
        return None
    rebound = EVENT_LETTERS["Rebound"][0]
    return evaluate(shots, ["X" if rebound in events[row["clip"]] else "M" for row in shots])["result"]
