"""A task's score over (gold, prediction) pairs: exact match, per-class and balanced accuracy, unparsed rate."""

from statistics import mean

from hoops.tasks import Task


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
