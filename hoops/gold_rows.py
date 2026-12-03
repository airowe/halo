"""Turn built eval rows into the two hand-labelled questions, catch or dribble and contested or open, for the one final
score. The labels stay outside this repository, and so must the file this writes.

    python -m hoops.gold_rows --rows /mnt/halo/bard/rows/late12/eval.jsonl --labels <labels.json> --out <gold.jsonl>
"""

import argparse
import json
import logging
from pathlib import Path

from hoops.tasks import HAND_TASKS, ask

logger = logging.getLogger(__name__)

# Per task: the label file's field, and the letter of each of its values. "no_shot" has none: the clip is not asked.
LETTERS = {
    "catch": ("catch_or_dribble", {"catch": "A", "dribble": "B"}),
    "contest": ("contested_or_open", {"contested": "C", "open": "O"}),
}


def gold_rows(built: list[dict], labels: dict[str, dict[str, str]]) -> list[dict]:
    """Per labelled clip, in label order, one row a question, on the frames of the clip's built ``result`` row. Raises on
    a labelled clip with no such row and on a row from outside the eval games."""
    shots = {row["clip"]: row for row in built if row["task"] == "result"}
    if missing := sorted(set(labels) - set(shots)):
        raise ValueError(f"{len(missing)} labelled clips have no built result row: {missing[:5]}")
    if outside := {shots[clip]["split"] for clip in labels} - {"eval"}:
        raise ValueError(f"gold clips come from the eval games, not from {sorted(outside)}")
    rows = []
    for clip, label in labels.items():
        row = shots[clip]
        for task in HAND_TASKS:
            field, letters = LETTERS[task.name]
            if label[field] == "no_shot":
                continue
            answer = letters[label[field]]
            messages = ask(task, None, answer, n_images=len(row["images"]))
            rows.append(
                {**row, "task": task.name, "answer": answer, "stratum": None, "messages": json.dumps(messages)}
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    built = [json.loads(line) for line in args.rows.read_text().splitlines()]
    labels = json.loads(args.labels.read_text())["labels"]
    rows = gold_rows(built, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    logger.info("%d rows on %d of %d labelled clips", len(rows), len({row["clip"] for row in rows}), len(labels))


if __name__ == "__main__":
    main()
