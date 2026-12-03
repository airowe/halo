"""Each task's score with the 95% interval from resampling clips, in the metrics the layout rule reads.

python -m hoops.intervals results/4b-even8-even8-dev.json results/4b-even8-even8-dev-masked.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

from hoops.choose_layout import METRICS, RESAMPLES, SEED, by_clip
from hoops.scoring import evaluate


def _scores(rows: list[dict]) -> dict[str, float]:
    report = evaluate(rows, [row["output"] for row in rows])
    scores = {task: report[task][metric] for task, metric in METRICS.items() if task in report}
    if made := report.get("result", {}).get("per_stratum", {}).get("made"):
        scores["made"] = made
    return scores


def task_intervals(rows: list[dict], resamples: int = RESAMPLES) -> dict[str, dict]:
    """``{task: {"score", "interval"}}``, plus ``made``: the share of made shots the model calls made."""
    held, rng = by_clip(rows), random.Random(SEED)
    clips = sorted(held)
    draws = [
        _scores([row for clip in rng.choices(clips, k=len(clips)) for row in held[clip]]) for _ in range(resamples)
    ]
    report = {}
    for name, score in _scores(rows).items():
        drawn = sorted(draw.get(name, 0.0) for draw in draws)
        report[name] = {"score": score, "interval": (drawn[int(0.025 * resamples)], drawn[int(0.975 * resamples) - 1])}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", type=Path, nargs="+")
    for path in parser.parse_args().reports:
        rows = [json.loads(line) for line in path.with_suffix(".outputs.jsonl").read_text().splitlines()]
        sys.stdout.write(f"{path.name}\n")
        for name, report in task_intervals(rows).items():
            low, high = report["interval"]
            sys.stdout.write(f"  {name:<7} {report['score']:.3f}  {low:.3f} to {high:.3f}\n")


if __name__ == "__main__":
    main()
