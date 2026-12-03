"""Pick the 4B's frame layout from dev answers, by a rule fixed before any of the runs.

    python -m hoops.choose_layout --reports results/4b-even8-even8-dev-masked.json ...-late12-dev-masked.json ...

Each file is a ``hoops.eval`` report, with its raw outputs beside it, on the dev games with the score graphic masked. A layout's headline is the mean of
event balanced accuracy, result accuracy averaged over its three strata, and actor exact match. ``even8`` holds the place;
``late12`` and then ``late15`` each take it only by gaining ``MIN_GAIN`` on the holder, with the paired bootstrap interval
above zero and no task falling by more than ``MAX_TASK_DROP``.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean

from hoops.layouts import LAYOUTS
from hoops.scoring import evaluate

MIN_GAIN = 0.02
MAX_TASK_DROP = 0.02
RESAMPLES = 2000
SEED = 0
METRICS = {"event": "balanced", "result": "stratified", "actor": "exact"}


def headline(rows: list[dict]) -> dict[str, float]:
    report = evaluate(rows, [row["output"] for row in rows])
    scores = {task: report[task][metric] for task, metric in METRICS.items()}
    return {**scores, "mean": mean(scores.values())}


def _by_clip(rows: list[dict]) -> dict[str, list[dict]]:
    clips: dict[str, list[dict]] = {}
    for row in rows:
        clips.setdefault(row["clip"], []).append(row)
    return clips


def _gain_interval(holder: list[dict], challenger: list[dict], resamples: int) -> tuple[float, float]:
    """The 95% interval of the headline gain when the clips, not the rows, are resampled; both layouts see one draw."""
    held, challenged = _by_clip(holder), _by_clip(challenger)
    clips, rng, gains = sorted(held), random.Random(SEED), []
    for _ in range(resamples):
        draw = rng.choices(clips, k=len(clips))
        gains.append(
            headline([row for clip in draw for row in challenged[clip]])["mean"]
            - headline([row for clip in draw for row in held[clip]])["mean"]
        )
    gains.sort()
    return gains[int(0.025 * resamples)], gains[int(0.975 * resamples) - 1]


def choose(outputs: dict[str, list[dict]], resamples: int = RESAMPLES) -> dict:
    """``{"chosen", "headlines", "steps"}``; raises unless every layout answered the same questions."""
    if set(outputs) != set(LAYOUTS):
        raise ValueError(f"the rule compares {sorted(LAYOUTS)}, not {sorted(outputs)}")
    questions = {
        name: sorted((row["clip"], row["task"], row["answer"]) for row in rows) for name, rows in outputs.items()
    }
    holder, *challengers = LAYOUTS
    if different := [name for name in challengers if questions[name] != questions[holder]]:
        raise ValueError(f"{different} answered other questions than {holder}")
    headlines = {name: headline(outputs[name]) for name in LAYOUTS}
    steps = []
    for challenger in challengers:
        gain = headlines[challenger]["mean"] - headlines[holder]["mean"]
        interval = _gain_interval(outputs[holder], outputs[challenger], resamples)
        fell = [task for task in METRICS if headlines[challenger][task] < headlines[holder][task] - MAX_TASK_DROP]
        passed = gain >= MIN_GAIN and interval[0] > 0 and not fell
        steps.append(
            {
                "holder": holder,
                "challenger": challenger,
                "gain": gain,
                "interval": interval,
                "fell": fell,
                "passed": passed,
            }
        )
        if passed:
            holder = challenger
    return {"chosen": holder, "headlines": headlines, "steps": steps}


def load_report(path: Path) -> tuple[str, list[dict]]:
    """The layout a report scored and its raw outputs; raises unless it is the dev games with the graphic covered."""
    report = json.loads(path.read_text())
    rows = Path(report["rows"])
    if rows.name != "dev.jsonl" or not report["score_masked"]:
        raise ValueError(
            f"{path} scored {rows.name}, graphic covered: {report['score_masked']}; the rule reads covered dev"
        )
    return rows.parent.name, [json.loads(line) for line in path.with_suffix(".outputs.jsonl").read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(choose(dict(map(load_report, args.reports))), indent=2) + "\n")


if __name__ == "__main__":
    main()
