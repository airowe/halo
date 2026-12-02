"""Where the shot is in a one-attempt clip: the frame and box of the strongest shooting pose a detector sees.

BARD times no action, so this reads only the pixels and runs the same on train, dev and eval clips.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from hoops.bard import Clip
from hoops.tasks import single_field_goal

SHOT_SAMPLE_SEED = 2027
SHOT_SAMPLE_SIZE = 50
SHOT_CLIPS_PATH = Path(__file__).with_name("shot_clips.json")
SCAN_FPS = 10.0
SHOOTING_POSES = frozenset({"player-jump-shot", "player-layup-dunk"})


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Shot:
    frame: int
    score: float
    box: tuple[float, float, float, float]


def sample_shot_clips(
    clips: Sequence[Clip], games: frozenset[str], dropped: frozenset[str], n: int, seed: int
) -> list[Clip]:
    """``n`` clips of ``games`` with one field-goal attempt and no free throw, ``dropped`` excluded, drawn with
    ``seed`` from the eligible clips sorted by id, in draw order."""
    eligible = sorted(
        (c for c in clips if c.game in games and c.clip_id not in dropped and single_field_goal(c)),
        key=lambda clip: clip.clip_id,
    )
    if n > len(eligible):
        raise ValueError(f"asked for {n} clips but only {len(eligible)} are eligible")
    return random.Random(seed).sample(eligible, n)


def scan_indices(n_frames: int, fps: float, scan_fps: float = SCAN_FPS) -> tuple[int, ...]:
    """The frames the detector reads, about ``scan_fps`` a second."""
    return tuple(range(0, n_frames, max(1, round(fps / scan_fps))))


def find_shot(frames: Mapping[int, Sequence[Detection]]) -> Shot | None:
    """The frame whose shooting pose is strongest averaged with its two scanned neighbours, so a one-frame flicker
    loses to a held pose; ``None`` if no frame shows one. A clip has one attempt, so no confidence cutoff applies."""
    order = sorted(frames)
    best = [
        max((d for d in frames[i] if d.name in SHOOTING_POSES), key=lambda d: d.confidence, default=None)
        for i in order
    ]
    strength = [0.0, *(d.confidence if d else 0.0 for d in best), 0.0]
    shots = [
        Shot(frame, sum(strength[k : k + 3]) / 3, pose.box)
        for k, (frame, pose) in enumerate(zip(order, best, strict=True))
        if pose
    ]
    return max(shots, key=lambda shot: shot.score, default=None)
