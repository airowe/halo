# Plan: a public basketball frame reader (ft-hf, Qwen/Qwen3.5-9B)

Working plan for the entry; `SUBMISSION.md` is the one-page description judges read.

## Goal

One Qwen3.5 model, LoRA SFT in Halo on public data only, that reads frames of a basketball broadcast clip and answers three
questions about it: what happened, whether the shot went in, and who acted. Qwen3.5-4B trains alongside; whichever holds up
ships.

**Scope (Adam, Dec 3): BARD's three questions only.** This replaces the plan for one model with five tasks. Catch or dribble
and contested or open stay as test questions: they train nothing, and are scored against Adam's 200 hand labels once, at the
end. Work on labelling them has stopped. Its results, all negative for training, are kept below and in
[SHOT_LABELS.md](SHOT_LABELS.md).

## Data: BARD

`GabrieleGiudici/BARD` at `d98a075d`, CC BY 4.0: 60 NBA 2024-25 games, 14,676 clips of 3–38 s, 720p at 60 fps.

- **Labels are per clip, not per moment.** Each clip lists its actions in order (1 to 5; 42% have 2 or more), each
  with type, made/missed for shots, assisted, the acting player's jersey number and colour, and an assister.
  There are no action timestamps, so a row shows frames placed by the clip's length and end
  ([Frame layouts](#frame-layouts-the-comparison-to-run-next)), not around a known moment.
- **Action counts** (all clips): 2PT 5,949, rebound 5,062, 3PT 4,509, free throw 2,589, foul 2,305, turnover 1,616,
  steal 953, block 512, violation 28.
- **Made/missed**: 2PT 3,317 / 2,632, 3PT 1,658 / 2,851, free throws 2,008 / 581; made shots assisted 3,200 of 4,975.
- **Captions** are the labels rendered into one template. No caption names a play type (no screen, pick, horns,
  roll, transition), so a play-type task is not possible from BARD.
- **Published dataset**: rows that name the BARD clip and frame indices (`references/*.jsonl`), not frames.

## Split

`hoops/split.json`, each part recomputed by a test:

- **eval**: the 9 games NVIDIA's basketball model never trained on (its playbook's `assign_clip_splits`, seed 42;
  2,208 clips, matching its model card). Looked at three times: base, run 1, final.
- **dev**: 5 of the other 51 games (`Random(42).sample`). Every recipe and checkpoint choice reads dev only.
- **train**: the remaining 46.
- **dropped**: 12 clips, 6 byte-identical pairs (same LFS sha256) whose labels disagree, 2 pairs in eval games.

## Tasks (`hoops/tasks.py`)

| Task | Rows | Answer | Labels |
|---|---|---|---|
| event | every clip without a Violation (28 clips in all, too rare to score) | sorted letters A–H | BARD |
| result | clips with one field-goal attempt and no free throw | M / X | BARD |
| actor | single-action clips | `<number> <colour>` | BARD |

Two more are asked at the end only, on the 200 hand-labelled shots, and have no training rows. The row builder cannot make
one, and a training run refuses a file that holds one (`require_training_rows`).

| Task | Answer | Labels |
|---|---|---|
| catch | A catch / B dribble | Adam |
| contest | C contested / O open | Adam; definition `CONTEST_DEFINITION` (Adam, 2026-11-25), quoted verbatim |

## Labels tried for catch and contest: none usable

**Hosted teachers (Dec 2): none passed, so they train nothing.** `hoops/hosted_teacher.py` asks an open-weight model the
same two questions over Baseten's model API, with 40 frames a clip at 672x384 and the answer held to a JSON schema. Three
models ran on the 50 training clips of `hoops/shot_clips.json`, which Adam labelled without seeing any model's answers.
Agreement with Adam:

| Model | Reasoning | catch, all | catch / dribble | contest, all | contested / open | List price |
|---|---|---|---|---|---|---|
| Nemotron 3.5 Super VL | off | 30/50 | 4/24, 26/26 | 26/50 | 15/38, 11/12 | $0.23 |
| Nemotron 3.5 Super VL | on | 32/50 | 9/24, 23/26 | 29/50 | 26/38, 3/12 | $0.13 |
| GLM-5.3 Flash | on | 39/50 | 20/24, 19/26 | 38/50 | 33/38, 5/12 | $0.21 |
| DeepSeek V4.1 Flash 1017 | on | 30/50 | 8/24, 22/26 | 35/50 | 34/38, 1/12 | $0.54 |
| Always the commoner answer | | 26/50 | 0/24, 26/26 | 38/50 | 38/38, 0/12 | |

The mark proposed before the first run was 85% overall and 75% on each answer. Nemotron's second pass read most of its
input from the host's cache, which is why it cost less. One prompt and one frame count were tried.

With reasoning on, GLM and Nemotron gave the same catch or dribble answer on 25 clips, and 23 of those matched Adam (6 of 7
catches, 17 of 18 dribbles). That pairing was picked after seeing the results, so it needs fresh clips before it counts. The
50 labels stay outside this repository.

A second test on Dec 3 packed the frames around the shot. No model passed both questions:
[Close-up test](SHOT_LABELS.md#close-up-test-of-hosted-models).

**Gold set.** Adam labelled 200 field goals from the eval games (`hoops/gold_clips.json`, drawn before any training) for
catch or dribble and contested or open, finished Dec 2. The labels stay outside this repository. They are used once, for
the final report, and never for tuning or for admitting teacher labels.

## Code

| Path | What |
|---|---|
| `hoops/bard.py` | pinned revision, label parsing, frozen split |
| `hoops/layouts.py`, `hoops/frames.py` | which frames a row shows; frames saved at 672x384 (252 vision tokens each) so train and eval see the same pixels |
| `hoops/tasks.py` | each task's prompt, label rule and parser |
| `hoops/gold_rows.py` | the two hand-labelled questions, for the final report; its output stays outside this repository |
| `hoops/rows.py`, `hoops/build_rows.py` | Halo rows (frame paths) and public references (clip + frame indices) |
| `hoops/repeats.py` | which training rows a run shows more than once, chosen by label |
| `hoops/scoring.py`, `hoops/eval.py` | per task: exact match, per-class and balanced accuracy, unparsed rate, the rebound rule; vLLM, greedy, thinking off |
| `hoops/score_mask.py`, `hoops/choose_layout.py` | covering the score graphic; the layout rule |
| `hoops/job.py`, `hoops/launch.py` | the steps of a run, and the command that starts one on Hugging Face Jobs or a Docker host |
| `hoops/checkpoints.py`, `hoops/recipe.py` | copying and restoring checkpoints; a run's copy of the recipe |
| `hoops/teacher.py` | NVIDIA model on shot clips, resumable |
| `hoops/hosted_teacher.py` | a hosted open-weight model on the 50 hand-check clips, resumable |
| `hoops/modal_app.py` | no longer used (Adam, Dec 2); run 1 and the baselines ran on it: build (CPU), train (Halo `blackwell-1.3.0` on a B200, or `hopper-1.3.0` on an H100), score (Halo `vllm-0.32.0-1.3.0`), teacher |
| `examples/sft/qwen3_5/qwen3.5-bard-lora.yaml` | the Halo recipe |

Training runs this checkout's `halo/`, mounted at `/opt/halo` beside the image's own 1.3.0 copy; the job stops if
`halo` imports from anywhere else. `base_commit` is Halo's `competition` at db5cca3f, merged Dec 2. Its `pyproject.toml`
and `uv.lock` are still the image's.

## Frame layouts: the comparison to run next

Eight even frames are about a second apart, and Adam pointed out that they miss too much. A 4B is trained on each of three
layouts (`hoops/layouts.py`), all cut from the same clips at 672x384. The late ones keep 2 frames before and 2 after a dense
stretch from 7.5 to 2.0 seconds before the clip's end: on 48 of the 50 marked training clips the release falls 7.6 to 2.4
seconds before the end, so packing the very last seconds would miss it. Shorter clips shrink the stretch in proportion.

| | `even8` | `late12` | `late15` |
|---|---|---|---|
| Frames | 8 even | 2 + 8 + 2 | 2 + 11 + 2 |
| Longest row, tokens (`max_length` 4096) | 2,124 | 3,141 | 3,903 |
| Clips with no frame within 0.25 s of the release | 32 of 50 | 9 | 3 |
| Clips with at most one frame from first touch to release | 28 of 50 | 17 | 12 |
| Clips with at most one frame 0.5 to 2 s after the release | 38 of 50 | 4 | 2 |
| Frames after the release, median (fewest) | 4 (2) | 6 (3) | 8 (3) |

Fifteen is the most that fits. Tokens were counted by `hoops/check_lengths.py` on 127 rows from those 50 clips. The release
and first-touch times are AI markers' marks; they placed the frames and train nothing.

**Estimated time and price of one 4B epoch** (24,419 rows, 1,527 steps). These scale the measured 8-frame step times by
tokens. Nothing has been timed at 12 or 15 frames, and no H200 has been timed at all, so its column uses the H100's time.
Prices are Dec 3 list prices: $5.00 an hour for an H200 at Hugging Face Jobs, $7.99 for a B200 at Lambda, before tax.

| | H200 | B200 |
|---|---|---|
| `even8` | 1.9 h, $10 | 0.9 h, $7 |
| `late12` | 2.8 h, $14 | 1.3 h, $10 |
| `late15` | 3.5 h, $18 | 1.6 h, $13 |
| All three | 8.2 h, $41 | 3.8 h, $30 |
| With setup, the resume check, dev scoring and frame building | about $65 | about $65 |

**The rule, fixed before any run** (`hoops/choose_layout.py`). It reads the dev games only, on frames with the score graphic
covered. A layout's score is the mean of event balanced accuracy, result accuracy over its three strata and actor exact match.
`even8` holds the place. `late12`, then `late15`, each take it only with all three of:

1. a gain of at least 2 points on the holder;
2. a 95% interval above zero, from 2,000 resamples of the dev clips;
3. no task more than 2 points lower.

One seed per layout is a limit: the interval covers which clips were drawn, not how much training varies. Full epochs, not
short ones, so the winner is a usable 4B. The 9B then trains once, on the winning layout, under its own approval.

**Shortcuts to keep in view.** A result answer can be right without seeing the ball go in:

- **The rebound rule.** "A rebound is listed, so it missed" scores 90.8% on single field goals. On shots that also have an
  event row it scores 0.909 on train, 0.894 on dev and 0.909 on eval, and 0.667 over the three strata. Every report prints it
  beside the model, and the stratified score is the one that counts.
- **The score on screen.** In 23 of the 31 makes among the 50 clips, the score graphic gives the make away by the last frame
  (a new score, "3-POINTER", "DUNK"), whatever the layout. It already shows in the second-last frame in about 10 of them
  with `even8` and about 16 with the late layouts, so a late layout makes the shortcut easier. Judged by eye; misses were
  not checked.
- **How it is measured.** Each adapter answers dev twice, as is and with the graphic covered (`hoops/score_mask.py`, boxes
  drawn by eye for the 5 dev and 9 eval games). The fall in recall on makes is how far it leans on the graphic. The graphic
  names events too, so all three tasks are chosen on covered frames. A large fall would mean covering it in training as
  well, which needs boxes for the 46 train games.
- **Not covered:** the cut to a close-up of the scorer after a make, the shot clock resetting, and arena boards.

**Old row files must not be mixed in.** The rows run 1 used held an older actor question, with no colour list, for 12 games:
all 9 eval games, one dev game and two train games. The published actor baselines on the eval games used that wording. Every
game is rebuilt from one commit, and the base models are scored again beside the adapter.

## Layout comparison and the 9B (Dec 3 to 4, Hugging Face Jobs, one H200)

Each run is one epoch, 1,527 steps, LoRA r 32, seed 0, trained by Halo in the `hopper-1.3.0` image and scored in the vLLM
image on the 5 dev games (2,564 rows). Scores are event balanced accuracy, result accuracy over its three strata, actor
exact match and recall on makes, each with its 95% interval from resampling clips.

**Score graphic covered (what the rule reads):**

| Run | event | result | actor | mean | makes |
|---|---|---|---|---|---|
| 4B `even8` | 0.758 (0.746 to 0.771) | 0.858 (0.832 to 0.883) | 0.404 (0.368 to 0.442) | 0.673 | 0.657 (0.608 to 0.706) |
| 4B `late12` | 0.780 (0.767 to 0.794) | 0.845 (0.815 to 0.872) | 0.473 (0.436 to 0.510) | 0.699 | 0.648 (0.598 to 0.698) |
| 4B `late15` | 0.797 (0.784 to 0.811) | 0.847 (0.815 to 0.876) | 0.492 (0.454 to 0.530) | 0.712 | 0.679 (0.628 to 0.727) |
| 9B `late12` | 0.794 (0.779 to 0.808) | 0.850 (0.823 to 0.875) | 0.504 (0.465 to 0.542) | 0.716 | 0.640 (0.590 to 0.690) |

**Score graphic visible:**

| Run | event | result | actor | makes |
|---|---|---|---|---|
| 4B `even8` | 0.801 | 0.940 | 0.413 | 0.885 (0.852 to 0.916) |
| 4B `late12` | 0.813 | 0.950 | 0.455 | 0.893 (0.860 to 0.925) |
| 4B `late15` | 0.833 (0.818 to 0.848) | 0.942 (0.918 to 0.964) | 0.505 (0.468 to 0.543) | 0.918 (0.890 to 0.946) |
| 9B `late12` | 0.811 (0.797 to 0.824) | 0.946 (0.926 to 0.965) | 0.496 (0.459 to 0.534) | 0.907 (0.875 to 0.936) |

**The rule's outcome: `late12`.** It beat `even8` by 0.026 (0.013 to 0.039) with no task more than 2 points lower. `late15`
beat `late12` by 0.013 (0.001 to 0.025), under the 2 points the rule asks for, so it did not take the place. The gain is
almost all on actor and event; result did not move.

**The 9B over the 4B, both on `late12`:** 0.016 (0.003 to 0.030) on the mean, most of it on actor. One seed each.

**Every model reads the make off the graphic.** Covering it drops recall on makes from about 0.90 to about 0.65 in all
four runs, and the 9B is no better than the 4B. The "rebound listed, so it missed" rule scores 0.894 exact and 0.667 over
the strata on the same shots (696 of them); with the graphic covered the models score 0.80 to 0.81 exact and 0.845 to
0.858 over the strata, and find 0.88 to 0.93 of the misses with no rebound, which the rule cannot. Seeing the ball go in
is the weak point, and actor is still wrong half the time.

**Muse Wonder 1.0 on half the dev clips** (Meta's hosted model, untrained, 12 frames, graphic covered, reasoning effort
minimal, 1,274 questions from 593 clips, every other clip of each game). Its answers are never training data.

| Model | event | result | actor | mean | makes |
|---|---|---|---|---|---|
| Muse Wonder 1.0 | 0.736 (0.711 to 0.761) | 0.665 (0.606 to 0.723) | 0.476 (0.421 to 0.532) | 0.626 | 0.475 (0.405 to 0.552) |
| 4B `late12` | 0.784 (0.765 to 0.804) | 0.837 (0.796 to 0.877) | 0.446 (0.396 to 0.500) | 0.689 | 0.650 (0.576 to 0.719) |
| 9B `late12` | 0.799 (0.779 to 0.819) | 0.847 (0.808 to 0.882) | 0.476 (0.420 to 0.528) | 0.708 | 0.638 (0.565 to 0.707) |

The 4B leads Muse Wonder by 0.064 (0.031 to 0.096) and the 9B by 0.082 (0.049 to 0.112). Muse Wonder matches the 9B on
actor and loses on result. It often gives two event letters, so every tag is right on only 0.288 of its event answers.

**Time and cost, measured.** An H200 is $5.00 an hour, billed by the minute.

| Job | Time | Cost |
|---|---|---|
| 4B `even8` train | 2 h 10 min | $10.83 |
| 4B `late12` train | 2 h 56 min | $14.67 |
| 4B `late15` train (after a 32-minute out-of-memory failure) | 3 h 34 min | $17.83 + $2.66 |
| 4B dev scoring, visible and covered | 10 to 12.5 min each | about $2.80 for three |
| 9B `late12` train (28.5 min of it setup; peak 40.3 GB) | 3 h 55 min | $19.65 |
| 9B dev scoring | 14 min | $1.18 |
| Muse Wonder, 1,274 questions | | $26.81 of Meta credit |

Hugging Face credit: $63.80 of $150 spent in all, with image builds, the resume check and frame uploads; $86.20 is left.
The adapters are private in the `airowe/halo-hoops` bucket under `checkpoints/<run>/checkpoint-1527`, the scores and every
answer under `results/`.

## Checks on the trained 9B (Dec 4)

**Where the actor answers go wrong** (685 dev rows, 9B `late12`, graphic covered; visible is the same within 6 rows):

| Answer | Rows | Share |
|---|---|---|
| Right | 345 | 0.504 |
| Right colour, a teammate's number (one who shoots in this game) | 158 | 0.231 |
| Right colour, a number no shooter on that team wears | 112 | 0.164 |
| Right number, wrong colour | 27 | 0.039 |
| Wrong colour and number | 43 | 0.063 |

- **Frames against size.** The share with the right colour and a wrong number is 0.486 for the 4B at 8 frames, 0.425 at 12
  and 0.406 at 15; the 9B at 12 is 0.394. More frames help a little and the larger model a little.
- **By question.** Free throws 0.662 right (157 rows), 3-point shots 0.517, 2-point shots 0.495, turnovers 0.444, fouls
  0.327, rebounds 0.200 (10 rows). Free throws are the ones with a close-up.
- **Checked against the frames.** 16 clips drawn with seed 0 from the 9B's answers: 6 teammate's number, 5 nobody's
  number, 2 colour only, 1 both, 2 right. All 12 frames were read at 672x384 for 11 of them and 6 frames for 5. In
  all 10 wrong-number clips the shooter's number cannot be read at the shot: the player is side-on, far from the camera or
  in a crowd under the basket. The model names a teammate whose number is plain. The right number shows in another frame
  in 2 of the 10, and half of it in a third. Both right answers have a close-up or the shooter's back to a near camera.
- **Size is not the whole cause.** Four of those clips were cut again at BARD's 1280x720. The shooter's number is still
  hidden in the shot frame in all four, while every other player's is sharp. A right answer needs the shooter followed to
  a frame where the number shows. A larger frame would make more of those frames readable; that is not tested.
- **One dev game's colour label disagrees with a training game's.** BARD labels Washington gray in
  `bos-vs-was-0022401217` (59 actor rows) and white in the training game `was-vs-mil-0022400382`. It is the same jersey:
  white with navy trim, seen in two close-ups. The 9B answers white on 56 of the 59. Counting white as right there, actor
  is 0.540 (0.501 to 0.578) for the 9B and 0.520 for the 4B at 12 frames, the rule still picks `late12` (gain 0.028,
  0.015 to 0.042), and the 9B's lead over the 4B is 0.013 (-0.001 to 0.028). The label is unchanged in the rows; every
  table above uses BARD's label.

**General-skills guard** (`python -m hoops.job guard`, base and adapter in one job on an H200 in the vLLM image, 5.4
minutes, $0.50). The change is paired by item, with a 95% interval from 2,000 resamples of the items.

| | Base 9B | 9B `late12` adapter | Change |
|---|---|---|---|
| MMLU-Pro (500) | 0.520 | 0.484 | -0.036 (-0.070 to -0.002) |
| MMStar (500) | 0.672 | 0.692 | +0.020 (-0.018 to +0.058) |
| IFEval strict (541) | 0.828 | 0.845 | +0.017 (-0.011 to +0.044) |
| IFEval loose (541) | 0.874 | 0.872 | -0.002 (-0.028 to +0.022) |

MMLU-Pro falls more than 2 points; nothing else falls. The base scored 0.520, 0.668, 0.834 and 0.876 on the H100 on Dec 2,
at most 3 items apart, so the GPU does not explain a fall of 18 items. The plan's answer to a fall of this size is replay
rows: general questions answered by the base model, mixed into training. The next section is that run.

## The untrained 9B on the dev games (Dec 4)

The base Qwen3.5-9B answered the same 2,564 dev rows as the trained 9B: `late12` frames, the same wording, forced answer
format and seed, no adapter. No answer failed to parse. The job ran 10 minutes and cost $0.84.

| Graphic | Model | event | result | actor | mean | makes |
|---|---|---|---|---|---|---|
| covered | base | 0.601 (0.586 to 0.617) | 0.669 (0.642 to 0.691) | 0.307 (0.273 to 0.343) | 0.526 | 0.110 (0.080 to 0.143) |
| covered | trained | 0.794 (0.779 to 0.808) | 0.850 (0.823 to 0.875) | 0.504 (0.465 to 0.542) | 0.716 | 0.640 (0.590 to 0.690) |
| visible | base | 0.622 (0.606 to 0.638) | 0.790 (0.769 to 0.811) | 0.291 (0.257 to 0.324) | 0.567 | 0.401 (0.351 to 0.451) |
| visible | trained | 0.811 (0.797 to 0.824) | 0.946 (0.926 to 0.965) | 0.496 (0.459 to 0.534) | 0.751 | 0.907 (0.875 to 0.936) |

**Gain of the trained 9B over the base, paired by clip** (2,000 resamples of the clips, both models on one draw):

| Graphic | event | result | actor | mean | makes |
|---|---|---|---|---|---|
| covered | 0.193 (0.174 to 0.211) | 0.181 (0.146 to 0.215) | 0.197 (0.165 to 0.232) | 0.190 (0.173 to 0.208) | 0.530 (0.478 to 0.582) |
| visible | 0.189 (0.169 to 0.209) | 0.156 (0.128 to 0.183) | 0.206 (0.173 to 0.241) | 0.183 (0.167 to 0.200) | 0.505 (0.452 to 0.557) |

**Each event action, found of total** (the clip holds the action and the answer lists it; 1,179 event questions). The
second number in a cell is how often the model gave that letter at all.

| Action | base, covered | trained, covered | base, visible | trained, visible |
|---|---|---|---|---|
| 2-point shot | 82 of 463 (102) | 359 of 463 (406) | 133 of 463 (162) | 396 of 463 (433) |
| 3-point shot | 345 of 362 (875) | 324 of 362 (387) | 338 of 362 (816) | 327 of 362 (365) |
| free throw | 152 of 190 (205) | 186 of 190 (191) | 139 of 190 (189) | 186 of 190 (194) |
| rebound | 56 of 378 (123) | 316 of 378 (469) | 137 of 378 (339) | 322 of 378 (408) |
| foul | 50 of 180 (71) | 144 of 180 (175) | 50 of 180 (74) | 166 of 180 (215) |
| turnover | 1 of 127 (2) | 53 of 127 (84) | 4 of 127 (9) | 44 of 127 (68) |
| steal | 27 of 74 (140) | 31 of 74 (58) | 39 of 74 (217) | 31 of 74 (55) |
| block | 17 of 35 (776) | 0 of 35 (1) | 12 of 35 (499) | 0 of 35 (1) |

**The trained 9B never finds a block.** It gave the block letter once in 1,179 answers and found 0 of 35. It finds 31 of
74 steals and 53 of 127 turnovers with the graphic covered. The base finds 17 blocks only because it answers "block" on
776 clips and "3-point shot" on 875, so those counts are guesses. Training fixed the over-answering and left the three
rare defensive actions as the weak part of the event score.

## Replay run (Dec 4): what it is and the rule it must pass

One more 9B epoch with the same 12-frame rows and settings, changed in one way: the base 9B's own answers to general text
questions are spread through the clip rows (`python -m hoops.job replay`, then `train --replay`). The questions come from
four public sets the guard does not score, each at a pinned revision in `hoops/replay_items.py`:

| Set | Questions drawn | Licence |
|---|---|---|
| `allenai/ai2_arc`, ARC-Challenge train | 400 | CC BY-SA 4.0 |
| `tau/commonsense_qa`, train | 400 | MIT |
| `openlifescienceai/medmcqa`, train | 400 | Apache 2.0 |
| `databricks/databricks-dolly-15k` | 1,200 | CC BY-SA 3.0 |

`python -m hoops.replay_overlap` compares each drawn question with every MMLU-Pro (12,032), MMStar (1,500) and IFEval (541)
question, not only the sampled ones. 18 of the 2,400 share a run of 8 words with a guard question and are dropped, which
leaves 2,382. The check finds a guard question planted among them. An answer the model does not finish in 1,024 tokens
is dropped too.

The rule, written before the training run started:

- MMLU-Pro, MMStar and IFEval (strict and loose) each no more than 2 points below the base.
- The covered dev mean no more than 1 point below the first 9B's 0.716, so at least 0.706.

If it fails either line there is no tuning and no rerun: both adapters' numbers are reported and Adam chooses.

**Result: it passes both lines, the first one exactly at the limit.** 2,293 of the 2,382 answers were kept (390 ARC, 399
CommonsenseQA, 391 MedMCQA, 1,113 Dolly), so the run trained on 26,712 rows for 1,670 steps, with a final loss of 0.119.

General skills, change from the base 9B, paired by item (2,000 resamples):

| Check | base | first 9B | replay 9B |
|---|---|---|---|
| MMLU-Pro (500) | 0.520 | 0.484, -0.036 (-0.070 to -0.002) | 0.500, -0.020 (-0.044 to 0.004) |
| MMStar (500) | 0.672 | 0.692, +0.020 (-0.018 to 0.058) | 0.706, +0.034 (0.002 to 0.066) |
| IFEval strict (541) | 0.828 | 0.845, +0.017 (-0.011 to 0.044) | 0.839, +0.011 (-0.013 to 0.037) |
| IFEval loose (541) | 0.874 | 0.872, -0.002 (-0.028 to 0.022) | 0.876, +0.002 (-0.022 to 0.028) |

The MMLU-Pro drop went from 18 questions to 10 of 500. Ten is exactly 2 points, the most the rule allows, and the
interval now reaches zero.

The 5 dev games, 2,564 rows, no unparsed answer:

| Graphic | Run | event | result | actor | mean | makes |
|---|---|---|---|---|---|---|
| covered | first 9B | 0.794 (0.779 to 0.808) | 0.850 (0.823 to 0.875) | 0.504 (0.465 to 0.542) | 0.716 | 0.640 (0.590 to 0.690) |
| covered | replay 9B | 0.791 (0.778 to 0.804) | 0.834 (0.807 to 0.860) | 0.502 (0.463 to 0.541) | 0.709 | 0.599 (0.550 to 0.650) |
| visible | first 9B | 0.811 (0.797 to 0.824) | 0.946 (0.926 to 0.965) | 0.496 (0.459 to 0.534) | 0.751 | 0.907 (0.875 to 0.936) |
| visible | replay 9B | 0.821 (0.808 to 0.835) | 0.943 (0.923 to 0.962) | 0.488 (0.450 to 0.525) | 0.751 | 0.896 (0.864 to 0.927) |

Covered, the replay 9B is 0.007 below the first on the mean (-0.018 to 0.004), inside the 1 point allowed. Event and
actor did not move. Result fell 0.016 (-0.038 to 0.005) and recall on makes fell 0.041 (-0.078 to -0.003), the one
change whose interval excludes zero. Blocks are still 0 of 35, steals 29 of 74 and turnovers 46 of 127.

Cost: $0.33 for the answers (one 16-second failed start included), $20.35 for 244 minutes of training, $1.15 for dev
scoring and $0.43 for the guard, $22.26 of the $30 allowed. One seed each, so the two adapters differ by less than a
second seed might.

**Adam chose the replay 9B (Dec 4)** as the adapter to submit: `checkpoints/9b-late12-replay/checkpoint-1670`. The first
9B stays in the bucket as the comparison.

## The 9 held-out games (Dec 4): base against the replay 9B, three seeds

Adam approved this look at the eval games. The frames were built for the current questions first (7 minutes on a CPU
machine), then the base 9B and the replay 9B each answered the 4,730 questions on 2,203 clips at seeds 0, 1 and 2, graphic
visible and covered (`score --split eval --seeds 0 1 2`). No answer failed to parse.

Mean of the three seeds, with seed 0's 95% interval from resampling clips:

| Graphic | Model | event | result | actor | mean | makes |
|---|---|---|---|---|---|---|
| covered | base | 0.621 (0.610 to 0.632) | 0.700 (0.681 to 0.717) | 0.275 (0.251 to 0.300) | 0.532 | 0.173 (0.144 to 0.202) |
| covered | replay 9B | 0.804 (0.793 to 0.814) | 0.846 (0.827 to 0.868) | 0.464 (0.438 to 0.493) | 0.705 | 0.644 (0.607 to 0.684) |
| visible | base | 0.631 (0.620 to 0.641) | 0.759 (0.745 to 0.772) | 0.289 (0.265 to 0.315) | 0.560 | 0.290 (0.254 to 0.326) |
| visible | replay 9B | 0.833 (0.823 to 0.843) | 0.924 (0.905 to 0.944) | 0.493 (0.466 to 0.519) | 0.750 | 0.895 (0.871 to 0.918) |

**Paired gain at seed 0** (2,000 resamples of the clips): covered 0.173 on the mean (0.161 to 0.186), with event 0.183,
result 0.149, actor 0.189 and makes 0.472 (0.431 to 0.514); visible 0.190 on the mean (0.179 to 0.203).

**The seeds barely matter.** Decoding is greedy. The base gave the same 4,730 answers at all three seeds. The adapter
changed 38 to 43 answers between seeds, and its covered mean was 0.7052, 0.7043 and 0.7041. The seeds measure the engine's
noise, not training: there is still one training seed.

**The held-out games agree with dev.** The replay 9B scores 0.705 covered here and 0.709 on dev. Found of total, covered,
seed 0: blocks 1 of 74, steals 76 of 146, turnovers 103 of 254. It gave the block letter once in 2,194 event answers.
The base answered "block" 1,381 times.

Cost: $9.03 by job time (frame build about $0.21, seed 0 $3.00, seeds 1 and 2 $5.82); the balance fell $9.39, to $52.64.

**One command for the judges** (`python3 -m hoops.judge --model Qwen/Qwen3.5-9B`, `--adapter` for the adapter). It
downloads the 9 games from public BARD, cuts the `late12` frames with the vLLM image's own ffmpeg, scores with the graphic
covered and prints the three scores and their mean. Tested on an H200 with no token and an empty work folder: the base scored
0.5318, the same as above, and the adapter 0.7046, inside the three seeds' 0.7041 to 0.7052. The frame build took 4 minutes
and each scoring 8; the job ran 22 minutes and cost $1.87. It runs in `halo:vllm-0.32.0-1.3.0`, not in the training image,
which has no vLLM.

## The 200 hand-labelled shots (Dec 4): the setup, fixed before any score

Adam approved scoring the base 9B and the replay 9B on his 200 labels. The set is scored once, so everything below was
written and committed before the first answer was read. Nothing was trained on these questions.

- **Labels.** All 200 clips of `hoops/gold_clips.json` are labelled, all from the 9 eval games, at this repository's BARD
  revision and with the contest definition of `hoops/tasks.py`. Two clips are marked "no shot" and are not asked, which
  leaves 198 questions each: catch 86 and dribble 112; contested 158 and open 40.
- **Wording.** The `catch` and `contest` prompts in `hoops/tasks.py`, unchanged since Dec 3. No wording is tried on
  these clips.
- **Frames.** The 12 `late12` frames of the clip's result row, with the score graphic covered.
- **Decoding.** Greedy, thinking off, the answer held to one letter, seed 0, one run a model.
- **Scores.** Per question: accuracy, balanced accuracy, the share of the larger class, each class's count, unparsed
  answers, and the adapter's change from the base paired by clip, with a 95% interval from 2,000 resamples of the clips.
- **No time rule.** First-touch and release times exist only for 50 training clips, not for these 200, so a
  "first touch to release" rule for catch or dribble cannot be scored here.
- **No rerun.** The result is recorded whatever it is.

**Result (one job, 7 minutes, $0.57; no unparsed answer).** 198 questions each.

| Question | Larger class | Model | accuracy | balanced accuracy | right, by class | answers given |
|---|---|---|---|---|---|---|
| catch or dribble | dribble, 0.566 | base | 0.535 | 0.570 | catch 72 of 86, dribble 34 of 112 | 150 catch, 48 dribble |
| | | replay 9B | 0.687 | 0.683 | catch 56 of 86, dribble 80 of 112 | 88 catch, 110 dribble |
| contested or open | contested, 0.798 | base | 0.788 | 0.494 | contested 156 of 158, open 0 of 40 | 196 contested, 2 open |
| | | replay 9B | 0.687 | 0.617 | contested 116 of 158, open 20 of 40 | 136 contested, 62 open |

Change from the base, paired by clip (2,000 resamples):

| Question | accuracy | balanced accuracy |
|---|---|---|
| catch or dribble | +0.152 (0.066 to 0.242) | +0.112 (0.035 to 0.195) |
| contested or open | -0.101 (-0.177 to -0.025) | +0.123 (0.039 to 0.212) |

- **Catch or dribble got better on both scores**, though nothing was trained on it. The adapter beats always answering
  "dribble" by 12 points of accuracy; the base was below it.
- **Contested or open is mixed.** The base answers "contested" almost every time, which matches the larger class and finds
  no open shot. The adapter finds half the open shots and loses 40 contested ones, so balanced accuracy rises and plain
  accuracy falls 10 points, to below always answering "contested".
- 198 clips and one run: the intervals are wide.

## The private Hugging Face repositories (Dec 4)

Both are private until Adam makes them public, which the final submission needs. Nothing of White Circle's can read them yet.

| Repository | Holds |
|---|---|
| model `airowe/qwen3.5-9b-bard-lora` | `checkpoints/9b-late12-replay/checkpoint-1670` without its optimizer, scheduler and random state, and a card. `adapter_model.safetensors` has the same sha256 as the bucket's copy (`914eb3a8`). |
| dataset `airowe/bard-clip-questions` | config `clips`: the late12 references of train (24,419 rows), dev (2,564) and eval (4,730). Config `replay`: the 2,293 stored answers. No frames. |

- The dataset files are `references/late12/<split>.jsonl` and `replay/Qwen3.5-9B.jsonl` with `messages` written as JSON
  text, so that one file has one type per column. The replay rows drop their empty `images` column.
- Both cards say the work is for the White Circle Halo Competition, as the rules ask.
- Adam confirmed the names and the licences on the cards (Dec 4): the adapter Apache 2.0, the base model's licence; the dataset CC BY-SA 4.0,
  because the replay rows hold ARC and Dolly questions, which are share-alike.
- `hoops.judge --adapter airowe/qwen3.5-9b-bard-lora` downloads the repository with a signed-in token. Without a token it
  is untested until the repository is public.

## One more 9B: 15 frames and repeated rare rows (Dec 4), fixed before the run

Adam approved one more 9B epoch (Dec 4): 15 frames a row instead of 12, with the rows the replay 9B answers worst shown
more than once. The run is `9b-late15-rare-replay`. The submitted adapter, its two Hub repositories and
`submission.yaml` stay as they are whatever it scores.

**What trains.** The `late15` rows of the 46 train games, repeated by `hoops/repeats.py` (mix `rare`), with the same
2,293 replay answers spread through them. Settings and seed are those of the replay 9B. A row is repeated for its own
question and BARD label and for nothing else: no model's answer, no dev or held-out game.

| Rows repeated | Rows | Times shown | Rows added |
|---|---|---|---|
| event rows that list a block | 401 | 3 | 802 |
| other event rows that list a turnover (every steal clip lists one) | 1,170 | 2 | 1,170 |
| result rows, missed with no rebound | 598 | 2 | 598 |
| result rows, made | 3,363 | 1.5: every second one twice | 1,681 |
| every other row | 18,887 | 1 | 0 |

That is 28,670 clip rows from 24,419, and 30,963 rows with the replay answers: 1,936 steps of 16 rows, against 1,670.

| Share of | Label | Before | After |
|---|---|---|---|
| event rows | block | 401 of 11,263, 0.036 | 1,203 of 13,235, 0.091 |
| | steal | 709, 0.063 | 1,427, 0.108 |
| | turnover | 1,185, 0.105 | 2,385, 0.180 |
| | 2-point shot | 4,229, 0.375 | 5,214, 0.394 |
| | 3-point shot | 3,391, 0.301 | 3,628, 0.274 |
| | free throw | 1,949, 0.173 | 1,952, 0.147 |
| | rebound | 3,654, 0.324 | 4,316, 0.326 |
| | foul | 1,738, 0.154 | 2,037, 0.154 |
| result rows | made | 3,363 of 6,661, 0.505 | 5,044 of 8,940, 0.564 |
| | missed, no rebound | 598, 0.090 | 1,196, 0.134 |
| | missed, rebound | 2,700, 0.405 | 2,700, 0.302 |
| clip rows | event | 0.461 | 0.462 |
| | result | 0.273 | 0.312 |
| | actor | 6,495, 0.266 | 6,495, 0.227 |
| all rows | replay | 2,293 of 26,712, 0.086 | 2,293 of 30,963, 0.074 |

- **Why by row and not by clip.** A block clip's result row is always a miss, and a made shot's event row is almost
  always one common letter. Repeating whole clips would push "missed" and the common letters along with the rare ones.
- **Risk: a "made" habit.** Made shots go from 0.505 to 0.564 of the result answers. The model could answer "made" more
  often without seeing more. Misses with no rebound are doubled beside them, the stratum the design review left open,
  so the extra result rows are not all makes. The report gives recall on makes and on each kind of miss, and how often
  "made" is answered.
- **Risk: answering "block" too often.** The base did, 776 times on 1,179 dev clips. Blocks go to 0.091 of event rows,
  3 times BARD's rate. The report gives how often each letter is given beside how often it is found.
- **Actor rows are not repeated**, so their share of the clip rows falls from 0.266 to 0.227; the count is unchanged.
  The replay share falls from 0.086 to 0.074. Either could cost a little on actor or on the general checks; the rule
  below reads both.
- **Two changes at once.** `late15` did not pass the layout rule on the 4B: it gained 0.013 on `late12`, under the 2
  points asked. This run changes the frames and the row mix together, so it cannot say which one helped or hurt.
- Training shuffles the rows, so a copy sits next to its original in the file only.

**Cost by step.** The balance is $50.14, all of it the hackathon coupon. The cap for everything here is $40, which
leaves $10.14. An H200 is $5.00 an hour. The replay 9B trained at 7.4 seconds a step on 12-frame rows, about 6,150
tokens a second; a 15-frame row is 3,660 tokens against 2,900, and the estimate adds 5% for longer rows.

| Step | Estimate | Cost | Timeout, the most it can bill |
|---|---|---|---|
| Train: unpack and decode 430,000 frames (about 40 min), then 1,936 steps (about 5 h) | 5 h 40 min | $28.30 | 6 h 30 min, $32.50 |
| Dev games, covered and visible | 17 min | $1.45 | 25 min, $2.08 |
| General-skills guard, base and adapter | 5 min | $0.45 | 12 min, $1.00 |
| Held-out games, base and adapter on `late15` frames, seed 0, only if the rule passes | 45 min | $3.75 | 50 min, $4.17 |
| Total | 6 h 47 min | $33.95 | $39.75 |

- Before each job the balance is read. No job starts if its timeout could take the balance under $10.14.
- The run saves a checkpoint every 100 steps and copies it to the bucket, so a timeout loses at most 100 steps. Going
  on from one costs the 40 minutes of setup again, and happens only if the remainder fits the cap.
- If the first steps run slower than 10.8 seconds each, the epoch would not fit 6 h 30 min: the job is stopped and
  reported, not left to run out.

**The rule, fixed now.** The new adapter is put to Adam as a replacement for the replay 9B only with all three of:

1. its covered dev mean is above the replay 9B's 0.709, and the gain's 95% interval is above zero (paired by clip,
   2,000 resamples; the replay 9B's answers are the stored `late12` ones);
2. none of event, result and actor is more than 2 points below the replay 9B's, covered;
3. MMLU-Pro, MMStar, IFEval strict and IFEval loose are each no more than 2 points below the base 9B.

One run, one seed. No tuning and no rerun, pass or fail. If it fails any line the replay 9B stays and the numbers are
reported. If it passes, the base and the new adapter are scored once on the 9 held-out games with `late15` frames, and
both sets of numbers go to Adam, who decides which adapter is submitted. The held-out answers are not read before the
rule's outcome is written down. Whatever the outcome, the report gives blocks, steals, turnovers and makes found, and
how often each letter and "made" are given.

### Dev result (Dec 5): the rule passes on all three lines

Written before any held-out answer of the new adapter was read. The run trained 1,936 steps in 5 h 5 min at 9.4
seconds a step, with no row dropped and no step skipped. The replay 9B's numbers are its stored `late12` answers; the
new adapter saw `late15` frames. Intervals are 95%, paired by clip, 2,000 resamples.

| The 5 dev games, graphic covered | replay 9B | `9b-late15-rare-replay` | gain |
|---|---|---|---|
| event, balanced accuracy | 0.791 | 0.825 | +0.034 (+0.016 to +0.052) |
| result, stratified accuracy | 0.834 | 0.872 | +0.037 (+0.011 to +0.063) |
| actor, exact | 0.502 | 0.542 | +0.039 (+0.013 to +0.067) |
| mean of the three | 0.709 | 0.746 | +0.037 (+0.023 to +0.051) |
| mean, graphic visible | 0.751 | 0.784 | +0.033 (+0.020 to +0.046) |

| General skills | base 9B | `9b-late15-rare-replay` |
|---|---|---|
| MMLU-Pro | 0.520 | 0.522 |
| MMStar | 0.672 | 0.690 |
| IFEval strict | 0.839 | 0.837 |
| IFEval loose | 0.882 | 0.876 |

1. The covered mean is 0.746 against 0.709 and the interval is above zero: pass.
2. Event, result and actor are each above the replay 9B's: pass.
3. The largest drop on the guard is 0.6 points, on IFEval loose: pass.

What the repeats did, graphic covered. "Found" is of the clips that hold the action; "given" is how often the model
names it over the 1,179 event questions, or says "made" over the 700 result questions.

| | in dev | replay 9B found | replay 9B given | new found | new given |
|---|---|---|---|---|---|
| block | 35 | 0 | 1 | 15 | 127 |
| steal | 74 | 29 | 63 | 37 | 63 |
| turnover | 127 | 46 | 86 | 72 | 115 |
| foul | 180 | 155 | 192 | 121 | 145 |
| made shot | 364 | 218 | 228 | 291 | 319 |

- Blocks are found now, 15 of 35, at the price of 112 false ones: the model names a block 127 times where 35 clips
  hold one. Balanced accuracy still rewards the trade, 0.665 against 0.500 on that action.
- Fouls fell from 155 found to 121. No foul row was repeated, so their share of the training rows shrank.
- Makes found rose from 218 to 291 of 364, while accuracy on misses fell from 0.970 to 0.917.
- With the graphic visible the new adapter finds 11 blocks, 43 steals, 82 turnovers and 336 makes.

Cost so far: training 356 minutes, $29.75; dev and guard $1.83. The balance was $18.56 before the held-out jobs, which
run as two jobs with a 30-minute limit each, $5.00 at most, 10 minutes more than the 50 planned and inside the $40 cap.

### Held-out result (Dec 5): ahead of the replay 9B on the mean, by less than on dev

Read after the rule passed. Seed 0 on each side, the 9 held-out games, 4,730 questions on 2,203 clips. The base and the
new adapter saw `late15` frames; the replay 9B's numbers are its stored `late12` answers at seed 0. Intervals are 95%,
paired by clip, 2,000 resamples.

| Graphic covered | base 9B | replay 9B | `9b-late15-rare-replay` | gain over replay 9B |
|---|---|---|---|---|
| event, balanced accuracy | 0.632 | 0.803 | 0.834 | +0.031 (+0.019 to +0.042) |
| result, stratified accuracy | 0.703 | 0.848 | 0.863 | +0.014 (-0.011 to +0.038) |
| actor, exact | 0.264 | 0.464 | 0.476 | +0.012 (-0.009 to +0.032) |
| mean of the three | 0.533 | 0.705 | 0.724 | +0.019 (+0.007 to +0.030) |
| mean, graphic visible | 0.557 | 0.750 | 0.769 | +0.019 (+0.009 to +0.029) |

Over the base with the same 15 frames the gain on the covered mean is +0.191 (+0.177 to +0.207), and +0.212 (+0.200 to
+0.225) with the graphic visible. The base scores 0.533 with 15 frames and 0.532 with 12 (mean of three seeds), so the extra
frames alone change nothing.

The gain over the replay 9B is half the dev gain of +0.037. Event is clearly ahead. Result and actor are ahead with
intervals that include zero, and with the graphic visible actor is level at 0.493.

Found and given, graphic covered, over the 2,194 event questions and the 1,227 result questions:

| | in held-out | base found | base given | replay 9B found | replay 9B given | new found | new given |
|---|---|---|---|---|---|---|---|
| 2-point shot | 777 | 255 | 367 | 632 | 790 | 691 | 878 |
| 3-point shot | 619 | 579 | 1,409 | 556 | 636 | 557 | 613 |
| free throw | 408 | 312 | 400 | 401 | 408 | 406 | 412 |
| rebound | 671 | 175 | 436 | 538 | 728 | 532 | 680 |
| foul | 363 | 109 | 159 | 293 | 378 | 207 | 255 |
| turnover | 254 | 6 | 15 | 103 | 155 | 154 | 223 |
| steal | 146 | 72 | 218 | 76 | 123 | 84 | 115 |
| block | 74 | 38 | 1,254 | 1 | 1 | 33 | 214 |
| made shot | 618 | 134 | 156 | 399 | 428 | 512 | 583 |

- Blocks found rose from 1 to 33 of 74, with 181 false ones. Turnovers found rose from 103 to 154 of 254, steals from
  76 to 84 of 146.
- Fouls found fell from 293 to 207 of 363, the same price as on dev.
- Makes found rose from 399 to 512 of 618, recall 0.646 to 0.828, while accuracy on misses fell from 0.952 to 0.883.
- With the graphic visible the new adapter finds 27 blocks (given 103), 97 steals, 174 turnovers, 302 fouls and 568
  makes.

The submitted adapter is unchanged: which one is submitted is Adam's choice. The whole run cost $35.00 of the $40 cap
(training $29.75, dev and guard $1.83, held-out $3.42) and left a balance of $15.14.

### Switched to this adapter (Dec 5), three scoring seeds

Adam chose the new adapter on Dec 5. Seeds 1 and 2 ran through `hoops.judge`, which now cuts 15 frames, with no token in
the job, graphic covered. The graphic-visible numbers stay at seed 0: two more visible runs would have taken the balance
under $10.

| Held-out, graphic covered, mean of seeds 0 to 2 | base 9B, `late15` | replay 9B, `late12` | `9b-late15-rare-replay` |
|---|---|---|---|
| event | 0.6324 | 0.8038 | 0.8335 |
| result | 0.7034 | 0.8459 | 0.8639 |
| actor | 0.2636 | 0.464 | 0.4802 |
| mean | 0.5331 | 0.7045 | 0.7259 |
| mean at each seed | 0.5330, 0.5333, 0.5330 | 0.7052, 0.7043, 0.7041 | 0.7242, 0.7262, 0.7273 |

- Model repository `airowe/qwen3.5-9b-bard-lora`: the new adapter at `4dff35c1`, `adapter_model.safetensors` sha256
  `543b8879cffba597...`. The replay 9B stays at tag `replay-9b-late12` (`6fe7b708`).
- Dataset repository `airowe/bard-clip-questions`: the `late15` rows with the training repeats at `d8fb72de`, 28,670
  train rows. The `late12` rows stay at tag `late12` (`2ed54208`). Both repositories are still private.
- The scoring job took 46 minutes, $3.92. The whole run, scoring included, cost $38.92 of the $40 cap and left a
  balance of $11.23.

## Running it: one set of steps, any host

`hoops/job.py` holds the steps (`build`, `resume-check`, `train`, `score`), each one command in a container. They keep what
must last under `/mnt/halo` and use `/work` for local disk. `hoops/launch.py` prints the command for a host and starts
nothing. It ships committed files only.

```bash
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops train --model Qwen/Qwen3.5-4B --layout late12 --run 4b-late12
python3 -m hoops.launch docker --gpu B200 --store /data/store --work /data/work train --model Qwen/Qwen3.5-4B --layout late12 --run 4b-late12
```

Order: `build` for dev, then train; `resume-check`; `train` then `score --split dev` per layout; `choose_layout` on the three
masked reports. A run can be scored only once it has reached its last step.

**A stopped run goes on.** The recipe saves optimizer, scheduler and random state every 100 steps, and the job copies each
finished checkpoint to the store. Running the same command again goes on from the newest one, so a stop costs at most 100
steps plus setup. `resume-check` tests this on the GPU first: it trains 20 steps, trains the last 10 again from step 10, and
fails unless the learning rates match and the losses stay within 0.02. It passed on an H200 on Dec 3 with the 4B at 15 frames:
learning rates equal, largest loss gap 0.005.

| | Hugging Face Jobs | Docker host such as Lambda |
|---|---|---|
| GPU | H200, $5.00 an hour; no B200 | B200 at $7.99 or H100 at $4.89; no H200 listed on demand |
| Account | sign in with `hf auth login`, a positive credit balance | an account, a payment method, an SSH key |
| Storage | a private bucket: `hf buckets create halo-hoops --private` | two folders on the machine's disk; copy the store off before deleting the machine |
| Code | the first printed command copies it to a folder of the same bucket, the second mounts it | copy the folder over, pass `--code` |
| Disk | the machine's own 3 TB | about 600 GB free for all three layouts |
| Time limit | 30 minutes unless set; the printed command sets it | none: it bills until somebody ends it |
| Images | pulls the public ones | Docker with the NVIDIA runtime, then the same images |

**Ran on Hugging Face Jobs (Dec 3).** The frame builds, the resume check and the scoring of its 20-step adapter. Two things
about that host shape the code:

- **A bucket mount drops large files.** It uploads a file after it is closed and gives up soon after the job ends. The 37 GB
  train archive vanished while its job reported success, and a 37 GB test file did the same; `fsync` returns at once and does
  not help. Frames are now one archive per game, about 0.7 GB, with a list of sizes written last, and `unpack` refuses a
  split with a missing or short part.
- **A container sees its host's processors, not its own.** The frame build sets its own number of workers and gives each
  ffmpeg one thread.

**Row preparation now fits an ordinary machine.** It held 1,000 decoded rows per worker, which is why it needed 320 GB. In
batches of 32 a worker peaks at about 4 GB, and Halo still finds the result. It runs at the start of the training job: the
15-frame cache is about 160 GB, more than is worth moving between machines.

## Design review (Dec 1)

Three independent designs were written against the same brief, then scored by a separate judge. The judge and I both
picked candidate 1 as the base: it is the only one that measured the made/missed shortcut. On single field goals,
"a rebound is listed, so it missed" scores 90.8% without looking at the ball. The judge spot-checked its numbers
against the label files. All three designs agreed on:
keep clip-level rows (no play-by-play localization), carve a dev split, drop Violation, admit teacher labels only
through the gold gate, guard general skills with self-distilled replay rows, and score base and adapter in one command
with 3 seeds that change something.

Landed today: the dev split and duplicate drops, Violation removed, and LoRA on the 24 linear-attention layers
(`in_proj_qkv`, `in_proj_z`, `out_proj`; the old targets adapted attention in only 8 of 32 layers).

Built since: the three result strata and the rebound rule printed beside the model, forced answer formats with the unparsed
rate, the general-skills guard, the length check, and the frame comparison below. Still open: training more on
missed shots with no rebound, scoring with three seeds and an interval for the final report, and replay rows answered by the
base model if the guard falls more than 2 points.

Rejected: an ordered `plays` answer as the run 1 headline (more parsing and scoring code for one run; revisit after
run 1), retraining on all 51 games for the shipped model (the shipped model would never be checked on dev), and 16
frames at 576x320 (jersey digits are about 10 px at 672x384 already).

## Smoke test (Dec 2, 20 steps, batch 4 x accumulation 4, 1,052 rows from 2 train games)

Both models train on both GPUs. On Dec 1 neither trained on an H100: fla 0.6 refuses Qwen3.5's gated delta-rule backward
under the images' Triton 3.6 ([whitecircle/halo#309](https://github.com/whitecircle/halo/issues/309)). Halo's fix runs
that one kernel in torch, and the merge above brings it in. Adam approved the B200 on Dec 1; where the next runs
happen is undecided, and `run.hardware` in the manifest follows that choice. Same rows, seed and recipe for all four runs, one run each, no tilelang:

| | 4B, H100 | 4B, B200 | 9B, H100 | 9B, B200 |
|---|---|---|---|---|
| Loss, step 1 → 5 → 20 | 2.023 → 0.492 → 0.275 | 2.017 → 0.490 → 0.274 | 1.129 → 0.434 → 0.236 | 1.135 → 0.440 → 0.238 |
| Token accuracy, step 1 → 20 | 0.72 → 0.90 | 0.72 → 0.90 | 0.73 → 0.94 | 0.73 → 0.92 |
| Seconds per step (16 rows), mean of steps 3 to 20 | 4.51 | 2.04 | 5.71 | 2.85 |
| Peak allocated, GB | 23.0 | 23.0 | 33.1 | 33.1 |
| One epoch, about 1,520 steps | 1.9 h | 0.9 h | 2.4 h | 1.2 h |
| GPU price of that epoch | $8.17 | $6.45 | $10.35 | $9.01 |

The epoch is all 24,419 rows, 1,527 steps: Halo copies 100 of them as a test split and still trains on them. Prices are Modal's on Dec 2, $4.29 an
hour for an H100 and $7.49 for a B200, and leave out CPU, memory, startup, saves and row preparation. The Dec 1 projection
of 4.5 B200-hours for the 9B was wrong: it averaged the one-time kernel compile at step 1 into every step.

**Preparing the rows (Dec 2, on Modal).** Halo opens every row's images before step 1. On the full train file one H100 had
done 11,956 of 24,419 rows after 24 minutes, so about 49 minutes of idle GPU, and the job was stopped. Halo can train from
rows prepared ahead of time (`scripts/before_training/`), but those store raw pixels, about 600 GB here. `prepare` in
`hoops/modal_app.py` instead runs Halo's own image map on 48 CPU cores and 320 GB of memory, and the training run reads
its cache: it loaded in under 2 minutes, and step 1 came about 4 minutes after the data load began.

## Run 1: 9B, one epoch on the B200 (Dec 2, stopped at step 709 of 1,527)

Adam stopped all work on Modal, so the run ended at 46% of the epoch. Nothing failed. Loss 0.962 at step 1, 0.202 at
step 20, 0.082 at step 300, 0.109 at step 709; 2.79 s a step. The adapters at steps 400 and 600 are on the Modal volume
under `checkpoints/bard-9b-e1`. They hold no optimizer state, so training cannot resume exactly from them. Neither has
been scored.

LoRA r 32, linear attention included, trains 61M parameters on the 4B (1.3%) and 80M on the 9B (0.85%). All 60 games are
built: 24,419 train rows, 2,564 dev and 4,730 eval, about 2,110 tokens each (8 frames x 252 + prompt).
`hoops/check_lengths.py` has counted every one; the longest is 2,125 tokens against `max_length` 4096.

## Baselines (zero-shot, the 9 eval games, greedy, thinking off, seed 0)

These are the bars. Answers are held to each task's `answer_regex` (vLLM structured outputs), so no row is unparsed.

| Task (n) | Metric | Qwen3.5-9B | Qwen3.5-4B |
|---|---|---|---|
| event (2,194) | balanced over A–H | 0.619 | 0.629 |
| | exact set | 0.105 | 0.115 |
| result (1,227) | balanced (M / X recall) | 0.663 (0.34 / 0.99) | 0.539 (0.80 / 0.27) |
| | stratified (made / missed+rebound / missed, no rebound) | 0.768 (0.34 / 0.99 / 0.97) | 0.457 (0.80 / 0.27 / 0.30) |
| actor (1,309) | number + colour exact | 0.251 | 0.162 |

Event per class, 9B: 2PT 0.56, 3PT 0.65, FT 0.85, rebound 0.57, foul 0.63, turnover 0.51, steal 0.73, block 0.46.
The 9B base leans "missed" (it catches 34% of makes); the 4B leans "made". Always answering "missed" scores 0.5
balanced and 0.667 stratified. Free decoding (the first run) gave the 9B 0.630 /
0.167 on event and left 97% of the 4B's actor answers unparsed; the forced format costs the 9B some exact-set
matches and turns the 4B's actor score from a format failure into a reading.

Where the 9B's first baseline time went: frames were read from the volume one JPEG at a time (~29 ms each, 15.7
min for the eval set) before any generation; generation itself took under 5 min. Frames now load on 32 threads in
512-row chunks, and the 4B forced-format run took 7.6 min end to end.

## Muse Glimmer 30B against the 9B (Dec 2, untrained, the 5 dev games)

Would a second model be worth training? Meta's Muse Glimmer 30B reads images, is Apache 2.0 and has its own track. Both
models answered the same 2,564 rows, greedy, forced format, seed 0, with no reasoning before the answer. The bar was a clear
win on result and actor. It did not win either, so it is not trained.

| Task (rows) | Metric | Qwen3.5-9B | Muse Glimmer 30B |
|---|---|---|---|
| event (1,179) | balanced | 0.606 | 0.569 |
| event (1,179) | every tag right | 0.088 | 0.119 |
| result (700) | balanced | 0.732 | 0.523 |
| result (700) | exact | 0.721 | 0.504 |
| actor (685) | number + colour exact | 0.247 | 0.247 |

Glimmer answers "missed" on 683 of 700 shots. It is built to reason first, so it may do better with reasoning on; that was
not tested. Its prompt states the day's date, which its template adds.

## General-skills guard (base models, greedy, thinking off, seed 0)

The fixed items an adapter is compared on: 500 MMLU-Pro, 500 MMStar, all 541 IFEval prompts (`hoops/guard.py`).
Choice answers are forced to a letter with no reasoning, so these are not comparable to published scores.

| Base | MMLU-Pro | MMStar | IFEval strict | IFEval loose |
|---|---|---|---|---|
| Qwen3.5-9B | 0.520 | 0.668 | 0.834 | 0.876 |
| Qwen3.5-4B | 0.448 | 0.590 | 0.815 | 0.861 |

## Shot-timing test (Dec 2): failed, 33 of 50

Could a public detector find the moment of the shot, so the frames could centre on it? The bar, set before any detector
ran, was 40 of 50 training clips (`hoops/shot_clips.json`) with the release within 0.5 s of the pick and the box on the
shooter. The detector was Roboflow's `basketball-player-detection-3-ycjdo/13` (RF-DETR medium, CC BY 4.0) at 10 frames a
second, and `hoops/shots.py` picked the strongest held shooting pose. One reader, the coding agent, judged every pick by
eye from close-ups; nobody has checked those calls.

| | Right | Of |
|---|---|---|
| All clips | 33 | 50 |
| 3-point shots | 20 | 25 |
| 2-point shots | 13 | 25 |

- The wrong picks (counting from 0 in `shot_clips.json`) are 0, 1, 5, 6, 7, 10, 13, 19, 24, 30, 36, 39, 40, 41, 42, 45
  and 48. They are players calling for the ball, passes, rebounds, defenders with their hands up, a referee and an
  advertising board. Clips 0 and 10 have the right moment with the box on another player.
- Three picks (9, 44, 46) box the shooter together with a defender and count as right.
- Evenly spaced frames already come close: in the 33 clips found, the nearest of the 8 is a median 0.33 s from the pick
  and at most 0.82 s.
- Picks scoring 0.55 or more were right 21 times of 24, but that cutoff was chosen after seeing the answers.
- So no frame or crop depends on this detector. It ran on CPU, 24 minutes for the 50 clips.

Two things seen while judging:

- **Some jersey colour labels are wrong.** Two of the 50 clips' games showed it; the check of all 60 games is the next
  section.
- **The scoreboard can give the result away.** The score on screen changes in some clips after a made shot, so a
  made/missed answer may come from reading it. Measure that before claiming the model sees the shot go in.

## Jersey colour check (Dec 2): one training game corrected

BARD gives each game two colours, one per team. One frame from each of the 60 games was compared by eye with the jersey
numbers listed under each colour. Nobody has checked those calls, and one frame cannot show an error in a single clip.

- **One swap, in training.** In `gsw-vs-mem-0022400366` the Warriors wear dark navy and are labelled red, and Memphis
  wears red and is labelled blue. BARD's labels
  gave all 138 of its actor rows the wrong colour. `SWAPPED_COLORS` in `hoops/bard.py` swaps the two (Adam approved, Dec 2);
  the rebuilt train file differs in those 138 rows and nowhere else. Every other label is as BARD ships it.
- **No swap in the 5 dev or 9 eval games.**
- **Debatable shades.** The label is on the right team, but another colour word fits as well or better:

| Game | Split | Team | Label | Jersey in the frame | Actor rows |
|---|---|---|---|---|---|
| `was-vs-cha-0022400860` | eval | Charlotte | blue | purple | 58 |
| `mem-vs-nop-0022400923` | eval | New Orleans | blue | purple or navy | 66 |
| `gsw-vs-nyk-0022400885` | eval | Warriors | blue | near-black navy | 69 |
| `nop-vs-ind-0022401216` | train | New Orleans | blue | purple or navy | 68 |
| `min-vs-sas-0022401218` | train | Spurs | white | pale blue | 58 |
| `min-vs-sas-0022401218` | train | Minnesota | green | black, green trim | 55 |
| `cle-vs-bkn-0022401224` | train | Brooklyn | gray | black and gray | 75 |
| `was-vs-mil-0022400382` | train | Washington | white | pale gray-blue | 74 |
| `bos-vs-was-0022401217` | dev | Washington | gray | pale gray-blue | 59 |

The three eval teams hold 193 of the 1,312 eval actor rows. The last two rows are the same jersey under two names.

- **Single-action slips.** 36 of 23,523 actions carry a number seen at most twice under that colour and at least 8 times
  under the other in the same game. Of those, 14 are train actor rows, 1 is a dev actor row and none is an eval actor
  row. Both teams can share a number, so these are suspects. One is confirmed by eye: the Milwaukee shooter in
  `was-vs-mil-0022400382/314` wears green and is labelled white.

## GPU-hours ledger

| Date | Job | GPU | Minutes | Notes |
|---|---|---|---|---|
| Dec 1 | teacher probe, 5 clips | H100 | 7.8 | includes loading the 62 GB model |
| Dec 1 | smoke 4B, 9B (failed: fla on Hopper) | H100 | 8.3 + 3.5 | |
| Dec 1 | smoke 4B, 20 steps | B200 | 3.2 | |
| Dec 1 | smoke 9B, 20 steps | B200 | 5.3 | |
| Dec 1 | score probe, 20 rows (+ short grpclib crash loops) | H100 | 3.0 | |
| Dec 1 | baseline 9B, eval games, free decoding | H100 | 89.0 | mostly serial frame reads; see Baselines |
| Dec 1 | baseline 4B, eval games, free decoding | H100 | 12.4 | |
| Dec 2 | baseline 9B, forced format (serial frame reads) | H100 | 23.4 | 15.7 min of it reading frames |
| Dec 2 | baseline 4B, forced format (parallel frame reads) | H100 | 7.6 | |
| Dec 2 | guard, base 9B and 4B | H100 | 4.1 + 3.2 | |
| Dec 2 | smoke 4B on the full row file, stopped before step 1 | H100 | about 25 | Halo was opening every row's images |
| Dec 2 | smoke 4B, 9B, 20 steps, merged Halo | H100 | 5.4 + 3.5 | |
| Dec 2 | smoke 4B, 9B, 20 steps, merged Halo | B200 | 2.2 + 2.3 | |
| Dec 2 | Muse Glimmer probes (one failed at start) | H100 | 0.6 + 6.0 | |
| Dec 2 | base 9B and Muse Glimmer, dev games | H100 | 26.9 + 31.6 | mostly first-time frame reads |
| Dec 2 | 9B epoch, stopped at step 709 | B200 | 38.7 | container start to stop |
| | **total** | | **5.3 h** | frame builds, length check, gold encodes and row preparation ran on CPU; Modal billed $43.99 in all |

## Writeup notes

- **Retraining runs on either GPU type.** Qwen3.5's LoRA SFT needs the merged `halo/` to train on an H100: the 1.3.0
  image's own copy fails at step 0 ([whitecircle/halo#309](https://github.com/whitecircle/halo/issues/309)). The H100 has run
  20 steps, never a full epoch.
- Print the "a rebound is listed, so it missed" rule (90.8% on single field goals) beside the made/missed score, and
  the label co-occurrence (Rebound ⇒ a missed shot 97.7%) beside the event score.

## Open items for Adam

- Sync the public fork's `competition` branch: it is still at e4048dd7, so it does not hold `base_commit` db5cca3f.
- Post the reply to whitecircle/halo#309 (draft in the session notes folder).
- White Circle: is publishing clip references instead of frames acceptable.
- What to train next: the 9B and the 4B both lean on the score graphic for makes, and actor is right half the time. A second 9B seed or any further run needs a new yes.
- Make `airowe/qwen3.5-9b-bard-lora` and `airowe/bard-clip-questions` public.
- `submission.yaml` names both repositories. Still empty: `run.command` and `run.minutes`, `finetune.post`, `builds_on`,
  `trajectories`, `artifacts`, `writeup`, the fork's branch in `SUBMISSION.md`. `result` now holds the 9 held-out games at 3 scoring seeds.
