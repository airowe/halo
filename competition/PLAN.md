# Plan: a public basketball frame reader (ft-hf, Qwen/Qwen3.5-9B)

Working plan for the entry; `SUBMISSION.md` is the one-page description judges read.

## Goal

One Qwen3.5 model, LoRA SFT in Halo on public data only, that reads 8 frames of a basketball broadcast clip and
answers short questions about it. Qwen3.5-4B trains alongside; whichever holds up ships.

## Data: BARD

`GabrieleGiudici/BARD` at `d98a075d`, CC BY 4.0: 60 NBA 2024-25 games, 14,676 clips of 3–38 s, 720p at 60 fps.

- **Labels are per clip, not per moment.** Each clip lists its actions in order (1 to 5; 42% have 2 or more), each
  with type, made/missed for shots, assisted, the acting player's jersey number and colour, and an assister.
  There are no action timestamps, so a row shows 8 frames spread evenly over the whole clip, not 2 fps around a
  moment. A finer cut can come later from the on-screen game clock and NBA play-by-play.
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
| catch | single-field-goal clips | A catch / B dribble | NVIDIA teacher, after a hand check |
| contest | single-field-goal clips | C / O | NVIDIA teacher, after a hand check; definition `CONTEST_DEFINITION` (Adam, 2026-11-25), quoted verbatim |

The NVIDIA model was fine-tuned only on questions built from BARD's labels, so its catch and contest answers are
zero-shot. They train nothing until a hand check on training clips says they are usable.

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
| `hoops/frames.py` | 8 evenly spaced frames, saved at 672x384 (252 vision tokens each) so train and eval see the same pixels |
| `hoops/tasks.py` | each task's prompt, label rule and parser; teacher questions |
| `hoops/rows.py`, `hoops/build_rows.py` | Halo rows (frame paths) and public references (clip + frame indices) |
| `hoops/scoring.py`, `hoops/eval.py` | per task: exact match, per-class and balanced accuracy, unparsed rate; vLLM, greedy, thinking off |
| `hoops/teacher.py` | NVIDIA model on shot clips, resumable |
| `hoops/hosted_teacher.py` | a hosted open-weight model on the 50 hand-check clips, resumable |
| `hoops/modal_app.py` | build (CPU), train (Halo `blackwell-1.3.0` on a B200, or `hopper-1.3.0` on an H100), score (Halo `vllm-0.32.0-1.3.0`), teacher |
| `examples/sft/qwen3_5/qwen3.5-bard-lora.yaml` | the Halo recipe |

Training on Modal runs this checkout's `halo/`, mounted at `/opt/halo` beside the image's own 1.3.0 copy; the job stops if
`halo` imports from anywhere else. `base_commit` is Halo's `competition` at db5cca3f, merged Dec 2. Its `pyproject.toml`
and `uv.lock` are still the image's.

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

Next, in order, each with its source:

| Change | From | Gate |
|---|---|---|
| Result scored in three strata (made; missed with rebound; missed without), the 90.8% rule printed beside the model, train oversamples missed-without-rebound | C1 | |
| Catch/dribble labels from NBA shot titles in `dataset.csv` (Driving/Pullup/Step Back = dribble; Cutting/Alley Oop/Putback/Tip/assisted jump shot = catch): ground truth for the teacher check | C1 | |
| Frame plan bake-off on 4B: 8 even (now) vs 12 weighted to the clip's end (98.1% of clips are the event video of their last action), plus a shifted-frames test | C1, C3 | keep 12-end only if ≥2 pts better on dev |
| One eval engine scoring base (`lora_request=None`) and adapter; seeds vary frame phase and menu order; paired bootstrap CI | C3, C1 | |
| Answer format forced by regex for base and adapter alike; unparsed rate reported | C2 | |
| General-skills guard: IFEval, MMLU-Pro and MMStar subsets, base vs adapter; replay rows answered by the base model, some with thinking on | C2 | drop over 2 pts → lr 5e-5, more replay |
| Token-count assert before training, so an overlong row cannot stop a run | C3 | |
| Merged-checkpoint eval if vLLM cannot load LoRA on the linear-attention modules | C2 | |

Rejected: an ordered `plays` answer as the run 1 headline (more parsing and scoring code for one run; revisit after
run 1), retraining on all 51 games for the shipped model (the shipped model would never be checked on dev), and 16
frames at 576x320 (jersey digits are about 10 px at 672x384 already).

## Smoke test (Dec 2, 20 steps, batch 4 x accumulation 4, 1,052 rows from 2 train games)

Both models train on both GPUs. On Dec 1 neither trained on an H100: fla 0.6 refuses Qwen3.5's gated delta-rule backward
under the images' Triton 3.6 ([whitecircle/halo#309](https://github.com/whitecircle/halo/issues/309)). Halo's fix runs
that one kernel in torch, and the merge above brings it in. **B200 stays the training GPU** (Adam approved, Dec 1;
manifest `run.hardware: B200`). Same rows, seed and recipe for all four runs, one run each, no tilelang:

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

**Prepare the rows before renting the GPU.** Halo opens every row's images before step 1. On the full train file one H100 had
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
- White Circle: is publishing clip references instead of frames acceptable; are open-weight teacher labels fine.
