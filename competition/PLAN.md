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
zero-shot. They train nothing until Adam's blind gold set (held-out games only) says they are usable.

## Code

| Path | What |
|---|---|
| `hoops/bard.py` | pinned revision, label parsing, frozen split |
| `hoops/frames.py` | 8 evenly spaced frames, saved at 672x384 (252 vision tokens each) so train and eval see the same pixels |
| `hoops/tasks.py` | each task's prompt, label rule and parser; teacher questions |
| `hoops/rows.py`, `hoops/build_rows.py` | Halo rows (frame paths) and public references (clip + frame indices) |
| `hoops/scoring.py`, `hoops/eval.py` | per task: exact match, per-class and balanced accuracy, unparsed rate; vLLM, greedy, thinking off |
| `hoops/teacher.py` | NVIDIA model on shot clips, resumable |
| `hoops/modal_app.py` | build (CPU), train (Halo `hopper-1.3.0`), score (Halo `vllm-0.32.0-1.3.0`), teacher |
| `examples/sft/qwen3_5/qwen3.5-bard-lora.yaml` | the Halo recipe |

Halo on Modal is the image's 1.3.0, whose `halo/`, `pyproject.toml` and `uv.lock` are identical to `base_commit`.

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

## Smoke test (Dec 1, 20 steps, batch 4 x accumulation 4, 1,052 rows from 2 train games)

**Training runs on B200, not H100** (Adam approved, Dec 1; manifest `run.hardware: B200`; reported as
[whitecircle/halo#309](https://github.com/whitecircle/halo/issues/309)). On Hopper, fla 0.6 refuses Qwen3.5's gated delta-rule backward under the images'
Triton 3.6 ("Triton >= 3.4.0 and < 3.7.1 on Hopper GPUs produces incorrect results"). Both models failed at step 0 on
H100. `train` now uses `halo:blackwell-1.3.0` on a B200: the same Halo release, no dependency change. Scoring and the
teacher stay on H100.

| | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| Loss, step 1 → 5 → 20 | 2.02 → 0.49 → 0.28 | 1.14 → 0.44 → 0.24 |
| Token accuracy, step 1 → 20 | 0.72 → 0.90 | 0.73 → 0.91 |
| Seconds per step (16 rows) | 7.1 | 10.8 |
| Trainable (LoRA r 32 incl. linear attention) | 61M (1.3%) | 80M (0.85%) |

All 60 games are built: 24,419 train rows, 2,564 dev and 4,730 eval. Rows are about 2,110 tokens each (8 frames x 252 +
prompt), uniform. `hoops/check_lengths.py` has counted every one; the longest is 2,125 tokens against `max_length` 4096.
Projection for one epoch of the run 1 mix (~24k rows, ~1,500 steps): 9B about 4.5 B200-hours, 4B about 3.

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

## Jersey colour check (Dec 2): one game swapped, no label changed yet

BARD gives each game two colours, one per team. One frame from each of the 60 games was compared by eye with the jersey
numbers listed under each colour. Nobody has checked those calls, and one frame cannot show an error in a single clip.

- **One swap, in training.** In `gsw-vs-mem-0022400366` the Warriors wear dark navy and are labelled red, and Memphis
  wears red and is labelled blue. All 138 of its actor rows carry the wrong colour. The fix is to swap the two labels.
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
| | **total** | | **2.8 h** | frame builds, length check and gold encodes ran on CPU |

## Writeup notes

- **Retraining needs Blackwell.** Qwen3.5's LoRA SFT fails at step 0 on H100 under Halo 1.3.0: fla refuses the
  gated delta-rule backward under the images' Triton 3.6
  ([whitecircle/halo#309](https://github.com/whitecircle/halo/issues/309)). Retrain on a B200 or B300 with
  `halo:blackwell-1.3.0`. Scoring (vLLM) runs on either.
- Print the "a rebound is listed, so it missed" rule (90.8% on single field goals) beside the made/missed score, and
  the label co-occurrence (Rebound ⇒ a missed shot 97.7%) beside the event score.

## Open items for Adam

- Ask the organizers (Discord or halo@whitecircle.ai) whether B200-only training is fine for a Qwen3.5 ft-hf entry,
  since a Hopper retrain hits #309. Draft in the session notes folder.


- Label the gold set: 200 pre-registered eval-game field goals (`hoops/gold_clips.json`) on a private labeling
  page, re-encoded at 270p and 12 fps with no audio, title or labels. About 1 to 1.5 hours. Answers save as you go;
  export the JSON when done. Used once, for the final report only.
- White Circle: is publishing clip references instead of frames acceptable; are open-weight teacher labels fine.
