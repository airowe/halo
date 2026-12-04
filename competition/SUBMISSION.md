# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @airowe
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Qwen3.5-9B gets one LoRA epoch (r 32) with Halo's SFT trainer so that it can look at 12 frames of an NBA broadcast clip and
say which actions happen, whether the shot went in, and which player acted. The questions and answers are built from the
public BARD labels by the code in `hoops/`; the recipe is `examples/sft/qwen3_5/qwen3.5-bard-lora.yaml`. The 12 frames sit
late in the clip, where the shot usually is. The base model's own answers to 2,293 general text questions are mixed into the
24,419 clip rows, so that the adapter keeps the base model's general skills.

## Result

Not final: these are the 5 BARD dev games (2,564 questions on 1,183 clips). The 9 held-out games are not scored yet.

The mean of the three scores goes from 0.5255 for the base model to 0.7091 for the adapter, as a fraction correct. Conditions:
12 frames a clip, score graphic covered, greedy decoding, thinking off, answer format forced, seed 0, one run a side, vLLM
on one H200.

- Event, balanced accuracy over 8 actions (1,179 questions): 0.6008 to 0.7909.
- Shot result, mean accuracy over makes and two kinds of miss (700 questions): 0.6692 to 0.8342.
- Actor, exact match on jersey number and colour (685 questions): 0.3066 to 0.5022.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

The model trains on three questions built from BARD's labels: what happened, whether the shot went in, and who acted. Training
runs on one GPU with this repository's `halo/`. The submitted adapter trained on one H200 with the public
`halo:hopper-1.3.0` image, through Halo's torch backward for linear attention (whitecircle/halo#309):

```bash
python3 -m hoops.job train --model Qwen/Qwen3.5-9B --layout late12 --run 9b-late12-replay --replay
```

`run.command` in the manifest is still empty: no reproduce command has been run from a fresh clone yet.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- It finds 0 of 35 blocks, 29 of 74 steals and 46 of 127 turnovers on the dev games.
- It leans on the score graphic to tell a make from a miss: recall on made shots is 0.599 with the graphic covered.
- Actor is right about half the time.
- MMLU-Pro is 2 points below the base, 0.500 against 0.520 on 500 questions.
- One training seed, and one scoring run a side.
- On an H100 and a B200 we ran only a 20-step check, not a full training run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @airowe, 2026-12-01
