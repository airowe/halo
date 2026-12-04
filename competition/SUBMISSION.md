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

On the 9 held-out BARD games (4,730 questions on 2,203 clips), the mean of the three scores goes from 0.5318 for the base
model to 0.7045 for the adapter, as a fraction correct. Conditions: 12 frames a clip, score graphic covered, greedy decoding,
thinking off, answer format forced, vLLM on one H200, each side scored at seeds 0, 1 and 2 and averaged. The base gave
identical answers at every seed; the adapter scored 0.7052, 0.7043 and 0.7041.

- Event, balanced accuracy over 8 actions (2,194 questions): 0.6208 to 0.8038.
- Shot result, mean accuracy over makes and two kinds of miss (1,227 questions): 0.6997 to 0.8459.
- Actor, exact match on jersey number and colour (1,309 questions): 0.275 to 0.464.
- Mean of the three with the score graphic visible: 0.5595 to 0.7502.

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

The eval is one command, run in the public `halo:vllm-0.32.0-1.3.0` image on one GPU. It downloads the 9 held-out games
from public BARD, cuts the frames and prints the scores, with no token and nothing installed. As written it scores the base
model; `--adapter` with the adapter's folder or Hub repository scores the submission, and `--seed` sets the seed:

```bash
python3 -m hoops.judge --model Qwen/Qwen3.5-9B
```

The adapter is `airowe/qwen3.5-9b-bard-lora` and the rows are `airowe/bard-clip-questions`, both on Hugging Face and both
still private. The dataset names BARD clips and frame indices and holds no frames; its test split is the eval data.
`run.command` in the manifest is still empty: no reproduce command can name the adapter until it is public.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- It finds 1 of 74 blocks, 76 of 146 steals and 103 of 254 turnovers on the held-out games.
- It leans on the score graphic to tell a make from a miss: recall on made shots is 0.644 with the graphic covered and 0.895 with it visible.
- Actor is right about half the time.
- MMLU-Pro is 2 points below the base, 0.500 against 0.520 on 500 questions.
- One training seed.
- On an H100 and a B200 we ran only a 20-step check, not a full training run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @airowe, 2026-12-01
