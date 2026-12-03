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

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

The model trains on three questions built from BARD's labels: what happened, whether the shot went in, and who acted. Training
runs on one GPU with this repository's `halo/`: a B200 with the public `halo:blackwell-1.3.0` image, or an H100 with
`halo:hopper-1.3.0`, through Halo's torch backward for linear attention (whitecircle/halo#309).

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

- On an H100 we ran only a 20-step check, not a full training run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @airowe, 2026-12-01
