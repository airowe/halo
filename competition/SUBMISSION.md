# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @airowe
- Branch of the public fork that holds the final code: work

## What changed and why

Qwen3.5-9B gets one LoRA epoch (r 32) with Halo's SFT trainer so that it can look at 15 frames of an NBA broadcast clip and
say which actions happen, whether the shot went in, and which player acted. The questions and answers are built from the
public BARD labels by the code in `hoops/`; the recipe is `examples/sft/qwen3_5/qwen3.5-bard-lora.yaml`. The 15 frames sit
late in the clip, where the shot usually is. The rows with the rarest answers (blocks, turnovers, misses with no rebound,
makes) are shown more than once, which turns 24,419 clip questions into 28,670 rows. The base model's own answers to 2,293
general text questions are mixed in, so that the adapter keeps the base model's general skills.

## Result

On the 9 held-out BARD games (4,730 questions on 2,203 clips), the mean of the three scores goes from 0.5331 for the base
model to 0.7259 for the adapter, as a fraction correct. Conditions: 15 frames a clip, score graphic covered, greedy decoding,
thinking off, answer format forced, vLLM on one H200, each side scored at seeds 0, 1 and 2 and averaged. The base scored
0.5330, 0.5333 and 0.5330; the adapter 0.7242, 0.7262 and 0.7273.

- Event, balanced accuracy over 8 actions (2,194 questions): 0.6324 to 0.8335.
- Shot result, mean accuracy over makes and two kinds of miss (1,227 questions): 0.7034 to 0.8639.
- Actor, exact match on jersey number and colour (1,309 questions): 0.2636 to 0.4802.
- Mean of the three with the score graphic visible, seed 0: 0.5568 to 0.7691.

An earlier adapter trained on 12 frames with no repeated rows scored 0.7045 (three seeds). It stays in the adapter's
repository at tag `replay-9b-late12`.

## How to reproduce

```bash
python3 -m hoops.job train --model Qwen/Qwen3.5-9B --layout late15 --run 9b-late15-rare-replay --replay --repeat rare
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

The model trains on three questions built from BARD's labels: what happened, whether the shot went in, and who acted. Training
runs on one GPU with this repository's `halo/`. The submitted adapter trained on one H200 with the public
`halo:hopper-1.3.0` image, through Halo's torch backward for linear attention (whitecircle/halo#309), in 5 hours 5 minutes:

```bash
python3 -m hoops.job train --model Qwen/Qwen3.5-9B --layout late15 --run 9b-late15-rare-replay --replay --repeat rare
```

The eval is one command, run in the public `halo:vllm-0.32.0-1.3.0` image on one GPU. It downloads the 9 held-out games
from public BARD, cuts the frames and prints the scores, with no token and nothing installed. As written it scores the base
model; `--adapter` with the adapter's folder or Hub repository scores the submission, and `--seed` sets the seed:

```bash
python3 -m hoops.judge --model Qwen/Qwen3.5-9B
```

The adapter is `airowe/qwen3.5-9b-bard-lora` and the rows are `airowe/bard-clip-questions`, both public on Hugging Face
and both downloadable without a token. The dataset names BARD clips and frame indices and holds no frames; its test
split is the eval data.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- BARD dataset, clips and labels (CC BY 4.0): https://huggingface.co/datasets/GabrieleGiudici/BARD
- Qwen3.5-9B, the base model: https://huggingface.co/Qwen/Qwen3.5-9B
- Qwen3.5-4B, used to choose the frame layout: https://huggingface.co/Qwen/Qwen3.5-4B
- NVIDIA's basketball playbook, the choice of the 9 eval games: https://github.com/NVIDIA/sports-intelligence-playbooks/blob/79423fec927e7e1f58ef55fcbea4ed6710199533/avlm/data_prep_example/basketball/generate_categorical_mcq_qa.py
- Questions for the general-text replay rows: allenai/ai2_arc, tau/commonsense_qa, openlifescienceai/medmcqa, databricks/databricks-dolly-15k
- General-skills check, scoring only: TIGER-Lab/MMLU-Pro, Lin-Chen/MMStar, google/IFEval
- Halo, the training toolkit: https://github.com/whitecircle/halo

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

On the held-out games, seed 0, graphic covered:

- It finds 33 of 74 blocks but names a block 214 times, so 181 are false.
- It finds 207 of 363 fouls, against 293 for the earlier 12-frame adapter.
- It calls a miss right 88% of the time against that adapter's 95%, because it says "made" more often. Recall on makes is 0.828.
- It finds 84 of 146 steals and 154 of 254 turnovers.
- Actor is right about half the time.
- Against the 12-frame adapter it changed two things at once, the frames and the repeated rows, so the gain can't be split
  between them. On the 4B, 15 frames alone gained 1.3 points on dev, under the 2 points the layout rule asked.
- One training seed.
- On an H100 and a B200 we ran only a 20-step check, not a full training run.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @airowe, 2026-12-01
