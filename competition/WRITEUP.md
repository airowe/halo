# Teaching Qwen3.5-9B to read basketball broadcasts

<!-- DRAFT, Dec 4. Every "[OPEN: ...]" needs a result or a decision before this is published.
     The model and dataset repositories are still private: make both public first. -->

Team lead: @airowe

Track: `ft-hf`, post-training Qwen3.5-9B with Halo, for the White Circle Halo Competition.

I fine-tuned Qwen3.5-9B to look at 12 frames of a basketball clip and answer three questions: what happened, whether the
shot went in, and which player did it. The training labels come from BARD, a public dataset of NBA broadcast clips.

**Result:** on 9 held-out games, training raised the mean score over the three questions from 0.532 to 0.705 with the
broadcast's score graphic covered, and from 0.559 to 0.750 with it visible.

Two findings may help anyone training on sports video:

- **The model reads the scoreboard.** With the score graphic visible, the final 9B finds 89% of made shots in the held-out
  games. With it covered, it finds 64%. All five models I trained show a drop like this on the dev games. I report both
  numbers.
- **Where the frames go matters.** Moving from 8 evenly spaced frames to 12 packed around the likely shot raised the 4B's
  mean score by 2.6 points, mostly on naming the player.

## The task

BARD (60 NBA games from 2024-25, 14,676 clips) lists the actions in each clip, with the acting player's jersey number and
colour. I turned that into three questions:

| Question | Asked about | Answer | Score |
|---|---|---|---|
| Event | Clips without a violation | Every action that applies, from 8 | Balanced accuracy over the 8 actions |
| Result | Clips with one field-goal attempt and no free throw | Made or missed | Mean accuracy over makes, misses with a rebound and misses without one |
| Actor | Clips with one action | Jersey number and colour, such as `23 white` | Exact match on both |

Result is split three ways because of a shortcut in the labels. "If a rebound is listed, the shot missed" is right on 90.8%
of single field goals without looking at the ball. It scores only 0.667 on the three-way average.

**Split by game.** No game appears in two parts.

| Part | Games | Used for |
|---|---|---|
| Train | 46 | Training (24,419 questions) |
| Dev | 5 | Every choice below (2,564 questions) |
| Eval | 9 | Final scores (4,730 questions) |

The eval games are the 9 that NVIDIA's basketball model also held out. I dropped 12 clips that were byte-identical pairs with
conflicting labels, and swapped the two team colours in one training game where BARD has them reversed.

## Method

**Training.** One epoch of LoRA SFT in Halo 1.3.0 on one H200, seed 0.

| Setting | Value |
|---|---|
| LoRA | r 32, alpha 64, on the text model's attention (including its linear-attention layers) and MLP |
| Learning rate | 1e-4, cosine, 20 warmup steps |
| Batch | 4 x 4 accumulation |
| Frames | 12 a clip at 672x384 |

**Choosing the frames.** Eight even frames are about a second apart, which is long enough to miss a shot. I trained a 4B on
each of three layouts. `late12` and `late15` put 8 or 11 of their frames between 7.5 and 2 seconds before the clip ends,
where the release usually falls. Before training I fixed a rule: more frames had to gain at least 2 points on the dev mean
with a 95% interval above zero, and no question could fall more than 2 points. All of this was scored with the score graphic
covered.

| 4B, dev games, graphic covered | Event | Result | Actor | Mean |
|---|---|---|---|---|
| 8 even frames | 0.758 | 0.858 | 0.404 | 0.673 |
| **12 frames (chosen)** | 0.780 | 0.845 | 0.473 | 0.699 |
| 15 frames | 0.797 | 0.847 | 0.492 | 0.712 |

Twelve beat eight by 2.6 points (95% interval 1.3 to 3.9). Fifteen beat twelve by 1.3 (0.1 to 2.5), short of the 2 points I
had set, so I kept twelve.

**Protecting general skills.** I compared the first trained 9B with the base model on 500 MMLU-Pro questions, 500 MMStar
questions and all 541 IFEval prompts. MMLU-Pro fell by 3.6 points. I then trained again with 2,293 general text questions
mixed in, each answered by the base 9B itself. The questions come from ARC-Challenge, CommonsenseQA, MedMCQA and Dolly. I
dropped 18 that shared an 8-word run with any question in the three tests.

The rule for that second run was also written before it started: each general test within 2 points of the base, and the
basketball mean at 0.706 or higher.

**One change to Halo.** Halo's filter for over-length image rows decoded 1,000 rows at a time, and my 15-frame run ran out of
memory. It now reads 32 at a time. For the rows here, that cut peak memory to about 4 GB per worker.

## Results

### Held-out games

The final model is the second 9B run, the one with general questions mixed in. The base and final 9B answered the same 4,730
questions, with the same 12 frames and wording. Each score is the average of three scoring runs (seeds 0, 1 and 2).

| 9 eval games | Event | Result | Actor | Mean | Makes found |
|---|---|---|---|---|---|
| Base 9B, graphic visible | 0.631 | 0.759 | 0.289 | 0.559 | 0.290 |
| Final 9B, graphic visible | 0.833 | 0.924 | 0.494 | 0.750 | 0.895 |
| Base 9B, graphic covered | 0.621 | 0.700 | 0.275 | 0.532 | 0.173 |
| Final 9B, graphic covered | 0.804 | 0.846 | 0.464 | 0.705 | 0.644 |

The mean rose 17.3 points with the graphic covered (95% interval 16.1 to 18.6) and 19.1 with it visible (17.9 to 20.3). The
intervals come from resampling the 2,203 clips on seed 0, with both models on the same draw.

The three seeds say little about luck, because the models always pick their most likely answer. The base gave identical
answers on all three. The final model changed at most 43 of 4,730 answers from seed 0, and its mean moved by about 0.1 points.

### Dev games

These scores guided my choices, so the held-out table is the one to trust.

| 5 dev games, 12 frames | Event | Result | Actor | Mean | Makes found |
|---|---|---|---|---|---|
| Base 9B, covered | 0.601 | 0.669 | 0.307 | 0.526 | 0.110 |
| Trained 4B, covered | 0.780 | 0.845 | 0.473 | 0.699 | 0.648 |
| Trained 9B, first run, covered | 0.794 | 0.850 | 0.504 | 0.716 | 0.640 |
| Final 9B, with general questions, covered | 0.791 | 0.834 | 0.502 | 0.709 | 0.599 |
| Base 9B, visible | 0.622 | 0.790 | 0.291 | 0.567 | 0.401 |
| Trained 9B, first run, visible | 0.811 | 0.946 | 0.496 | 0.751 | 0.907 |
| Final 9B, with general questions, visible | 0.821 | 0.943 | 0.488 | 0.751 | 0.896 |

With the graphic covered, the first training run raised the 9B's mean by 19.0 points (95% interval 17.3 to 20.8). With it
visible, the gain was 18.3 (16.7 to 20.0). Covered, the base model calls most shots missed and finds only 11% of makes.

Mixing in general questions cost little here. Covered, the final 9B's mean is 0.7 points below the first run's, which could
be noise (95% interval of the change -1.8 to 0.4). It does find 4.1 points fewer makes (0.3 to 7.8). Visible, the two means
are level.

The first trained 9B beat the 4B by 1.6 points (0.3 to 3.0), one seed each. That lead is fragile. BARD calls Washington's jersey gray in
one dev game, and it looks white. If white also counts as right there, the lead is 1.3 points (-0.1 to 2.8), which could be
noise. The tables use BARD's labels as shipped.

**Against a hosted model.** On half the dev clips (1,274 questions, graphic covered), Meta's Muse Wonder 1.0 scored a mean of
0.626 and the first trained 9B scored 0.708. They tied on actor at 0.476. Muse Wonder was untrained and ran at its lowest
reasoning setting, so this is not its best score.

### General skills

| | Base 9B | First run | Final, with general questions |
|---|---|---|---|
| MMLU-Pro (500) | 0.520 | 0.484 | 0.500 |
| MMStar (500) | 0.672 | 0.692 | 0.706 |
| IFEval strict (541) | 0.828 | 0.845 | 0.839 |
| IFEval loose (541) | 0.874 | 0.872 | 0.876 |

Multiple-choice answers were forced to a single letter with no reasoning, so these are not comparable with published scores.
MMLU-Pro's drop in the first run has a 95% interval of 0.2 to 7.0 points.

The second run passed its rule with nothing to spare. MMLU-Pro is 2.0 points below the base (10 questions of 500), exactly
the limit I had set, with a 95% interval from a 4.4-point drop to a 0.4-point gain. The drop is smaller than in the first
run, but I can't say it is gone. The other three scores are above the base, and the covered dev mean of 0.709 cleared 0.706.
I chose this run as the final model before scoring the held-out games.

### Two questions it never trained on

I hand-labelled 200 shots from the held-out games: catch-and-shoot or off the dribble, and contested or open. Two clips had no
shot, which leaves 198. I fixed the wording and frames before scoring, and scored each model once with the graphic covered.
Balanced accuracy averages the two answers' accuracies, so always giving the same answer scores 0.5.

| 198 shots | Accuracy | Balanced accuracy | Always giving the commoner answer (accuracy) |
|---|---|---|---|
| Catch or dribble, base 9B | 0.535 | 0.570 | 0.566 |
| Catch or dribble, final 9B | 0.687 | 0.683 | 0.566 |
| Contested or open, base 9B | 0.788 | 0.494 | 0.798 |
| Contested or open, final 9B | 0.687 | 0.617 | 0.798 |

Catch or dribble improved by 15.2 points of accuracy (95% interval 6.6 to 24.2), with no training on it.

Contested or open is mixed. The base calls 196 of 198 shots contested and finds none of the 40 open ones. The final model finds 20
of the 40, but gets 40 more contested shots wrong. Balanced accuracy rises 12.3 points (3.9 to 21.2) and plain accuracy falls
10.1 (2.5 to 17.7), to below always answering "contested".

## What does not work

- **Seeing the ball go in.** With the graphic covered, the final 9B misses 36% of made shots in the held-out games. A
  larger model and more frames did not fix it. Covering the graphic does not hide the arena's own boards or the cut to the scorer after a
  make.
- **Naming the shooter.** In the held-out games the final 9B gets the number and colour right 46% of the time with the graphic
  covered and 49% with it visible. Its most common mistake is the right team and the wrong number (43% of answers, covered).
  I had a coding agent inspect 10 wrong-number answers by the first trained 9B on the dev games. In all 10 the shooter's
  number could not be read at the moment of the shot. No person has checked those calls.
- **Blocks, steals and turnovers.** In the held-out games with the graphic covered (seed 0), the final 9B found 1 of 74
  blocks, 76 of 146 steals and 103 of 254 turnovers. It found 401 of 408 free throws. An average over the 8 actions hides
  this. The base model found 40 of the 74 blocks, but only by answering "block" on 1,381 of 2,194 questions. Training
  replaced that guessing with almost never answering it.
- **Catch or dribble, contested or open.** I wanted to train these too, but BARD has no labels for them. I hand-labelled 50
  training clips and tested open-weight models as labellers. None passed both questions. The one pass, 45 of 50 on catch or
  dribble, was matched by a rule that only used the time from first touch to release. I did not train on any of those labels.
  Neither answer is reliable yet: on my 200 hand-labelled shots, the final 9B is right on 69% of each question.
- **One training seed.** Each model was trained once. The intervals cover which clips were drawn, not how much training varies.
- **One league.** Every clip is from an NBA broadcast in 2024-25. I have not tested college, high school or phone video.

## Reproduce it

Code: [OPEN: public fork, branch and commit].
Model: [airowe/qwen3.5-9b-bard-lora](https://huggingface.co/airowe/qwen3.5-9b-bard-lora), Apache 2.0.
Dataset: [airowe/bard-clip-questions](https://huggingface.co/datasets/airowe/bard-clip-questions), CC BY-SA 4.0.

**Score a model.** One command downloads the 9 held-out games from BARD, cuts the frames, asks all 4,730 questions and prints
the three scores and their mean. Run it from the repository root in the public `halo:vllm-0.32.0-1.3.0` image on one GPU. It
needs no token and installs nothing.

```bash
# base model
python3 -m hoops.judge --model Qwen/Qwen3.5-9B
# final model
python3 -m hoops.judge --model Qwen/Qwen3.5-9B --adapter airowe/qwen3.5-9b-bard-lora
```

It covers the score graphic unless you add `--visible`. `--seed N` sets the seed. On an H200, cutting the frames took 4 minutes,
once, and each scoring took 8. From an empty folder with no token, at seed 0, it gave a mean of 0.5318 for the base and 0.7046
for the final model, read from a local copy of the adapter. The held-out table has 0.532 and 0.705.

**Train it again.** The dataset names each BARD clip and the frames to cut from it. It does not include the frames. The build
step downloads BARD and cuts them.

Each command prints the HuggingFace Jobs commands that run the step:

```bash
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split train
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split dev
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split eval
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops replay --model Qwen/Qwen3.5-9B
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops train --model Qwen/Qwen3.5-9B --layout late12 --run 9b-late12-replay --replay
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops score --model Qwen/Qwen3.5-9B --layout late12 --run 9b-late12-replay --split dev
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops score --model Qwen/Qwen3.5-9B --layout late12 --run 9b-late12-replay --split eval --seeds 0 1 2
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops guard --model Qwen/Qwen3.5-9B --run 9b-late12-replay
```

Leave out `--run` in a `score` step to score the base model.

The first 9B run took 3 h 55 min on one H200 and cost $19.65. The final run took 4 h 4 min and cost $20.35, plus $0.33 to
generate the general answers. Scoring the final model took 14 minutes on the dev games and about an hour on the held-out
games at three seeds, with the graphic visible and covered.

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| HuggingFace Jobs and storage | Frame building, all the finished training runs, their scoring, the general-skills comparison | $99.86 of credit so far [OPEN: final total] |
| Modal | Early smoke tests, the first scores of untrained models, and a 9B run I stopped at step 709 of 1,527 | $43.99 |
| Baseten | Open-weight models tested as labellers for catch/dribble and contested/open | About $4 at list price [OPEN: confirm] |
| Nebius Token Factory | One more labeller, Inkling 2 Small | $0.60 at list price |
| Meta Model API | Muse Wonder 1.0, for comparison only | $26.81 of credit |

No hosted model's answers were used for training. The only model-written training answers are the base 9B's own.

I worked with Claude Code (Claude Opus 5.5), which wrote most of the code and ran the jobs. [OPEN: Adam to confirm wording.]

## Third-party materials

| Material | Version | Licence | Used for |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `c2022362` | Apache 2.0 | The model I trained |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e8` | Apache 2.0 | Choosing the frame layout |
| [BARD](https://huggingface.co/datasets/GabrieleGiudici/BARD) | `d98a075d` | CC BY 4.0 | Clips and labels |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | `210d026f` | CC BY-SA 4.0 | General questions |
| [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | `94630fe3` | MIT | General questions |
| [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) | `91c6572c` | Apache 2.0 | General questions |
| [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | `bdd27f4d` | CC BY-SA 3.0 | General questions |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | `b189ec76` | MIT | General-skills comparison only |
| [MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar) | `bc98d668` | None stated on its HuggingFace or GitHub page | General-skills comparison only |
| [IFEval](https://huggingface.co/datasets/google/IFEval) | `966cd895` | Apache 2.0 | General-skills comparison only |
| [NVIDIA's basketball playbook](https://github.com/NVIDIA/sports-intelligence-playbooks/blob/79423fec927e7e1f58ef55fcbea4ed6710199533/avlm/data_prep_example/basketball/generate_categorical_mcq_qa.py) | `79423fec` | Apache 2.0 | The choice of the 9 eval games |
| [Halo](https://github.com/whitecircle/halo) | 1.3.0, `competition` at `db5cca3f` | Halo License | Training |
