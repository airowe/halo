# Teaching Qwen3.5-9B to read basketball broadcasts

<!-- DRAFT, Dec 5. Every "[OPEN: ...]" needs a result or a decision before this is published.
     The model and dataset repositories are public since Dec 5. -->

Team lead: @airowe

Track: `ft-hf`, post-training Qwen3.5-9B with Halo, for the White Circle Halo Competition.

The goal is stats that a scorebook does not record: whether a shot came off the catch or the dribble, how closely it was
guarded, where the players moved. No public dataset labels those at scale. BARD, a public dataset of NBA broadcast clips,
labels what a scorebook does record. So I fine-tuned Qwen3.5-9B on BARD to look at 15 frames of a clip and answer three
questions (what happened, whether the shot went in, and which player did it), then tested whether that training also
taught it to see what the scorebook leaves out.

**Result:** on 9 held-out games, training raised the mean score over the three questions from 0.533 to 0.726 with the
broadcast's score graphic covered (three scoring seeds), and from 0.557 to 0.769 with it visible (one seed).

Three findings may help anyone training on sports video:

- **Training on scorebook questions taught a stat the scorebook never records.** On 198 hand-labelled held-out shots,
  the final 9B tells catch-and-shoot from off-the-dribble 69% of the time, with a balanced accuracy of 0.686 against
  0.535 for the base (+15.1 points, 95% interval 8.2 to 22.1). It was never asked that question in training. The base
  answers "catch" on 181 of 198 shots; the trained model answers "catch" on 85, close to the true 86. How closely the
  shot was guarded did not transfer as well (see [What does not work](#what-does-not-work)).
- **The score graphic is a strong signal.** On the dev games the final 9B finds 92% of made shots with the score graphic
  visible and 80% with it covered. A viewer uses the graphic too, so I report both. The covered score shows how much the
  model gets from the picture alone, which is what matters for anything the scorebook never records.
- **Where the frames go, and which rows repeat, matters.** Moving from 8 evenly spaced frames to 12 packed around the likely
  shot raised the 4B's mean score by 2.6 points, mostly on naming the player. Moving the 9B to 15 frames and showing rare
  plays more often found 33 of 74 blocks where the 12-frame model found 1, at the cost of many false blocks.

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

**Training.** One epoch of LoRA SFT in Halo 1.3.0 on one H200, seed 0, 1,936 steps in 5 h 5 min.

| Setting | Value |
|---|---|
| LoRA | r 32, alpha 64, on the text model's attention (including its linear-attention layers) and MLP |
| Learning rate | 1e-4, cosine, 20 warmup steps |
| Batch | 4 x 4 accumulation |
| Frames | 15 a clip at 672x384 (`late15`) |
| Rows | 28,670 clip questions (24,419 with rare ones repeated) and 2,293 general answers |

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
had set, so the first two 9B runs used twelve.

**Protecting general skills.** I compared the first trained 9B with the base model on 500 MMLU-Pro questions, 500 MMStar
questions and all 541 IFEval prompts. MMLU-Pro fell by 3.6 points. I then trained again with 2,293 general text questions
mixed in, each answered by the base 9B itself. The questions come from ARC-Challenge, CommonsenseQA, MedMCQA and Dolly. I
dropped 18 that shared an 8-word run with any question in the three tests.

The rule for that second run was also written before it started: each general test within 2 points of the base, and the
basketball mean at 0.706 or higher.

**Fifteen frames and rare rows repeated.** The 12-frame 9B almost never answered "block" and found few steals and
turnovers. One more run changed two things at once: 15 frames a clip, and the rows with the rarest answers shown more than
once. Block rows appear 3 times, other turnover rows and misses with no rebound twice, and every second made shot twice.
A row is repeated for its own BARD label only. Blocks go from 3.6% to 9.1% of the event rows.

Before it trained I wrote down when it could replace the 12-frame 9B: a higher covered dev mean with a 95% interval above
zero, no question more than 2 points lower, and each general test within 2 points of the base. It passed all three on the
dev games (mean 0.709 to 0.746, gain +3.7 points, 2.3 to 5.1). Only then were the held-out games scored. Both 9Bs were
scored on them before I chose which to submit, so that choice saw held-out numbers; the 12-frame 9B stays in the model
repository at tag `replay-9b-late12`.

**One change to Halo.** Halo's filter for over-length image rows decoded 1,000 rows at a time, and my 15-frame run ran out of
memory. It now reads 32 at a time. For the rows here, that cut peak memory to about 4 GB per worker.

## Results

### Held-out games

The final model is the third 9B run: 15 frames, rare rows repeated, general questions mixed in. Each model answered the
same 4,730 questions with the same wording, on its own frames. Covered scores are the average of three scoring runs
(seeds 0, 1 and 2).

| 9 eval games, graphic covered | Event | Result | Actor | Mean | Makes found |
|---|---|---|---|---|---|
| Base 9B, 15 frames | 0.632 | 0.703 | 0.264 | 0.533 | 0.217 |
| 12-frame 9B, with general questions | 0.804 | 0.846 | 0.464 | 0.705 | 0.644 |
| **Final 9B, 15 frames, rare rows repeated** | 0.834 | 0.864 | 0.480 | 0.726 | 0.828 |

The final mean is 19.3 points above the base and 2.1 above the 12-frame 9B. On seed 0, resampling the 2,203 clips with the
models on the same draw, those gains are 19.1 (95% interval 17.7 to 20.7) and 1.9 (0.7 to 3.0). By question, the gain over
the 12-frame 9B is clear on event (+3.1, 1.9 to 4.2) and not on result (+1.4, -1.1 to 3.8) or actor
(+1.2, -0.9 to 3.2). The gain over the 12-frame 9B is smaller than on the dev
games (+3.7).

With the graphic visible, on seed 0 only, the mean is 0.557 for the base and 0.769 for the final 9B (the 12-frame 9B: 0.750
over three seeds). Scoring two more visible seeds would have broken my spending floor.

The three seeds say little about luck, because the models always pick their most likely answer. The final model's covered
mean was 0.7242, 0.7262 and 0.7273; the base's 0.5330, 0.5333 and 0.5330.

### Dev games

These scores guided my choices, so the held-out table is the one to trust.

| 5 dev games | Event | Result | Actor | Mean | Makes found |
|---|---|---|---|---|---|
| Base 9B, 12 frames, covered | 0.601 | 0.669 | 0.307 | 0.526 | 0.110 |
| Trained 4B, 12 frames, covered | 0.780 | 0.845 | 0.473 | 0.699 | 0.648 |
| Trained 9B, first run, 12 frames, covered | 0.794 | 0.850 | 0.504 | 0.716 | 0.640 |
| 12-frame 9B, with general questions, covered | 0.791 | 0.834 | 0.502 | 0.709 | 0.599 |
| **Final 9B, 15 frames, covered** | 0.825 | 0.872 | 0.542 | 0.746 | 0.799 |
| Base 9B, 12 frames, visible | 0.622 | 0.790 | 0.291 | 0.567 | 0.401 |
| Trained 9B, first run, 12 frames, visible | 0.811 | 0.946 | 0.496 | 0.751 | 0.907 |
| 12-frame 9B, with general questions, visible | 0.821 | 0.943 | 0.488 | 0.751 | 0.896 |
| **Final 9B, 15 frames, visible** | | | | 0.784 | 0.923 |

With the graphic covered, the first training run raised the 9B's mean by 19.0 points (95% interval 17.3 to 20.8). With it
visible, the gain was 18.3 (16.7 to 20.0). Covered, the base model calls most shots missed and finds only 11% of makes.

Mixing in general questions cost little here. Covered, the 12-frame 9B's mean is 0.7 points below the first run's, which could
be noise (95% interval of the change -1.8 to 0.4). It does find 4.1 points fewer makes (0.3 to 7.8). Visible, the two means
are level.

The first trained 9B beat the 4B by 1.6 points (0.3 to 3.0), one seed each. That lead is fragile. BARD calls Washington's jersey gray in
one dev game, and it looks white. If white also counts as right there, the lead is 1.3 points (-0.1 to 2.8), which could be
noise. The tables use BARD's labels as shipped.

**Against a hosted model.** On half the dev clips (1,274 questions, graphic covered), Meta's Muse Wonder 1.0 scored a mean of
0.626 and the first trained 9B scored 0.708. They tied on actor at 0.476. Muse Wonder was untrained and ran at its lowest
reasoning setting, so this is not its best score.

### General skills

| | Base 9B | First run | 12-frame, with general questions | Final |
|---|---|---|---|---|
| MMLU-Pro (500) | 0.520 | 0.484 | 0.500 | 0.522 |
| MMStar (500) | 0.672 | 0.692 | 0.706 | 0.690 |
| IFEval strict (541) | 0.828 (0.839) | 0.845 | 0.839 | 0.837 |
| IFEval loose (541) | 0.874 (0.882) | 0.872 | 0.876 | 0.876 |

Each comparison job re-ran the base, and its IFEval scores moved between jobs. The numbers in brackets are the base in the
final model's job, which is the one to compare the final model with.

Multiple-choice answers were forced to a single letter with no reasoning, so these are not comparable with published scores.
MMLU-Pro's drop in the first run has a 95% interval of 0.2 to 7.0 points.

The 12-frame run with general questions passed its rule with nothing to spare. MMLU-Pro is 2.0 points below the base (10 questions of 500), exactly
the limit I had set, with a 95% interval from a 4.4-point drop to a 0.4-point gain. The drop is smaller than in the first
run, but I can't say it is gone. The other three scores are above the base, and the covered dev mean of 0.709 cleared 0.706.
I chose it before scoring the held-out games. The final model is no more than 0.6 points below the base on any of the four tests, and
MMLU-Pro is back level with the base.

### Two questions it never trained on

These are the stats the project is after, and BARD has no labels for them, so no model here was trained on them.

I hand-labelled 200 shots from the held-out games: catch-and-shoot or off the dribble, and contested or open. Two clips had no
shot, which leaves 198 (86 catch, 112 dribble; 158 contested, 40 open). I fixed the wording and frames before scoring, and
scored each model once with the graphic covered. Each model saw the frames it was trained with (the base twice, at 12 and
15). Balanced accuracy averages the two answers' accuracies, so always giving the same answer scores 0.5.

| 198 shots | Accuracy | Balanced accuracy | Right, by answer | Always giving the commoner answer (accuracy) |
|---|---|---|---|---|
| Catch or dribble, base 9B, 12 frames | 0.535 | 0.570 | catch 72/86, dribble 34/112 | 0.566 |
| Catch or dribble, base 9B, 15 frames | 0.480 | 0.535 | catch 82/86, dribble 13/112 | 0.566 |
| Catch or dribble, 12-frame 9B | 0.687 | 0.683 | catch 56/86, dribble 80/112 | 0.566 |
| Catch or dribble, final 9B | 0.692 | 0.686 | catch 55/86, dribble 82/112 | 0.566 |
| Contested or open, base 9B, 12 frames | 0.788 | 0.494 | contested 156/158, open 0/40 | 0.798 |
| Contested or open, base 9B, 15 frames | 0.793 | 0.497 | contested 157/158, open 0/40 | 0.798 |
| Contested or open, 12-frame 9B | 0.687 | 0.617 | contested 116/158, open 20/40 | 0.798 |
| Contested or open, final 9B | 0.601 | 0.629 | contested 92/158, open 27/40 | 0.798 |

Paired by clip, 2,000 resamples, 95% intervals:

- **Catch or dribble transferred.** The final 9B beats the base at 15 frames by 21.2 points of accuracy (11.6 to 29.8) and
  15.1 points of balanced accuracy (8.2 to 22.1). The base mostly answers "catch"; the trained models split their answers
  close to the true split. The final 9B is no better than the 12-frame 9B (+0.3 balanced, −5.8 to 6.7), so the gain came
  from the BARD training itself, not from the final run's changes.
- **Contested or open did not, yet.** The base calls nearly every shot contested and finds none of the 40 open ones. The final
  9B finds 27 of them but calls 66 contested shots open. Balanced accuracy rises 13.2 points over the base (4.6 to 21.2),
  while plain accuracy falls 19.2 (10.1 to 27.8), well below always answering "contested".

## Closest prior work

NVIDIA released a basketball model on Oct 15, 2026:
[NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball),
a fine-tune of Nemotron 3 Nano Omni (31B parameters, about 3B active). It was also trained on BARD, on 127,211 template
questions from 51 games, which are my 46 training and 5 dev games. It was tested on the same 9 held-out games, the ones I
took from its playbook. Its card describes its evaluation but gives no scores that I could find. It reads up to 32 frames and the broadcast audio, so the commentary
gives it the same kind of shortcut the score graphic gives mine. Its tasks are actions, shot types, makes and jersey
numbers; like mine, it was not trained on how a shot was created or how closely it was guarded.

I have not compared the two. It runs one clip at a time outside vLLM and answers in free text, so scoring it on the 2,203
held-out clips would take an estimated 3 to 6 hours of H200 time, more than my remaining budget, and its answers would
need converting to my three questions. A comparison on the same 9 games is the obvious next step.

## What does not work

- **Seeing the ball go in.** With the graphic covered, the final 9B misses 17% of made shots in the held-out games, down
  from 36% for the 12-frame 9B. Part of that came from answering "made" more often: it calls a miss right 88% of the time,
  against 95%. Covering the graphic does not hide the arena's own boards or the cut to the scorer after a
  make.
- **Naming the shooter.** In the held-out games the final 9B gets the number and colour right 48% of the time with the graphic
  covered. For the 12-frame 9B the most common mistake was the right team and the wrong number (43% of answers, covered).
  I had a coding agent inspect 10 wrong-number answers by the first trained 9B on the dev games. In all 10 the shooter's
  number could not be read at the moment of the shot. No person has checked those calls.
- **Blocks, steals, turnovers and fouls.** In the held-out games with the graphic covered (seed 0), the final 9B found 33
  of 74 blocks, but named a block 214 times, so 181 were false. It found 84 of 146 steals, 154 of 254 turnovers and 406 of
  408 free throws. Fouls got worse: 207 of 363, against 293 for the 12-frame 9B, because their share of the training rows
  shrank. The 12-frame 9B found 1 block, and the base found 38, but only by answering "block" on 1,254 of 2,194 questions.
- **Catch or dribble, contested or open.** I wanted to train these too, but BARD has no labels for them. I hand-labelled 50
  training clips and tested open-weight models as labellers. None passed both questions. The one pass, 45 of 50 on catch or
  dribble, was matched by a rule that only used the time from first touch to release. I did not train on any of those labels.
  On my 198 hand-labelled shots the final 9B is right on 69% of catch-or-dribble, which is a start, not a stat you could
  publish. On contested or open it is worse than always answering "contested". Each was scored once, on 198 shots.
- **Tracking players.** The model reads short clips and answers about one play. It does not follow players across a
  possession or place them on the court, which most scorebook-free stats need.
- **One training seed.** Each model was trained once. The intervals cover which clips were drawn, not how much training varies.
- **Two changes at once.** The final run changed the frames and the repeated rows together, so I can't say how much each
  one helped.
- **One league.** Every clip is from an NBA broadcast in 2024-25. I have not tested college, high school or phone video.

## Reproduce it

Code: [airowe/halo](https://github.com/airowe/halo/tree/work), branch `work`, commit
[`ab4f84c7`](https://github.com/airowe/halo/tree/ab4f84c7688d06d0b465f7ada9d27388ffdcf9cd). The task's code is in `hoops/`.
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

It uses 15 frames and covers the score graphic unless you add `--visible`. `--seed N` sets the seed. The final model's seed 1
and 2 scores in the held-out table came from this command with no token, reading a local copy of the adapter. With no token,
downloading the adapter from the Hub gives the same file (sha256 `543b8879`); a full scoring run from the Hub copy has not
been done.

**Train it again.** The dataset names each BARD clip and the frames to cut from it. It does not include the frames. The build
step downloads BARD and cuts them.

Each command prints the HuggingFace Jobs commands that run the step:

```bash
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split train
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split dev
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops build --split eval
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops replay --model Qwen/Qwen3.5-9B
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops train --model Qwen/Qwen3.5-9B --layout late15 --run 9b-late15-rare-replay --replay --repeat rare
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops score --model Qwen/Qwen3.5-9B --layout late15 --run 9b-late15-rare-replay --split dev
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops score --model Qwen/Qwen3.5-9B --layout late15 --run 9b-late15-rare-replay --split eval --seeds 0 1 2
python3 -m hoops.launch hf --bucket NAMESPACE/halo-hoops guard --model Qwen/Qwen3.5-9B --run 9b-late15-rare-replay
```

Leave out `--run` in a `score` step to score the base model.

The first 9B run took 3 h 55 min on one H200 and cost $19.65. The 12-frame run with general questions took 4 h 4 min and
cost $20.35, plus $0.33 to generate the general answers. The final run took 5 h 5 min and cost $29.75. Its dev scoring and
general-skills check cost $1.83, the held-out games at three seeds $7.34, and the 198 hand-labelled shots $0.67.

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| HuggingFace Jobs and storage | Frame building, all the finished training runs, their scoring, the general-skills comparison | $139.44 of the $150 hackathon credit |
| Modal | Early smoke tests, the first scores of untrained models, and a 9B run I stopped at step 709 of 1,527 | $43.99 |
| Baseten | Open-weight models tested as labellers for catch/dribble and contested/open | About $4 at list price |
| Nebius Token Factory | One more labeller, Inkling 2 Small | $0.60 at list price |
| Meta Model API | Muse Wonder 1.0, for comparison only | $26.81 of credit |

No hosted model's answers were used for training. The only model-written training answers are the base 9B's own.

I worked with Claude Code (Claude Opus 5.5 and Claude Fable 5.2), which wrote most of the code and ran the jobs.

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
