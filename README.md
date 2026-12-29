<a id="top"></a>
<div align="center">

# ✦ Multimodal Driving Behaviour Prediction

**Which 96 training examples should a model see to predict how a vehicle will move in the next two seconds?**

[Try it](#try-it) · [How it works](#how-it-works) · [Evaluation](#how-we-know-it-works) · [Design notes](docs/DEMO.md) · [Experiment log](#development-history)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-147969)
![Argoverse 2](https://img.shields.io/badge/Argoverse_2-Sensor-395B97)
![nuScenes](https://img.shields.io/badge/nuScenes-mini-59566F)
[![Tests](https://img.shields.io/badge/tests-109%20passing-2ea44f)](tests/)

<a href="#try-it"><img src="docs/figures/overview.svg" width="820" alt="Three controlled changes at 96 training windows. Speed macro-F1 rose 4.65 points over random sampling and 1.29 over Tournament. Adding vision on the same motion-selected examples cost 3.79 points."></a>

[Explore the results offline](docs/explorer.html) · [Run the code](#run-it) · [Full report](experiments/diversity_fused.md)

</div>

## The problem

A car spends several seconds slowing down before a turn. A sliding window turns that one maneuver into many overlapping examples. A model that struggles with it can give almost every one of those examples a high loss.

> If only 96 windows fit in the final training set, how many should come from that same turn?

I compared five ways of choosing examples, then held the selected windows fixed to ask a second question. **What do front-camera images add beyond the vehicle's recent motion?**

## What it does

| | |
|---|---|
| **Predicts two changes at once.** Five front views and four motion intervals give the model two seconds of history. It predicts speed and heading changes over the next two seconds. [Window rules](src/driving/windows.py) | <img src="docs/figures/history.svg" width="410" alt="History stops at the present. Targets cover the next two seconds."> |
| **Chooses hard examples across logs.** All methods start with the same 16 windows. Diverse Hard favors less represented logs, limits repeated frames and keeps the harder of two eligible candidates. [Selection code](src/driving/diversity.py) | <img src="docs/figures/budget.svg" width="410" alt="Sixteen initial windows plus eighty selections make a training set of 96."> |
| **Checks who benefits.** Deceleration recall rose by 14.43 percentage points over random sampling. Recall for maintaining speed fell from 77.99% to 69.54%. [Class breakdown](experiments/diversity_fused.md#which-behaviors-changed) | <img src="docs/figures/recall.svg" width="410" alt="Deceleration recall rose from 34.38 to 48.81 percent."> |

## How it works

![Two input branches join before independent speed and turn heads.](docs/figures/pipeline.svg)

1. **Group the recordings.** Keep nearby drives together. Each of four folds holds out 32 logs and 768 windows, leaving 2,304 candidates for training.
2. **Rank training examples.** A pilot model trains for 20 updates on the shared 16 windows and scores the remaining 2,288 labeled candidates. Random and Diversity ignore these losses. Hard, Tournament and Diverse Hard use them differently.
3. **Fuse the inputs.** Average the five frozen CLIP embeddings and project them to 16 values. A [motion encoder](src/driving/state.py) transforms speed, relative heading, yaw rate and elapsed time into 16 more. The [classifier](src/driving/fusion.py) joins both vectors.
4. **Train and score.** Fit a fresh classifier for 390 AdamW updates. Pool out-of-fold predictions before computing three-class macro-F1 for each head.

<details>
<summary><strong>Follow one batch through the network</strong></summary>

| Step | Tensor shape |
|---|---|
| Frozen image features → temporal mean | <code>[16, 5, 512] → [16, 512]</code> |
| Linear projection and ReLU | <code>[16, 16]</code> |
| Ordered motion history → motion encoder | <code>[16, 4, 4] → [16, 16]</code> |
| Concatenate along the feature dimension | <code>[16, 32]</code> |
| Speed logits and turn logits | <code>[16, 3]</code> each |

The [synthetic trace](scripts/trace_fusion.py) reverses the five images while holding motion fixed. Their mean stays the same, so the predictions do too. The motion branch preserves order.

</details>

## How we know it works

![Diverse Hard compared with random sampling at two budgets, with paired geographic bootstrap intervals for both model families.](docs/diversity_fused.png)

The analysis covers 3,072 windows from 128 Argoverse 2 Sensor training logs. Each mean combines 12 selection seeds with 3 fitting seeds. The table reports macro-F1 changes in points at **96 windows per fit**.

| Controlled change | Held fixed | Speed | Turn |
|---|---|---:|---:|
| Random → Diverse Hard | Fused predictor | **+4.65** | **+2.99** |
| Tournament → Diverse Hard | Fused predictor and harder-of-two rule | +1.29 | +1.29 |
| Motion → motion + CLIP | Same motion-selected rows | −3.79 | −0.06 |
| Motion pilot → fused pilot | Fused final predictor | +0.41 | −0.10 |

For speed, Diverse Hard beat Random on 11 of 12 draws and Tournament on 8. The 95% paired interval against Tournament crossed zero (−0.06 to +2.59 points). The additional constraints fell short of the [prespecified stability rule](experiments/diversity_fused_protocol.md).

These are internal validation results. The intervals resample 83 geographic groups conditional on the fitted models. Mining uses the full pool of training labels and incurs extra computation. The fixed budget covers the final fit.

[Paired estimates](experiments/diversity_fused.md) · [Scene and time ablations](experiments/av2_ablation.md) · [All 180 follow-up comparisons](experiments/av2_ablation.csv)

## Design highlights

- **Separate selection from prediction.** The [transfer experiment](scripts/compare_av2_selection.py) gives the fused model exactly the windows chosen by the motion-only pilot.
- **Test a stronger baseline.** Tournament already avoids the most extreme behavior of global top-loss selection. It isolates the contribution of scene coverage and time spacing.
- **Keep failures visible.** On [nuScenes mini](experiments/final.md), the training split contained zero right turns. Every model missed all 13 held-out right-turn windows, which came from one log.

## Run it

Python 3.12 or newer is enough to recalculate the headline results. The [checker](scripts/check_results.py) reads the published confusion matrices and verifies class support and seed pairing.

```bash
git clone https://github.com/charleszh0520/driving-behavior-prediction.git
cd driving-behavior-prediction
python3 scripts/check_results.py
python3 scripts/check_results.py --budget 48
```

For a synthetic forward pass and the test suite, use [uv](https://docs.astral.sh/uv/) with the locked Python 3.12 environment.

```bash
uv sync --locked
uv run --locked python scripts/trace_fusion.py --synthetic --batch-size 16
uv run --locked python -m pytest -q
```

[Full training instructions](docs/REPRODUCTION.md) cover dataset access, feature caches, fitting, grouped resampling and audits.

## Try it

Open [the interactive results page](docs/explorer.html) using **Download raw file** on GitHub, then open the saved HTML file in a browser. Switch the budget and prediction head to compare paired results offline. Or expand a question here.

<details>
<summary><strong>1. Which of the five selectors wins with half the budget?</strong></summary>

| Windows | Task | Random | Hard | Tournament | Diversity | Diverse Hard |
|---:|---|---:|---:|---:|---:|---:|
| 48 | Speed | .4683 | .4372 | **.5050** | .4690 | .4978 |
| 48 | Turn | .6088 | .5610 | .6637 | .6377 | **.6703** |
| 96 | Speed | .5138 | .4581 | .5474 | .5196 | **.5603** |
| 96 | Turn | .7044 | .5253 | .7215 | .7170 | **.7343** |

Tournament has the highest mean for speed at 48 windows. Picking only the highest-loss windows gives the lowest mean in all four rows.

</details>

<details>
<summary><strong>2. How can speed prediction both improve and get worse?</strong></summary>

Changing the sampler while keeping the fused model raises speed macro-F1 from 0.5138 to 0.5603. Holding the motion-selected examples fixed and adding the visual branch lowers it from 0.5942 to 0.5563. The visual comparison also changes model capacity. A [separate blank-input control](experiments/av2.md) examines that issue.

</details>

<details>
<summary><strong>3. Would you choose the same method to catch deceleration?</strong></summary>

Check the [constraint study](experiments/av2_ablation.md). Temporal spacing improved speed macro-F1 in two conditions that passed the simultaneous check. Deceleration recall fell in both. A system optimized for braking events would need a different selection criterion.

</details>

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| The browser displays HTML source | GitHub is showing the file viewer | Download the raw HTML file and open it locally. |
| The trace requests a checkpoint | The default mode reads saved weights | Add `--synthetic` to run without data or weights. |
| An audit cannot find trial files | Per-window outputs stay local | Run `scripts/check_results.py` or [recreate the study](docs/REPRODUCTION.md). |

## Repository

| Path | Contents |
|---|---|
| [src/driving/](src/driving/) | Window construction, sampling, encoders, training and evaluation |
| [configs/](configs/) | Split definitions, seed schedule and frozen input digests |
| [scripts/](scripts/) | Data preparation, runners, [aggregate export](scripts/export_matrices.py) and checks |
| [experiments/](experiments/) | Protocols, reports and [pooled confusion matrices](experiments/pooled_counts.csv) |
| [docs/](docs/) · [tests/](tests/) | Walkthroughs, figures, interactive comparisons and test fixtures |

## Development history

| Date | Milestone | Evidence |
|---|---|---|
| 21–22 Dec 2026 | Built causal windows, motion baselines and frozen camera controls | [Visual study](experiments/visual.md) |
| 23 Dec | Audited missing classes and expanded to Argoverse 2 | [Holdout report](experiments/final.md) · [AV2 pilot](experiments/av2.md) |
| 24 Dec | Compared five selectors and isolated the visual branch | [Motion](experiments/diversity.md) · [Fusion](experiments/diversity_fused.md) |
| 25–29 Dec | Added tensor traces and reproducible aggregate checks | [Walkthrough](docs/DEMO.md) · [Checks](tests/test_results.py) |

## Author

**Zihao Zeng** · I proposed testing scene coverage and repeated windows, worked through the controls and interpreted the results. I used Codex to help implement, run and verify the experiments.

## Data and licensing

See [sources and usage terms](docs/SOURCES.md) for Argoverse 2, nuScenes and CLIP. Raw sensor data, cached embeddings and checkpoints stay outside this repository.

[Back to top](#top)
