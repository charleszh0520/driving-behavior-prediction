# Multimodal driving behavior prediction and hard example mining

Given two seconds of front-camera images and ego motion, can a model anticipate a change in speed or direction over the next two seconds? I studied which training examples to keep when the final classifier can fit on just 96 windows.

**Choosing different windows helped more than adding camera features.** On Argoverse 2, changing the sampling rule improved speed macro-F1 by 4.65 points. In a separate comparison using identical training windows, adding the frozen visual branch reduced it by 3.79 points.

[Full results](experiments/diversity_fused.md) · [Model walkthrough](docs/DEMO.md) · [Reproduction guide](docs/REPRODUCTION.md)

## What changed between runs?

Each row changes one part of the experiment. Scores are means over 12 selection seeds crossed with 3 fitting seeds. Differences are in macro-F1 points, calculated before rounding.

| Change at 96 windows | Held fixed | Speed F1 | Speed Δ | Turn Δ |
|---|---|---:|---:|---:|
| Random → Diverse Hard | Fused predictor | 0.5138 → 0.5603 | +4.65 | +2.99 |
| Tournament → Diverse Hard | Fused predictor and harder-of-two rule | 0.5474 → 0.5603 | +1.29 | +1.29 |
| Motion → motion + CLIP | Exact windows selected by the motion model | 0.5942 → 0.5563 | −3.79 | −0.06 |
| Motion pilot → fused pilot | Fused final predictor | 0.5563 → 0.5603 | +0.41 | −0.10 |

The class breakdown explains part of the gain over random sampling. Deceleration recall rose from 34.38% to 48.81%, while recall for maintaining speed fell from 77.99% to 69.54%.

**How much did diversity add?** A simple tournament draws two candidates and keeps the one with higher loss. Diverse Hard first favors underrepresented logs, then windows with the fewest repeated history frames, before applying the same rule. For speed, Diverse Hard beat Random on 11 of 12 selection seeds and Tournament on 8 of 12. The paired 95% interval against Tournament spanned −0.06 to +2.59 points. The extra constraints fell short of the [stability criterion](experiments/diversity_fused_protocol.md).

## Check the results

From a fresh clone, run these commands with Python 3.12 or newer. They use only the standard library.

```bash
python3 scripts/check_results.py
python3 scripts/check_results.py --budget 48
```

The [script](scripts/check_results.py) computes macro-F1 and recall from [pooled confusion matrices](experiments/pooled_counts.csv). It checks class support and the complete set of paired fits, then averages the three fits within each selection seed to count wins. The spatial bootstrap requires the original group-level predictions.

To inspect the actual PyTorch network with synthetic inputs, install the locked environment with [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked python scripts/trace_fusion.py --synthetic --batch-size 16
uv run --locked python -m pytest -q
```

The trace checks both heads against the forward pass. It also reverses the five images while keeping motion fixed. The predictions stay the same because the visual encoder averages over time. This is a property of the architecture. The experiment does not establish why the fused model lost accuracy.

## Experimental design

- **Data.** 3,072 windows from 128 Argoverse 2 Sensor training logs. Four validation folds keep 83 geographic groups intact. Each fit draws from 2,304 windows and predicts 768 held-out windows. The analysis pools all four folds before scoring.
- **Predictor.** [Five frozen CLIP ViT-B/32 embeddings](src/driving/av2_features.py) are averaged and projected to 16 features. An [MLP](src/driving/state.py) encodes four ordered motion intervals into another 16. [Two linear heads](src/driving/fusion.py) predict accelerate / maintain / decelerate and left / straight / right. Future poses supply [proxy labels](src/driving/windows.py) only.
- **Selection.** [Five sampling rules](src/driving/diversity.py) share 16 initial windows. A pilot trains for 20 updates and scores the remaining 2,288 labeled windows. Every final model starts from scratch and receives 390 AdamW updates. Mining requires full training-pool labels, so the budget measures examples used in the final fit. It says little about annotation cost.
- **Controls.** The [fixed-subset comparison](scripts/compare_av2_selection.py) reuses the motion pilot's choices. A [separate study](experiments/av2_ablation.md) varies training-log coverage and temporal spacing independently. In the [nuScenes mini holdout](experiments/final.md), the training split contained no right turns and all models missed all 13 right-turn windows.

These are open-loop classification results on internal splits. The 95% intervals resample geographic groups conditional on the fitted models. A useful next experiment would compare mean pooling with an order-sensitive visual encoder at matched capacity, keeping the selected windows fixed and reserving new logs for evaluation.

[Data and attribution](docs/SOURCES.md) · [Experiment index](experiments/README.md) · [Aggregate export](scripts/export_matrices.py)

I proposed testing scene coverage and repeated windows and worked through the experimental controls. I used Codex for implementation, running the experiments and verification.
