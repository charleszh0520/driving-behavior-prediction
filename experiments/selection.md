# Training-window selection on nuScenes mini

On these two development scenes, neither joint balancing nor high-loss selection beat random selection on the three-seed mean supported macro-F1 of either head at either budget. The variability is large. This experiment cannot identify a generally superior selector.

## Scope

Use the [fixed protocol](day2_protocol.md), [selection code](../src/driving/selection.py) and [full-data controls](visual.md). Select unique training anchors from 196 labeled windows. Every final fit uses a fresh 9,478-parameter fused classifier with scaling fitted on its own subset. All methods retain the same randomly drawn 16-window pilot per seed. Selection uses no dev feedback. All use 390 updates of 16 samples, covering 6,240 presentations. This takes 130 passes for 48 unique windows and 65 for 96.

Random fills uniformly without replacement. Balanced prioritizes the least-represented available longitudinal and lateral label pair. Hard fits a pilot for 20 extra updates and ranks the remaining 180 training windows by two-head average cross-entropy. It spends extra compute and requires pool labels. This study measures the size of the final training subset. It provides no estimate of label savings. There are no gradient projections or LESS experiments here.

## Development results

The 63 dev windows contain 53 maintain, 10 decelerate, 16 left and 47 straight labels. Acceleration and right-turn recall are unavailable. Each supported score uses the two present classes for its head. Fixed macro-F1 includes all three classes with undefined F1 set to zero. The spread is the sample standard deviation over seeds 42, 43 and 44.

| Windows | Rule | Long. supported | Long. fixed | Lat. supported | Lat. fixed | Accuracy, long. / lat. |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Random | 0.4505 ± 0.0532 | 0.3003 | 0.6591 ± 0.2070 | 0.4394 | 64.02% / 82.54% |
| 48 | Balanced | 0.4424 ± 0.0501 | 0.2950 | 0.5758 ± 0.0264 | 0.3839 | 57.14% / 78.31% |
| 48 | Hard | 0.3787 ± 0.0327 | 0.2524 | 0.5132 ± 0.0401 | 0.3421 | 44.97% / 75.66% |
| 96 | Random | 0.4369 ± 0.0531 | 0.2913 | 0.5048 ± 0.0859 | 0.3365 | 62.43% / 76.72% |
| 96 | Balanced | 0.3986 ± 0.0077 | 0.2657 | 0.4273 ± 0.0000 | 0.2848 | 58.20% / 74.60% |
| 96 | Hard | 0.2437 ± 0.1714 | 0.1625 | 0.4691 ± 0.0362 | 0.3127 | 31.22% / 75.66% |

## Rare behavior coverage and errors

Triples are separate runs in seed order. Each dev run has the same 10 true decelerations and 16 left turns. Counting the same dev windows across seeds would overstate independent support.

| Budget and rule | Train decelerate | Train left | Dev decelerate hits | Dev left hits |
| --- | --- | --- | --- | --- |
| 48 random | 5 / 4 / 7 | 2 / 3 / 1 | 0 / 0 / 2 | 9 / 6 / 0 |
| 48 balanced | 13 / 13 / 13 | 8 / 8 / 8 | 1 / 1 / 0 | 3 / 3 / 2 |
| 48 hard | 10 / 16 / 10 | 6 / 8 / 8 | 0 / 2 / 0 | 1 / 3 / 1 |
| 96 random | 7 / 10 / 10 | 4 / 7 / 5 | 0 / 1 / 0 | 3 / 0 / 1 |
| 96 balanced | 17 / 17 / 17 | 8 / 8 / 8 | 0 / 0 / 0 | 0 / 0 / 0 |
| 96 hard | 17 / 17 / 17 | 8 / 8 / 8 | 0 / 0 / 0 | 1 / 0 / 1 |

- At budget 96, balancing included all 17 decelerations and all 8 left turns in every run, yet missed both classes completely on dev. The eight left turns are consecutive windows from one training scene. No subset can supply a training example of simultaneous deceleration and left turn.
- At budget 48 and seed 44, random detected two decelerations with four false alarms. Precision was 2/6 and recall 2/10. A gain in hits can accompany a loss of precision.
- At budget 96 and seed 43, hard predicted acceleration on 57/63 windows despite zero true accelerations. It missed 10/10 decelerations and predicted acceleration on 31/32 windows in scene-0796. Its longitudinal confusion matrix in accelerate, maintain, decelerate order was [[0,0,0],[48,3,2],[9,1,0]]. This run is included in the mean. The observed errors do not establish why the model failed.
- Higher mean scores for 48 random than 96 random on this small dev sample cannot establish that additional data hurts. Subsets are nested within seeds and neighboring windows overlap. The number of passes over each selected window also changes with budget.

## Cost and checks

Mean milliseconds per seed on one Apple M5 CPU thread. Selection includes validation, shuffling and subset construction. For hard it also includes scoring and ranking. Pilot warmup is measured separately, including initialization. Final-loop timings exclude model setup, checkpoint I/O, evaluation and the shared frozen feature cache.

| Budget and rule | Warmup | Selection | Final loop |
| --- | ---: | ---: | ---: |
| 48 random | 0 | 0.053 | 119.60 |
| 48 balanced | 0 | 0.115 | 116.21 |
| 48 hard | 6.92 | 1.568 | 116.27 |
| 96 random | 0 | 0.055 | 114.52 |
| 96 balanced | 0 | 0.121 | 115.07 |
| 96 hard | 6.63 | 1.478 | 114.01 |

Peak resident memory for the complete selection process including data loading was 500,940,800 bytes. No GPU was used. These short timings are descriptive. Repeating the study reproduced selected IDs, scores, model tensors, losses and predictions. Independent checks reconstructed each selection, validated the training-only scaler and recomputed both heads' metrics with scikit-learn. See the [README](../docs/REPRODUCTION.md) for the local per-window and per-class outputs.
