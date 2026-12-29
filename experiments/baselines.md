# Majority and state-only baselines

The state MLP improved lateral macro-F1 but missed every deceleration on two development scenes. These results measure performance on correlated windows from nuScenes mini. The final holdout was not scored.

## Protocol

The [fixed scene and log split](../configs/mini_split.toml) yields 196 training windows in six scenes and 63 dev windows in two scenes. The [label protocol](windows.md) uses pose-derived speed and heading changes. No image embeddings entered these runs. The majority predictor independently fits the modal training label for each head, giving maintain and straight.

The state MLP standardizes each channel over all training examples and their four time steps, then flattens the four observed intervals in order. A 16 → 32 → 16 ReLU network feeds two independent three-logit linear heads. The 1,174 trainable parameters minimize the mean of the two unweighted cross-entropies. Checkpoints include the fitted means and scales, class order, feature names, configuration and source hashes.

All [three runs](../configs/baselines.toml) used AdamW, learning rate 0.003, weight decay 0.01, batch size 16 and 30 epochs. Each run includes the short final batch, giving 390 updates. We evaluated the final epoch for every seed. No dev-based checkpoint selection.

## Development metrics

The main macro-F1 averages classes with positive ground-truth support. In the fixed three-class score undefined F1 is set to zero. Missing ground-truth classes have unavailable recall. The standard deviation below is the sample standard deviation across seeds, not an uncertainty estimate over independent scenes.

| Head | Predictor | Accuracy | Supported macro-F1 | Fixed macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Longitudinal | Majority | 84.13% | 0.4569 | 0.3046 |
| Longitudinal | State MLP | 62.43% | 0.4184 ± 0.0032 | 0.2790 |
| Lateral | Majority | 74.60% | 0.4273 | 0.2848 |
| Lateral | State MLP | 78.31% | 0.5758 ± 0.0264 | 0.3839 |

| Seed | Longitudinal macro-F1 | Lateral macro-F1 | Decelerate hits | Left hits | Loop seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.4211 | 0.5463 | 0/10 | 2/16 | 0.0805 |
| 43 | 0.4194 | 0.5971 | 0/10 | 3/16 | 0.0801 |
| 44 | 0.4149 | 0.5840 | 0/10 | 3/16 | 0.0793 |

Timing used one PyTorch CPU thread on an Apple M5. It covers training batch iteration, optimization and epoch loss reads. Data preparation, initialization, evaluation and file I/O are excluded. No sampling stage or GPU memory measurement applies.

## What failed

- The majority baseline predicted maintain on all 63 dev windows. It got 53 correct and missed all 10 decelerations. The MLP also failed to predict any deceleration across seeds. It predicted acceleration on 21–23 windows, although there were no actual accelerations in dev.
- All longitudinal errors came from scene-0061. For seed 42, eight deceleration windows were classified as acceleration and two as maintain. The model also misclassified 13 maintain windows as acceleration. The other scene, scene-0796, contains 32 maintain windows, all classified correctly. Measure scene-specific performance before attributing this behavior to a feature or a training method.
- All eight left-turn training windows come from scene-1094. All 16 left-turn dev windows come from scene-0061. At most three were detected in any run. The gain in macro-F1 depends on very few correct predictions. Extra seeds cannot compensate for limited scene coverage.
- There are no right turns in training or dev. There are no accelerations in dev. These runs cannot establish recall for either unsupported dev class.

## Verification

A separate training-only diagnostic memorized eight real windows representing all observed label pairs. Both heads reached 8/8 on this subset after 400 full-batch AdamW updates with learning rate 0.01 and no weight decay. Loss fell from 1.13738 to 0.000141. Each full run then started from fresh weights.

Checkpoint reload produced identical dev logits. A second execution reproduced parameters, predictions, losses and metrics exactly on this machine. Independent scikit-learn calculations matched the saved accuracy, confusion matrices and both macro-F1 definitions. The per-seed records under `results/baselines/` contain individual predictions for error analysis. Reproduce them with the commands in the [reproduction guide](../docs/REPRODUCTION.md#train-and-evaluate-the-baselines).
