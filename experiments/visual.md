# Frozen vision and state fusion

The fused classifier did not improve either head's mean supported macro-F1 over the original state MLP on this development split. All full-data models missed every true deceleration. Zeroing the fused visual branch recovered some left turns for two seeds.

## Controls and inputs

The [protocol](day2_protocol.md) was fixed before visual training. The [window inventory](windows.md) contains 196 train and 63 development examples. Train has 35 accelerate, 144 maintain, 17 decelerate and 8 left, 188 straight, 0 right. Dev has 0 accelerate, 53 maintain, 10 decelerate and 16 left, 47 straight, 0 right. The two development scenes share no frames or source logs with the six training scenes. No holdout examples were used.

The 980 train and 315 dev image references mapped to 220 and 71 distinct front camera frames. The frozen [CLIP encoder](../docs/SOURCES.md) produced finite L2-normalized 512-vectors. The first window of every included scene matched direct encoding exactly (40 frames). Preparing and checking the cache took 7.584 s on four CPU threads. The raw vectors occupy 595,968 bytes. Archives and weights stay local.

Mean pooling over five frames is insensitive to their order. The [visual projection](../src/driving/fusion.py) maps 512 values to 16. The fused model concatenates that result with the 16 values from the ordered state encoder. Both branches end in ReLU. Each head is linear in these features, so contributions to a logit add. The visual-only model has 8,310 trainable parameters, the fused model 9,478 and the state control 1,174. Differences in parameter count and optimization limit attribution from separate training runs.

## Development scores

Mean and sample standard deviation over seeds 42, 43 and 44. Supported macro-F1 includes maintain and decelerate for longitudinal and left and straight for lateral. Fixed macro-F1 includes all three classes per head with undefined F1 set to zero. Acceleration and right-turn recall are unavailable. See [state controls](baselines.md) for the original runs.

| Model | Long. accuracy | Long. supported | Long. fixed | Lat. accuracy | Lat. supported | Lat. fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 84.13% | 0.4569 | 0.3046 | 74.60% | 0.4273 | 0.2848 |
| State | 62.43% | 0.4184 ± 0.0032 | 0.2790 | 78.31% | 0.5758 ± 0.0264 | 0.3839 |
| Vision | 81.48% | 0.4489 ± 0.0073 | 0.2993 | 74.60% | 0.4273 ± 0.0000 | 0.2848 |
| Fused | 62.96% | 0.4175 ± 0.0045 | 0.2783 | 75.66% | 0.4669 ± 0.0687 | 0.3113 |
| Fused, vision zeroed at inference | 60.32% | 0.4099 ± 0.0099 | 0.2733 | 82.54% | 0.6866 ± 0.1312 | 0.4578 |

## What changed when vision was removed

For each trained fused checkpoint, replace the 16 post-projection visual activations with zeros. Keep the original states, weights, biases and example order fixed. This isolates the direct visual term in each logit. The all-zero representation may be unfamiliar to the model. The separately trained state control also learned different weights.

| Seed | Left hits out of 16, full → zeroed | False lefts out of 47, full → zeroed | Changed lateral labels | Changed longitudinal labels | Training seconds, vision / fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 2 → 2 | 0 → 0 | 0 | 3 | 0.1003 / 0.1530 |
| 43 | 0 → 9 | 0 → 1 | 10 | 2 | 0.0883 / 0.1249 |
| 44 | 0 → 6 | 0 → 1 | 7 | 3 | 0.1029 / 0.1192 |

In scene-0061 at seed 43, anchor `2afb9d` is labeled left. The left and straight logits were 0.165 and 1.769. With vision zeroed they became 1.715 and −0.134. The [plotting script](../scripts/plot_visual.py) displays the left-minus-straight margin for every window in that scene. Across its 16 true left windows, adding vision lowered that margin by 0.45, 3.51 and 3.39 on average across the respective seeds. A score change need not change the predicted class.

All 16 left windows belong to one scene and overlap. Seven of the ten decelerations co-occurred with left turns, a label pair absent from training. Fused classified 7, 6 and 7 of those seven as acceleration across seeds. The other three decelerations were also missed each time. Testing unfamiliar intersections requires independent recordings at additional locations.

## Reproduction

Run the [reproduction commands](../docs/REPRODUCTION.md). Rerunning the state control after sharing the encoder reproduced all earlier tensors and predictions. The six visual checkpoints reloaded with identical logits. A second run reproduced weights, losses, predictions and metrics. Independent scikit-learn calculations matched per-class precision and recall, confusion matrices, accuracy and both F1 definitions. Per-seed details are in `results/visual/metrics.json` and the accompanying JSONLs.

Timings cover the training loop on one Apple M5 CPU thread with cached inputs, excluding initialization, evaluation and checkpoint writes. Peak resident memory of the whole visual experiment process was 500,531,200 bytes including data loading. GPU memory was inapplicable.
