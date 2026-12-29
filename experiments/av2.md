# Does greater source coverage improve the value of vision?

[Design fixed in 6080844](av2_protocol.md) · [Source notes](../docs/SOURCES.md) · [Reproduction](../docs/REPRODUCTION.md)

## What changed

This pilot uses only Argoverse 2 Sensor train. It adds independent data without reusing the nuScenes holdout. The source pool contains 128 log IDs, with an additional 64 reserved as evaluation candidates by a salted hash of all 700 train IDs. Inspecting pool support informed the seven label combinations. We retained 24 training logs in 12 same-city pairs. Each pair supplies two four-anchor blocks with identical joint labels. Logs come from Pittsburgh, Miami, Detroit and Washington, DC.

In the low-coverage condition, sample one four-window block from each pair. In high coverage take a consecutive half from each block in the pair. Complementing consecutive draws equalizes overall inclusion. Every one of the 96 training anchors appears exactly six times in each condition over 12 draws. The fit seeds 42, 43, 44 use the same selected rows and order across models within a draw. Every fit starts from scratch and fits scaling only on its training windows.

| Per fit | Logs | Windows | Unique images | Consecutive pairs | Accelerate / maintain / decelerate | Left / straight / right |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Low | 12 | 48 | 96 | 36 | 16 / 24 / 8 | 8 / 32 / 8 |
| High | 24 | 48 | 144 | 24 | 16 / 24 / 8 | 8 / 32 / 8 |
| Validation | 32 | 128 | 256 | 96 | 31 / 60 / 37 | 13 / 110 / 5 |

Both training conditions have the same city-by-joint-label counts. Each has eight accelerate/straight, sixteen maintain/straight, eight decelerate/straight and four examples each of accelerating or maintaining while turning left or right. Neither includes deceleration during a turn. Selection used training proxy labels. No labeling savings are implied.

The 32 validation blocks use hash-selected positions, without selecting for class support. They cover all six cities. The smallest planar distance between sampled train and validation trajectories within the same city was 110.9 m. The four left-bearing and two right-bearing validation logs limit turn conclusions. A geographically distinct log need not represent a new road type.

## Measurement

We sampled ring_front_center at 2 Hz and joined exact camera and pose timestamps before converting to microseconds. Every selected history and forecast used 0.5 s intervals. Independent position and quaternion calculations agreed with all 224 serialized examples. Fourteen longitudinal examples had speed changes within 0.1 m/s of a threshold. None were within 1 degree of the turning threshold. The proxy rule may classify curves as turns or hide short maneuvers. Offline pose estimates do not establish online sensor availability.

The same frozen ViT-B/32 and [dual-head MLPs](day2_protocol.md) were used throughout. Compare state and fused on identical rows. A third fit receives zero CLIP inputs in training and evaluation with the same fused architecture and projection bias. All 216 fits use 390 AdamW steps of 16 on one CPU thread. Majority is included as a deterministic reference. Accuracy and per-class support, precision, recall, confusion and both F1 definitions are kept for each fit.

For each head the primary quantities are high-coverage visual lift and the difference between high and low lift. Lift means fused macro-F1 minus state macro-F1. A positive interaction can occur even if adding vision still hurts at high coverage. We average per-fit metrics, keeping the same validation logs across all conditions. The intervals use 2,000 paired whole-log bootstrap replicates, recalculating fixed-three F1 and retaining zero for undefined classes. All three classes are supported on the full validation set. The intervals condition on these training selections and fits. They do not estimate variation across new training pools or account for multiple endpoints.

## Results

Adding images at higher log coverage showed no reliable improvement on either head. The state-only mean increased at higher coverage while the fused mean changed little. Individual coverage effects have intervals spanning zero. The [plotting script](../scripts/plot_av2.py) displays effects on the original F1 scale.

| Coverage | Model | Longitudinal macro-F1 | Lateral macro-F1 | Accuracy, long. / lat. |
| --- | --- | ---: | ---: | ---: |
| Both | Majority | 0.2128 | 0.3081 | 46.88% / 85.94% |
| 12 | State | 0.3961 | 0.6370 | 40.99% / 86.96% |
| 12 | Fused | 0.3824 | 0.6488 | 41.19% / 88.04% |
| 12 | Blank | 0.3891 | 0.6266 | 40.49% / 86.91% |
| 24 | State | 0.4250 | 0.6540 | 43.25% / 88.87% |
| 24 | Fused | 0.3804 | 0.6444 | 40.67% / 88.65% |
| 24 | Blank | 0.4225 | 0.6568 | 42.97% / 89.06% |

The training modes were maintain and straight at both coverage levels. All contrasts below were computed before rounding. Brackets give paired conditional 95% percentile intervals.

| Difference | Longitudinal | Lateral |
| --- | ---: | ---: |
| Fused minus state at 12 logs | −0.0137 [−0.0615, +0.0317] | +0.0118 [−0.0479, +0.0485] |
| Fused minus state at 24 logs | −0.0446 [−0.1021, +0.0117] | −0.0096 [−0.0607, +0.0235] |
| Interaction | −0.0309 [−0.0670, +0.0026] | −0.0214 [−0.0372, −0.0009] |
| State at 24 minus 12 | +0.0289 [−0.0152, +0.0711] | +0.0170 [−0.0109, +0.0674] |
| Fused at 24 minus 12 | −0.0019 [−0.0259, +0.0231] | −0.0044 [−0.0329, +0.0505] |
| Fused minus blank at 24 | −0.0420 [−0.1003, +0.0147] | −0.0124 [−0.0614, +0.0188] |

By fitting seed, high-coverage visual lift was −0.0412, −0.0722 and −0.0203 longitudinally and −0.0038, −0.0112 and −0.0139 laterally. In the full set of 12 draws after averaging the three seeds, visual lift was positive in 0/12 and 5/12 respectively. The draws reuse the same examples and include complements.

## Reading the errors

Mean recall at high coverage across 36 fits on the same 128 windows. Percentage changes by class can be large despite small changes in macro-F1.

| Class | Windows | Logs | State | Fused | Blank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accelerate | 31 | 10 | 68.01% | 72.22% | 67.74% |
| Maintain | 60 | 20 | 43.84% | 44.54% | 43.24% |
| Decelerate | 37 | 11 | 21.55% | 7.96% | 21.77% |
| Left | 13 | 4 | 66.03% | 55.56% | 66.03% |
| Straight | 110 | 28 | 94.09% | 94.97% | 94.32% |
| Right | 5 | 2 | 33.33% | 35.56% | 33.33% |

High-coverage fusion traded away deceleration and left recall while scoring higher on acceleration, straight and right recall. In particular, the blank-input model retained much more deceleration recall with identical parameter shapes. That motivates testing how the image branch is used and how the two heads are trained. No single mechanism is identified.

## Sensitivity and limits

- The lateral interaction interval barely excludes zero. Grouping nearby validation logs into 29 connected components yielded [−0.0310, −0.0038] laterally and [−0.0677, +0.0012] longitudinally. Those estimates still condition on the same training pool.
- In an additional leave-one-validation-log-out check, the high-coverage visual difference ranged from −0.0542 to −0.0247 longitudinally and −0.0267 to +0.0105 laterally. The lateral conclusion is particularly fragile. The lateral interaction was positive for two of the six complementary draw pairs. Do not promote a small negative point estimate to a general claim about visual inputs.
- The high condition exposes the encoder to more distinct images and fewer overlapping neighbors. Log count, image diversity and redundancy change together. Two training logs in one pair pass within 67 m. This is a comparison of log sampling strategies, with no proof that the number of independent intersections doubled. The validation sample includes two cities absent from the selected training logs.
- The pilot tests a fixed, mean-pooled general-purpose image encoder and a small MLP on motion-derived labels. It does not test whether stronger temporal features, better exposure alignment or known navigation intent would help. Neither condition is a driving policy.

## Reproduction and checks

Run the [AV2 commands](../docs/REPRODUCTION.md). Downloaded 448 front JPEGs totaling 129,912,159 bytes. Each image matched size and single-part object ETag. The [input manifest](../configs/av2.sha256) pins the selected keys, window data and split. The Feather conversion ran with PyArrow 21.0.0 outside the original locked Python 3.12 environment. Training and scoring used the existing lock. Initial checks and feature preparation took 12.63 s on four CPU threads. Fitting, prediction and the primary bootstrap took 27.11 s with PyTorch set to one CPU thread. Process peak RSS was 1,712,963,584 bytes.

The [independent score audit](../scripts/audit_av2.py) checked 432 head-level confusion matrices and macro-F1 values against scikit-learn. All matched, as did the city-by-label histograms and source separation. The complete training replay exactly reproduced assignments, predictions, metrics and intervals. The original results and the replay are kept locally under results/av2 and results/av2-replay. This pilot used no paid compute.
