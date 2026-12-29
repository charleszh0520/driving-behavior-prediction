# Frozen evaluation on two nuScenes mini logs

[Protocol and model list](day3_protocol.md) fixed in ab545a2 before labeling or scoring. This is a project holdout drawn from mini_val. The 27 checkpoint hashes matched independent local replays. The separate [evaluation path](../src/driving/holdout.py) reproduced all 3,906 original dev decisions, then evaluated the frozen panel once. No model was selected or updated.

## What could be measured

| Scene | Windows | Accelerate | Maintain | Decelerate | Left | Straight | Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene-0103 | 32 | 14 | 10 | 8 | 0 | 32 | 0 |
| scene-0916 | 33 | 1 | 27 | 5 | 6 | 14 | 13 |
| Both | 65 | 15 | 37 | 13 | 6 | 46 | 13 |

The 65 overlapping windows use 73 unique historical images. All three classes per head have true support so both macro-F1 definitions agree on the pooled test data. Dev supported only two classes per head. A change in supported scores between the two splits also reflects a change in the classes counted. Training contained no right turns. All test turns come from a single log.

## Primary comparison

Fused minus state mean macro-F1 was +0.0335 longitudinal and −0.1075 lateral. The differences by seed were +0.0097, +0.1395, −0.0486 and −0.0582, −0.1322, −0.1322 respectively. The longitudinal change reversed for one seed and both full models trailed majority. The lateral decline repeated across seeds. This evidence concerns a specific representation and training recipe.

| Full model | Longitudinal F1 | Lateral F1 | Accuracy, long. / lat. |
| --- | ---: | ---: | ---: |
| Majority | 0.2418 | 0.2763 | 56.92% / 70.77% |
| State | 0.1227 ± 0.0307 | 0.5062 ± 0.0000 | 15.90% / 75.38% |
| Vision | 0.2418 ± 0.0000 | 0.2763 ± 0.0000 | 56.92% / 70.77% |
| Fused | 0.1562 ± 0.0674 | 0.3987 ± 0.0427 | 23.08% / 72.82% |
| Fused, visual activations zeroed | 0.2135 ± 0.0675 | 0.4832 ± 0.0398 | 29.74% / 73.33% |

Means and sample standard deviations use seeds 42, 43, 44. A standard deviation across seeds measures variability under training randomness. It says little about new trips. Vision-only always predicted maintain and straight.

## Errors and the paired intervention

- At 2.00 s in scene-0103, anchor 747aa4 was the first fused seed 42 longitudinal mistake. The rule gives maintain. Fused, masked and state predicted deceleration. The first lateral error was at 1.90 s in scene-0916, anchor ac8b4d. All three returned straight for a right turn.
- Across the entire panel, no run predicted right. Test right recall was 0/13, precision was undefined. The 13 windows are correlated. State found 3/6 lefts with no false lefts in each seed. Fused found 2, 1, 1 with no false lefts. After masking, hits rose to 3, 4, 3 with 0, 6, 0 false lefts. Five of seed 43's false lefts were straight and one was right.
- Fused missed all 15 accelerations in each seed. Deceleration hits were 1, 3, 4 of 13, with 29, 22, 38 false alarms. In scene-0916 alone 19, 13, 26 of 27 maintain windows were predicted as deceleration. Masking gave 11, 0, 0 deceleration hits, with 43, 0, 23 false alarms.
- Masking changed 15, 12, 17 longitudinal predictions in scene-0103 and 11, 16, 8 in scene-0916. Lateral changes were 0, 4, 0 and 1, 5, 2 respectively. Masking may create an unfamiliar hidden representation.

## Secondary comparisons

| Unique train windows | Rule | Longitudinal F1 | Lateral F1 | Accuracy, long. / lat. |
| ---: | --- | ---: | ---: | ---: |
| 48 | Random | 0.2368 ± 0.0160 | 0.4584 ± 0.0901 | 28.21% / 74.36% |
| 48 | Balanced | 0.2404 ± 0.0286 | 0.4484 ± 0.0576 | 24.10% / 72.31% |
| 48 | Hard | 0.1662 ± 0.0409 | 0.4868 ± 0.0336 | 19.49% / 74.87% |
| 96 | Random | 0.2546 ± 0.0709 | 0.4427 ± 0.0662 | 31.79% / 73.85% |
| 96 | Balanced | 0.2150 ± 0.0606 | 0.4234 ± 0.0427 | 24.10% / 73.33% |
| 96 | Hard | 0.1237 ± 0.0361 | 0.4482 ± 0.0004 | 16.92% / 74.36% |

Hard trailed random longitudinally and narrowly exceeded it laterally at both budgets. Balanced changed direction relative to random longitudinally between budgets. These comparisons provide no reliable overall ranking. For 96-hard seed 43, the original dev failure was 57/63 predicted accelerations with no true accelerations. On test the same model predicted deceleration on 58/65, with only 10 correct. The error pattern shifted between logs. The development comparison and selection costs remain in [selection.md](selection.md).

## Audit trail

Frozen ViT-B/32 on four CPU threads, then one CPU thread for the classifier panel. Preparation including inventory checks took 3.325 s. In-memory panel prediction took 0.0157 s. Process peak RSS was 2,371,944,448 bytes. The [independent check](../scripts/verify_final.py) recomputed per-class support, precision, recall, F1, confusion matrices and aggregate scores from saved decisions for all 31 sets, pooled and by scene. Detailed results remain in the ignored results/final directory. Proxy labels and open-loop observations cannot establish driving safety. Future model changes need new independent test data.

The original development revision `0acf4f2` in the frozen protocol corresponds to `b2dbfa8` in this repository. Public commit IDs reflect the author email used for publication.
