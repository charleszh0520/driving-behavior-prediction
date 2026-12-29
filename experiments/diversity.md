# Does diversity-aware hard selection beat uniform sampling?

**Yes for the AV2 state-only model under the predeclared stability rule. No for the original nuScenes mini fusion model.** Both used the same two training budgets. The two panels differ in data, class support, training pool size and model, so the gap between them cannot identify which factor matters.

[Protocol fixed in 5cd298a](diversity_protocol.md) · [Selector](../src/driving/diversity.py) · [Reproduction](../docs/REPRODUCTION.md#compare-diversity-aware-hard-selection)

![Paired macro-F1 changes for speed and turn prediction at 48 and 96 windows. All four intervals include zero for nuScenes mini and exclude zero on the positive side for AV2.](../docs/diversity.png)

## What was tested

The original [hard mining failure](robustness.md) involved many neighboring windows in a few scenes. **Diverse Hard** first chooses uniformly among the least represented scenes with candidates left. Within the chosen scene it finds the windows adding the most new historical frame IDs. It samples up to two of these and keeps the one with higher pilot loss. All five methods retain a shared random pilot of 16 windows within each budget.

**Hard** takes the highest losses in the remaining pool. **Tournament** takes the harder of two random candidates without any diversity rule. **Diversity** follows the same scene and time constraints as Diverse Hard but takes a random eligible candidate. Together these controls separate the effects of reducing the pressure to select extreme losses and changing source coverage.

Each final fit started from scratch and used 390 AdamW updates with batches of 16. We paired 12 selection seeds with three initialization and shuffle seeds. Each table entry averages 36 macro-F1 values computed after pooling out-of-fold predictions for one seed pair. A win means a positive difference for one selection seed after averaging its three fits. The protocol requires at least 9 of 12 wins, positive differences averaged separately for each fitting seed, and a positive lower bound on the paired 95% interval at **both** budgets for a head to pass.

## Primary experiment · nuScenes mini with CLIP and ego motion

Six source logs, 259 train/dev windows, leave-one-log-out evaluation. Longitudinal support was 35 accelerate, 197 maintain, 27 decelerate. Lateral support was 24 left, 235 straight, zero right. Only the two observed lateral classes contribute to the primary lateral score. The two logs with left turns make lateral effects sensitive to individual sources.

| Windows | Task | Random | Hard | Tournament | Diversity | Diverse Hard | Change vs Random [95% interval] | Wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 48 | Speed | 0.2884 | 0.2957 | 0.2893 | 0.2874 | 0.2848 | −0.0035 [−0.0111, +0.0060] | 6/12 |
| 48 | Turn | 0.6424 | 0.6340 | 0.6477 | 0.6614 | 0.6541 | +0.0117 [−0.0037, +0.0257] | 7/12 |
| 96 | Speed | 0.2867 | 0.2913 | 0.2894 | 0.2868 | 0.2830 | −0.0036 [−0.0157, +0.0016] | 6/12 |
| 96 | Turn | 0.6775 | 0.6578 | 0.6541 | 0.6768 | 0.6577 | −0.0199 [−0.0624, +0.0104] | 3/12 |

At 48 windows the mean number of adjacent training pairs fell from 10.68 with Random to 1.58 with Diverse Hard. Distinct history frames rose from 160.7 to 213.0. The extra coverage did not yield consistent gains. On the original 196/63 split, speed and turn differences were +0.0117 and +0.0128 at 48, then −0.0022 and −0.0211 at 96. That split was a diagnostic on known data.

## Secondary experiment · Argoverse 2 Sensor with ego motion alone

We used the entire 128-log training pool with 24 windows per log, **3,072 windows** in total. Clustering nearby logs within city boundaries produced 83 spatial groups. Each of four folds held out 32 logs and trained on a pool of 2,304 windows from the other 96 logs. The previous [AV2 visual pilot](av2.md) used a different subset and validation protocol. Its scores cannot serve as baselines here.

| Windows | Task | Random | Hard | Tournament | Diversity | Diverse Hard | Change vs Random [95% interval] | Wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 48 | Speed | 0.5049 | 0.4592 | 0.5501 | 0.5090 | 0.5533 | +0.0484 [+0.0336, +0.0626] | 9/12 |
| 48 | Turn | 0.6080 | 0.5548 | 0.6573 | 0.6384 | 0.6632 | +0.0551 [+0.0404, +0.0778] | 11/12 |
| 96 | Speed | 0.5321 | 0.4677 | 0.5776 | 0.5422 | 0.5942 | +0.0620 [+0.0477, +0.0775] | 12/12 |
| 96 | Turn | 0.7019 | 0.5553 | 0.7257 | 0.7222 | 0.7360 | +0.0341 [+0.0192, +0.0484] | 10/12 |

All differences use unrounded scores. At 96 windows, the speed gains for fitting seeds 42, 43 and 44 were +0.0626, +0.0557 and +0.0678. Turn gains were +0.0319, +0.0304 and +0.0401. A descriptive check by fold showed positive mean changes in 15 of 16 fold × task × budget comparisons. The exception was turn prediction in fold 1 at 96 windows (−0.0095). The folds have overlapping training sets.

### What did diversity add?

At 96 windows, Random covered 61.5 source logs on average, Hard 32.6, Tournament 61.5 and Diverse Hard 94.9. The mean count of adjacent anchor pairs was 3.17, 55.85, 4.46 and 0.17 respectively. In this setting, most additional selections come from previously unseen training logs, so time overlap inside a chosen log rarely breaks a tie.

Tournament alone captured much of the gain over Random. Comparing Diverse Hard directly to Tournament gives the following paired increments. Only the 96-window speed interval excludes zero. The evidence for the extra diversity rule is narrower than for the complete selector against Random.

| Budget | Speed increment [95% interval] | Turn increment [95% interval] |
| ---: | --- | --- |
| 48 | +0.0032 [−0.0075, +0.0147] | +0.0059 [−0.0076, +0.0209] |
| 96 | +0.0165 [+0.0048, +0.0286] | +0.0104 [−0.0044, +0.0244] |

### Which behaviors changed?

Mean recall at 96 windows. Higher recall for acceleration, deceleration and turns came with more missed maintain and straight windows.

| Class | Support | Random | Diverse Hard |
| --- | ---: | ---: | ---: |
| Accelerate | 607 | 37.30% | 53.70% |
| Maintain | 1,788 | 83.64% | 75.82% |
| Decelerate | 677 | 33.22% | 46.67% |
| Left | 178 | 44.19% | 58.22% |
| Straight | 2,716 | 97.70% | 96.91% |
| Right | 178 | 52.37% | 55.60% |

## Budget and uncertainty

The matched budget covers unique windows in the final training set. On AV2 the mining methods also trained the pilot for 20 updates and scored 2,288 other labeled candidates per fold and selection seed. Pilot and ranking work was shared across budgets and fit seeds. Mean AV2 pilot training, scoring and Diverse Hard ranking took 7.1, 13.5 and 1.7 ms respectively. Mean final training loop time at 96 was 111 ms for Diverse Hard and 113 ms for Random on concurrent CPU workers. These timings do not establish a speedup or a labeling saving.

The 2,000 paired bootstrap resamples use source logs on mini and geographic components on AV2. Intervals condition on fitted models and the observed training pools. Seed variation is summarized separately. Overlapping windows share observations and six mini logs provide limited information. This is internal cross-validation with pose-derived labels. No final test, official AV2 validation or prior AV2 evaluation logs were used.

The first pass took 141 seconds with four CPU workers and one PyTorch thread each. It produced 3,960 final fits (2,160 mini grouped, 1,440 AV2 grouped, 360 original split) and 132 shared pilots. The [audit](../scripts/audit_diversity.py) reconstructed the training subsets, checked source and frame coverage, and matched all 2,160 pooled head scores and confusion matrices against scikit-learn.

A complete second run matched the manifest, all 132 trial records, all three per-run metric files and the summary exactly after excluding time and memory. This checks reproducibility on the same CPU environment. It adds no new driving data.
