# How much do the driving conclusions depend on the sample?

**The original fusion recipe lost lateral F1 on average. The effect changed direction across the two logs with turns. A specific hard selection caused many false accelerations across three final fits. Much of that failure persisted with random sampling when the allocation of labels across scenes was fixed.** The data do not identify a universal winner or a unique failure mechanism.

These are [exploratory follow-ups](robustness_protocol.md) after the [frozen evaluation](final.md). The six-log study repartitions the original train and dev examples. The seed study retains the original split. Neither uses the two test logs. All scores below are supported macro-F1. The three training seeds are 42, 43 and 44.

## How much evidence is in the training pool?

The original 196 training windows contain 140 maintain/straight, 31 accelerate/straight, 17 decelerate/straight, 4 maintain/left and 4 accelerate/left. The eight lefts are one contiguous run in scene-1094. The 17 decelerations are two contiguous runs, four in scene-0655 and thirteen in scene-0757. A contiguous run of proxy labels is only a redundancy diagnostic. It need not correspond to exactly one real maneuver.

All ten original dev decelerations are in scene-0061. Seven occur during left turns, a combination absent from train. The three remaining straight decelerations were missed as well. Selecting all windows of a class preserves the same limited pool of source situations. All six train/dev logs together contain 35 accelerations across two logs, 197 maintain windows, 27 decelerations across three logs, 24 lefts across two logs, 235 straight windows and zero right turns.

## 1. Change the validation log

Hold out each of six source logs once, with all its scenes. For each seed concatenate all 259 out-of-fold predictions before scoring, so every window is evaluated exactly once and larger logs have more influence. Averaging fold F1 would mix different supported classes. Folds share training data. The ± values describe sample SD over seeds only. Longitudinal F1 includes all three classes. Lateral includes left and straight, so fixed-three lateral F1 equals two thirds of the reported value.

| Input or control | Longitudinal | Lateral | Left hits out of 24 by seed |
| --- | ---: | ---: | --- |
| Majority | 0.2880 | 0.4757 | 0 / 0 / 0 |
| State | 0.2748 ± 0.0097 | 0.7277 ± 0.0256 | 8 / 10 / 10 |
| Vision | 0.2880 ± 0.0000 | 0.4757 ± 0.0000 | 0 / 0 / 0 |
| Fused | 0.2797 ± 0.0101 | 0.6425 ± 0.0153 | 5 / 5 / 6 |
| Same architecture, zero image inputs throughout training and evaluation | 0.2763 ± 0.0074 | 0.7156 ± 0.0342 | 7 / 10 / 8 |
| Original fused weights, projected vision zeroed only at inference | 0.2831 ± 0.0073 | 0.8149 ± 0.0550 | 10 / 17 / 15 |

All full-data models used 30 epochs within a fold, 330 steps when holding out 97 windows and 450 otherwise. Training with zero CLIP input retains the projection bias and all parameter shapes. Relative to this control, image-dependent input reduced lateral F1 by 0.0516, 0.1190 and 0.0487 by seed. It changed longitudinal F1 by −0.0022, +0.0047 and +0.0077. This comparison includes the effect of the input on optimization. Masking after training measures a different intervention and may shift hidden activations outside their training distribution.

| Held-out log with turns | Windows | Left | State lateral | Fused lateral | Fused minus state |
| --- | ---: | ---: | ---: | ---: | ---: |
| scene-0061 | 31 | 16 | 0.5627 | 0.3481 | −0.2146 |
| scenes 1077, 1094, 1100 | 97 | 8 | 0.7750 | 0.7956 | +0.0206 |

The four remaining logs contain only straight labels laterally. Both state and fused classified these perfectly. The pooled decline depends heavily on scene-0061. The study cannot separate visual overfitting, pooling, alignment, optimization and proxy noise. A shortage of independent turning examples is observable directly.

### Selection ranking changes with the split

| Budget | Random, long. / lat. | Balanced, long. / lat. | Hard, long. / lat. |
| ---: | ---: | ---: | ---: |
| 48 | 0.3064 / 0.6201 | 0.2850 / 0.6245 | 0.2948 / 0.6303 |
| 96 | 0.2941 / 0.6366 | 0.2957 / 0.6582 | 0.2913 / 0.6890 |

All subset fits use 390 updates. At 96, hard minus random lateral F1 was −0.0281, +0.1619 and +0.0234 across seeds. The positive average is sensitive to seed 43. The original conclusion that random led on the [specific dev split](selection.md) does not transfer unchanged. Grouped folds change both the available training pool and the validation distribution.

## 2. Separate selection randomness from final fitting

The original comparison used the same seed for selection and fitting. Here each of three subsets per method is fitted with each of three final seeds, producing nine cells per condition on the same 63 dev windows. The diagonal exactly reproduces original selected IDs and metrics. The fourth rule retains the pilot and matches hard's joint class counts while sampling uniformly inside each class pair.

| Budget | Rule | Longitudinal | Lateral | Mean adjacent anchor pairs | Mean unique history frames |
| ---: | --- | ---: | ---: | ---: | ---: |
| 48 | Random | 0.4294 | 0.6226 | 10.0 | 156.0 |
| 48 | Balanced | 0.4735 | 0.5846 | 23.3 | 119.7 |
| 48 | Hard | 0.3809 | 0.5310 | 28.7 | 110.3 |
| 48 | Matched random | 0.4154 | 0.5772 | 24.0 | 117.3 |
| 96 | Random | 0.4224 | 0.5235 | 44.7 | 202.7 |
| 96 | Balanced | 0.4096 | 0.4803 | 60.7 | 185.0 |
| 96 | Hard | 0.2445 | 0.5067 | 72.0 | 171.7 |
| 96 | Matched random | 0.4031 | 0.4992 | 62.7 | 179.0 |

At 96, balanced found at least one left in five of nine cells and at least one deceleration in one of nine, despite missing both throughout the original three diagonal cells. These nine fits reuse three training sets and the same validation examples. They do not supply nine independent drives.

## 3. Diagnose the 96-hard collapse

All 63 dev windows are negative for acceleration. Each entry below is a false-positive count. Columns vary the final initialization and shuffle while holding the selected windows fixed. Rows also change the pilot and training scaler.

| Hard selection seed | Fit 42 | Fit 43 | Fit 44 |
| ---: | ---: | ---: | ---: |
| 42 | 30 | 29 | 28 |
| 43 | 56 | 57 | 57 |
| 44 | 42 | 35 | 36 |

The 43 selection contains 29 accelerate, 50 maintain and 17 decelerate windows. Of the 80 added after the pilot, 23 come from the nearly stationary scene-0553. The complete set includes 25 windows from that scene. Of 46 maintain/straight windows, 25 are from this one scene. Hard includes 72 adjacent pairs, versus 45 for random with seed 43.

**Conditional resampling.** Keep the same 16 pilot windows and the five joint counts. In a second condition also match those counts separately in every scene. Draw 30 subsets per condition and refit each with all three seeds. First average over fits within a subset, then summarize those averages. The range is observed across draws. It is not a confidence interval.

| Selection | Mean false accelerations / 63 | Range across draws | Mean longitudinal F1 | Mean adjacent pairs |
| --- | ---: | ---: | ---: | ---: |
| Original 96-hard, selection seed 43 | 56.7 | One subset | 0.0529 | 72.0 |
| Random within joint labels | 24.0 | 21.0–26.7 | 0.4108 | 57.1 |
| Random within each scene and joint label | 51.8 | 37.0–58.7 | 0.1404 | 65.6 |

The severe error returns under random selection when the per-scene label composition is restored. Overall class counts alone give an incomplete explanation. Preserving scene counts also changes state distributions, scaler statistics, temporal redundancy and the pool of feasible alternatives. The effect of any single scene or label noise remains unresolved. These draws were motivated by one known failure. No significance test or general causal claim follows.

## What would resolve the remaining questions?

1. Acquire independent logs for right turns, left turns and simultaneous deceleration and turning. Record locations and separate new routes before modeling. Have reviewers blind to model outputs audit disagreements and a random sample of controls against a written proxy-label rubric.
2. At fixed window and joint-label budgets, cross low versus high independent source coverage with state and fused models. Repeat each draw with matched fitting seeds on the same unseen logs. Compare the data effect within each model, the model effect within each data condition, and their interaction. With one training left-turn source the current pool cannot support this contrast.
3. Test an order-sensitive visual representation with a capacity-matched control. For selection, compare group-balanced draws, constrained hard selection, and random under the same scene quotas. Track distinct maneuvers and label access as well as computation. Change one factor per contrast.
4. Predeclare paired differences by head, rare-class recall and false positives, class inclusion and stopping rules. With enough independent logs, resample entire logs jointly for both methods and recompute the paired metric differences. Keep per-log results visible. Reserve fresh logs for confirmation after development.

## Reproduction

Use [the reproduction commands](../docs/REPRODUCTION.md). The grouped and crossed run took 29.85 s on one CPU thread after input loading with process peak RSS 503,169,024 bytes. Resampling took 21.09 s and 502,366,208 bytes. A separate execution reproduced all grouped and crossed predictions and assignments. Across both studies 1,008 head-level confusion matrices and supported macro-F1 values were checked with scikit-learn, including pooled scores. Predictions, selection indices, per-log confusion matrices, fit times and the resampling chart remain local. [Generate the chart](../scripts/plot_robustness.py) after the grouped runs.
