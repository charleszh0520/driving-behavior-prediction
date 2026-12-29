# AV2 camera and motion fusion under a fixed training budget

**Diverse Hard beat Random under the prespecified stability rule for both prediction heads at both budgets.** The improvement also held for the [motion-only model](diversity.md). It did not establish that adding images improves prediction or that the diversity constraints consistently beat a simpler two-candidate tournament.

[Protocol fixed before fitting, cbebc28](diversity_fused_protocol.md) · [Fixed-subset control, 687da26](diversity_transfer_protocol.md) · [Reproduce](../docs/REPRODUCTION.md#run-the-same-selection-experiment-with-av2-camera-features)

![Paired macro-F1 changes from replacing Random with Diverse Hard on the same AV2 folds, for CLIP plus motion and motion alone](../docs/diversity_fused.png)

## Paired results

The same fusion architecture estimated hardness and trained each final predictor. Five frozen CLIP ViT-B/32 image embeddings were averaged, projected to 16 units and joined with 16 motion features. The two heads classified the next two seconds of speed and heading changes from two seconds of history. Only the input history entered the model.

Each entry averages 36 pooled out-of-fold macro-F1 scores from 12 selection seeds crossed with three final training seeds. A win is a positive difference for one selection seed averaged over its three fits. Changes are computed before rounding.

| Windows | Task | Random | Hard | Tournament | Diversity | Diverse Hard | Gain over Random [95% interval] | Wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 48 | Speed | 0.4683 | 0.4372 | 0.5050 | 0.4690 | 0.4978 | +0.0296 [+0.0158, +0.0442] | 10/12 |
| 48 | Turn | 0.6088 | 0.5610 | 0.6637 | 0.6377 | 0.6703 | +0.0614 [+0.0437, +0.0888] | 11/12 |
| 96 | Speed | 0.5138 | 0.4581 | 0.5474 | 0.5196 | 0.5603 | +0.0465 [+0.0336, +0.0604] | 11/12 |
| 96 | Turn | 0.7044 | 0.5253 | 0.7215 | 0.7170 | 0.7343 | +0.0299 [+0.0182, +0.0419] | 11/12 |

The rule required at least 9 wins per row, positive average gains for each training seed and positive lower interval bounds. All 12 training-seed means were positive, ranging from +0.0213 to +0.0657. Mean gains also had the same sign in all 16 fold × task × budget comparisons. Fold-specific means share much of their training pool.

### Which behaviors changed?

At 96 windows, mean deceleration recall rose by 14.43 percentage points. The classifier missed more cases of maintaining speed. Aggregate improvements therefore do not imply gains for every behavior.

| Behavior | Windows | Random recall | Diverse Hard recall |
| --- | ---: | ---: | ---: |
| Accelerate | 607 | 38.15% | 49.81% |
| Maintain | 1,788 | 77.99% | 69.54% |
| Decelerate | 677 | 34.38% | 48.81% |
| Left | 178 | 45.44% | 58.18% |
| Straight | 2,716 | 97.88% | 97.06% |
| Right | 178 | 50.56% | 53.98% |

### How much did diversity add?

Tournament keeps the harder of two random candidates. Diverse Hard applies that rule within a least-represented source log among windows with minimal history overlap. At 96 windows it covered 94.9 of 96 training logs on average. The number of logs and the budget are close enough that most picks come from new logs. Source coverage generally takes precedence over within-log time spacing.

| Windows | Task | Diverse Hard minus Tournament [95% interval] | Wins |
| ---: | --- | --- | ---: |
| 48 | Speed | −0.0071 [−0.0198, +0.0048] | 3/12 |
| 48 | Turn | +0.0066 [−0.0063, +0.0227] | 8/12 |
| 96 | Speed | +0.0129 [−0.0006, +0.0259] | 8/12 |
| 96 | Turn | +0.0129 [+0.0011, +0.0244] | 8/12 |

The complete method beat global top-loss selection on all 12 selection seeds for each task and budget. Against Tournament it failed the stability threshold in every row. Much of the gain over Random is already available through the softer two-candidate rule.

## Separating the predictor from the selector

We checked identical fold memberships, input order, 16 pilot windows per selection, Random subsets and Diversity subsets against the earlier state-only runs. The two pilots chose an average of 42.1 common windows out of 48 and 81.3 out of 96 for Diverse Hard. To compare the final predictors on identical data we trained 288 extra fused classifiers on the subsets selected by the motion-only pilot.

Each cell is a paired macro-F1 difference. The first two columns after the task change the final model from motion-only to fused with the stated subset held fixed. The third changes only the mining pilot for the fused predictor. The final column compares the two pipelines' improvements over their respective Random baselines.

| Windows | Task | Model change on Random | Model change on state-mined rows | Pilot change with fusion fixed | Change in selection gain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 48 | Speed | −0.0367 | −0.0552 | −0.0003 | −0.0188 |
| 48 | Turn | +0.0008 | −0.0017 | +0.0087 | +0.0063 |
| 96 | Speed | −0.0183 | −0.0379 | +0.0041 | −0.0155 |
| 96 | Turn | +0.0026 | −0.0006 | −0.0010 | −0.0042 |

At 96 windows on the state-mined subsets, the paired intervals for the model change were [−0.0481, −0.0288] for speed and [−0.0097, +0.0092] for turns. Changing only the pilot gave intervals [−0.0022, +0.0109] and [−0.0076, +0.0044]. These comparisons point to weaker speed prediction with this fusion architecture. They cannot identify the reason. The 48-window pilot change for turns was positive [+0.0008, +0.0178] and did not recur at 96.

## Scope and checks

- The 128 AV2 Sensor **training pool** logs supplied 3,072 windows. Four folds kept 83 spatial components intact. Each fit selected from 2,304 training windows and predicted 768 held-out windows. The 2,000 paired bootstrap draws resampled entire components conditional on the fitted models. This follow-up reused internal validation folds. No previous AV2 evaluation candidate, official validation/test log or nuScenes holdout entered the comparison.
- All 3,584 front images (1,066,768,037 bytes) passed size and ETag checks. The 15,360 ordered history lookups matched the source timeline. Re-encoding one frame per log in separate batches gave zero maximum absolute error. Features were cached before fitting under frozen preprocessing. CLIP center crops can discard vertical context.
- Each final fit used 390 updates, batch size 16. The pilot used 20 additional updates, followed by loss scoring on 2,288 labeled training windows. On this CPU the pilot and pool scoring averaged 46.0 and 24.4 ms, shared across mining methods, budgets and fitting seeds. Final Diverse Hard training averaged about 167 ms per fit. Equal final subset size does not guarantee equal total work or label access.
- The main panel took 65.6 seconds on four CPU workers after cache preparation. The [audit](../scripts/audit_diversity.py) replayed all 48 pilots, checked 1,440 final training budgets and verified 720 pooled head scores and confusion matrices against scikit-learn. The [fixed-subset comparison](../scripts/compare_av2_selection.py) checked 144 additional pooled scores.
- A complete second execution reproduced the 1,440 main fits and 288 control fits. All 52 compared JSON files matched exactly after excluding runtime and process memory. Replaying the same CPU pipeline adds no independent validation data.
