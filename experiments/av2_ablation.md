# When do scene coverage and temporal spacing beat Tournament?

**Temporal spacing has the clearest evidence for the fused model's longitudinal task.** With 24 available training logs and 96 selected windows, it improved macro-F1 from 0.5185 to 0.5425. With 96 logs and 160 windows it improved the same score from 0.5602 to 0.5726. Both passed the prespecified per-cell screen and the simultaneous sensitivity check. The second lower bound was close to zero.

**The main tradeoff was recall.** In both cases, more constant-speed windows were classified correctly, while fewer accelerations and decelerations were recovered. These results support a targeted choice for longitudinal macro-F1. A system prioritizing rare-event recall would need a different decision criterion.

[Plan fixed before fitting, d973614](av2_ablation_protocol.md) · [All 180 paired comparisons in CSV](av2_ablation.csv) · [Selection code](../src/driving/av2_ablation.py) · [Reproduction](../docs/REPRODUCTION.md#separate-scene-coverage-from-temporal-overlap)

![All 72 Scene and Temporal gains in macro-F1 points, with an outline for the individual screen and a dot for the additional simultaneous check.](../docs/av2_ablation.png)

## Where the screen passed

The grid had 36 comparisons per individual constraint. **Scene passed 5/36 and Temporal passed 7/36.** The table gives every passing cell. Scores are on the 0–1 scale. Gains and intervals are in macro-F1 points, calculated before rounding. A dagger marks a cell that also passed the simultaneous check across all 72 comparisons. The full CSV includes all failures, the three training-seed effects and all secondary contrasts.

| Constraint | Model | Logs | Budget | Task | Tournament | Constrained | Gain [95% paired interval] | Wins | Simultaneous interval |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | --- |
| Scene | State | 24 | 96 | Turn | 0.6887 | 0.6983 | +0.95 [+0.062, +1.741] | 9/12 | [-0.601, +2.503] |
| Scene | State | 96 | 96 | Speed | 0.5776 | 0.5942 | +1.65 [+0.485, +2.861] | 10/12 | [-0.509, +3.812] |
| Scene | State | 96 | 160 | Speed | 0.5843 | 0.6063 | +2.20 [+1.000, +3.446] | 10/12 | [-0.007, +4.401] |
| Scene | Fused | 24 | 160 | Turn | 0.6855 | 0.7073 | +2.18 [+0.297, +3.873] | 10/12 | [-1.153, +5.510] |
| Scene | Fused | 96 | 160 | Speed | 0.5602 | 0.5821 | +2.19 [+0.758, +3.627] | 10/12 | [-0.362, +4.736] |
| Temporal | State | 48 | 96 | Speed | 0.5717 | 0.5893 | +1.76 [+0.590, +2.820] | 9/12 | [-0.198, +3.713] |
| Temporal | State | 96 | 160 | Speed | 0.5843 | 0.5987 | +1.44 [+0.498, +2.406] | 10/12 | [-0.276, +3.152] |
| Temporal | Fused | 24 | 48 | Speed | 0.4900 | 0.5075 | +1.75 [+0.822, +2.747] | 9/12 | [-0.027, +3.524] |
| Temporal | Fused | 24 | 48 | Turn | 0.6261 | 0.6507 | +2.46 [+0.880, +3.928] | 10/12 | [-0.218, +5.146] |
| Temporal † | Fused | 24 | 96 | Speed | 0.5185 | 0.5425 | +2.40 [+1.291, +3.699] | 9/12 | [+0.261, +4.539] |
| Temporal | Fused | 24 | 96 | Turn | 0.6733 | 0.6866 | +1.33 [+0.494, +2.418] | 10/12 | [-0.439, +3.091] |
| Temporal † | Fused | 96 | 160 | Speed | 0.5602 | 0.5726 | +1.24 [+0.585, +1.935] | 9/12 | [+0.018, +2.470] |

Only **96 logs and 160 windows on the speed task** passed the per-cell screen across both architectures, for each individual constraint. Scene gained 2.20 points on state and 2.19 on fusion. Temporal gained 1.44 and 1.24. Neither constraint survived the simultaneous check on both models. No combination of log count and budget passed for both tasks on both architectures.

We used a maximum standardized deviation cutoff of 3.502 across the primary comparisons. The Temporal gain on the state-only turn task at 24 logs and 96 windows had a positive simultaneous lower bound, but won only 8/12 selection draws, below the required nine. The two criteria address different sources of variation. Intervals alone cannot substitute for the seed screen.

## What changed under the constraints?

### Temporal spacing with 24 logs and 96 windows

For fusion, mean adjacent anchor pairs fell from 17.29 with Tournament to 0.58 with Temporal. Distinct historical frames rose from 346.6 to 475.7. Mean log coverage also rose slightly, from 23.46 to 24. Applying the time constraint to the same sequence of training logs (Both minus Scene) isolated the additional within-log effect. It restricted eligible candidates on 67.42 of 80 post-pilot steps on average. The selected window differed on 63.19 steps and an average of 57.85 final windows were replaced. Once the two trajectories diverge, later differences can reflect earlier decisions.

That controlled change improved speed macro-F1 by **1.87 points** [0.80, 3.13], winning 9/12 draws. Turn macro-F1 changed by −1.13 points [−2.94, +1.04]. This was the only one of the 36 Both-minus-Scene comparisons to pass the individual screen. At 160 windows with 24 logs, overlap filtering occurred on 130.5 of 144 post-pilot decisions for fusion, yet Temporal alone changed speed macro-F1 by −0.21 points. More filtering did not consistently imply greater benefit.

### High source coverage with 96 logs and 160 windows

Scene covered all 96 logs, up from 77.6 under the global tournament for fusion. For speed, the additional gain of Scene over Local was +1.59 points [0.65, 2.56] on fusion and −0.11 [−1.08, +0.77] on state. A preference for less represented logs thus had clearer evidence on fusion when both candidates had to come from one log. The speed improvement over global Tournament cannot all be assigned to quota balancing on the state model.

Combining the constraints at this setting gave +2.60 speed points for state (10/12 wins) and +2.69 for fusion (12/12 wins). The extra gain over Scene alone was +0.40 and +0.50 points, respectively, winning only 7/12 draws each. Turn effects of the combined method were +0.08 and −0.25 points. The primary simultaneous check does not extend to these secondary contrasts.

When the budget was at or below the log count, Both and Scene always selected exactly the same windows. In particular, the earlier 96-log results at budgets 48 and 96 cannot identify any contribution from temporal filtering inside the quota rule.

## Recall in the two cells passing both checks

Each row uses the same 607 accelerate, 1,788 maintain and 677 decelerate windows, evaluated out of fold. Values are mean recall over the 36 seed pairs.

| Logs / budget | Fused selector | Accelerate | Maintain | Decelerate |
| --- | --- | ---: | ---: | ---: |
| 24 / 96 | Tournament | 49.52% | 61.73% | 47.03% |
| 24 / 96 | Temporal | 41.69% | 76.60% | 40.81% |
| 96 / 160 | Tournament | 58.44% | 58.47% | 58.64% |
| 96 / 160 | Temporal | 56.64% | 64.21% | 55.52% |

## How to read the comparison

The reference, **Tournament**, scores all remaining labeled windows with a 20-step pilot, then repeatedly keeps the higher-loss member of a random pair. Pilots and final predictors use the same architecture. Each selector retains the common 16-window pilot and each final predictor starts from scratch.

- **Scene** chooses a training log with the fewest selections so far, breaking ties randomly. The pair competes inside that log.
- **Temporal** draws both candidates globally among windows that add the most new history frame IDs. This can also increase log coverage.
- **Both** applies Scene and then minimizes overlap inside the chosen log. Comparing Both against Scene holds the entire sequence of chosen logs fixed.
- **Local** samples a log in proportion to its remaining window count and compares two windows inside it. Comparing Scene against Local helps distinguish a quota effect from a change in where the pair competes.

Each of four folds held out 32 of the 128 AV2 Sensor training pool logs. We kept neighboring recordings in the same fold using 83 geographic components. The 24- and 48-log pools are nested subsets of 96 training logs. The 12 draws rotate source availability so every eligible log appears 3, 6 and 12 times respectively. At the smaller sizes, a draw changes the training pool as well as the pilot. The 48-, 96- and 160-window subsets are nested within each method. All final fits used 390 AdamW updates with batch size 16. The comparison fixes final subset size and updates. Ranking requires labels for all 576, 1,152 or 2,304 candidates.

We pooled 3,072 out-of-fold predictions once per seed pair before scoring each head. Each reported change is 100 times the difference in three-class macro-F1, averaged across 12 selection draws and three final training seeds. A win means a positive difference for one draw averaged across the three fits. The operational screen requires at least 9/12 wins, positive mean gains for each fit seed and a positive lower bound on the paired 95% interval. The 2,000 bootstrap draws resample entire geographic components. The simultaneous check uses the largest absolute standardized deviation over the 72 primary comparisons in each draw.

The intervals condition on these fitted models. They exclude variation from entirely new training pools. The pool and some 96-log results were already known from earlier experiments. These are exploratory internal comparisons using motion-derived labels. They cannot establish behavior on new data or driving safety.

## Verification

The first pass used six CPU workers for 439.6 seconds after preparing the existing camera cache. We ran 288 pilot fits and 12,096 final fits. Of the 12,960 scheduled model comparisons, 864 reused exact duplicates of the sorted training indices, architecture, fold, budget and fitting seed. Replaying one draw and one fold at each model and pool size reproduced all 252 sampled final fits, apart from timing.

The [audit](../scripts/audit_av2_ablation.py) verified all grouped folds, balanced pool frequencies, budgets, active constraints and reuse identities. It matched 6,480 pooled macro-F1 values and confusion matrices against scikit-learn. All 1,152 prediction sets shared with the previous 96-log studies matched. The CSV expresses scores, changes and interval endpoints in original macro-F1 units.
