# Diversity-aware hard selection at a fixed training budget

Frozen on 2026-12-24 before fitting this panel. The question is whether diversity-aware hard selection beats uniform sampling consistently for both driving tasks. This is an exploratory study motivated by an earlier [failure](robustness.md). Use development data only. Keep the original mini holdout, the AV2 evaluation candidate list and all official AV2 validation/test data out of the comparison.

## Data and evaluation

- Primary experiment: keep the original CLIP + state model on the 259 nuScenes mini training and development windows. Leave one of the six source logs out at a time. Keep its scenes together. Also report the original 196/63 split as a diagnostic only. This reuses data and cannot serve as independent confirmation.
- Secondary experiment: apply the same selectors to a state-only MLP on all 3,072 windows from the 128 AV2 Sensor **pool** logs (24 anchors per log). Only pose and timestamp tables are needed. Join logs transitively within 100 m in the same city, then assign whole components largest first to the lightest of four folds, with stable ID tie breaks. This checks transfer to another model and sample distribution. It cannot isolate a dataset effect.
- Within each fold, selectors see only training rows. Each model fits its own scaler. The primary metric is macro-F1 **per head**, averaged over the classes with ground truth in the pooled validation rows. Pool held-out predictions once per anchor before scoring each seed pair. Report both heads, including conflicting effects. Save fixed-three scores, class metrics, predictions, runtime and selected IDs locally. No ranking by test performance.

## Paired selectors

Shuffle training indices once per selection seed. All methods retain the same first 16 windows, counted inside the budget. The remaining candidates have a common shuffled order. Train the pilot for 20 updates on the initial 16 using the architecture of the final model. Rank candidates by mean two-head cross entropy. Share these scores across methods that use them.

1. **Random** takes the next rows of the shuffle.
2. **Hard** takes the largest losses globally, as in the [original comparison](selection.md).
3. **Tournament** picks the harder of two uniformly drawn remaining candidates at each step. This isolates softer mining.
4. **Diversity** picks uniformly from the least represented nonempty scenes, then keeps only candidates in that scene with the fewest historical frame IDs already covered. Draw up to two uniformly, keeping the first.
5. **Diverse Hard** follows the same scene and overlap rule, keeping the higher loss of the two instead. A singleton wins automatically. Ties keep the first candidate. A scene is a nuScenes scene or one AV2 log. AV2 frame IDs here refer to timestamps. Diversity is temporal and source-based, with no semantic distance or class quotas.

The pilot contributes to scene and overlap counts. Use separate scene and candidate random streams, both shared between the two diversity rules. Sampling is without replacement. Keep the 48-window selection nested inside the 96-window selection. Sort final subsets in input order. On AV2 the budget can cover nearly one window per training log, so source coverage may dominate temporal effects.

## Stability and costs

Cross 12 selection seeds (101 to 112) with three final fit seeds (42, 43, 44). Run a fresh fit on each subset with the existing AdamW settings, batch size 16 and 390 updates. This matches the **unique final training windows** and final fitting work. Hardness additionally requires the pilot and loss evaluation on the rest of the labeled pool. No claims about label savings or equal total cost.

Compute Diverse Hard minus Random in paired runs. For each head and budget report the mean delta, strict win count among 12 selection seeds after averaging their three fits, and deltas for each fit seed averaged over selections. Estimate conditional 95% paired percentile intervals by resampling whole source logs (mini) or geographic components (AV2) 2,000 times with replacement using seed 20261224. Use identical source multiplicities across all paired models. Recompute F1 for each run before averaging differences. Fix the set of scored classes to those present in the original pooled evaluation and use zero if a class has zero denominator in a replicate.

Call an advantage stable on a head only if **at both budgets** the mean is positive, at least 9 of 12 selection seeds win, all three fit-seed means are positive and the lower interval bound exceeds zero. Require both heads for an overall claim on a panel. The 9/12 cutoff is an operational criterion. No claim of a formal significance test. Folds share training data, seed pairs share validation rows and these intervals condition on the fitted models. Six mini logs give weak uncertainty estimates. Do not tune or drop runs after inspecting results.
