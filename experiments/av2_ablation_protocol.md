# AV2 selection ablation · plan fixed before fitting

Question: at which training pool sizes and subset budgets do explicit source or time constraints improve on the original two-candidate Tournament? The earlier [state](diversity.md) and [fusion](diversity_fused.md) experiments motivate this follow-up. Their results at 96 logs and 48/96 windows are already known. This is an exploratory study on the same AV2 Sensor training pool. No test or prior AV2 evaluation candidates are available for selection, scoring or tuning.

## Paired grid

Reuse the pinned 128 logs, 3,072 windows, 83 spatial groups, four folds, features, labels and row order. Every fold evaluates the same 32 logs for all conditions. Select **24, 48 or 96** of its 96 remaining logs before looking at losses or labels. Each log contributes all 24 windows. To avoid confounding pool size with a single lucky subset, split the 12 selection seeds (101–112) into three consecutive blocks of four. In each block shuffle sorted training log IDs with Python Random(20261224 + 100 × fold index + block index), using zero-based indices. Rotate a quarter at a time for the four seeds. Take the first 24 or 48 or all 96, retaining original window order. Each log therefore appears 3, 6 and 12 times, respectively. At reduced pool sizes selection-seed variability includes changes in training logs.

Cross state-only and frozen CLIP + motion classifiers with each pool. Match the pilot architecture to the final model. Use the same 16 random pilot rows inside each nested budget of **48, 96 and 160**. Train the pilot for 20 updates and score all remaining pool windows once by mean two-head cross entropy. Share the scores across selectors. Each final model fits a fresh scaler on its own subset, starts from scratch and runs 390 AdamW updates at batch size 16, with seeds 42, 43, 44. Training windows and final updates match. Pool labels and pilot work are required. Compare only within a pool size, budget, architecture and task.

## Selection arms

After the pilot sample up to two remaining eligible windows uniformly, keep the larger loss, leave the loser available and remove the winner. Break ties by sample order. Count pilot rows toward each constraint. Use the existing random streams and tie rules. A source is one log, not necessarily one distinct intersection.

- **Tournament** draws the pair globally without any filtering.
- **Scene** picks uniformly among nonexhausted logs with the lowest selection count and draws the pair from that log.
- **Temporal** draws the pair globally among windows with the fewest of their five historical frame IDs already covered by any selected history. No explicit source quota. This can indirectly change source coverage.
- **Both** applies Scene first, then Temporal within that log. This is the previous Diverse Hard selector. It shares the exact log sequence with Scene.
- **Local** is an additional control. Draw one log proportional to its remaining window count and run the tournament inside it. It controls for drawing both contenders from one log without forcing balanced source counts.

For each arm save source counts, distinct history frames, adjacent anchor pairs and the number of post-pilot steps where each filter strictly shrinks its eligible set. Track how often each added constraint changes the selected window at the same step relative to its parent run. Orders can diverge after the first difference. If budget is no larger than the number of training logs, Scene and Both must select identical rows. Reuse a fit only for exactly identical sorted training indices, model, fold, training seed and budget.

## Analysis

Primary contrasts are Scene minus Tournament and Temporal minus Tournament for every head, model, pool size and budget. Secondary contrasts are Both minus Tournament, Both minus Scene (time conditional on a fixed log sequence) and Scene minus Local (balanced log counts conditional on within-log competition). Report all cells, including zero and negative effects. Do not tune based on these results.

Use the [prior rule](diversity_protocol.md) at each grid cell. Pool out-of-fold predictions once per window before computing three-class macro-F1 for each of 36 seed pairs. Average over the three fitting seeds before counting strict wins among 12 draws. Require at least 9 wins, positive overall mean, positive mean at each fitting seed and a positive lower bound for the paired 95% percentile interval. Use the same 2,000 bootstrap draws of the 83 spatial components (seed 20261224), with a fixed list of classes and zero for undefined F1. Call a condition consistent across models only if both pass for the same head and grid cell. Require both heads to pass to claim a general gain in that cell.

Because there are 72 primary contrasts, also report a simultaneous sensitivity check. Use the 95th percentile of the maximum absolute centered bootstrap deviation divided by each contrast's bootstrap standard deviation, with identical source draws across the family. Report which cell passes also have a positive simultaneous lower bound. These approximate bands condition on fitted models. They do not capture uncertainty from entirely new training pools. Shared validation data and overlapping folds do not provide independent replications.
