# Exploratory checks after the fixed mini evaluation

This is follow-up work prompted by development failures and questions about model and data effects. The original dev and final results are already known. The following checks use only the 259 original train and dev examples. They cannot confirm a new model on the two previously scored scenes. Keep every condition and report reversals.

## Split sensitivity

Repartition official mini_train by source log in a separate analysis. Hold out each of the six logs once. All scenes of a log stay together. No held log may contribute to fitting, scaling, sampling or pilot scoring. The input cache uses a fixed externally trained encoder and no statistics across frames. Use the same predictions per fold for both aggregate and log-level scores.

- For each seed 42, 43, 44 use majority, state, vision, fused, and inference masking. Include a fused control trained and evaluated with all CLIP inputs zero. Keep its visual projection bias, initialization, parameter count, batch order and optimizer unchanged. This controls the presence of image-dependent input during learning. Inference masking alone changes the representation of a trained model. Use 30 epochs, with the same number of updates for all full models within each fold. Fold sizes differ.
- Repeat random, balanced and hard selection from each training fold at 48 and 96 windows. Follow the [original protocol](day2_protocol.md) with 390 final updates and fit each scaler on the selected rows. Each candidate pool size depends on its fold.
- Per seed and condition concatenate predictions on unseen logs, each window exactly once. Score pooled supported macro-F1 per head, also keeping fixed F1, confusion counts and each held log separately. Compare fused minus state and selection minus random within budget. Report the number of logs contributing rare classes. Overlapping training folds and windows preclude treating all scores as independent.

## Selection versus fitting randomness

Return to the original 196/63 train/dev split. Cross each original selection seed (42, 43, 44) with all three final fitting seeds for both budgets. The selection seed controls pilot membership, pilot optimization and tie breaks. The fitting seed controls final initialization and shuffling. On the diagonal verify the prior metrics and selected IDs. Summarize paired means across the nine cells and inspect the 96-hard selection with seed 43 across all final fitting seeds.

Include a fourth diagnostic, uniform sampling within each joint class with exactly the same pilot and joint counts as hard. Shuffle candidates using selection seed + 1000. This also uses labels. At fixed counts the remaining contrast includes both example identity and redundancy. One matched draw per selection seed. Refit the scaler on every chosen subset. Describe adjacent selected anchor pairs, distinct history images, source coverage and the scenes represented by high-loss examples. These diagnostics cannot establish label noise or independent event counts.
