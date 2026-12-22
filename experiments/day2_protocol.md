# Development protocol for the visual and subset experiments

Specified before scoring the visual models. Use the [fixed windows](windows.md), [baseline settings](../configs/baselines.toml) and [study settings](../configs/visual.toml). Use the same 196 train and 63 dev rows throughout. Do not open, label or score holdout examples. These comparisons are exploratory. We already know the development label distribution and the state-only results.

## Visual value at full budget

- Use projected, individually L2-normalized, float32 OpenAI ViT-B/32 outputs for the five observed CAM_FRONT tokens. Freeze the encoder and keep the frame order in the cache lookup. Mean-pool time, then apply a trainable 512 to 16 linear layer with ReLU. The mean loses temporal order.
- Use the original state encoder (standardize on the current training subset only, flatten in order, 16 to 32 to 16 with ReLU). Compare the existing majority and state-only runs with vision-only and concatenated state plus vision. The last two use separate three-way linear heads on 16 and 32 values respectively. Compare full models as different architectures with different parameter counts.
- At inference, zero the entire projected visual branch of the trained fused model. Keep states, weights, heads and example order fixed. Count prediction changes as well as metric changes. This intervention can create unfamiliar representations. A separately trained state-only model answers a different question.
- Single-thread CPU, seeds 42, 43 and 44, AdamW with learning rate 0.003, weight decay 0.01, equal head cross-entropies, batch size 16, 30 shuffled epochs including the final four examples each epoch. Use update 390, with no dev tuning or checkpoint choice.

## Unique-window budgets

- Use the same fused architecture, loss, optimizer, seed list and final update count throughout. Select 48 or 96 unique training anchors, close to one quarter and one half of the pool. Use 390 batches of exactly 16 by repeating independent random permutations of each selected set. This gives 130 or 65 passes over the subset. The full-data epoch comparison above includes short batches and serves as context only.
- For each seed share a uniform 16-window pilot across methods and budgets. Retain it in the final selection. Random fills from a single shuffled remainder without replacement. Balanced greedily fills a least-represented available joint label pair, breaking ties and ordering its candidates by that shuffle. Hard trains a fresh pilot-only model for 20 full-batch updates, then ranks the remainder by descending mean of the two per-window cross-entropies. Use shuffled order for ties. Sort selected indices before training. Start final training from scratch with the original seed. Fit scaling on the selected set only.
- The budget counts unique windows in final training. It does not cap label access, total compute, or distinct driving events. Balanced uses pool labels and hard mining scores the remaining labeled training pool. Report pilot training and ranking time separately from final fitting. No target gradients, LESS reproduction, dev mining or holdout feedback.

## Reporting

Record the per-seed predictions, class supports, confusion matrices (truth by prediction), precision, recall, accuracy, supported macro-F1 and fixed-three macro-F1 per head. Report absent-class recall as unavailable. Set undefined F1 to zero for the fixed convention. Summarize seeds by arithmetic mean and sample standard deviation. Track the 10 decelerations, including 7 with simultaneous left turns, and the 16 left turns. Save timing, parameter counts and device context. GPU allocation is inapplicable on CPU. Treat overlapping windows and the two dev scenes as a diagnostic sample.
