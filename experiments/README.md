# Driving experiment protocol

## Setup

[mini_split.toml](../configs/mini_split.toml) was chosen before generating behavior labels. Keep official mini_val scenes for a local final holdout. From the five mini_train scenes with one scene per log, draw two development scenes using Python 3.12 random.Random(42).sample on sorted names. Keep the three scenes sharing one source log together in train. The manifest is authoritative. Confirm both scene and log isolation before creating windows.

## Pending comparisons

- Compare majority and state MLP against vision-only and fused classifiers. Use the same held-out windows for all methods. Include a visual perturbation test and examine per-class changes.
- Use the [fixed label definitions](windows.md). Use past positions and heading only for inputs. A central difference at the last observed time leaks a future observation.
- Set unique training budgets after the window inventory. Match architecture, update count and batch size across selectors. Account separately for mining, warmup and gradient computation. Document replacement sampling and repeated seeds. Do not score final holdout examples for selection.
- Report both heads with class order, class counts, per-class precision and recall, macro-F1, confusion matrices, missing-class policy, selected sample count, training and selection time and supported memory statistics. Inspect errors and record limitations before claiming improvement.

The [first baseline report](baselines.md) covers the majority predictor and state-only MLP. Visual controls and selection experiments remain pending.
