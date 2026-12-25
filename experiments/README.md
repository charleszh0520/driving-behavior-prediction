# Driving experiment protocol

## Setup

[mini_split.toml](../configs/mini_split.toml) was chosen before generating behavior labels. Keep official mini_val scenes for a local final holdout. From the five mini_train scenes with one scene per log, draw two development scenes using Python 3.12 random.Random(42).sample on sorted names. Keep the three scenes sharing one source log together in train. The manifest is authoritative. Confirm both scene and log isolation before creating windows.

## Development evidence

1. The [window protocol](windows.md) defines the two behavior labels, timing rules, split inventory and missing classes.
2. [Baselines](baselines.md) cover the majority rule and state MLP.
3. The [Day 2 protocol](day2_protocol.md) fixes the visual controls, subset rules and budget accounting.
4. [Visual results](visual.md) compare the original controls with frozen vision and state fusion, including paired visual ablation.
5. [Selection results](selection.md) cover random, balanced and high-loss sampling on training data.

The [frozen final protocol](day3_protocol.md) preceded the [evaluation of both reserved logs](final.md). Keep them outside training, selection and subsequent development studies.

The [exploratory follow-up](robustness.md) checks source-log dependence, selection and fitting seeds, and conditional resampling. Its [protocol](robustness_protocol.md) records the post-hoc nature of the failure analysis.

## Matched data expansion

The [AV2 Sensor protocol](av2_protocol.md) and [2 by 2 pilot report](av2.md) concern a separate source of real driving data. All inputs came from AV2 Sensor train. This is a controlled validation study, with official validation and test data left out.

The later [selection panel](diversity.md) and [fusion comparison](diversity_fused.md) used grouped cross-validation within the AV2 training pool. The [constraint study](av2_ablation.md) separated scene coverage and temporal spacing. See the [walkthrough](../docs/DEMO.md) for paired comparisons and saved-output checks.
