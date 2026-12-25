# Which change improved driving prediction?

Use the [project tables](../experiments/diversity_fused.md) for a walkthrough without local data. With the retained outputs, run the commands below at the repository root. The scripts read the two selection runs and the closed mini report. They never train, fetch data or run inference.

```bash
uv run --locked python scripts/inspect_selection.py --budget 96
uv run --locked python scripts/inspect_selection.py --budget 48
uv run --locked python scripts/verify_final.py
```

## 1 · Follow a window

To see each tensor on a real training batch, run `uv run --locked python scripts/trace_fusion.py --batch-size 8`. Compare with `--batch-size 16`. This optional [trace](../scripts/trace_fusion.py) needs the prepared mini data, cached features, shared CLIP checkpoint for checksum validation and seed 42 fused weights. It checks both outputs against the model's forward pass. It uses no holdout examples.

At the last observed frame, five front views cover about two seconds. Four backward motion intervals provide speed, cumulative heading change, yaw rate and elapsed time. The [window builder](../src/driving/windows.py) uses later poses only to derive targets after checking timestamp eligibility. A 1 m/s change between terminal speed estimates defines acceleration or deceleration. A 10° heading change over at least 1 m defines a turn. These rules can confuse a road bend with a deliberate turn.

| Path | Shape through the fused model for a batch of 16 |
| --- | --- |
| Frozen CLIP | 16 × 5 × 512 → temporal mean → 16 × 512 → projection and ReLU → 16 × 16 |
| Ego motion | 16 × 4 × 4 → train-subset scaling and ordered flattening → 16 × 16 → MLP → 16 × 16 |
| Joint | concatenate to 16 × 32 → two separate 16 × 3 logit matrices |

The [classifier](../src/driving/fusion.py) averages image features, so reversing the five frames preserves that branch's representation up to rounding. The motion path preserves order. The [training loop](../src/driving/training.py) averages the two cross-entropies and uses AdamW. The encoder stays frozen. Projection and classifier weights learn from the selected rows.

## 2 · Change one part at a time

Each of four validation folds holds out 32 logs and 768 windows. Nearby recordings stay together. Pool one prediction per window across folds, calculate each class F1 and average the three values. Repeat for each of 12 selection seeds and three fit seeds. A win counts once per selection seed after averaging its three paired differences.

The [read-only demo](../scripts/inspect_selection.py) verifies paired folds, shared pilot IDs, control orders, final updates, pooled scores and displayed win counts from the local artifacts in `results/diversity/` and `results/diversity-fused/`. Use the first speed table at budget 96.

| Question | Held fixed | Change | Speed macro-F1 points |
| --- | --- | --- | ---: |
| Does the whole selector help relative to random sampling? | Fused predictor recipe | Random → Diverse Hard | +4.65 |
| What do the constraints add to a two-candidate rule? | Fused predictor and harder-of-two rule | Tournament → Diverse Hard | +1.29 |
| Does adding the visual branch help on these examples? | Exact state-mined rows | State → Fused | −3.79 |
| Does changing the mining model help? | Fused final predictor | State pilot → Fused pilot | +0.41 |

The first row won 11 of 12 draws. The second won 8, below the required 9. Its paired interval included zero. The third changes the architecture as well as the input. A separate [blank-input control](../experiments/av2.md) keeps the architecture fixed in a different experiment. The [temporal ablation](../experiments/av2_ablation.md) also shows that a gain in macro-F1 can coincide with worse deceleration recall.

## 3 · Explain the cost and the failure

The [selector](../src/driving/diversity.py) retains 16 pilot windows, fits for 20 steps and scores the other 2,288 labeled candidates. Diverse Hard first chooses a least-represented log, then picks among windows with the fewest repeated history frames. It keeps the higher-loss member of a random pair when two candidates are available. A fresh predictor trains for 390 updates. At 96 windows and batch size 16 that is 65 passes. All methods share the final update budget. Label access and selection cost differ.

On [nuScenes mini](../experiments/final.md), training had no right turns. The held-out logs had 13 right-turn windows, all from one log, and every model missed them. This is an open-loop proxy-label study. Confirm any new method on fresh independent logs and audit the proxy labels before drawing broader conclusions.
