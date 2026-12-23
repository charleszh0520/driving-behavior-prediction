# Final evaluation on the local nuScenes mini holdout

Specified at the start of Day 3, before generating holdout labels or scoring. The development work ends at 0acf4f2. [The manifest](../configs/final.sha256) fixes the 27 locally reproduced checkpoints, configuration files, lock, train/dev rows and extraction inventory by SHA-256. All checkpoints matched their independent local replays byte for byte.

## Fixed comparisons

- Primary contrast for each head is full-data fused minus full-data state mean supported macro-F1. Pair by seed. Include majority (the training modes maintain and straight), vision-only and the same fused weights with the 16 projected visual activations zeroed as controls. Count paired decision changes.
- Secondary comparisons use the existing fused random, joint-balanced and hard subsets at 48 and 96 distinct training windows. Compare against random within each budget. Retain every result, including the 96-hard seed 43 run that predicted acceleration on 57/63 development examples. No further selection, retraining, ensembling, calibration or test-driven choice.
- Use all of seeds 42, 43 and 44, update 390, and the [original selection and optimization rules](day2_protocol.md). One deterministic majority result plus 30 learned prediction sets including three paired ablations. SmolVLM2, LoRA and LESS are outside this evaluation. No model or prompt was developed for the optional VLM study.

## Inputs and inference

Use [scene-0103 and scene-0916](../configs/mini_split.toml) from official mini_val as a custom holdout in that order, with 32 and 33 eligible anchors respectively. Check official membership, source logs and frame identities. Use the unchanged [window and proxy rules](windows.md). The forecast supplies reference labels only. Apply the saved training scaler of each state branch. Use the same frozen ViT-B/32, RGB transform and per-frame L2 normalization, mean-pool the five observed vectors. No new fitted statistics. Encode on CPU with four threads. Evaluate classifiers in batches of 16 on one CPU thread, in evaluation mode without gradients. Use argmax in the original class order. Keep outputs private and separate from development data.

## Reporting and error review

- Pool windows for the main scores. Report both heads separately, with per-seed and per-scene details, accuracy, true-by-predicted counts, class support, precision, recall, and macro-F1. Main macro-F1 averages F1 over classes with positive truth support. Also report the fixed-three mean with undefined F1 set to zero. Undefined ratios remain null. Give means and sample standard deviations across seeds without counting repeated predictions as new observations.
- Audit missed accelerations, decelerations and turns, false alarms, and the impact of masking by scene. For a worked example on each head, use the first chronological mistake by the full fused model at seed 42, if one exists. Retain every per-window prediction. Independently verify metrics from saved predictions without rerunning selection. Record CPU time and process peak RSS where available.
- These are overlapping windows in two logs. Seeds describe optimization variation. Missing classes, noisy proxy labels and correlated observations constrain interpretation. No population, causal or driving safety claims. Do not adapt the pipeline to results from these scenes.
