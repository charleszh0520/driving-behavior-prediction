# AV2 multimodal replication of the paired selection experiment

Fixed before any multimodal fitting on this panel, 2026-12-24. Does Diverse Hard consistently beat Random for CLIP plus ego motion on exactly the AV2 development folds used for [state-only selection](diversity.md)?

## What changes

Both the pilot that estimates hardness and each final predictor use the existing fused model. Encode each observed ring_front_center image with frozen OpenAI CLIP ViT-B/32 on CPU. Use the existing 224 px center crop and normalize each 512-dimensional embedding. Average five vectors over time, project to 16 units with ReLU, concatenate with the 16-unit motion representation, then apply the two linear classification heads. No visual fine-tuning. Fused pilot losses can change the selected windows. Compare the two architectures descriptively, with identical Random subsets and potentially different mined subsets.

## What stays fixed

Use the [original protocol](diversity_protocol.md) and the same AV2 pool digest, pose-derived labels, chronological histories, 83 geographic groups, four folds, training order, five selection rules, starts and seed schedule. Require all 128 training pool logs, 3,072 anchors and 3,584 unique five-frame history inputs across those anchors. Never substitute images, discard a failed download from evaluation or use AV2 evaluation candidates. The mini holdout stays sealed. This is a follow-up on known internal development data.

Cross selection seeds 101–112 with fitting seeds 42–44. All five selectors retain the same random pilot of 16 within each nested 48/96-window budget. Use 20 pilot updates and mean two-head cross entropy over all 2,288 remaining labeled candidates for Hard, Tournament and Diverse Hard. Fit a fresh final model for 390 AdamW updates (batch size 16). Match unique final windows and final steps. Selection costs and full-pool label access differ.

## Decision rule

Pool the four held-out prediction blocks for each seed pair, then compute three-class macro-F1 separately for longitudinal and lateral behavior. At each budget require positive mean Diverse Hard minus Random, wins for at least 9/12 selection seeds after averaging the three final fits, a positive mean delta at each fitting seed, and a positive lower bound of a 95% conditional paired percentile interval. Resample whole geographic components 2,000 times with the same weights across methods using seed 20261224. Average within-fit F1 differences after recomputing them per resample. Give undefined classes zero F1 in a resample. Both budgets must pass for a head and both heads for the full model. Retain failures and report the Tournament control to assess the additional contribution of the diversity constraints. No tuning or alternate thresholds.
