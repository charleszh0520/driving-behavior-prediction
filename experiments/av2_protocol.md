# Argoverse 2 Sensor matched 2 by 2 pilot

Separate exploratory dataset. No changes to the completed nuScenes evaluation. Fix these rules before evaluating new models. Development feasibility counts informed the choice of cells. The official AV2 validation and test splits are outside this experiment.

## Sources and estimand

Use the hash ordering in [av2.toml](../configs/av2.toml) on 700 official train log IDs. First 128 form the selection pool, next 64 the evaluation candidate list. Use the first 32 eligible evaluation logs in that order with at least four consecutive valid windows and at least 100 m separation in city coordinates from the training logs used. Select a contiguous four-window block per evaluation log by a deterministic hash of its ID without looking at behavior labels. Check for repeated camera content and log identities. The target is a new AV2 log under this filter. Unique logs do not guarantee independent intersections or routes.

Use the front-center camera. Choose the closest exposure on a half-second grid starting at the first image (50 ms tolerance). Join to the exact pose timestamp. Truncate ns to microseconds for the existing [window rules](windows.md). Four observed motion intervals and five frozen CLIP images precede each two-second forecast. No labels, future images or maps enter the predictor.

## Design

For each of 12 prespecified joint-label slots, pair two distinct unused logs in the same city, each with four consecutive qualifying anchors of that joint label. Choose in salted hash order, with hash tie-breaking for the block. Each log occurs once. The 24 logs form a deliberately turn-enriched pool. Low coverage draws one log per pair and takes its four windows. High coverage draws two consecutive windows from each log. Pair each random draw with its complement, so over each two draws the same windows occur equally often under both conditions. Shuffle training examples in the same joint-slot order before applying the same seeded training loop. Preserve each condition's training-only scaler.

Each training set has 48 windows with the same city-by-label histogram. Compare state-only and fused on identical windows at each coverage level. Include the same fused architecture with blank visual input during fitting and validation as a secondary control. Freeze ViT-B/32, use the existing AdamW hyperparameters, 390 updates of batch size 16, 12 paired draws, three independent fitting seeds per draw. Include majority for context. No adaptation to evaluation outcomes.

## Analysis

Report per-head supported macro-F1 and fixed-three macro-F1. Average scores across fits within each draw, then over draws. For each head report low and high visual lift (fused minus state), and the interaction (high lift minus low lift). Positive interaction alone is insufficient to demonstrate benefit at high coverage. Estimate 95% percentile intervals by paired resampling of whole evaluation logs with replacement (2,000 draws, seed 20261223). Use fixed-three F1 for every resample to avoid changing classes. This interval conditions on the selected training logs and the fitted models. Show seed sensitivity and per-class results. More logs also change history overlap and effective sample size. This pilot cannot separately identify all aspects of diversity.

## Additional spatial check

Before model fitting, four validation log pairs had sampled city-frame poses less than 100 m apart. As a sensitivity analysis, connect any two validation logs meeting this rule within a city and bootstrap the connected components with replacement. Keep the prespecified per-log estimate as primary. The grouping is a geographic heuristic, not a map-based route annotation.
