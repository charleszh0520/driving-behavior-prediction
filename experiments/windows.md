# Window protocol and class inventory

## Inputs and time alignment

Use the [custom split](../configs/mini_split.toml) before windowing. Each candidate consists of nine same-scene front keyframes centered on index i. Slide by one sample. Frames i−4 through i are observed. Four subsequent poses supply target motion relative to i. Reject candidates with gaps above 0.65 s or either four-interval span outside 2.00 ± 0.25 s. The duration check uses integer microsecond boundaries. No eligible example crossed a scene or source log. The 244 training frames yielded 244 − 6 × 8 = 196 windows with no timestamp exclusions.

| Tensor | Shape | Contents |
| --- | --- | --- |
| state | [B, 4, 4] | Speed (m/s), cumulative heading from the first observed pose (rad), yaw rate (rad/s), interval length (s) |
| images, optional | [B, 5, 3, 224, 224] | Five observed RGB images with OpenAI ViT-B/32 preprocessing |
| longitudinal | [B] | int64 class in accelerate, maintain, decelerate order |
| lateral | [B] | int64 class in left, straight, right order |

The state and image inputs end at the same time. State steps end at observed frames i−3 through i. Motion uses actual elapsed seconds and shortest signed angles. A separate calculation uses the observed anchor and the following four poses to construct labels. The serialized examples omit future images and poses. Processing is O(Nk) per N-frame scene for k intervals per side. At fixed k = 4 it scales linearly. Images load on demand.

## Proxy labels

These project rules are defined in [local.toml](../configs/local.toml). They are derived from pose estimates and do not represent human annotations or vehicle commands.

- Compare the terminal speeds of the history and forecast. Each is distance summed over its final two intervals divided by their total duration. A change ≥ +1.0 m/s means accelerate, ≤ −1.0 m/s means decelerate, and smaller absolute changes mean maintain. This reduces single-interval noise but may miss brief maneuvers.
- Sum wrapped heading increments across the forecast only. A net change ≥ +10° means left, ≤ −10° means right, otherwise straight. If forecast travel is under 1 m, assign straight to suppress orientation noise. This policy groups stationary windows with straight travel and can suppress tight low-speed turns.
- Thresholds are engineering defaults. We checked training support at speed changes of 0.5, 1.0 and 1.5 m/s and turn angles of 5°, 10° and 15° before evaluating dev coverage. No tested angle produced any right-turn training window under the distance rule. Keep these definitions fixed for the mini comparisons.

## Observed inventory

| Split | Windows | Accelerate | Maintain | Decelerate | Left | Straight | Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 196 | 35 | 144 | 17 | 8 | 188 | 0 |
| Dev | 63 | 0 | 53 | 10 | 16 | 47 | 0 |
| Holdout | 65 | — | — | — | — | — | — |

Training history spans ranged from 1.75 to 2.05 s, forecast spans from 1.80 to 2.05 s. Dev spans ranged from 1.90 to 2.15 s on each side. All three splits had zero timing exclusions. Holdout labels remain ungenerated.

All eight left-turn training windows came from scene-1094 and overlap in time. All 16 dev left turns came from scene-0061. Correlated windows provide little evidence of generalization. Keep fixed three-class prediction heads. Report unsupported recall as unavailable. For each head, report macro-F1 over classes with positive reference support and explicitly list the included classes. Include the fixed-three-class macro-F1 with undefined F1 set to zero as a separate sensitivity measure. Dev cannot measure acceleration or right-turn recall. Larger real-data coverage is needed to study rare turns.

## Sanity checks

At t = 5.00 s in scene-1094, observations span 3.00–5.00 s. Future motion ends at 7.00 s. A +0.199 m/s change in terminal speed and +40.287° heading change produce maintain and left. No model prediction was made.

An in-memory diagnostic held each training history fixed and replaced subsequent poses with the anchor pose. All 196 inputs remained identical and 94 target pairs changed. These altered poses are used only to check isolation. Synthetic unit tests also cover heading wrap, low motion, irregular time steps, eligibility boundaries, cross-scene errors and loading historical images only.
