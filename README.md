# Data-Efficient Multimodal Driving Behavior Prediction with Targeted Sample Selection

Can past camera frames improve a prediction made from ego motion alone? Can a limited training budget cover rare maneuvers more effectively? This project predicts two independent three-way behavior labels about two seconds ahead. It is an offline research prototype.

**[Diversity-aware hard selection](experiments/diversity_fused.md)** improved both speed and turn macro-F1 over Random at 48 and 96 training windows on Argoverse 2, using the same grouped cross-validation folds for motion-only and CLIP fusion models. At 96 windows, the fused model gained 4.65 points for speed and 2.99 points for turns. The [scene and temporal ablation](experiments/av2_ablation.md) identified two fused speed conditions where temporal spacing beat a two-candidate tournament after a simultaneous check. Both had lower deceleration recall. The [nuScenes mini experiment](experiments/diversity.md) also showed no stable advantage over Random. Mining requires access to the labeled training pool.

![Gains in macro-F1 from replacing Random with Diverse Hard for two AV2 model families](docs/diversity_fused.png)

## Start with the evidence

The [two-minute walkthrough](docs/DEMO.md) traces one example through the network and separates three experiments that can easily be confused. The headline gains compare **selectors using the same fused predictor**. The [fixed-subset comparison](experiments/diversity_fused.md#separating-the-predictor-from-the-selector) changed the predictor and found weaker speed performance. The [mini holdout](experiments/final.md) exposed a missing training class.

On the original workspace, inspect the saved trials without loading a model or images. A source-only checkout includes the reports and fixture tests. It excludes local results, data and weights.

```bash
uv run --locked python scripts/inspect_selection.py --budget 96
uv run --locked python scripts/verify_final.py
```

## Local setup

Use Python 3.12, uv, curl and gzip. Run commands at the repository root. The lockfile pins Python dependencies and the upstream CLIP source. The exported requirements file lists runtime packages for pip users.

```bash
uv sync --locked
uv run --locked python -m driving.runtime
uv run --locked python -m pytest -q
```

The runtime probe checks gradients on an available device. Pass `--device cpu` for an explicit CPU check. A forced unavailable backend raises an error. A successful probe does not establish model accuracy.

## Prepare the data

Review the [source and usage notes](docs/SOURCES.md) first. These commands download the official mini archive, validate it and extract only the metadata, maps and front keyframes.

```bash
uv run --locked python scripts/fetch_mini.py
uv run --locked python scripts/prepare_front.py
uv run --locked python -m driving.splits
uv run --locked python scripts/check_clip.py --cache ../.cache/models/clip
```

Allow about 9 GB of temporary space for the archive and resumable parts. Rerun the downloader after interruption to reuse completed ranges. The extractor checks the required files against the metadata, decodes each front frame, checks the camera-to-pose joins and writes a local SHA-256 inventory. The extracted subset omits sweeps and all other sensor streams.

For a smaller transfer, replace the first two commands above with the following. The first 608 MiB of this specific archive contain all required records and images. The script verifies a project-pinned prefix digest. This prefix is intentionally incomplete and cannot be treated as a full gzip archive.

```bash
uv run --locked python scripts/fetch_mini.py --front-only
uv run --locked python scripts/prepare_front.py --archive data/raw/front-cache/prefix.gz
```

The optional encoder check uses the first front frame of a training scene. It downloads the official CLIP checkpoint on first use if absent from the specified cache.

## Inspect a training trajectory

Run `uv run --locked python scripts/inspect_trajectory.py --scene scene-1094` after preparing the front keyframes. The script writes one CSV per training scene, a summary and the selected plot under `results/trajectories/`. It rejects dev and holdout scene names.

Follow `sample.next` within each scene and join the CAM_FRONT keyframe to its own ego pose. Use integer microsecond timestamps before converting elapsed time to seconds. Estimate speed from planar displacement divided by the actual interval, then wrap successive yaw differences into the shortest signed turn before dividing by elapsed time. Each interval is recorded at its ending frame. The first row has empty motion fields. These are estimates derived from poses rather than direct wheel-speed measurements.

The stationary scene-0553 serves as a noise check. The moving example scene-1094 has 40 observations and 39 intervals, including a transition across the ±180° heading boundary. The scene-wide plot is for diagnosis only. Prediction inputs must end at the last observed frame.

## Build prediction windows

Run `uv run --locked python scripts/prepare_windows.py` after front keyframe preparation. It checks the scene manifest, source logs and raw frame identities, serializes train and dev examples to `data/processed/v1.0-mini/`, and writes a class inventory in `report.json`. The holdout receives an eligibility count only. Outputs are regenerated locally.

```python
from pathlib import Path
from driving.dataset import DrivingDataset, make_loader

train = DrivingDataset.from_jsonl(Path("data/processed/v1.0-mini/train.jsonl"))
batch = next(iter(make_loader(train, batch_size=8, shuffle=True, seed=42)))
print(batch["state"].shape)  # [8, 4, 4]
```

With the optional CLIP preprocessing transform, the loader also returns five RGB frames per example. The state features remain in physical units. Fit any standardization on the appropriate training examples. See the [window protocol](experiments/windows.md) for label definitions and coverage.

## Scope and validation

The versioned [project split](configs/mini_split.toml) separates scenes and source logs. Official mini_val serves as a local holdout. This is a custom protocol, separate from the official benchmark. The counts below are pre-window keyframes.

| Split | Scenes | Source logs | Keyframes |
| --- | ---: | ---: | ---: |
| Train | 6 | 4 | 244 |
| Development | 2 | 2 | 79 |
| Holdout | 2 | 2 | 81 |

Mini is a pipeline and feasibility dataset. Its ten scenes provide little evidence about long-tail generalization. See the [experiment protocol](experiments/README.md) for controls.

## Train and evaluate the baselines

After building the windows, run both commands at the repository root.

```bash
uv run --locked python scripts/run_baselines.py
uv run --locked python scripts/plot_baselines.py
```

The [development report](experiments/baselines.md) compares a majority predictor with the state-only MLP on 63 windows from two development scenes. The MLP improved lateral macro-F1 but missed every deceleration. The later [frozen holdout report](experiments/final.md) covers the two separate test scenes.

The runner writes `metrics.json`, per-seed inference checkpoints and validation predictions under `results/baselines/`. The plotting command renders `confusion.png` for the first configured seed. Pass `--output results/another-run` to both commands to keep a separate run.

## Storage

Keep input files in `data/raw/`, derived tables in `data/processed/` and cached frame representations in `data/features/`. Store checkpoint files in `checkpoints/`. All are ignored by Git. Cache frozen visual features per unique frame with the camera token, dataset version, model checksum, preprocessing revision and dtype. Fit any learned normalization on training scenes only.

## Cache frozen visual features

After window preparation and the encoder check above, use the local ViT-B/32 weights.

```bash
uv run --locked python scripts/cache_features.py --verify
```

[Cache preparation](src/driving/features.py) validates mini train/dev histories against raw sample chains, including anchor, order, filename and split. Each split has an archive indexed by camera token. Its key includes the image bytes, filenames, tokens, dataset, weight checksum, preprocessing, package versions, lockfile and embedding convention. A changed key requires a fresh archive. A corrupt archive fails validation. The encoder runs only on cache misses or explicit verification. The optional check re-encodes the first window from each train and dev scene.

The frozen vectors are L2-normalized before temporal averaging. Loading with `driving.features.visual_inputs()` gives a training dataset, a development dataset and source metadata. A batch has `embeddings` of shape [B,5,512], `state` of shape [B,4,4] and two integer targets of shape [B]. See the [comparison protocol](experiments/day2_protocol.md).

## Train the visual controls

```bash
uv run --locked python scripts/run_visual.py
uv run --locked python scripts/plot_visual.py
```

The [visual results](experiments/visual.md) cover vision-only and fused models, plus a paired intervention that zeroes the trained visual branch. Each seed has a checkpoint and an ordered JSONL under `results/visual/`. The plot shows the left-minus-straight logit difference on the only development scene with left turns.

## Compare training subsets

```bash
uv run --locked python scripts/run_selection.py
```

The [subset study](experiments/selection.md) compares random, balanced and high-loss selection at 48 and 96 unique training windows. It logs pool membership, selected IDs, pilot IDs, hard scores, timing, class support, precision, recall, confusion matrices and both macro-F1 conventions in `results/selection/metrics.json`. Per-seed checkpoints and dev predictions accompany the report. Use `--output results/selection-replay` to reproduce it separately.

## Review the frozen evaluation

The [protocol](experiments/day3_protocol.md) and [results](experiments/final.md) cover two held-out logs. Run `uv run --locked python scripts/run_final.py` to check the original artifacts without constructing test windows. On a fresh exact reproduction, adding `--score` evaluates the complete frozen panel and creates `results/final/` once. The local manifest pins byte-identical files from this build. It may reject retraining on a different platform. Keep the manifest fixed. Use `uv run --locked python scripts/verify_final.py` to audit saved decisions without rerunning inference.

## Investigate split and seed sensitivity

After the original development workflows, run these separate train/dev diagnostics. They never load final predictions or train on final windows.

```bash
uv run --locked python scripts/run_robustness.py
uv run --locked python scripts/diagnose_hard.py
uv run --locked python scripts/plot_robustness.py
```

[Results and interpretation](experiments/robustness.md) include leave-one-log-out validation, a zero-image training control, independent selection and fitting seeds, and matched resampling of one failure case. Outputs are local to `results/robustness/`.

## Expand to Argoverse 2 Sensor

The [AV2 protocol](experiments/av2_protocol.md) fixes two matched coverage levels, a blank-input control and paired validation-log intervals. This uses a separate dataset and keeps the original mini evaluation frozen. Read the [attribution and access notes](docs/SOURCES.md) first. Run from the repository root using the existing CLIP weights. Pose conversion uses a standalone PyArrow environment so the original classifier lock stays unchanged.

```bash
uv run --locked python scripts/fetch_av2.py
uv run --no-project scripts/index_av2.py
uv run --locked python scripts/prepare_av2.py
uv run --locked python scripts/fetch_av2.py --images
uv run --locked python scripts/run_av2.py
uv run --locked python scripts/audit_av2.py
uv run --locked python scripts/plot_av2.py
```

These commands select a subset of the public train split. They request inventories and poses for 192 logs plus 448 front images from 56 of those logs. Downloads resume at file boundaries. Keep materialized tables in `data/processed/av2/`, the frozen embeddings in `data/features/av2/` and predictions and charts in `results/av2/`. Use the [pilot report](experiments/av2.md) for the measured effects and limitations.

## Compare diversity-aware hard selection

Prepare the nuScenes train/dev feature cache and run the first two AV2 commands above to index poses. The AV2 arm uses only the 128 training pool logs and needs no AV2 images. Run from this repository root. The [protocol](experiments/diversity_protocol.md) specifies five selectors, two budgets and paired selection and fitting seeds.

```bash
uv run --locked python scripts/run_diversity.py --workers 4
uv run --locked python scripts/analyze_diversity.py
uv run --locked python scripts/audit_diversity.py
uv run --locked python scripts/plot_diversity.py
```

The first three commands accept `--output` for a separate run. The runner requires an empty output directory. The plot reads the default `results/diversity/summary.json` and updates `docs/diversity.png`. The [report](experiments/diversity.md) includes the stronger mining controls, per-class tradeoffs, conditional intervals and compute costs. No final holdout scoring is needed.

### Run the same selection experiment with AV2 camera features

After indexing AV2 poses, run these commands from the repository root. The downloader reads only the historical front images required by the 128 pool logs. It verifies 3,584 JPEGs (1.07 GB in total) and reuses complete files from the earlier visual pilot. Use the same pinned CLIP checkpoint as above. The cache can resume at log boundaries. See the [fused protocol](experiments/diversity_fused_protocol.md) and [source notes](docs/SOURCES.md).

```bash
uv run --locked python scripts/fetch_av2_pool.py
uv run --locked python scripts/cache_av2_pool.py --verify
uv run --locked python scripts/run_diversity.py --av2-fused --workers 4
uv run --locked python scripts/analyze_diversity.py --output results/diversity-fused
uv run --locked python scripts/audit_diversity.py --output results/diversity-fused
```

For the [fixed-subset control](experiments/diversity_transfer_protocol.md), keep both sets of trial files from the state-only and fused runs at their default paths. The comparison verifies identical splits, pilot indices and random subsets. It trains the fused model on the exact subsets selected by the motion-only pilot.

```bash
uv run --locked python scripts/compare_av2_selection.py --workers 4
uv run --locked python scripts/plot_diversity.py --av2-only
```

### Separate scene coverage from temporal overlap

See the [results](experiments/av2_ablation.md) and [comparison table](experiments/av2_ablation.csv). The [AV2 ablation protocol](experiments/av2_ablation_protocol.md) varies the number of available logs (24, 48, 96) and the final training subset size (48, 96, 160). It compares the global two-candidate tournament against each constraint separately, both together and an additional within-log tournament. Prepare the AV2 pool and CLIP cache as above.

```bash
uv run --locked python scripts/run_av2_ablation.py --workers 4
uv run --locked python scripts/analyze_av2_ablation.py
uv run --locked python scripts/audit_av2_ablation.py
uv run --locked python scripts/plot_av2_ablation.py
```

The default output directory is `results/av2-ablation/`. Start with an empty directory. Add `--check-prior` to the audit command if both original AV2 selection panels are present in their default locations. This also compares the common pilot scores, selections and predictions with those earlier runs. The analysis writes per-run scores and selection diagnostics in `summary.json` and aggregate paired results in `contrasts.csv`.
