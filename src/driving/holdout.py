"""Evaluation only. Verify the entire panel before constructing any holdout window."""

from collections import Counter
from pathlib import Path

import torch

from driving.dataset import DrivingDataset
from driving.evaluation import class_ids, evaluate, predict_logits
from driving.features import (
    WEIGHTS,
    encoder_spec,
    historical_frames,
    load_encoder,
    sha256,
    validate_features,
)
from driving.fusion import load_visual
from driving.inputs import read_inputs
from driving.splits import validate_split
from driving.state import CLASSES, load_checkpoint, majority_classes
from driving.study import summarize
from driving.trajectory import read_scene
from driving.windows import WindowConfig, build_window, valid_anchors

MANIFEST = Path("configs/final.sha256")
ROOT = Path("data/raw/nuscenes")
SEEDS = (42, 43, 44)
SCENE_COUNTS = {"scene-0103": 32, "scene-0916": 33}
BATCH = 16


def verify_files(manifest: Path, root: Path = Path(".")) -> set[Path]:
    seen = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if path in seen or sha256(path) != digest:
            raise ValueError(f"Changed or repeated frozen file: {path}")
        seen.add(path)
    return seen


def panel_paths() -> dict[tuple[str, int], Path]:
    folders = {"state": "baselines", "vision": "visual/vision", "fused": "visual/fused"}
    for n in (48, 96):
        for method in ("random", "balanced", "hard"):
            folders[f"{n}-{method}"] = f"selection/{n}-{method}"
    return {
        (name, seed): Path("results") / folder / f"seed-{seed}" / f"{mode}.pt"
        for name, folder in folders.items()
        for mode in [name if name in ("state", "vision") else "fused"]
        for seed in SEEDS
    }


def preflight() -> tuple[dict, dict, dict]:
    paths = panel_paths()
    frozen = verify_files(MANIFEST)
    if {p for p in frozen if p.suffix == ".pt"} != set(paths.values()) or len(frozen) != 35:
        raise ValueError("Incomplete frozen panel")
    train, dev, source = read_inputs()
    groups = source["split"]
    if groups["test"] != list(SCENE_COUNTS) or (len(train), len(dev)) != (196, 63):
        raise ValueError("Unexpected mini partitions")
    spec = encoder_spec(WEIGHTS)
    train_ids = {w.anchor_token for w in train.windows}
    panel = {}
    for (name, seed), path in paths.items():
        load = load_checkpoint if name == "state" else load_visual
        model, meta = load(path, torch.device("cpu"))
        if (
            meta["seed"] != seed
            or meta["config"]["batch_size"] != BATCH
            or any(meta["source"][k] != v for k, v in source.items())
        ):
            raise ValueError(f"Inconsistent metadata: {path}")
        if name != "state":
            ids = meta["train_ids"]
            n = 196 if name in ("vision", "fused") else int(name.split("-")[0])
            if (
                meta["source"]["encoder"] != spec
                or model.settings["mode"] != ("vision" if name == "vision" else "fused")
                or not set(ids) <= train_ids
                or len(set(ids)) != n
                or len(ids) != n
            ):
                raise ValueError(f"Inconsistent visual checkpoint: {path}")
        panel[name, seed] = model.requires_grad_(False)
    return panel, majority_classes(train), {**source, "encoder": spec}


def holdout_inputs(source: dict) -> tuple[DrivingDataset, list[float]]:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import mini_train, mini_val

    groups = source["split"]
    if set(groups["test"]) != set(mini_val) or set(groups["train"] + groups["dev"]) != set(
        mini_train
    ):
        raise ValueError("Unexpected mini membership")
    verify_files(ROOT / "front_files.sha256", ROOT)
    db = NuScenes(version=source["dataset"], dataroot=str(ROOT), verbose=False)
    validate_split(db.scene, groups)
    scenes = {s["name"]: s for s in db.scene}
    cfg = WindowConfig(**source["settings"])
    rows = {name: read_scene(db, scenes[name]) for name in groups["test"]}
    windows, seconds = [], []
    for scene in rows.values():
        for i in valid_anchors(scene, cfg):
            windows.append(build_window(scene, i, cfg))
            seconds.append((scene[i].camera_us - scene[0].camera_us) / 1e6)
    frames = historical_frames(windows, rows, cfg)
    if Counter(w.scene for w in windows) != SCENE_COUNTS or len(frames) != 73:
        raise ValueError("Unexpected holdout inventory")
    # Transient embeddings only. No test feature or label file enters a training directory.
    encode = load_encoder(WEIGHTS, ROOT)
    tokens = sorted(frames)
    table = {}
    for start in range(0, len(tokens), BATCH):
        batch = tokens[start : start + BATCH]
        vectors = encode([frames[t] for t in batch])
        validate_features(vectors, len(batch))
        table.update(zip(batch, vectors, strict=True))
    return DrivingDataset(windows, embeddings=table), seconds


def predict_panel(panel: dict, modes: dict, data: DrivingDataset) -> dict:
    predictions = {("majority", None): {h: [modes[h]] * len(data) for h in CLASSES}}
    for (name, seed), model in panel.items():
        predictions[name, seed] = class_ids(predict_logits(model, data, BATCH))
        if name == "fused":
            masked = predict_logits(model, data, BATCH, zero_vision=True)
            predictions["zero_vision", seed] = class_ids(masked)
    return predictions


def score_panel(data: DrivingDataset, predictions: dict) -> dict:
    groups = {}
    for (name, seed), guesses in predictions.items():
        run = {"seed": seed, "test": evaluate(data, guesses), "scenes": {}}
        for scene in dict.fromkeys(w.scene for w in data.windows):
            idx = [i for i, w in enumerate(data.windows) if w.scene == scene]
            subset = DrivingDataset([data.windows[i] for i in idx])
            local = {h: [guesses[h][i] for i in idx] for h in CLASSES}
            run["scenes"][scene] = evaluate(subset, local)
            if name == "zero_vision":
                full = predictions["fused", seed]
                run["scenes"][scene]["changes"] = {
                    h: sum(guesses[h][i] != full[h][i] for i in idx) for h in CLASSES
                }
        groups.setdefault(name, []).append(run)
    return {k: {"runs": runs, "aggregate": summarize(runs, "test")} for k, runs in groups.items()}


def prediction_rows(data: DrivingDataset, seconds: list[float], predictions: dict):
    for i, (w, time) in enumerate(zip(data.windows, seconds, strict=True)):
        yield {
            "scene": w.scene,
            "anchor_token": w.anchor_token,
            "seconds": time,
            "true": {h: labels[getattr(w, h)] for h, labels in CLASSES.items()},
            "predictions": {
                name if seed is None else f"{name}/{seed}": {
                    h: labels[guesses[h][i]] for h, labels in CLASSES.items()
                }
                for (name, seed), guesses in predictions.items()
            },
        }
