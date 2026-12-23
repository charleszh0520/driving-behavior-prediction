"""Train/dev diagnostics. Keep the fixed holdout and its artifacts outside this study."""

from collections import Counter
from random import Random

import torch

from driving.dataset import DrivingDataset
from driving.evaluation import class_ids, evaluate, predict_logits
from driving.selection import subset
from driving.state import CLASSES, majority_classes
from driving.training import fit_state, fit_visual


def folds(data: DrivingDataset, logs: dict[str, str]):
    """Each validation log owns all its scenes, even if they are far apart in the list."""
    if {w.scene for w in data.windows} != logs.keys() or len(set(logs.values())) < 2:
        raise ValueError("Expected exactly the development scene map and multiple logs")
    if len({w.anchor_token for w in data.windows}) != len(data):
        raise ValueError("Repeated anchor")
    for log in sorted(set(logs.values())):
        fit, valid = [], []
        for i, w in enumerate(data.windows):
            (valid if logs[w.scene] == log else fit).append(i)
        train_tokens = {t for i in fit for t in data.windows[i].camera_tokens}
        if any(t in train_tokens for i in valid for t in data.windows[i].camera_tokens):
            raise ValueError("Shared camera frame between logs")
        yield log, subset(data, fit), subset(data, valid)


def stratum(window, by_scene):
    pair = (window.longitudinal, window.lateral)
    return (window.scene, *pair) if by_scene else pair


def joint_counts(data: DrivingDataset, by_scene=False) -> Counter:
    return Counter(stratum(w, by_scene) for w in data.windows)


def matched_random(pool, hard, pilot_ids, seed, *, by_scene=False):
    """Retain the same pilot and sample uniformly without replacement within label pairs."""
    pilot = set(pilot_ids)
    chosen = [i for i, w in enumerate(pool.windows) if w.anchor_token in pilot]
    if len(chosen) != len(pilot_ids) or not pilot <= {w.anchor_token for w in hard.windows}:
        raise ValueError("Missing or repeated pilot")
    needed = joint_counts(hard, by_scene) - joint_counts(subset(pool, chosen), by_scene)
    remaining = [i for i, w in enumerate(pool.windows) if w.anchor_token not in pilot]
    Random(seed).shuffle(remaining)
    for i in remaining:
        window = pool.windows[i]
        pair = stratum(window, by_scene)
        if needed[pair]:
            chosen.append(i)
            needed[pair] -= 1
    result = subset(pool, sorted(chosen))
    if joint_counts(result, by_scene) != joint_counts(hard, by_scene):
        raise ValueError("Cannot match joint counts")
    return result


def coverage(data):
    # On these mini scenes every consecutive anchor advances the camera by one frame.
    last = {w.camera_tokens[-1] for w in data.windows}
    return {
        "scenes": dict(Counter(w.scene for w in data.windows)),
        "adjacent_pairs": sum(w.camera_tokens[-2] in last for w in data.windows),
        "images": len({t for w in data.windows for t in w.camera_tokens}),
        "label_pairs": {f"{a},{b}": n for (a, b), n in joint_counts(data).items()},
    }


def blank(data):
    return DrivingDataset(
        data.windows,
        embeddings={
            t: torch.zeros_like(data.embeddings[t]) for w in data.windows for t in w.camera_tokens
        },
    )


def fit_predict(train, valid, config, seed, mode):
    if mode == "state":
        model, stats = fit_state(train, config, seed, torch.device("cpu"))
    else:
        model, stats = fit_visual(train, config, seed, torch.device("cpu"), mode)
    guesses = class_ids(predict_logits(model, valid, config["batch_size"]))
    return model, {
        "predictions": guesses,
        "updates": stats["updates"],
        "loop_seconds": stats["loop_seconds"],
    }


def full_controls(train, valid, config, seed):
    modes = majority_classes(train)
    runs = {"majority": {"predictions": {h: [modes[h]] * len(valid) for h in CLASSES}}}
    for mode in ("state", "vision", "fused"):
        model, runs[mode] = fit_predict(train, valid, config, seed, mode)
        if mode == "fused":
            masked = predict_logits(model, valid, config["batch_size"], zero_vision=True)
            runs["masked"] = {"predictions": class_ids(masked)}
    _, runs["blank"] = fit_predict(blank(train), blank(valid), config, seed, "fused")
    return runs


def pool_predictions(data, splits, seed):
    """Reassemble validation predictions in original anchor order before calculating F1."""
    indices = {w.anchor_token: i for i, w in enumerate(data.windows)}
    names = set(splits[0]["runs"][str(seed)])
    results = {name: {h: [-1] * len(data) for h in CLASSES} for name in names}
    seen = set()
    for split in splits:
        runs = split["runs"][str(seed)]
        if runs.keys() != names:
            raise ValueError("Inconsistent comparison panel")
        for j, token in enumerate(split["valid_ids"]):
            if token in seen or token not in indices:
                raise ValueError("Misaligned validation predictions")
            seen.add(token)
            for name, run in runs.items():
                for h in CLASSES:
                    results[name][h][indices[token]] = run["predictions"][h][j]
    if len(seen) != len(data):
        raise ValueError("Incomplete validation predictions")
    return {name: evaluate(data, guesses) for name, guesses in sorted(results.items())}
