"""Paired source-diverse selection trials on the development pools only."""

import argparse
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter

import torch

from driving.av2 import spatial_groups, windows_for
from driving.av2_features import load_pool
from driving.dataset import DrivingDataset
from driving.diversity import METHODS, grouped_assignment, paired_orders
from driving.features import sha256, visual_inputs
from driving.robustness import coverage, fit_predict, folds
from driving.selection import subset, training_epochs
from driving.state import CLASSES
from driving.study import inventory, settings, write_report
from driving.windows import WindowConfig

DESIGN = Path("configs/diversity.toml")
PROTOCOL = Path("experiments/diversity_protocol.md")
FUSED_PROTOCOL = Path("experiments/diversity_fused_protocol.md")


def av2_inputs(design):
    table_path = Path("data/processed/av2/pool.json")
    split_path = Path("data/raw/av2/split.json")
    if sha256(table_path) != design["av2_pool_sha256"]:
        raise ValueError("AV2 training pool changed")
    if sha256(split_path) != Path("configs/av2.sha256").read_text().split()[0]:
        raise ValueError("AV2 source manifest changed")
    table = json.loads(table_path.read_text())
    split = json.loads(split_path.read_text())
    if list(table) != split["pool"] or table.keys() & set(split["evaluation"]):
        raise ValueError("Expected only AV2 pool logs")
    cfg = WindowConfig.from_config(tomllib.loads(Path("configs/local.toml").read_text()))
    rows = windows_for(table, cfg)
    if len(rows) != 128 or any(len(block) != 24 for block in rows.values()):
        raise ValueError("AV2 window inventory changed")
    groups = spatial_groups(table, design["separation_m"])
    assignment = grouped_assignment(groups, design["av2_folds"])
    data = DrivingDataset([w for block in rows.values() for w in block])
    return list(folds(data, assignment)), groups


def mini_inputs():
    train, dev, source = visual_inputs()
    names = set(source["split"]["train"] + source["split"]["dev"])
    records = json.loads((train.root / source["dataset"] / "scene.json").read_text())
    logs = {s["name"]: s["log_token"] for s in records if s["name"] in names}
    if len(set(logs.values())) != 6 or names & set(source["split"]["test"]):
        raise ValueError("Unexpected mini sources")
    data = DrivingDataset(train.windows + dev.windows, embeddings=train.embeddings | dev.embeddings)
    return list(folds(data, logs)), ("dev", train, dev), logs, source


def check_fold(train, valid, groups):
    seen = {groups[w.scene] for w in train.windows}
    frames = {t for w in train.windows for t in w.camera_tokens}
    if seen & {groups[w.scene] for w in valid.windows} or any(
        t in frames for w in valid.windows for t in w.camera_tokens
    ):
        raise ValueError("Training and evaluation share sources or frames")


def attach_pool_features(splits, embeddings):
    """Give each loader only the frame IDs observable on its own side of the fold."""
    for _, train, valid in splits:
        for data in (train, valid):
            tokens = {t for w in data.windows for t in w.camera_tokens}
            data.embeddings = {t: embeddings[t] for t in tokens}
        if train.embeddings.keys() & valid.embeddings.keys():
            raise ValueError("Shared training and validation images")


@cache
def panels(av2_fused=False):
    torch.set_num_threads(1)
    design = tomllib.loads(DESIGN.read_text())
    av2, groups = av2_inputs(design)
    if av2_fused:
        rows = [w for _, _, valid in av2 for w in valid.windows]
        embeddings, source = load_pool(rows, design["av2_pool_sha256"])
        attach_pool_features(av2, embeddings)
        return {"av2_fused": (av2, groups, "fused")}, source
    mini, dev, logs, source = mini_inputs()
    specs = {
        "mini": (mini, logs, "fused"),
        "av2": (av2, groups, "state"),
        "dev": ([dev], logs, "fused"),
    }
    return specs, source


def describe(specs):
    meta = {}
    for panel, (splits, groups, mode) in specs.items():
        info = []
        for label, train, valid in splits:
            check_fold(train, valid, groups)
            info.append(
                {
                    "fold": label,
                    "train_ids": [w.anchor_token for w in train.windows],
                    "valid_ids": [w.anchor_token for w in valid.windows],
                    "groups": [groups[w.scene] for w in valid.windows],
                    "truth": {h: [getattr(w, h) for w in valid.windows] for h in CLASSES},
                    "train": inventory(train),
                    "valid": inventory(valid),
                }
            )
        meta[panel] = {"mode": mode, "folds": info}
    return meta


def trial(job):
    output, panel, index, seed = job
    specs, _ = panels(panel == "av2_fused")
    splits, groups, mode = specs[panel]
    _, train, valid = splits[index]
    check_fold(train, valid, groups)
    config, policy = settings()
    orders, info = paired_orders(train, config, policy, seed, mode)
    results = {}
    for budget in policy["budgets"]:
        epochs = training_epochs(budget, config["batch_size"], policy["updates"])
        results[budget] = {}
        for method in METHODS:
            part = subset(train, sorted(orders[method][:budget]))
            fits = {}
            for fit_seed in config["seeds"]:
                _, fit = fit_predict(part, valid, {**config, "epochs": epochs}, fit_seed, mode)
                if fit["updates"] != policy["updates"]:
                    raise RuntimeError("Unmatched fitting budget")
                fits[fit_seed] = fit
            results[budget][method] = {"coverage": coverage(part), "fits": fits}
    path = output / panel / f"fold-{index}-seed-{seed}.json"
    write_report(path, {"selection": info, "orders": orders, "results": results})
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--av2-fused", action="store_true", help="Run only the AV2 fusion panel")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("results/diversity-fused" if args.av2_fused else "results/diversity")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    start = perf_counter()
    specs, source = panels(args.av2_fused)
    design = tomllib.loads(DESIGN.read_text())
    config, policy = settings()
    metadata = {
        "panels": describe(specs),
        "design": design,
        "config": config,
        "policy": {**policy, "methods": METHODS},
        "protocol_sha256": sha256(PROTOCOL),
        "lock_sha256": sha256(Path("uv.lock")),
        "workers": args.workers,
    }
    if args.av2_fused:
        metadata.update(av2_source=source, fused_protocol_sha256=sha256(FUSED_PROTOCOL))
    else:
        metadata["mini_source"] = source
    write_report(args.output / "manifest.json", metadata)
    jobs = [
        (args.output, panel, i, seed)
        for panel, (splits, _, _) in specs.items()
        for i in range(len(splits))
        for seed in design["selection_seeds"]
    ]
    if args.workers == 1:
        for job in jobs:
            print(trial(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i, name in enumerate(executor.map(trial, jobs), 1):
                print(i, "/", len(jobs), name, f"{perf_counter() - start:.1f}s", flush=True)
    write_report(args.output / "runtime.json", {"wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    main()
