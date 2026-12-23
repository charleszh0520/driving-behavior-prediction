"""Exploratory grouped validation and crossed seeds using only the original train/dev pool."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from driving.dataset import DrivingDataset
from driving.evaluation import evaluate
from driving.features import visual_inputs
from driving.robustness import (
    coverage,
    fit_predict,
    folds,
    full_controls,
    matched_random,
    pool_predictions,
)
from driving.selection import select, training_epochs
from driving.study import inventory, settings, write_report


def selections(train, config, policy, seed, budget, *, matched):
    scenes = sorted({w.scene for w in train.windows})
    for rule in policy["methods"]:
        selected, info = select(train, scenes, config, policy, rule, seed, budget)
        yield rule, selected, info
        if matched and rule == "hard":
            control = matched_random(train, selected, info["pilot_ids"], seed + 1000)
            yield "matched", control, {"pilot_ids": info["pilot_ids"]}


def subset_fit(train, valid, config, policy, seed):
    epochs = training_epochs(len(train), config["batch_size"], policy["updates"])
    _, run = fit_predict(train, valid, {**config, "epochs": epochs}, seed, "fused")
    if run["updates"] != policy["updates"]:
        raise RuntimeError("Different final training budgets")
    return run


def grouped(data, logs, config, policy):
    splits = []
    for log, train, valid in folds(data, logs):
        fold = {
            "log": log,
            "scenes": sorted({w.scene for w in valid.windows}),
            "valid_ids": [w.anchor_token for w in valid.windows],
            "train": inventory(train),
            "valid": inventory(valid),
            "runs": {},
        }
        for seed in config["seeds"]:
            runs = full_controls(train, valid, config, seed)
            for budget in policy["budgets"]:
                for rule, part, info in selections(
                    train, config, policy, seed, budget, matched=False
                ):
                    run = subset_fit(part, valid, config, policy, seed)
                    run.update(train_ids=[w.anchor_token for w in part.windows], selection=info)
                    runs[f"{budget}-{rule}"] = run
            for run in runs.values():
                run["metrics"] = evaluate(valid, run["predictions"])
            fold["runs"][str(seed)] = runs
        splits.append(fold)
        print("Held log", log[:8], fold["scenes"], len(valid), flush=True)
    pooled = {str(seed): pool_predictions(data, splits, seed) for seed in config["seeds"]}
    return {"folds": splits, "pooled": pooled}


def crossed(train, dev, config, policy):
    previous = json.loads(Path("results/selection/metrics.json").read_text())["comparisons"]
    cells = []
    for budget in policy["budgets"]:
        for seed in config["seeds"]:
            for rule, part, info in selections(train, config, policy, seed, budget, matched=True):
                ids = [w.anchor_token for w in part.windows]
                fits = {}
                for fit_seed in config["seeds"]:
                    run = subset_fit(part, dev, config, policy, fit_seed)
                    run["dev"] = evaluate(dev, run["predictions"])
                    if rule != "matched" and fit_seed == seed:
                        old = previous[f"{budget}-{rule}"]["runs"]
                        ref = next(r for r in old if r["seed"] == seed)
                        if ref["train_ids"] != ids or ref["dev"] != run["dev"]:
                            raise RuntimeError("Original development result changed")
                    fits[str(fit_seed)] = run
                cells.append(
                    {
                        "budget": budget,
                        "rule": rule,
                        "selection_seed": seed,
                        "train_ids": ids,
                        "selection": info,
                        "coverage": coverage(part),
                        "fits": fits,
                    }
                )
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config, policy = settings()
    train, dev, source = visual_inputs()
    names = set(source["split"]["train"] + source["split"]["dev"])
    metadata = json.loads((train.root / source["dataset"] / "scene.json").read_text())
    logs = {s["name"]: s["log_token"] for s in metadata if s["name"] in names}
    if len(set(logs.values())) != 6 or names & set(source["split"]["test"]):
        raise ValueError("Expected six development source logs")
    data = DrivingDataset(train.windows + dev.windows, embeddings=train.embeddings | dev.embeddings)
    start = perf_counter()
    report = {"source": source, "config": config, "policy": policy, "logs": logs}
    report["crossed"] = crossed(train, dev, config, policy)
    report["grouped"] = grouped(data, logs, config, policy)
    report["seconds"] = perf_counter() - start
    write_report(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()
