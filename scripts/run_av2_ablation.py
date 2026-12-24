"""Fit the paired AV2 source-count and time-overlap ablation."""

import argparse
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter

from run_diversity import DESIGN, check_fold, describe, panels

from driving.av2_ablation import ARMS, ablate, diagnostics, training_pool
from driving.dataset import DrivingDataset
from driving.features import sha256
from driving.robustness import coverage, fit_predict
from driving.selection import subset, training_epochs
from driving.study import settings, write_report

DEFAULT = Path("results/av2-ablation")
PLAN = Path("experiments/av2_ablation_protocol.md")


@cache
def setup():
    specs, features = panels(True)
    splits, groups, _ = specs["av2_fused"]
    design = tomllib.loads(DESIGN.read_text())
    grid = tomllib.loads(Path("configs/av2_ablation.toml").read_text())
    config, policy = settings()
    policy.update(budgets=grid["budgets"], methods=list(ARMS))
    return (
        splits,
        groups,
        {
            "design": design,
            "grid": grid,
            "config": config,
            "policy": policy,
            "protocol_sha256": sha256(PLAN),
            "lock_sha256": sha256(Path("uv.lock")),
            "av2_source": features,
            "folds": describe(specs)["av2_fused"]["folds"],
        },
    )


def path_for(root, mode, size, fold, seed):
    return root / f"{mode}-{size}" / f"fold-{fold}-seed-{seed}.json"


def trial(job):
    root, mode, size, fold, draw = job
    splits, groups, meta = setup()
    cfg, policy = meta["config"], meta["policy"]
    seed = meta["design"]["selection_seeds"][draw]
    _, train, valid = splits[fold]
    pool = training_pool(train, fold, draw, size, meta["grid"]["pool_seed"])
    check_fold(pool, valid, groups)
    if mode == "state":
        pool, valid = DrivingDataset(pool.windows), DrivingDataset(valid.windows)
    orders, traces, info = ablate(pool, cfg, policy, seed, mode)
    results = {}
    activity = {}
    fitted = 0
    for budget in policy["budgets"]:
        fit_config = {
            **cfg,
            "epochs": training_epochs(budget, cfg["batch_size"], policy["updates"]),
        }
        activity[budget] = diagnostics(orders, traces, policy["pilot_size"], budget)
        reuse = {}
        entries = {}
        for arm, order in orders.items():
            indices = tuple(sorted(order[:budget]))
            if len(set(indices)) != budget or indices[0] < 0 or indices[-1] >= len(pool):
                raise RuntimeError("Subset did not meet its budget")
            if indices in reuse:
                parent = reuse[indices]
                entries[arm] = {**entries[parent], "identical_to": parent}
                continue
            reuse[indices] = arm
            part = subset(pool, indices)
            fits = {}
            for fit_seed in cfg["seeds"]:
                _, run = fit_predict(part, valid, fit_config, fit_seed, mode)
                if run["updates"] != policy["updates"]:
                    raise RuntimeError("Mismatched step count")
                fits[fit_seed] = run
                fitted += 1
            entries[arm] = {"coverage": coverage(part), "fits": fits}
        results[budget] = entries
    path = path_for(root, mode, size, fold, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "pool_ids": [w.anchor_token for w in pool.windows],
        "orders": orders,
        "selection": info,
        "diagnostics": activity,
        "results": results,
        "actual_fits": fitted,
    }
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    return fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory")
    start = perf_counter()
    splits, _, meta = setup()
    jobs = [
        (args.output, mode, size, fold, draw)
        for size in meta["grid"]["pool_sizes"]
        for fold in range(len(splits))
        for draw in range(len(meta["design"]["selection_seeds"]))
        for mode in meta["grid"]["models"]
    ]
    write_report(args.output / "manifest.json", meta)
    count = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, n in enumerate(pool.map(trial, jobs), 1):
            count += n
            if i % 6 == 0:
                print(
                    i,
                    "/",
                    len(jobs),
                    "jobs",
                    count,
                    "fits",
                    f"{perf_counter() - start:.1f}s",
                    flush=True,
                )
    write_report(
        args.output / "runtime.json",
        {
            "wall_seconds": perf_counter() - start,
            "workers": args.workers,
            "pilots": len(jobs),
            "actual_fits": count,
        },
    )


if __name__ == "__main__":
    main()
