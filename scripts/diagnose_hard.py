"""Resample the known development failure under two different matching constraints."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from driving.evaluation import evaluate
from driving.features import visual_inputs
from driving.robustness import coverage, fit_predict, matched_random
from driving.selection import select, training_epochs
from driving.study import settings, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/robustness"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config, policy = settings()
    train, dev, source = visual_inputs()
    start = perf_counter()
    hard, info = select(train, source["split"]["train"], config, policy, "hard", 43, 96)
    config["epochs"] = training_epochs(len(hard), config["batch_size"], policy["updates"])
    report = {
        "source": source,
        "config": config,
        "policy": policy,
        "selection": info,
        "reference_ids": [w.anchor_token for w in hard.windows],
        "draws": [],
    }
    for by_scene in (False, True):
        for seed in range(2000, 2030):
            part = matched_random(train, hard, info["pilot_ids"], seed, by_scene=by_scene)
            draw = {
                "by_scene": by_scene,
                "draw_seed": seed,
                "coverage": coverage(part),
                "ids": [w.anchor_token for w in part.windows],
                "fits": {},
            }
            for fit_seed in config["seeds"]:
                _, run = fit_predict(part, dev, config, fit_seed, "fused")
                run["dev"] = evaluate(dev, run["predictions"])
                draw["fits"][str(fit_seed)] = run
            report["draws"].append(draw)
        print(f"30 conditional draws with scene matching = {by_scene}", flush=True)
    report["seconds"] = perf_counter() - start
    write_report(args.output / "resampled.json", report)


if __name__ == "__main__":
    main()
