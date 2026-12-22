"""Compare uniform, joint-balanced and high-loss subsets on the locked dev split."""

import argparse
from pathlib import Path

import torch

from driving.features import WEIGHTS, visual_inputs
from driving.selection import select, training_epochs
from driving.study import inventory, run_visual, settings, summarize, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("results/selection"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config, policy = settings()
    pool, dev, source = visual_inputs(args.weights)
    report = {
        "source": source,
        "config": config,
        "policy": policy,
        "pool": inventory(pool),
        "dev": inventory(dev),
        "comparisons": {},
    }
    for budget in policy["budgets"]:
        epochs = training_epochs(budget, config["batch_size"], policy["updates"])
        fit_config = {**config, "epochs": epochs}
        for method in policy["methods"]:
            name = f"{budget}-{method}"
            runs = []
            for seed in config["seeds"]:
                train, selection = select(
                    pool, source["split"]["train"], config, policy, method, seed, budget
                )
                run = run_visual(train, dev, fit_config, seed, "fused", source, args.output / name)
                if run["updates"] != policy["updates"]:
                    raise RuntimeError("Update budget mismatch")
                run["selection"] = selection
                runs.append(run)
            report["comparisons"][name] = {
                "epochs": epochs,
                "runs": runs,
                "aggregate": summarize(runs),
            }
    write_report(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()
