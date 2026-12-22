"""Fit the full-data visual controls and mask the trained fused visual branch."""

import argparse
from pathlib import Path

import torch

from driving.features import WEIGHTS, visual_inputs
from driving.study import inventory, run_visual, settings, summarize, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("results/visual"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config, _ = settings()
    train, dev, source = visual_inputs(args.weights)
    report = {"config": config, "source": source, "train": inventory(train), "dev": inventory(dev)}
    for mode in ("vision", "fused"):
        runs = [
            run_visual(
                train, dev, config, seed, mode, source, args.output / mode, ablate=mode == "fused"
            )
            for seed in config["seeds"]
        ]
        report[mode] = {"runs": runs, "aggregate": summarize(runs)}
        if mode == "fused":
            report[mode]["zero_vision"] = summarize(runs, "zero_vision")
    write_report(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()
