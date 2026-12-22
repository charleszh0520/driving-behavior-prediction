"""Build local frozen front-camera features. Use --verify to check direct encoding."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from driving.dataset import make_loader
from driving.features import WEIGHTS, visual_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = perf_counter()
    train, dev, source = visual_inputs(args.weights, build=True, verify=args.verify)
    for data in (train, dev):
        batch = next(iter(make_loader(data, batch_size=8, shuffle=False, seed=42)))
        print({k: list(t.shape) for k, t in batch.items()})
    print(source["cache_keys"])
    print(f"Preparation time: {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
