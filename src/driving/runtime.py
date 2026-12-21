"""Select a PyTorch backend and check forward and backward execution."""

import argparse
import json
import platform
import random
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def resolve_device(requested: str) -> torch.device:
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return torch.device(next(name for name, ok in available.items() if ok))
    if not available.get(requested):
        raise ValueError(f"Unsupported or unavailable device: {requested}")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_autograd(device: torch.device) -> None:
    """Check a small matrix product against its analytical gradient."""
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4)
    x.requires_grad_()
    loss = (x @ x.T).sum()
    loss.backward()
    expected = 2 * x.detach().cpu().sum(dim=0).expand(3, 4)
    torch.testing.assert_close(x.grad.cpu(), expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.toml"))
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    seed_everything(config["seed"])
    device = resolve_device(args.device or config["device"])
    check_autograd(device)
    packages = ("torch", "torchvision", "numpy", "clip", "nuscenes-devkit")
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.machine(),
                "versions": {name: version(name) for name in packages},
                "seed": config["seed"],
                "device": str(device),
                "mps_built": torch.backends.mps.is_built(),
                "mps_available": torch.backends.mps.is_available(),
                "cuda_available": torch.cuda.is_available(),
                "autograd": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
