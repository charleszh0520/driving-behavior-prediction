"""Probe the frozen encoder on the first front image of a training scene."""

import argparse
import json
import tomllib
from pathlib import Path

import clip
import torch
from nuscenes.nuscenes import NuScenes
from PIL import Image

from driving.runtime import resolve_device, seed_everything
from driving.splits import validate_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/clip"))
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()
    with Path("configs/local.toml").open("rb") as stream:
        config = tomllib.load(stream)
    with Path("configs/mini_split.toml").open("rb") as stream:
        groups = tomllib.load(stream)
    seed_everything(config["seed"])
    device = resolve_device(args.device or config["device"])
    dataset = NuScenes(version=config["dataset"], dataroot="data/raw/nuscenes", verbose=False)
    assignment = validate_split(dataset.scene, groups)
    scene = next(row for row in dataset.scene if assignment[row["name"]] == "train")
    sample = dataset.get("sample", scene["first_sample_token"])
    token = sample["data"][config["camera"]]
    model, preprocess = clip.load(config["clip_model"], device="cpu", download_root=str(args.cache))
    model = model.eval().requires_grad_(False).to(device)
    with Image.open(dataset.get_sample_data_path(token)) as image:
        batch = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        feature = model.encode_image(batch).cpu()
    if feature.shape != (1, 512) or not torch.isfinite(feature).all() or feature.norm() == 0:
        raise ValueError("Invalid ViT-B/32 image embedding")
    print(
        json.dumps(
            {
                "scene": scene["name"],
                "device": str(device),
                "model": config["clip_model"],
                "input": list(batch.shape),
                "output": list(feature.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
