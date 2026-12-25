"""Trace a training batch through the saved mini model. No evaluation or fitting."""

import argparse
from pathlib import Path

import torch

from driving.dataset import make_loader
from driving.features import visual_inputs
from driving.fusion import load_visual


@torch.inference_mode()
def trace(model, frames, state):
    pooled = frames.mean(dim=1)
    visual = model.vision(pooled)
    motion = model.state(state)
    joined = torch.cat([motion, visual], dim=1)
    logits = model(frames, state)
    for name, head in model.heads.items():
        torch.testing.assert_close(head(joined), logits[name], rtol=0, atol=0)
    return {
        "Frame embeddings": frames,
        "Mean across frames": pooled,
        "Visual projection + ReLU": visual,
        "Motion intervals": state,
        "Motion encoder": motion,
        "Concatenate features": joined,
        "Speed logits": logits["longitudinal"],
        "Turn logits": logits["lateral"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-size", type=int, default=8, choices=range(1, 197), metavar="1..196"
    )
    args = parser.parse_args()
    train, _, source = visual_inputs()
    model, meta = load_visual(Path("results/visual/fused/seed-42/fused.pt"), torch.device("cpu"))
    if meta["source"] != source or meta["train_ids"] != [w.anchor_token for w in train.windows]:
        raise ValueError("Checkpoint and training examples differ")
    batch = next(iter(make_loader(train, args.batch_size, shuffle=False, seed=42)))
    steps = trace(model, batch["embeddings"], batch["state"])
    print("nuScenes mini · train · one row per example")
    for name, tensor in steps.items():
        print(f"{name:26} {list(tensor.shape)}")
    print("Both heads matched the model forward pass exactly.")


if __name__ == "__main__":
    main()
