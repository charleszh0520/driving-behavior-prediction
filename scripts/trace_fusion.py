"""Trace either a synthetic batch or a saved mini training batch through the fusion model."""

import argparse
from pathlib import Path

import torch

from driving.dataset import make_loader
from driving.features import visual_inputs
from driving.fusion import VisualMLP, load_visual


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


def synthetic_trace(batch_size: int):
    """Demonstrate which input order is lost, independently of the learned weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = VisualMLP("fused", steps=4, hidden=[32, 16], visual_width=16).eval()
        frames = torch.nn.functional.normalize(torch.randn(batch_size, 5, 512), dim=-1)
        state = torch.randn(batch_size, 4, 4)
        steps = trace(model, frames, state)
        reversed_images = model(frames.flip(1), state)
        for name, logits in model(frames, state).items():
            torch.testing.assert_close(reversed_images[name], logits)
        return steps


def real_trace(batch_size: int):
    train, _, source = visual_inputs()
    model, meta = load_visual(Path("results/visual/fused/seed-42/fused.pt"), torch.device("cpu"))
    if meta["source"] != source or meta["train_ids"] != [w.anchor_token for w in train.windows]:
        raise ValueError("Checkpoint and training examples differ")
    batch = next(iter(make_loader(train, batch_size, shuffle=False, seed=42)))
    return trace(model, batch["embeddings"], batch["state"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-size", type=int, default=8, choices=range(1, 197), metavar="1..196"
    )
    parser.add_argument("--synthetic", action="store_true", help="Use random weights and inputs")
    args = parser.parse_args()
    if args.synthetic:
        steps = synthetic_trace(args.batch_size)
        print("Synthetic inputs and random weights. Reversing only the frames preserved logits.")
    else:
        steps = real_trace(args.batch_size)
        print("nuScenes mini · train · one row per example")
    for name, tensor in steps.items():
        print(f"{name:26} {list(tensor.shape)}")
    print("Both heads matched the model forward pass exactly.")


if __name__ == "__main__":
    main()
