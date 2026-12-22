"""Compare matched left versus straight margins across all trained fused checkpoints."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from driving.evaluation import predict_logits
from driving.features import WEIGHTS, visual_inputs
from driving.fusion import load_visual
from driving.windows import LATERAL

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("results/visual"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = json.loads((args.output / "metrics.json").read_text())
    _, dev, source = visual_inputs(args.weights)
    if source != report["source"]:
        raise ValueError("Visual data changed since scoring")
    rows = dev.windows
    scene = "scene-0061"
    idx = [i for i, w in enumerate(rows) if w.scene == scene]
    left = np.array([rows[i].lateral == LATERAL.index("left") for i in idx])
    seeds = report["config"]["seeds"]
    ink, muted, full, masked = "#172f45", "#53677a", "#007775", "#b94417"
    fig, axes = plt.subplots(len(seeds), 1, figsize=(10.6, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.102, right=0.96, top=0.795, bottom=0.155, hspace=0.34)
    fig.text(0.05, 0.93, "How vision shifts the left-turn score", size=18, weight="bold", color=ink)
    fig.text(
        0.05,
        0.882,
        "Left minus straight logits   /   Positive values favor left   /   Shading marks true left turns",
        size=11,
        color=muted,
    )
    x = np.arange(1, len(idx) + 1)
    fig.text(0.05, 0.835, "●  Fused", weight="bold", color=full, size=11)
    fig.text(0.18, 0.835, "●  Visual branch zeroed", weight="bold", color=masked, size=11)
    fig.text(
        0.96,
        0.835,
        f"{scene}   /   {len(idx)} overlapping dev windows",
        ha="right",
        color=muted,
        size=10,
    )
    for ax, seed in zip(axes, seeds, strict=True):
        path = args.output / "fused" / f"seed-{seed}" / "fused.pt"
        model, info = load_visual(path, torch.device("cpu"))
        if info["source"] != source or info["seed"] != seed:
            raise ValueError("Mismatched checkpoint")
        for j in x[left]:
            ax.axvspan(j - 0.5, j + 0.5, facecolor="#e6eff6", linewidth=0)
        ax.axhline(0, color=ink, linewidth=1.0)
        for zero, color in [(True, masked), (False, full)]:
            z = predict_logits(model, dev, info["config"]["batch_size"], zero_vision=zero)[
                "lateral"
            ]
            diffs = (z[:, 0] - z[:, 1]).numpy()
            ax.plot(x, diffs[idx], color=color, lw=1.8, marker="o", markersize=3.4)
        ax.set_xlim(0.5, len(idx) + 0.5)
        ax.set_title(f"Seed {seed}", loc="left", color=ink, weight="bold", fontsize=10, pad=4)
        ax.tick_params(length=0, pad=6, colors=muted, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
    axes[-1].set_xticks([1, 5, 10, 15, 20, 25, 31])
    axes[-1].set_xlabel("Window in chronological order", color=muted, labelpad=8)
    fig.text(
        0.05,
        0.032,
        "All 16 dev left turns come from this scene. Right was never the top class in these paired predictions.",
        color=muted,
        size=10,
    )
    fig.savefig(args.output / "left_margins.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
