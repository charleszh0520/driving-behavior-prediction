"""Plot counts for the preregistered first seed on the development set."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/baselines"))
    args = parser.parse_args()
    report = json.loads((args.output / "metrics.json").read_text())
    run = report["runs"][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    fig.subplots_adjust(left=0.14, right=0.965, bottom=0.27, top=0.715, wspace=0.48)
    ink = "#152d42"
    muted = "#506779"
    fig.text(
        0.05,
        0.904,
        "State-only MLP on unseen development scenes",
        fontsize=17,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.05,
        0.84,
        f"nuScenes mini   /   {report['dev_n']} windows   /   seed {run['seed']}   /   rows show true labels",
        fontsize=10,
        color=muted,
    )
    for ax, (head, stats) in zip(axes, run["dev"].items(), strict=True):
        matrix = np.array(stats["confusion"])
        categories = np.where(matrix == 0, 0, np.where(np.eye(len(matrix)), 1, 2))
        empty = matrix.sum(axis=1) == 0
        categories[empty] = 3
        ax.imshow(
            categories,
            cmap=ListedColormap(["#f0f4f8", "#c5efe5", "#ffddc8", "#e8ebef"]),
            vmin=0,
            vmax=3,
            aspect="auto",
        )
        for (r, c), n in np.ndenumerate(matrix):
            ax.text(
                c,
                r,
                "—" if empty[r] else str(n),
                ha="center",
                va="center",
                fontsize=14,
                color=ink if n else muted,
                weight="bold" if n else "normal",
            )
        labels = [name.capitalize() for name in stats["classes"]]
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=ink)
        for line in np.arange(0.5, len(labels) - 1, 1):
            ax.axvline(line, color="white", lw=3)
            ax.axhline(line, color="white", lw=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(head.capitalize(), loc="left", pad=10, weight="bold", color=ink)
        ax.set_xlabel("Predicted label", labelpad=7, color=muted)
    fig.text(
        0.05,
        0.06,
        "Green cells count correct predictions. Orange cells count errors. A dash indicates no true examples.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(args.output / "confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
