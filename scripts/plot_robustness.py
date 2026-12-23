"""Show conditional resampling on the original dev set, without rereading any images."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def false_alarms(cell):
    counts = []
    for fit in cell["fits"].values():
        cls = fit["dev"]["longitudinal"]["per_class"]["accelerate"]
        if cls["support"] != 0:
            raise ValueError("Expected the original dev split with no accelerations")
        counts.append(cls["predicted"])
    return mean(counts)


def main():
    root = Path("results/robustness")
    cells = json.loads((root / "metrics.json").read_text())["crossed"]
    study = json.loads((root / "resampled.json").read_text())
    (ref,) = [c for c in cells if (c["rule"], c["budget"], c["selection_seed"]) == ("hard", 96, 43)]
    if study["reference_ids"] != ref["train_ids"]:
        raise ValueError("Different reference selections")
    groups = [[false_alarms(ref)]] + [
        [false_alarms(d) for d in study["draws"] if d["by_scene"] == flag] for flag in (False, True)
    ]
    ink, muted = "#172f45", "#52667b"
    colors = ["#a63819", "#007775", "#335c9c"]
    fig, ax = plt.subplots(figsize=(10.6, 5.1))
    fig.subplots_adjust(left=0.255, right=0.875, top=0.735, bottom=0.25)
    fig.text(
        0.047,
        0.895,
        "Why did the model predict acceleration so often?",
        color=ink,
        weight="bold",
        size=17,
    )
    fig.text(
        0.047,
        0.817,
        "96 training windows   /   Same 16-window pilot   /   No true accelerations in 63 dev windows",
        size=11,
        color=muted,
    )
    labels = [
        ("High-loss selection", "Selection seed 43"),
        ("Match label pairs", "30 random subsets"),
        ("Match within scenes", "30 random subsets"),
    ]
    for y, (values, (title, note), color) in enumerate(zip(groups, labels, colors, strict=True)):
        ax.text(
            -0.025,
            y - 0.09,
            title,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            size=11,
            color=ink,
            weight="bold",
        )
        ax.text(
            -0.025,
            y + 0.16,
            note,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            size=9,
            color=muted,
        )
        ax.axhline(y, lw=0.7, color="#e2e8ed", zorder=0)
        if len(values) > 1:
            # Stagger markers with nearby x coordinates symmetrically around the row.
            levels = [0] + [sign * j * 0.071 for j in range(1, 7) for sign in (1, -1)]
            last = {}
            for x in sorted(values):
                dy = next(d for d in levels if x - last.get(d, -99) > 0.59)
                last[dy] = x
                ax.scatter(x, y + dy, s=16, c=color, alpha=0.75, lw=0, zorder=2)
        ax.scatter(mean(values), y, s=115, marker="D", c=color, edgecolor="white", lw=1.3, zorder=3)
        ax.text(
            1.025,
            y,
            f"{mean(values):.1f}",
            ha="left",
            va="center",
            transform=ax.get_yaxis_transform(),
            size=13,
            color=color,
            weight="bold",
        )
    ax.set_xlim(0, 63)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 63])
    ax.set_ylim(2.49, -0.49)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, colors=muted)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", lw=0.8, color="#e2e8ed")
    ax.set_axisbelow(True)
    ax.set_xlabel("False acceleration predictions per 63 dev windows", labelpad=8, color=ink)
    fig.text(
        0.047,
        0.047,
        "Each dot averages three training seeds for one subset. Diamonds show the mean for each row.",
        color=muted,
        size=10,
    )
    fig.savefig(root / "hard_failure.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
