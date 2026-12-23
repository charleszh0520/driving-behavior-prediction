"""Plot paired F1 differences and uncertainty from the logged AV2 pilot."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/av2")
INK = "#182f43"
SUB = "#506679"
TEAL = "#066f69"
BLUE = "#365ca0"


def main():
    report = json.loads((ROOT / "metrics.json").read_text())
    data = report["bootstrap"]
    effects = ["low_lift", "high_lift", "interaction"]
    labels = ["12 training logs", "24 training logs", "Change in lift"]
    rows = [(head, key) for head in ("longitudinal", "lateral") for key in effects]
    extent = max(abs(x) for h, k in rows for x in data[h][k]["interval"]) * 1.08
    fig, ax = plt.subplots(figsize=(11, 6.1))
    fig.subplots_adjust(left=0.234, right=0.696, top=0.76, bottom=0.203)
    fig.text(
        0.043,
        0.918,
        "Does broader log coverage change the value of vision?",
        color=INK,
        size=17,
        weight="bold",
    )
    fig.text(
        0.043,
        0.852,
        "Visual lift = fused − state-only macro-F1.  Change in lift = 24-log lift − 12-log lift.",
        color=SUB,
        size=11,
    )
    ax.set_xlim(-extent, extent)
    ax.set_ylim(7, -0.85)
    ax.axvline(0, c=INK, lw=1)
    ax.grid(axis="x", color="#e0e7ef", lw=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=SUB)
    ax.set_yticks([])
    ax.set_xlabel("Difference in macro-F1", color=SUB, labelpad=6)
    for i, (h, k) in enumerate(rows):
        y = i if i < 3 else i + 1.15
        color = TEAL if i < 3 else BLUE
        if i % 3 == 0:
            ax.text(
                -0.41,
                y - 0.67,
                h.capitalize(),
                transform=ax.get_yaxis_transform(),
                color=color,
                size=12,
                weight="bold",
            )
        a, b = data[h][k]["interval"]
        x = data[h][k]["estimate"]
        ax.plot([a, b], [y, y], lw=2.1, color=color, solid_capstyle="round")
        ax.scatter(
            x, y, c=color, s=61 if i % 3 == 2 else 43, marker="D" if i % 3 == 2 else "o", zorder=3
        )
        style = "bold" if i % 3 == 2 else "normal"
        ax.text(
            -0.41,
            y,
            labels[i % 3],
            transform=ax.get_yaxis_transform(),
            va="center",
            color=INK,
            weight=style,
            size=10.5,
        )
        ax.text(
            1.025,
            y,
            f"{x:+.3f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=INK,
            weight=style,
            size=10.5,
        )
        ax.text(
            1.195,
            y,
            f"[{a:+.3f}, {b:+.3f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=SUB,
            size=10,
        )
    fig.text(0.706, 0.78, "Mean", color=SUB, weight="bold", size=10)
    fig.text(0.785, 0.78, "95% interval", color=SUB, weight="bold", size=10)
    fig.text(
        0.043,
        0.071,
        "48 windows per fit   /   12 matched draws × 3 seeds   /   128 validation windows in 32 Argoverse 2 logs",
        color=SUB,
        size=10,
    )
    fig.text(
        0.043,
        0.033,
        "Intervals resample validation logs together for all fitted models. Training logs are held fixed.",
        color=SUB,
        size=10,
    )
    fig.savefig(ROOT / "visual_lift.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
