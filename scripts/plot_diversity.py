"""Plot aggregate effects from the two grouped development experiments."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--av2-only", action="store_true", help="Compare fused and state-only AV2")
    args = parser.parse_args()
    results = json.loads(Path("results/diversity/summary.json").read_text())
    upper = (8, "mini", "nuScenes mini", "CLIP + motion", "#5167a4")
    title = "Does diversity-aware hard mining beat random sampling?"
    path = "docs/diversity.png"
    if args.av2_only:
        results.update(json.loads(Path("results/diversity-fused/summary.json").read_text()))
        upper = (8, "av2_fused", "Argoverse 2", "CLIP + motion", "#5167a4")
        title = "AV2 selection gains with and without camera features"
        path = "docs/diversity_fused.png"
    ink, muted = "#152d43", "#4e6475"
    fig = plt.figure(figsize=(11, 6.45), dpi=160)
    fig.text(
        0.035,
        0.92,
        title,
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.868,
        "Change in macro-F1  ×  100     /     Positive values favor Diverse Hard",
        fontsize=11,
        color=muted,
    )
    ax = fig.add_axes([0.34, 0.185, 0.427, 0.60])
    ax.set(xlim=(-8, 8.5), ylim=(-0.6, 8.75), yticks=[], xticks=[-8, -6, -4, -2, 0, 2, 4, 6, 8])
    if args.av2_only:
        limits = [
            100 * v
            for panel in ("av2", "av2_fused")
            for row in results[panel]["budgets"].values()
            for head in ("longitudinal", "lateral")
            for v in row[head]["diverse_hard_minus"]["random"]["interval"]
        ]
        lo = min(-2, math.floor(min(limits) / 2) * 2)
        hi = math.ceil(max(limits) / 2) * 2
        ax.set(xticks=range(lo, hi + 1, 2), xlim=(lo - 0.4, hi + 0.4))
    ax.tick_params(axis="x", colors=muted, length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e3eaf0", lw=0.9)
    ax.axvline(0, color="#718496", linewidth=1.3)

    def label(x, y, value, **kw):
        ax.text(x, y, value, transform=ax.get_yaxis_transform(), va="center", clip_on=False, **kw)

    for x, title in [
        (-0.714, "Dataset and model"),
        (-0.29, "Task"),
        (-0.072, "Budget"),
        (1.06, "Change"),
        (1.29, "Wins"),
    ]:
        label(
            x,
            9.07,
            title,
            weight="bold",
            fontsize=9,
            color=muted,
            ha="left" if x < -0.1 else "center",
        )
    for top, panel, name, model, color in [
        upper,
        (3, "av2", "Argoverse 2", "Motion only", "#007969"),
    ]:
        label(-0.714, top - 0.35, name, weight="bold", fontsize=12.5, color=color)
        label(-0.714, top - 1.12, model, fontsize=10.5, color=ink)
        label(
            -0.714, top - 1.92, f"{results[panel]['windows']:,} windows", fontsize=10, color=muted
        )
        for j, (h, task) in enumerate([("longitudinal", "Speed"), ("lateral", "Turn")]):
            for k, budget in enumerate(("48", "96")):
                y = top - (2 * j + k)
                record = results[panel]["budgets"][budget][h]["diverse_hard_minus"]["random"]
                lo, hi = [100 * v for v in record["interval"]]
                point = record["mean"] * 100
                label(-0.29, y, task, fontsize=10, color=ink)
                label(-0.072, y, budget, fontsize=10, color=ink, ha="center")
                ax.plot([lo, hi], [y, y], color=color, linewidth=2.4, solid_capstyle="round")
                ax.scatter(point, y, s=75, facecolor=color, edgecolor="white", lw=1.1, zorder=3)
                label(
                    1.06, y, f"{point:+.2f}", fontsize=10.5, color=color, weight="bold", ha="center"
                )
                label(1.29, y, f"{record['wins']}/12", fontsize=10.5, color=ink, ha="center")
    ax.axhline(4, xmin=-0.714, xmax=1.38, color="#d1dce4", clip_on=False, lw=0.95)
    fig.text(
        0.035,
        0.069,
        "Bars show conditional 95% paired bootstrap intervals by source group. Each win averages three training seeds.",
        fontsize=9.5,
        color=muted,
    )
    fig.text(
        0.035,
        0.033,
        "Budget counts distinct training windows per fit. Both methods use 390 final updates. Mining also scores the labeled pool.",
        fontsize=9.5,
        color=muted,
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
