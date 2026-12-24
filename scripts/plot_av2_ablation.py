"""Plot all single-constraint AV2 comparisons without choosing a winning subset."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


def main():
    table = json.loads(Path("results/av2-ablation/summary.json").read_text())["rows"]
    rows = {(v["model"], v["logs"], v["budget"]): v for v in table}
    fig = plt.figure(figsize=(13, 7.8), dpi=150, facecolor="white")
    ink, muted, line = "#112D3E", "#496277", "#173548"
    palette = LinearSegmentedColormap.from_list("effect", ["#e89b7e", "#f4f6f7", "#5fc6b4"])
    fig.text(
        0.036,
        0.93,
        "When does a diversity constraint beat Tournament?",
        weight="bold",
        size=21,
        color=ink,
    )
    fig.text(
        0.036,
        0.882,
        "Change in macro-F1 points   /   Positive values favor the added constraint   /   AV2 grouped cross-validation",
        size=12,
        color=muted,
    )
    for i, title in enumerate(["Scene coverage", "Temporal spacing"]):
        left = 0.174 + i * 0.413
        fig.text(left + 0.19, 0.801, title, ha="center", weight="bold", size=15, color=ink)
        fig.add_artist(plt.Line2D([left, left + 0.38], [0.78, 0.78], color="#b9cad1", lw=1))
    for i, (model, label) in enumerate([("state", "Motion only"), ("fused", "CLIP + motion")]):
        bottom = 0.492 - i * 0.319
        fig.text(0.036, bottom + 0.116, label, weight="bold", size=12, color=ink)
        fig.text(0.036, bottom + 0.079, "Training logs", size=10, color=muted)
        for j, arm in enumerate(("scene", "temporal")):
            for k, (h, task) in enumerate([("longitudinal", "Speed"), ("lateral", "Turn")]):
                left = 0.174 + j * 0.413 + k * 0.198
                ax = fig.add_axes([left, bottom, 0.182, 0.211])
                ax.set(xlim=(0, 3), ylim=(3, 0))
                ax.set_xticks([0.5, 1.5, 2.5], ["48", "96", "160"])
                ax.set_yticks([0.5, 1.5, 2.5], ["24", "48", "96"] if j == 0 and k == 0 else [])
                ax.tick_params(length=0, pad=5, colors=muted, labelsize=10)
                ax.spines[:].set_visible(False)
                if i == 0:
                    ax.set_title(task, fontsize=12, color=ink, pad=9, weight="bold")
                for r, size in enumerate((24, 48, 96)):
                    for c, budget in enumerate((48, 96, 160)):
                        v = rows[model, size, budget][h]["contrasts"][arm + "_vs_tournament"]
                        x = v["mean"] * 100
                        ax.add_patch(
                            Rectangle(
                                (c + 0.025, r + 0.033),
                                0.95,
                                0.934,
                                facecolor=palette(0.5 + x / 6),
                                edgecolor=line if v["passed"] else "none",
                                lw=1.7,
                            )
                        )
                        ax.text(
                            c + 0.5,
                            r + 0.5,
                            f"{x:+.2f}",
                            ha="center",
                            va="center",
                            color=ink,
                            weight="bold" if v["passed"] else "normal",
                            fontsize=11.3,
                        )
                        if v["passes_both_checks"]:
                            ax.scatter([c + 0.86], [r + 0.18], s=19, facecolor=ink, zorder=5)
    fig.text(0.561, 0.10, "Final training budget (windows)", ha="center", size=11, color=muted)
    fig.add_artist(
        Rectangle(
            (0.038, 0.034),
            0.014,
            0.023,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor=line,
            lw=1.5,
        )
    )
    fig.text(0.062, 0.036, "Passes the per-cell stability rule", color=ink, size=10.5)
    fig.text(0.365, 0.034, "●", color=ink, size=13)
    fig.text(
        0.389,
        0.036,
        "Also passes the simultaneous check across all 72 comparisons",
        color=ink,
        size=10.5,
    )
    fig.savefig("docs/av2_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
