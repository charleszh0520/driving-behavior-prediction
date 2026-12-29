"""Export only pooled counts from the verified local AV2 runs to standard output."""

import csv
import sys

from inspect_selection import FUSED, load_trials, read, verify


def counts(folds, fits, head):
    """One confusion matrix per fit seed, pooled over the four validation folds."""
    matrix = [0] * 9
    for fold, fit in zip(folds, fits, strict=True):
        for actual, predicted in zip(fold["truth"][head], fit["predictions"][head], strict=True):
            matrix[3 * actual + predicted] += 1
    return matrix


def main():
    verify()  # Check the split, matched pilots, budgets and scores before exporting.
    folds, trials, fit_seeds = load_trials()
    transfer = read(FUSED / "transfer.json")["fits"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["budget", "draw", "fit", "head", "model", "pilot", "selector"]
        + [f"n{i}{j}" for i in range(3) for j in range(3)]
    )
    for budget in ("48", "96"):
        for draw, cells in trials:
            for fit in fit_seeds:
                for head, label in [("longitudinal", "speed"), ("lateral", "turn")]:
                    key = [budget, draw, fit, label]
                    for panel, model in enumerate(("motion", "fused")):
                        for method in sorted(cells[0][panel][budget]):
                            runs = [c[panel][budget][method]["fits"][fit] for c in cells]
                            pilot = "none" if method in ("random", "diversity") else model
                            writer.writerow(
                                key + [model, pilot, method] + counts(folds, runs, head)
                            )
                    # These extra models reuse exactly the subset chosen by the motion pilot.
                    runs = [fold[draw][budget][fit] for fold in transfer]
                    writer.writerow(
                        key + ["fused", "motion", "diverse_hard"] + counts(folds, runs, head)
                    )


if __name__ == "__main__":
    main()
