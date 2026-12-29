"""Recalculate AV2 macro-F1, paired effects and recall using only the standard library."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "experiments" / "pooled_counts.csv"
DRAWS = range(101, 113)
FITS = (42, 43, 44)
SUPPORT = {"speed": (607, 1788, 677), "turn": (178, 2716, 178)}
# Each key distinguishes the final model from the model used to rank examples.
CONDITIONS = {
    (model, "none" if method in ("random", "diversity") else model, method)
    for model in ("motion", "fused")
    for method in ("random", "hard", "tournament", "diversity", "diverse_hard")
}
TRANSFER = ("fused", "motion", "diverse_hard")
TARGET = ("fused", "fused", "diverse_hard")
RANDOM = ("fused", "none", "random")
COMPARISONS = [
    ("Random -> Diverse Hard", RANDOM, TARGET),
    ("Tournament -> Diverse Hard", ("fused", "fused", "tournament"), TARGET),
    ("Motion -> fusion, same rows", ("motion", "motion", "diverse_hard"), TRANSFER),
    ("Motion -> fused pilot", TRANSFER, TARGET),
]


def load(path=DATA):
    """Require a complete crossed design and the same ground-truth support in every fit."""
    matrices = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            condition = (row["model"], row["pilot"], row["selector"])
            key = (int(row["budget"]), row["head"], condition, int(row["draw"]), int(row["fit"]))
            matrix = tuple(int(row[f"n{i}{j}"]) for i in range(3) for j in range(3))
            totals = tuple(sum(matrix[i : i + 3]) for i in (0, 3, 6))
            if key in matrices or min(matrix) < 0 or totals != SUPPORT.get(row["head"]):
                raise ValueError(f"Duplicate key or inconsistent class support at {key}")
            matrices[key] = matrix
    expected = set(product((48, 96), SUPPORT, CONDITIONS | {TRANSFER}, DRAWS, FITS))
    if matrices.keys() != expected:
        raise ValueError("Incomplete or unexpected set of paired fits")
    return matrices


def macro_f1(matrix):
    """Rows are actual classes. Each denominator equals actual plus predicted support."""
    return mean(
        2 * matrix[4 * i] / (sum(matrix[3 * i : 3 * i + 3]) + sum(matrix[i::3])) for i in range(3)
    )


def compare(matrices, budget, head, before, after):
    """Score each seed pair separately. Only then average fits within each draw."""

    def score(condition, draw):
        return mean(macro_f1(matrices[budget, head, condition, draw, fit]) for fit in FITS)

    paired = [(score(before, d), score(after, d)) for d in DRAWS]
    return mean(a for a, _ in paired), mean(b for _, b in paired), sum(b > a for a, b in paired)


def recall(matrices, budget, condition, index):
    support = SUPPORT["speed"][index]
    return mean(
        matrices[budget, "speed", condition, draw, fit][4 * index] / support
        for draw, fit in product(DRAWS, FITS)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=[48, 96], default=96)
    budget = parser.parse_args().budget
    matrices = load()
    print(f"AV2 | {budget} windows per fit | 4 pooled folds | 12 draws x 3 fit seeds")
    for head in SUPPORT:
        print(f"\n{head.title()} macro-F1               Before    After   Points  Draws won")
        for name, before, after in COMPARISONS:
            a, b, wins = compare(matrices, budget, head, before, after)
            print(f"{name:28} {a:.4f}   {b:.4f}   {100 * (b - a):+6.2f}  {wins:2}/12")
    print("\nRecall with the fused predictor, Random -> Diverse Hard")
    for i, name in enumerate(("Accelerate", "Maintain", "Decelerate")):
        a, b = (recall(matrices, budget, c, i) for c in (RANDOM, TARGET))
        print(f"{name:12} {a:.2%} -> {b:.2%}")


if __name__ == "__main__":
    main()
