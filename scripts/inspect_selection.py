"""Read saved AV2 folds and separate changes to selection, pilot and final predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

STATE = Path("results/diversity")
FUSED = Path("results/diversity-fused")


def read(path):
    return json.loads(path.read_text())


def check_folds(folds):
    anchors, groups = set(), set()
    for fold in folds:
        ids, sources = fold["valid_ids"], fold["groups"]
        if len(ids) != len(sources) or len(set(ids)) != len(ids) or anchors.intersection(ids):
            raise ValueError("Invalid out-of-fold inventory")
        if groups.intersection(sources):
            raise ValueError("Shared spatial component")
        anchors.update(ids)
        groups.update(sources)
    for fold in folds:
        train = fold["train_ids"]
        if len(set(train)) != len(train) or set(train) != anchors.difference(fold["valid_ids"]):
            raise ValueError("Training IDs must complement validation IDs")
    return len(anchors), len(groups)


def pooled_f1(folds, fits, head):
    """Compute one score for a seed pair, pooling the validation folds before scoring."""
    truth, predicted = [], []
    for fold, fit in zip(folds, fits, strict=True):
        y, p = fold["truth"][head], fit["predictions"][head]
        if len(y) != len(p) or len(y) != len(fold["valid_ids"]) or fit["updates"] != 390:
            raise ValueError("Unpaired predictions or wrong training budget")
        truth.extend(y)
        predicted.extend(p)
    if set(truth) != {0, 1, 2} or not set(predicted) <= set(truth):
        raise ValueError("Unexpected class IDs or missing pooled support")
    return f1_score(truth, predicted, average="macro")


def compare(candidate, baseline, reference):
    """Average the three paired fits within each draw before counting wins."""
    diff = candidate - baseline
    draws = diff.mean(axis=1)
    wins = int((draws > 0).sum())
    np.testing.assert_allclose(draws, reference["selection_deltas"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(diff.mean(), reference["mean"], rtol=0, atol=1e-12)
    if wins != reference["wins"]:
        raise ValueError("Incorrect win count")
    return wins


def load_trials():
    state, fused = (read(root / "manifest.json") for root in (STATE, FUSED))
    folds = state["panels"]["av2"]["folds"]
    if folds != fused["panels"]["av2_fused"]["folds"] or any(
        state[k] != fused[k] for k in ("design", "config", "policy", "lock_sha256")
    ):
        raise ValueError("Unmatched study settings or fold membership")
    if check_folds(folds) != (3072, 83) or len(folds) != 4:
        raise ValueError("Unexpected AV2 training pool")
    seeds = state["design"]["selection_seeds"]
    fit_seeds = list(map(str, state["config"]["seeds"]))
    if seeds != list(range(101, 113)) or fit_seeds != ["42", "43", "44"]:
        raise ValueError("Unexpected seed schedule")
    trials = []
    for s in seeds:
        cells = []
        for i in range(len(folds)):
            name = f"fold-{i}-seed-{s}.json"
            a, b = read(STATE / "av2" / name), read(FUSED / "av2_fused" / name)
            if a["selection"]["pilot"] != b["selection"]["pilot"] or any(
                a["orders"][m] != b["orders"][m] for m in ("random", "diversity")
            ):
                raise ValueError("Unmatched pilot or control samples")
            cells.append((a["results"], b["results"]))
        trials.append((str(s), cells))
    return folds, trials, fit_seeds


def verify():
    folds, trials, fit_seeds = load_trials()
    state = read(STATE / "summary.json")["av2"]["budgets"]
    fused = read(FUSED / "summary.json")["av2_fused"]["budgets"]
    transfer = read(FUSED / "transfer.json")
    results = {}
    for budget in ("48", "96"):
        for head in ("longitudinal", "lateral"):
            scores = {}
            for panel, summary in enumerate((state, fused)):
                for method, saved in summary[budget][head]["methods"].items():
                    values = []
                    for _, cells in trials:
                        for fit in fit_seeds:
                            runs = [c[panel][budget][method]["fits"][fit] for c in cells]
                            values.append(pooled_f1(folds, runs, head))
                    matrix = np.array(values).reshape(len(trials), len(fit_seeds))
                    np.testing.assert_allclose(matrix.mean(), saved["f1"], rtol=0, atol=1e-12)
                    scores[panel, method] = matrix
            control = transfer["comparisons"][budget][head]
            matched = np.mean(
                [
                    pooled_f1(folds, [f[s][budget][fit] for f in transfer["fits"]], head)
                    for s, _ in trials
                    for fit in fit_seeds
                ]
            )
            state_mined = scores[0, "diverse_hard"].mean()
            candidate = scores[1, "diverse_hard"]
            for actual, saved in (
                (matched, control["transfer_f1"]),
                (matched - state_mined, control["fused_minus_state_same_mined"]["delta"]),
                (candidate.mean() - matched, control["change_pilot_only"]["delta"]),
            ):
                np.testing.assert_allclose(actual, saved, rtol=0, atol=1e-12)
            lines = []
            for method in ("random", "tournament"):
                base = scores[1, method]
                ref = fused[budget][head]["diverse_hard_minus"][method]
                wins = compare(candidate, base, ref)
                lines.append(
                    (
                        f"{method.title()} -> Diverse Hard",
                        base.mean(),
                        candidate.mean(),
                        f"{wins}/12 wins",
                    )
                )
            lines.append(("State -> Fused", state_mined, matched, "same state-mined rows"))
            lines.append(
                ("State pilot -> Fused pilot", matched, candidate.mean(), "fused predictor")
            )
            results[budget, head] = lines
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=["48", "96"], default="96")
    args = parser.parse_args()
    results = verify()
    print("AV2 training pool · 4 grouped folds · 3,072 windows · 12 draws × 3 fit seeds")
    print(f"Budget {args.budget} windows · 390 final updates · mining uses the labeled pool")
    for head in ("longitudinal", "lateral"):
        print(f"\n{head.title()} macro-F1         Before    After   Points  Paired comparison")
        for name, a, b, note in results[args.budget, head]:
            print(f"{name:27} {a:.4f}   {b:.4f}  {100 * (b - a):+6.2f}  {note}")
    print("\nFirst two rows use fusion throughout. Wins average over fit seeds within a draw.")
    print("Internal cross-validation only. No new training or holdout inference.")


if __name__ == "__main__":
    main()
