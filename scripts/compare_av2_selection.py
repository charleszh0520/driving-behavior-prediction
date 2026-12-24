"""Separate the AV2 predictor change from the effect of ranking with a fused pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from run_diversity import describe, panels
from sklearn.metrics import f1_score

from driving.diversity_metrics import score_draws, source_weights
from driving.features import sha256
from driving.robustness import fit_predict
from driving.selection import subset, training_epochs
from driving.state import CLASSES
from driving.study import settings, write_report


def read(path):
    return json.loads(path.read_text())


def check_reference(state, fused):
    if state["panels"]["av2"]["mode"] != "state" or fused["panels"]["av2_fused"]["mode"] != "fused":
        raise ValueError("Expected state-only and fused AV2 runs")
    for key in ("design", "config", "policy", "protocol_sha256", "lock_sha256"):
        if state[key] != fused[key]:
            raise ValueError(f"Different experiment settings for {key}")
    folds = state["panels"]["av2"]["folds"]
    if folds != fused["panels"]["av2_fused"]["folds"]:
        raise ValueError("Different training order, fold or validation data")
    return folds


def load_cells(root, panel, seeds, folds):
    return [
        [read(root / panel / f"fold-{i}-seed-{seed}.json") for i in range(len(folds))]
        for seed in seeds
    ]


def transfer_fit(job):
    row, fold, order = job
    specs, _ = panels(True)
    _, train, valid = specs["av2_fused"][0][fold]
    config, policy = settings()
    results = {}
    for b in policy["budgets"]:
        part = subset(train, sorted(order[:b]))
        if len(set(order[:b])) != b:
            raise ValueError("Invalid subset")
        epochs = training_epochs(b, config["batch_size"], policy["updates"])
        fits = {}
        for seed in config["seeds"]:
            _, fit = fit_predict(part, valid, {**config, "epochs": epochs}, seed, "fused")
            if fit["updates"] != policy["updates"]:
                raise ValueError("Mismatched final steps")
            fits[str(seed)] = fit
        results[str(b)] = {"transfer": {"fits": fits}}
    return row, fold, results


def score(cells, budget, method, fit_seeds, head, truth, resampling):
    pred = [
        [
            x
            for cell in row
            for x in cell["results"][budget][method]["fits"][str(s)]["predictions"][head]
        ]
        for row in cells
        for s in fit_seeds
    ]
    draws = score_draws(truth, pred, *resampling)
    if method == "transfer":
        expected = [f1_score(truth, p, average="macro", labels=[0, 1, 2]) for p in pred]
        np.testing.assert_allclose(draws[0], expected, rtol=0, atol=1e-12)
    return draws.mean(axis=1)


def effect(diff):
    return {"delta": float(diff[0]), "interval": np.quantile(diff[1:], [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("results/diversity"))
    parser.add_argument("--fused", type=Path, default=Path("results/diversity-fused"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    state = read(args.state / "manifest.json")
    fused = read(args.fused / "manifest.json")
    folds = check_reference(state, fused)
    specs, source = panels(True)
    if describe(specs) != fused["panels"] or source != fused["av2_source"]:
        raise ValueError("Fusion inputs changed")
    design = state["design"]
    seeds = design["selection_seeds"]
    a = load_cells(args.state, "av2", seeds, folds)
    b = load_cells(args.fused, "av2_fused", seeds, folds)
    overlap = {str(n): [] for n in state["policy"]["budgets"]}
    jobs = []
    for i, row in enumerate(a):
        for j, cell in enumerate(row):
            ao, bo = cell["orders"], b[i][j]["orders"]
            for method in ("random", "diversity"):
                if ao[method] != bo[method]:
                    raise ValueError(f"Different {method} subsets")
            if cell["selection"]["pilot"] != b[i][j]["selection"]["pilot"]:
                raise ValueError("Different pilot rows")
            for n, counts in overlap.items():
                left, right = (set(o["diverse_hard"][: int(n)]) for o in (ao, bo))
                counts.append(len(left & right))
            jobs.append((i, j, ao["diverse_hard"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, j, results in pool.map(transfer_fit, jobs):
            for n, result in results.items():
                b[i][j]["results"][n].update(result)
    resampling = source_weights(
        [g for f in folds for g in f["groups"]], design["resamples"], design["bootstrap_seed"]
    )
    comparisons = {}
    for n, counts in overlap.items():
        comparisons[n] = {"mean_common_windows": mean(counts)}
        for h in CLASSES:
            truth = [x for f in folds for x in f["truth"][h]]

            def values(cells, method, n=n, h=h, truth=truth):
                return score(cells, n, method, state["config"]["seeds"], h, truth, resampling)

            sr, sd = values(a, "random"), values(a, "diverse_hard")
            fr, fd = values(b, "random"), values(b, "diverse_hard")
            transfer = values(b, "transfer")
            comparisons[n][h] = {
                "transfer_f1": float(transfer[0]),
                "fused_minus_state_random": effect(fr - sr),
                "fused_minus_state_same_mined": effect(transfer - sd),
                "change_pilot_only": effect(fd - transfer),
                "change_in_selection_gain": effect((fd - fr) - (sd - sr)),
            }
    write_report(
        args.fused / "transfer.json",
        {
            "protocol_sha256": sha256(Path("experiments/diversity_transfer_protocol.md")),
            "comparisons": comparisons,
            "fits": [
                {
                    str(seed): {n: b[i][j]["results"][n]["transfer"]["fits"] for n in overlap}
                    for i, seed in enumerate(seeds)
                }
                for j in range(len(folds))
            ],
        },
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
