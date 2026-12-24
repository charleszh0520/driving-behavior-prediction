"""Pool out-of-fold decisions, retaining each selection seed and fitting seed separately."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from driving.diversity import METHODS, MINING
from driving.diversity_metrics import contrast, score_draws, source_weights
from driving.features import sha256
from driving.metrics import classification_metrics
from driving.state import CLASSES


def method_summary(cells, method, budget, fit_seeds):
    entries = [c["results"][budget][method] for row in cells for c in row]
    coverage = [e["coverage"] for e in entries]
    selection = [c["selection"] for row in cells for c in row]
    return {
        "scenes": mean(len(c["scenes"]) for c in coverage),
        "history_frames": mean(c["images"] for c in coverage),
        "adjacent_pairs": mean(c["adjacent_pairs"] for c in coverage),
        "fit_seconds": mean(e["fits"][s]["loop_seconds"] for e in entries for s in fit_seeds),
        "ranking_seconds": mean(s["ranking_seconds"][method] for s in selection),
        "pilot_seconds": mean(s["pilot_seconds"] for s in selection) if method in MINING else 0,
        "scoring_seconds": mean(s["scoring_seconds"] for s in selection) if method in MINING else 0,
    }


def fold_effects(cells, folds, budget, head, seeds):
    """Descriptive sensitivity check. The headline statistic still pools all folds."""
    effects = []
    for i, fold in enumerate(folds):
        truth = fold["truth"][head]
        means = {}
        for method in ("random", "diverse_hard"):
            predictions = (
                row[i]["results"][budget][method]["fits"][s]["predictions"][head]
                for row in cells
                for s in seeds
            )
            means[method] = mean(
                classification_metrics(truth, p, CLASSES[head])["macro_f1_supported"]
                for p in predictions
            )
        effects.append(means["diverse_hard"] - means["random"])
    return effects


def evaluate_head(cells, folds, budget, head, seeds, design, resampling):
    truth = [x for fold in folds for x in fold["truth"][head]]
    results, scores, details = {}, {}, {}
    labels = CLASSES[head]
    for method in METHODS:
        predictions = [
            [x for c in row for x in c["results"][budget][method]["fits"][s]["predictions"][head]]
            for row in cells
            for s in seeds
        ]
        metrics = [classification_metrics(truth, guesses, labels) for guesses in predictions]
        draws = score_draws(truth, predictions, *resampling)
        np.testing.assert_allclose(draws[0], [m["macro_f1_supported"] for m in metrics], atol=1e-12)
        results[method] = {
            "f1": float(draws[0].mean()),
            "fixed": mean(m["macro_f1_fixed"] for m in metrics),
            "recall": {
                label: mean(m["per_class"][label]["recall"] for m in metrics)
                for label in metrics[0]["supported_classes"]
            },
            "mean_confusion": np.mean([m["confusion"] for m in metrics], axis=0).tolist(),
        }
        scores[method] = draws
        details[method] = metrics
    comparisons = {
        method: contrast(scores["diverse_hard"], scores[method], len(seeds), design["min_wins"])
        for method in METHODS
        if method != "diverse_hard"
    }
    support = Counter(truth)
    return {
        "support": {label: support[i] for i, label in enumerate(labels)},
        "methods": results,
        "diverse_hard_minus": comparisons,
        "per_fold_deltas_vs_random": fold_effects(cells, folds, budget, head, seeds),
    }, details


def analyze(folder, panel, metadata):
    design = metadata["design"]
    folds = metadata["panels"][panel]["folds"]
    ids = [token for fold in folds for token in fold["valid_ids"]]
    groups = [g for fold in folds for g in fold["groups"]]
    if len(set(ids)) != len(ids) or len(ids) != len(groups):
        raise ValueError("Duplicate validation anchor or missing source")
    if panel != "dev" and any(set(f["train_ids"]) != set(ids) - set(f["valid_ids"]) for f in folds):
        raise ValueError("Incomplete out-of-fold partition")
    resampling = source_weights(groups, design["resamples"], design["bootstrap_seed"])
    cells = [
        [
            json.loads((folder / panel / f"fold-{i}-seed-{seed}.json").read_text())
            for i in range(len(folds))
        ]
        for seed in design["selection_seeds"]
    ]
    seeds = list(map(str, metadata["config"]["seeds"]))
    summary, details = {}, {}
    for budget in map(str, metadata["policy"]["budgets"]):
        results = {"cost_coverage": {m: method_summary(cells, m, budget, seeds) for m in METHODS}}
        details[budget] = {}
        for h in CLASSES:
            results[h], details[budget][h] = evaluate_head(
                cells, folds, budget, h, seeds, design, resampling
            )
            delta = results[h]["diverse_hard_minus"]["random"]
            print(
                panel,
                budget,
                h,
                "DAH - Random",
                round(delta["mean"], 5),
                delta["wins"],
                "wins",
                np.round(delta["interval"], 5),
            )
        summary[budget] = results
    stable = {
        h: all(v[h]["diverse_hard_minus"]["random"]["passed"] for v in summary.values())
        for h in CLASSES
    }
    (folder / panel / "per_run.json").write_text(json.dumps(details, allow_nan=False) + "\n")
    return {
        "windows": len(ids),
        "groups": len(set(groups)),
        "budgets": summary,
        "stable_by_head": stable,
        "stable": all(stable.values()),
        "peak_worker_rss_bytes": max(
            c.get("process_peak_rss_bytes", 0) for row in cells for c in row
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/diversity"))
    args = parser.parse_args()
    folder = args.output
    metadata = json.loads((folder / "manifest.json").read_text())
    if metadata["protocol_sha256"] != sha256(Path("experiments/diversity_protocol.md")):
        raise ValueError("Protocol changed")
    if "av2_fused" in metadata["panels"] and metadata["fused_protocol_sha256"] != sha256(
        Path("experiments/diversity_fused_protocol.md")
    ):
        raise ValueError("Fused protocol changed")
    summary = {name: analyze(folder, name, metadata) for name in metadata["panels"]}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
