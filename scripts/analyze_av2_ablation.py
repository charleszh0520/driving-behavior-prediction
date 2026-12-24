"""Pool paired AV2 decisions and compute pointwise and simultaneous intervals."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from run_av2_ablation import DEFAULT, PLAN, path_for

from driving.av2_ablation import ARMS, COMPARISONS
from driving.diversity_metrics import contrast, score_draws, source_weights
from driving.features import sha256
from driving.metrics import classification_metrics
from driving.state import CLASSES


def cells_for(root, model, size, meta):
    return [
        [
            json.loads(path_for(root, model, size, fold, seed).read_text())
            for fold in range(len(meta["folds"]))
        ]
        for seed in meta["design"]["selection_seeds"]
    ]


def simultaneous(primary):
    """Studentize source-paired deviations using the same scale for all draws per cell."""
    draws = np.array([series for _, series in primary])
    scale = draws[:, 1:].std(axis=1, ddof=1)
    centered = np.abs(draws[:, 1:] - draws[:, :1])
    standardized = np.divide(
        centered, scale[:, None], out=np.zeros_like(centered), where=scale[:, None] > 0
    )
    cutoff = float(np.quantile(standardized.max(axis=0), 0.95))
    for (result, series), sd in zip(primary, scale, strict=True):
        lo, hi = series[0] - cutoff * sd, series[0] + cutoff * sd
        result["simultaneous_interval"] = [float(lo), float(hi)]
        result["passes_both_checks"] = bool(result["passed"] and lo > 0)
    return cutoff


def summarize_selection(cells, budget):
    flat = [c for row in cells for c in row]
    diag = [c["diagnostics"][budget] for c in flat]
    summary = {}
    for arm in ARMS:
        entries = [c["results"][budget][arm] for c in flat]
        coverage = [entry["coverage"] for entry in entries]
        summary[arm] = {
            "logs": mean(len(c["scenes"]) for c in coverage),
            "adjacent_pairs": mean(c["adjacent_pairs"] for c in coverage),
            "distinct_frames": mean(c["images"] for c in coverage),
            "training_seconds": mean(
                f["loop_seconds"] for e in entries for f in e["fits"].values()
            ),
            "rank_seconds": mean(c["selection"]["ranking_seconds"][arm] for c in flat),
            "quota_active": mean(x.get(arm, {}).get("quota", 0) for x in diag),
            "overlap_active": mean(x.get(arm, {}).get("overlap", 0) for x in diag),
            "single_candidate": mean(x.get(arm, {}).get("singleton", 0) for x in diag),
        }
    summary["paired"] = {
        key: {metric: mean(x[key][metric] for x in diag) for metric in diag[0][key]}
        for key in diag[0]
        if "_vs_" in key
    }
    return summary


def analyze_head(cells, head, budget, meta, resampling, primary):
    fit_seeds = meta["config"]["seeds"]
    truth = [x for f in meta["folds"] for x in f["truth"][head]]
    if set(truth) != {0, 1, 2}:
        raise ValueError("Changed AV2 class support")
    scores, methods = {}, {}
    for arm in ARMS:
        preds = [
            [
                x
                for c in row
                for x in c["results"][budget][arm]["fits"][str(seed)]["predictions"][head]
            ]
            for row in cells
            for seed in fit_seeds
        ]
        scores[arm] = score_draws(truth, preds, *resampling)
        metrics = [classification_metrics(truth, v, CLASSES[head]) for v in preds]
        np.testing.assert_allclose(
            scores[arm][0], [v["macro_f1_fixed"] for v in metrics], rtol=0, atol=1e-12
        )
        methods[arm] = {
            "f1": float(scores[arm][0].mean()),
            "per_run_f1": scores[arm][0].tolist(),
            "mean_confusion": np.mean([m["confusion"] for m in metrics], axis=0).tolist(),
            "recall": {
                label: mean(m["per_class"][label]["recall"] for m in metrics)
                for label in CLASSES[head]
            },
        }
    contrasts = {}
    for arm, ref in COMPARISONS:
        paired = contrast(scores[arm], scores[ref], len(fit_seeds), meta["design"]["min_wins"])
        contrasts[f"{arm}_vs_{ref}"] = paired
        if ref == "tournament" and arm in ("scene", "temporal"):
            primary.append((paired, (scores[arm] - scores[ref]).mean(axis=1)))
    return {"methods": methods, "contrasts": contrasts}


def export_csv(folder, rows):
    with (folder / "contrasts.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "logs",
                "budget",
                "head",
                "arm",
                "reference",
                "f1",
                "ref_f1",
                "delta",
                "wins_of_12",
                "lower_95",
                "upper_95",
                "seed42",
                "seed43",
                "seed44",
                "passed",
                "family_lower",
                "family_upper",
                "passes_both_checks",
            ]
        )
        for row in rows:
            for head in CLASSES:
                result = row[head]
                for a, b in COMPARISONS:
                    d = result["contrasts"][f"{a}_vs_{b}"]
                    writer.writerow(
                        [
                            row["model"],
                            row["logs"],
                            row["budget"],
                            head,
                            a,
                            b,
                            result["methods"][a]["f1"],
                            result["methods"][b]["f1"],
                            d["mean"],
                            d["wins"],
                            *d["interval"],
                            *d["fit_deltas"],
                            d["passed"],
                            *d.get("simultaneous_interval", ["", ""]),
                            d.get("passes_both_checks", ""),
                        ]
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    root = parser.parse_args().output
    meta = json.loads((root / "manifest.json").read_text())
    if meta["protocol_sha256"] != sha256(PLAN):
        raise ValueError("Study protocol changed")
    cfg = meta["design"]
    groups = [g for block in meta["folds"] for g in block["groups"]]
    ids = [t for block in meta["folds"] for t in block["valid_ids"]]
    if len(set(ids)) != len(ids) or len(ids) != 3072 or len(set(groups)) != 83:
        raise ValueError("Unexpected held-out rows")
    resampling = source_weights(groups, cfg["resamples"], cfg["bootstrap_seed"])
    rows, primary = [], []
    for model in meta["grid"]["models"]:
        for size in meta["grid"]["pool_sizes"]:
            cells = cells_for(root, model, size, meta)
            for budget in meta["grid"]["budgets"]:
                row = {
                    "model": model,
                    "logs": size,
                    "budget": budget,
                    "coverage": summarize_selection(cells, str(budget)),
                }
                for head in CLASSES:
                    row[head] = analyze_head(cells, head, str(budget), meta, resampling, primary)
                rows.append(row)
            print(model, size, "pooled", flush=True)
    if len(primary) != 72:
        raise ValueError("Expected the full primary comparison family")
    cutoff = simultaneous(primary)
    (root / "summary.json").write_text(
        json.dumps({"cutoff": cutoff, "rows": rows}, indent=2, allow_nan=False) + "\n"
    )
    export_csv(root, rows)
    print("Simultaneous critical value", cutoff)


if __name__ == "__main__":
    main()
