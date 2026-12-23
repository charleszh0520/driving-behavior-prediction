"""Independently recompute final scores from stored decisions, without model access."""

import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from driving.features import sha256
from driving.holdout import MANIFEST, SCENE_COUNTS, panel_paths
from driving.state import CLASSES


def check(saved, expected):
    if expected is None:
        assert saved is None
    else:
        assert isclose(saved, expected, abs_tol=1e-12)


def verify_head(rows, method, head, metrics):
    labels = list(CLASSES[head])
    actual = [r["true"][head] for r in rows]
    guessed = [r["predictions"][method][head] for r in rows]
    matrix = confusion_matrix(actual, guessed, labels=labels)
    assert matrix.sum() == metrics["n"] == len(rows)
    assert matrix.tolist() == metrics["confusion"]
    p, r, f, n = precision_recall_fscore_support(
        actual, guessed, labels=labels, average=None, zero_division=0
    )
    counted = matrix.sum(axis=0)
    for i, name in enumerate(labels):
        details = metrics["per_class"][name]
        assert details["support"] == n[i] and details["predicted"] == counted[i]
        check(details["precision"], p[i] if counted[i] else None)
        check(details["recall"], r[i] if n[i] else None)
        check(details["f1"], f[i] if n[i] + counted[i] else None)
    assert metrics["supported_classes"] == [name for i, name in enumerate(labels) if n[i]]
    check(metrics["accuracy"], accuracy_score(actual, guessed))
    check(metrics["macro_f1_supported"], np.mean(f[n > 0]))
    check(metrics["macro_f1_fixed"], np.mean(f))


def main():
    root = Path("results/final")
    report = json.loads((root / "metrics.json").read_text())
    rows = [json.loads(s) for s in (root / "predictions.jsonl").read_text().splitlines()]
    assert report["manifest_sha256"] == sha256(MANIFEST)
    assert len(rows) == len({r["anchor_token"] for r in rows}) == sum(SCENE_COUNTS.values())
    scenes = {s: [r for r in rows if r["scene"] == s] for s in SCENE_COUNTS}
    assert {s: len(rs) for s, rs in scenes.items()} == SCENE_COUNTS
    keys = {f"{name}/{seed}" for name, seed in panel_paths()}
    keys.update(["majority", "zero_vision/42", "zero_vision/43", "zero_vision/44"])
    assert all(row["predictions"].keys() == keys for row in rows)
    for name, group in report["models"].items():
        for run in group["runs"]:
            key = name if run["seed"] is None else f"{name}/{run['seed']}"
            keys.remove(key)
            for h in CLASSES:
                verify_head(rows, key, h, run["test"][h])
                for s, subset in scenes.items():
                    verify_head(subset, key, h, run["scenes"][s][h])
                    if name == "zero_vision":
                        full = f"fused/{run['seed']}"
                        changes = sum(
                            r["predictions"][key][h] != r["predictions"][full][h] for r in subset
                        )
                        assert run["scenes"][s]["changes"][h] == changes
        for h in CLASSES:
            for metric, stats in group["aggregate"][h].items():
                values = [run["test"][h][metric] for run in group["runs"]]
                check(stats["mean"], mean(values))
                check(stats["sample_sd"], stdev(values) if len(values) > 1 else None)
    assert not keys
    print("Verified 31 prediction sets, two heads, pooled and per scene.")


if __name__ == "__main__":
    main()
