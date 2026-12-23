"""Verify saved predictions and resample spatial clusters without training new models."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from driving.av2 import as_windows, distance_m, spatial_groups
from driving.factorial import effects, paired_intervals
from driving.features import sha256
from driving.state import CLASSES

DATA = Path("data/processed/av2")

OUT = Path("results/av2")


def main():
    report = json.loads((OUT / "metrics.json").read_text())
    assert report["source"]["design_sha256"] == sha256(DATA / "design.json")
    records = json.loads((DATA / "pool.json").read_text()) | json.loads(
        (DATA / "evaluation.json").read_text()
    )
    design = json.loads((DATA / "design.json").read_text())
    training = {
        w.anchor_token: w for p in design["pairs"] for block in p for w in as_windows(block)
    }
    valid = [w for b in design["validation"] for w in as_windows(b)]
    assert [w.anchor_token for w in valid] == report["validation_ids"]
    vt = {w.scene: records[w.scene] for w in valid}
    tt = {w.scene: records[w.scene] for w in training.values()}
    assert not vt.keys() & tt.keys()
    separation = min(distance_m(a, b) for a in vt.values() for b in tt.values())
    assert separation >= 100 and len(vt) == 32 and len(tt) == 24
    groups = spatial_groups(vt)
    routes = [replace(w, scene=groups[w.scene]) for w in valid]
    for draw in report["draws"]:
        hist = []
        for level in ["low", "high"]:
            chosen = [training[i] for i in draw[level]["ids"]]
            hist.append(Counter((tt[w.scene]["city"], w.longitudinal, w.lateral) for w in chosen))
            assert len({w.anchor_token for w in chosen}) == 48
            assert len({w.scene for w in chosen}) == {"low": 12, "high": 24}[level]
        assert hist[0] == hist[1]
    runs = report["runs"]
    assert {(r["draw"], r["seed"]) for r in runs} == {
        (i, s) for i in range(12) for s in (42, 43, 44)
    }
    assert len(runs) == 36
    for run in runs:
        for cell in run["conditions"].values():
            assert cell["updates"] == 390
            for h in CLASSES:
                y = [getattr(w, h) for w in valid]
                z = cell["predictions"][h]
                score = f1_score(y, z, average="macro", labels=[0, 1, 2], zero_division=0)
                saved = cell["metrics"][h]
                assert saved["confusion"] == confusion_matrix(y, z, labels=[0, 1, 2]).tolist()
                assert abs(saved["macro_f1_fixed"] - score) < 1e-12
                assert abs(saved["macro_f1_supported"] - score) < 1e-12
    result = {
        "min_separation_m": separation,
        "components": len(set(groups.values())),
        "cluster_bootstrap": paired_intervals(routes, runs),
        "heads": {},
    }
    for h in CLASSES:
        scores = {
            name: np.asarray(
                [run["conditions"][name]["metrics"][h]["macro_f1_fixed"] for run in runs]
            )
            for name in runs[0]["conditions"]
        }
        summary = {}
        for k, v in {**scores, **effects(scores)}.items():
            assert np.isclose(v.mean(), report["bootstrap"][h][k]["estimate"])
            seeds = {s: float(v[[r["seed"] == s for r in runs]].mean()) for s in (42, 43, 44)}
            draws = [float(v[[r["draw"] == i for r in runs]].mean()) for i in range(12)]
            summary[k] = {"seeds": seeds, "draws": draws}
            if k in scores:
                summary[k]["mean_recall"] = {
                    label: mean(
                        r["conditions"][k]["metrics"][h]["per_class"][label]["recall"] for r in runs
                    )
                    for label in CLASSES[h]
                }
        result["heads"][h] = summary
    (OUT / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Verified 432 head scores, matched histograms and spatial separation.",
        result["components"],
        "validation groups.",
    )


if __name__ == "__main__":
    main()
