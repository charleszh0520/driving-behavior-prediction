"""Audit selection geometry, matched budgets and pooled scores from saved predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
from analyze_av2_ablation import cells_for
from run_av2_ablation import DEFAULT, setup
from sklearn.metrics import confusion_matrix, f1_score

from driving.av2_ablation import ARMS, COMPARISONS, training_pool
from driving.robustness import coverage
from driving.selection import subset
from driving.state import CLASSES


def check_constraints(pool, cell, n):
    rows = pool.windows
    orders = cell["orders"]
    assert orders["scene"][: len(pool) // 24] == orders["both"][: len(pool) // 24]
    assert [rows[i].scene for i in orders["scene"]] == [rows[i].scene for i in orders["both"]]
    for arm in ("scene", "temporal", "both"):
        counts = Counter(rows[i].scene for i in orders[arm][:n])
        available = {i for i in range(len(rows)) if i not in orders[arm][:n]}
        logs = {r.scene for r in rows}
        frames = {t for i in orders[arm][:n] for t in rows[i].camera_tokens}
        filtered = 0
        for step, i in enumerate(orders[arm][n:], n + 1):
            scene = rows[i].scene
            if arm in ("scene", "both"):
                assert counts[scene] == min(counts[s] for s in logs if counts[s] < 24)
            if arm in ("temporal", "both"):
                gains = [
                    len(set(rows[k].camera_tokens) - frames)
                    for k in available
                    if arm == "temporal" or rows[k].scene == scene
                ]
                assert len(set(rows[i].camera_tokens) - frames) == max(gains)
                filtered += min(gains) != max(gains)
            frames.update(rows[i].camera_tokens)
            available.remove(i)
            counts[scene] += 1
            if str(step) in cell["results"]:
                assert filtered == cell["diagnostics"][str(step)][arm]["overlap"]


def audit_cell(pool, cell, size, seed, meta, audits):
    assert cell["pool_ids"] == [w.anchor_token for w in pool.windows]
    order = list(range(len(pool)))
    Random(seed).shuffle(order)
    policy = meta["policy"]
    n = policy["pilot_size"]
    info = cell["selection"]
    assert info["pilot"] == order[:n] and info["updates"] == policy["pilot_steps"]
    assert set(map(int, info["loss_by_index"])) == set(order[n:])
    assert len(pool) == 24 * size
    check_constraints(pool, cell, n)
    audits["pilots"] += 1
    for arm in ARMS:
        chosen = cell["orders"][arm]
        assert chosen[:n] == order[:n] and len(set(chosen)) == len(chosen) == max(policy["budgets"])
        for b in policy["budgets"]:
            entry = cell["results"][str(b)][arm]
            assert coverage(subset(pool, sorted(chosen[:b]))) == entry["coverage"]
            if "identical_to" in entry:
                parent = entry["identical_to"]
                assert set(chosen[:b]) == set(cell["orders"][parent][:b])
                assert entry["fits"] == cell["results"][str(b)][parent]["fits"]
            for fit in entry["fits"].values():
                assert fit["updates"] == policy["updates"]
                assert all(len(fit["predictions"][h]) == 768 for h in CLASSES)
                audits["model_comparisons"] += 1
                audits["trained"] += "identical_to" not in entry


def check_prior(folder, cell, panel, fold, seed, audits):
    prior = json.loads((folder / panel / f"fold-{fold}-seed-{seed}.json").read_text())
    assert cell["selection"]["loss_by_index"] == prior["selection"]["loss_by_index"]
    for arm, reference in (("both", "diverse_hard"), ("tournament", "tournament")):
        assert cell["orders"][arm][:96] == prior["orders"][reference]
        for b in ("48", "96"):
            for fit_seed, result in prior["results"][b][reference]["fits"].items():
                assert (
                    result["predictions"]
                    == cell["results"][b][arm]["fits"][fit_seed]["predictions"]
                )
                audits["matched_previous_fits"] += 1


def check_metrics(row, cells, meta, counts):
    b = str(row["budget"])
    for head in CLASSES:
        truth = [y for f in meta["folds"] for y in f["truth"][head]]
        values = {}
        for arm in ARMS:
            scores, matrices = [], []
            for group in cells:
                for fit in meta["config"]["seeds"]:
                    pred = [
                        p
                        for cell in group
                        for p in cell["results"][b][arm]["fits"][str(fit)]["predictions"][head]
                    ]
                    scores.append(f1_score(truth, pred, average="macro", labels=[0, 1, 2]))
                    matrices.append(confusion_matrix(truth, pred, labels=[0, 1, 2]))
                    counts["pooled_head_scores"] += 1
            saved = row[head]["methods"][arm]
            np.testing.assert_allclose(scores, saved["per_run_f1"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                np.mean(matrices, axis=0), saved["mean_confusion"], rtol=0, atol=1e-12
            )
            values[arm] = np.array(scores).reshape(len(cells), -1)
        for arm, ref in COMPARISONS:
            effect = values[arm] - values[ref]
            results = row[head]["contrasts"][f"{arm}_vs_{ref}"]
            np.testing.assert_allclose(effect.mean(1), results["selection_deltas"], atol=1e-12)
            np.testing.assert_allclose(effect.mean(0), results["fit_deltas"], atol=1e-12)
            assert int((effect.mean(1) > 1e-12).sum()) == results["wins"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check-prior", action="store_true")
    args = parser.parse_args()
    root = args.output
    splits, _, meta = setup()
    saved = json.loads((root / "manifest.json").read_text())
    assert {k: saved[k] for k in meta} == meta
    counts = Counter()
    summary = json.loads((root / "summary.json").read_text())["rows"]
    for size in meta["grid"]["pool_sizes"]:
        for mode in meta["grid"]["models"]:
            cells = cells_for(root, mode, size, meta)
            for j, (_, train, _) in enumerate(splits):
                freq = Counter()
                for i, seed in enumerate(meta["design"]["selection_seeds"]):
                    pool = training_pool(train, j, i, size, meta["grid"]["pool_seed"])
                    freq.update({w.scene for w in pool.windows})
                    cell = cells[i][j]
                    audit_cell(pool, cell, size, seed, meta, counts)
                    if args.check_prior and size == 96:
                        folder, panel = (
                            ("diversity", "av2")
                            if mode == "state"
                            else ("diversity-fused", "av2_fused")
                        )
                        check_prior(Path("results") / folder, cell, panel, j, seed, counts)
                assert len(freq) == 96 and set(freq.values()) == {size // 8}
            for row in summary:
                if row["model"] == mode and row["logs"] == size:
                    check_metrics(row, cells, meta, counts)
            print(mode, size, "verified", flush=True)
    assert counts["trained"] == json.loads((root / "runtime.json").read_text())["actual_fits"]
    assert counts["pooled_head_scores"] == 6480
    print(counts)
    (root / "audit.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
