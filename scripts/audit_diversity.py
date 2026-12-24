"""Replay selection and audit all pooled predictions against scikit-learn."""

import argparse
import json
import tomllib
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
from run_diversity import DESIGN, FUSED_PROTOCOL, PROTOCOL, describe, panels
from sklearn.metrics import confusion_matrix, f1_score

from driving.diversity import METHODS, paired_orders
from driving.features import sha256
from driving.robustness import coverage
from driving.selection import subset
from driving.state import CLASSES
from driving.study import settings


def verify_coverage(train, order, n):
    counts = Counter(w.scene for w in [train.windows[i] for i in order[:n]])
    frames = {t for i in order[:n] for t in train.windows[i].camera_tokens}
    candidates = {}
    for i, w in enumerate(train.windows):
        if i not in order[:n]:
            candidates.setdefault(w.scene, {})[i] = set(w.camera_tokens)
    for index in order[n:]:
        scene = train.windows[index].scene
        assert counts[scene] == min(counts[s] for s in candidates)
        options = candidates[scene]
        gain = len(options[index] - frames)
        assert gain == max(len(allowed - frames) for allowed in options.values())
        counts[scene] += 1
        frames.update(options.pop(index))
        if not options:
            del candidates[scene]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/diversity"))
    folder = parser.parse_args().output
    meta = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    config, policy = settings()
    fused = "av2_fused" in meta["panels"]
    specs, source = panels(fused)
    design = tomllib.loads(DESIGN.read_text())
    assert meta["design"] == design and meta["protocol_sha256"] == sha256(PROTOCOL)
    assert meta["panels"] == describe(specs) and meta["lock_sha256"] == sha256(Path("uv.lock"))
    if fused:
        assert meta["fused_protocol_sha256"] == sha256(FUSED_PROTOCOL)
    assert meta["av2_source" if fused else "mini_source"] == json.loads(json.dumps(source))
    assert meta["config"] == config and meta["policy"] == {**policy, "methods": list(METHODS)}
    audits = Counter()
    for panel, (splits, _, mode) in specs.items():
        details = json.loads((folder / panel / "per_run.json").read_text())
        data = {}
        for seed in design["selection_seeds"]:
            for i, (_, train, _) in enumerate(splits):
                cell = json.loads((folder / panel / f"fold-{i}-seed-{seed}.json").read_text())
                data[seed, i] = cell["results"]
                orders, info = paired_orders(train, config, policy, seed, mode)
                assert cell["orders"] == orders and info["pilot"] == cell["selection"]["pilot"]
                assert {str(k): v for k, v in info["loss_by_index"].items()} == cell["selection"][
                    "loss_by_index"
                ]
                audits["pilots"] += 1
                n = policy["pilot_size"]
                shuffled = list(range(len(train)))
                Random(seed).shuffle(shuffled)
                assert orders["random"] == shuffled[: max(policy["budgets"])]
                assert set(info["loss_by_index"]) == set(shuffled[n:])
                for method, order in orders.items():
                    assert order[:n] == shuffled[:n]
                    assert len(order) == len(set(order)) == max(policy["budgets"])
                    if method in ("diversity", "diverse_hard"):
                        verify_coverage(train, order, n)
                    for b in policy["budgets"]:
                        result = cell["results"][str(b)][method]
                        assert coverage(subset(train, sorted(order[:b]))) == result["coverage"]
                        assert set(result["fits"]) == set(map(str, config["seeds"]))
                        for fit in result["fits"].values():
                            assert fit["updates"] == policy["updates"]
                            assert all(
                                len(fit["predictions"][h]) == len(splits[i][2]) for h in CLASSES
                            )
                            audits["final_fits"] += 1
        for h in CLASSES:
            y = [getattr(w, h) for _, _, valid in splits for w in valid.windows]
            for budget, result in summary[panel]["budgets"].items():
                values = {}
                for method in METHODS:
                    saved = details[budget][h][method]
                    scores = []
                    for seed in design["selection_seeds"]:
                        for fit in config["seeds"]:
                            guesses = [
                                x
                                for i in range(len(splits))
                                for x in data[seed, i][budget][method]["fits"][str(fit)][
                                    "predictions"
                                ][h]
                            ]
                            row = saved[len(scores)]
                            cm = confusion_matrix(y, guesses, labels=[0, 1, 2])
                            assert cm.tolist() == row["confusion"]
                            score = f1_score(
                                y, guesses, labels=np.unique(y), average="macro", zero_division=0
                            )
                            assert abs(score - row["macro_f1_supported"]) < 1e-12
                            scores.append(score)
                            audits["pooled_head_scores"] += 1
                    values[method] = np.array(scores).reshape(-1, len(config["seeds"]))
                    assert abs(np.mean(scores) - result[h]["methods"][method]["f1"]) < 1e-12
                delta = values["diverse_hard"] - values["random"]
                reference = result[h]["diverse_hard_minus"]["random"]
                np.testing.assert_allclose(delta.mean(1), reference["selection_deltas"], atol=1e-12)
                np.testing.assert_allclose(delta.mean(0), reference["fit_deltas"], atol=1e-12)
        print(panel, "verified", flush=True)
    (folder / "audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    print(audits)


if __name__ == "__main__":
    main()
