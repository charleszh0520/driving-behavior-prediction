"""Estimate the effect of doubling log coverage on the value of vision."""

import argparse
import hashlib
import json
import tomllib
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from driving.av2 import as_windows
from driving.dataset import DrivingDataset
from driving.evaluation import evaluate
from driving.factorial import matched_draws, paired_intervals
from driving.features import WEIGHTS, cache_key, encoder_spec, feature_table, load_encoder, sha256
from driving.robustness import blank, coverage, fit_predict
from driving.selection import training_epochs
from driving.state import CLASSES, majority_classes
from driving.study import inventory, settings, write_report

ROOT = Path("data/raw/av2")
DATA = Path("data/processed/av2")


def inputs(cfg):
    for line in Path("configs/av2.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256(Path(name)) != digest:
            raise ValueError(f"Frozen AV2 design changed: {name}")
    design = json.loads((DATA / "design.json").read_text())
    pairs = [[as_windows(b) for b in p] for p in design["pairs"]]
    validation = [w for b in design["validation"] for w in as_windows(b)]
    pool = [w for p in pairs for b in p for w in b]
    if (
        len(pairs) != len(cfg["joint_pairs"])
        or len(validation) != cfg["validation_logs"] * cfg["block_windows"]
    ):
        raise ValueError("Unexpected panel size")
    train_cities = {
        log: rec["city"] for log, rec in json.loads((DATA / "pool.json").read_text()).items()
    }
    for pair, label in zip(pairs, cfg["joint_pairs"], strict=True):
        if len({train_cities[w.scene] for b in pair for w in b}) != 1 or any(
            [w.longitudinal, w.lateral] != label for b in pair for w in b
        ):
            raise ValueError("Mismatch in city or labels")
    if {w.scene for w in pool} & {w.scene for w in validation}:
        raise ValueError("Shared evaluation log")
    if len({w.anchor_token for w in pool + validation}) != len(pool) + len(validation):
        raise ValueError("Repeated anchors")
    frames = {
        token: name
        for w in pool + validation
        for token, name in zip(w.camera_tokens, w.filenames, strict=True)
    }
    jobs = json.loads((DATA / "requests.json").read_text())
    if set(frames.values()) != {f"{log}/{name}" for log, name, *_ in jobs}:
        raise ValueError("Image inventory changed")
    for log, name, size, etag, camera in jobs:
        path = ROOT / log / name
        if (
            camera != cfg["camera"]
            or path.stat().st_size != size
            or hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != etag
        ):
            raise ValueError(f"Corrupt image {path}")
    spec = {**encoder_spec(WEIGHTS), "dataset": "AV2 Sensor train", "camera": cfg["camera"]}
    key = cache_key(spec, frames, ROOT)
    target = Path("data/features/av2") / f"front-{key}.npz"
    encode = load_encoder(WEIGHTS, ROOT) if not target.exists() else None
    table = feature_table(target, key, frames, encode)
    info = {
        "encoder": spec,
        "cache_key": key,
        "images": len(table),
        "design_sha256": sha256(DATA / "design.json"),
        "lock_sha256": sha256(Path("uv.lock")),
        "protocol_sha256": sha256(Path("experiments/av2_protocol.md")),
    }
    return pairs, DrivingDataset(validation, embeddings=table), info


def compare(pairs, valid, config, cfg):
    runs = []
    draws = []
    blank_valid = blank(valid)
    for i, groups in enumerate(matched_draws(pairs, cfg["draws"], cfg["draw_seed"])):
        observation = {}
        for level, windows in groups.items():
            if (
                len(windows) != 48
                or len({w.scene for w in windows}) != {"low": 12, "high": 24}[level]
            ):
                raise ValueError("Coverage or budget changed")
            train = DrivingDataset(windows, embeddings=valid.embeddings)
            observation[level] = {
                "ids": [w.anchor_token for w in windows],
                "coverage": coverage(train),
                "counts": inventory(train),
            }
        if (
            observation["low"]["coverage"]["label_pairs"]
            != observation["high"]["coverage"]["label_pairs"]
        ):
            raise ValueError("Unmatched class pairs")
        draws.append(observation)
        for seed in cfg["fit_seeds"]:
            conditions = {}
            for level, windows in groups.items():
                train = DrivingDataset(windows, embeddings=valid.embeddings)
                for model in ("state", "fused", "blank"):
                    if model == "blank":
                        _, run = fit_predict(blank(train), blank_valid, config, seed, "fused")
                    else:
                        _, run = fit_predict(train, valid, config, seed, model)
                    if run["updates"] != 390:
                        raise ValueError("Unexpected step count")
                    run["metrics"] = evaluate(valid, run["predictions"])
                    conditions[f"{level}_{model}"] = run
            runs.append({"draw": i, "seed": seed, "conditions": conditions})
        print(f"Completed draw {i + 1}", flush=True)
    frequency = [Counter(token for d in draws for token in d[k]["ids"]) for k in ("low", "high")]
    if frequency[0] != frequency[1] or set(frequency[0].values()) != {cfg["draws"] // 2}:
        raise ValueError("Unequal marginal inclusion")
    modes = majority_classes(DrivingDataset(groups["low"]))
    majority = evaluate(valid, {h: [modes[h]] * len(valid) for h in CLASSES})
    return {
        "draws": draws,
        "runs": runs,
        "majority": majority,
        "bootstrap": paired_intervals(valid.windows, runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/av2"))
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/av2.toml").read_text())
    config, policy = settings()
    config["epochs"] = training_epochs(48, config["batch_size"], policy["updates"])
    torch.set_num_threads(4)
    start = perf_counter()
    pairs, valid, source = inputs(cfg)
    prepared = perf_counter()
    torch.set_num_threads(1)
    report = compare(pairs, valid, config, cfg)
    report.update(
        source=source,
        experiment=cfg,
        config=config,
        validation=inventory(valid),
        validation_ids=[w.anchor_token for w in valid.windows],
        preparation_seconds=prepared - start,
        comparison_seconds=perf_counter() - prepared,
    )
    write_report(args.output / "metrics.json", report)
    print(json.dumps(report["bootstrap"], indent=2))


if __name__ == "__main__":
    main()
