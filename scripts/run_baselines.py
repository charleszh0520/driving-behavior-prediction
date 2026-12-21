"""Run fixed-budget driving baselines on mini. Never read test examples."""

import argparse
import hashlib
import json
import statistics
import tomllib
from dataclasses import asdict
from pathlib import Path

import torch

from driving.dataset import DrivingDataset
from driving.evaluation import class_ids, evaluate, predict_logits
from driving.runtime import resolve_device
from driving.state import CLASSES, load_checkpoint, majority_classes, save_checkpoint
from driving.training import fit_state, tiny_subset
from driving.windows import STATE_COLUMNS, WindowConfig


def write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def read_inputs() -> tuple[DrivingDataset, DrivingDataset, dict]:
    local = tomllib.loads(Path("configs/local.toml").read_text())
    split = tomllib.loads(Path("configs/mini_split.toml").read_text())
    root = Path("data/processed") / local["dataset"]
    report = json.loads((root / "report.json").read_text())
    if (
        report["dataset"] != split["version"]
        or report["camera"] != local["camera"]
        or report["settings"] != asdict(WindowConfig.from_config(local))
        or report["state_columns"] != list(STATE_COLUMNS)
    ):
        raise ValueError("Rebuild windows for the current data and feature configuration")
    hashes = {}
    datasets = {}
    for name in ("train", "dev"):
        path = root / f"{name}.jsonl"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = DrivingDataset.from_jsonl(path)
        if len(data) != report["splits"][name]["windows"] or {w.scene for w in data.windows} != set(
            split[name]
        ):
            raise ValueError(f"Unexpected {name} inventory")
        datasets[name] = data
    train, dev = datasets["train"], datasets["dev"]
    if {w.scene for w in train.windows} & {w.scene for w in dev.windows}:
        raise ValueError("Shared scenes")
    if {c for w in train.windows for c in w.camera_tokens} & {
        c for w in dev.windows for c in w.camera_tokens
    }:
        raise ValueError("Shared input frame")
    return (
        train,
        dev,
        {
            "dataset": local["dataset"],
            "split": split,
            "settings": report["settings"],
            "data_sha256": hashes,
            "torch": str(torch.__version__),
            "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        },
    )


def overfit_check(train: DrivingDataset, config: dict, device: torch.device) -> dict:
    check = config["overfit"]
    seed = config["seeds"][0]
    tiny = tiny_subset(train, check["examples"], seed)
    diagnostic = {**config, **check, "batch_size": len(tiny), "weight_decay": 0.0}
    model, run = fit_state(tiny, diagnostic, seed, device)
    predictions = class_ids(predict_logits(model, tiny, len(tiny)))
    scores = evaluate(tiny, predictions)
    if not all(scores[h]["accuracy"] == 1.0 for h in CLASSES):
        raise RuntimeError("The model failed to memorize the tiny training subset")
    return {
        "seed": seed,
        "sample_ids": [w.anchor_token for w in tiny.windows],
        "initial_loss": run["loss_by_epoch"][0],
        "last_loss": run["loss_by_epoch"][-1],
        "updates": run["updates"],
        "training_accuracy": {h: scores[h]["accuracy"] for h in CLASSES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baselines.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/baselines"))
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    if len(set(config["seeds"])) != len(config["seeds"]) or not config["seeds"]:
        parser.error("Provide unique seeds")
    device = resolve_device(config["device"])
    torch.set_num_threads(1)
    train, dev, source = read_inputs()
    results = {
        "source": source,
        "config": config,
        "device": str(device),
        "train_n": len(train),
        "dev_n": len(dev),
    }
    modes = majority_classes(train)
    majority = {h: [c] * len(dev) for h, c in modes.items()}
    results["majority"] = {"classes": modes, "dev": evaluate(dev, majority)}
    results["overfit"] = overfit_check(train, config, device)
    print("Tiny training subset:", results["overfit"]["training_accuracy"])
    results["runs"] = []
    for seed in config["seeds"]:
        model, run = fit_state(train, config, seed, device)
        before = predict_logits(model, dev, config["batch_size"])
        path = args.output / f"seed-{seed}" / "state.pt"
        save_checkpoint(path, model, {"seed": seed, "config": config, "source": source})
        restored, _ = load_checkpoint(path, device)
        after = predict_logits(restored, dev, config["batch_size"])
        for h in CLASSES:
            torch.testing.assert_close(before[h], after[h], atol=0, rtol=0)
        predictions = class_ids(after)
        run["reload_exact"] = True
        run["train"] = evaluate(
            train, class_ids(predict_logits(restored, train, config["batch_size"]))
        )
        run["dev"] = evaluate(dev, predictions)
        run["parameters"] = sum(p.numel() for p in restored.parameters())
        results["runs"].append(run)
        with (path.parent / "dev_predictions.jsonl").open("w") as stream:
            for i, w in enumerate(dev.windows):
                record = {"scene": w.scene, "anchor_token": w.anchor_token}
                for h, names in CLASSES.items():
                    record[h] = {
                        "true": names[getattr(w, h)],
                        "predicted": names[predictions[h][i]],
                        "majority": names[modes[h]],
                    }
                stream.write(json.dumps(record) + "\n")
        print(
            f"Seed {seed}, {run['updates']} steps, {run['loop_seconds']:.3f} s, dev macro-F1",
            {h: round(run["dev"][h]["macro_f1_supported"], 4) for h in CLASSES},
        )
    results["aggregate"] = {}
    for h in CLASSES:
        results["aggregate"][h] = {}
        for metric in ("accuracy", "macro_f1_supported", "macro_f1_fixed"):
            values = [run["dev"][h][metric] for run in results["runs"]]
            results["aggregate"][h][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    write_json(args.output / "metrics.json", results)


if __name__ == "__main__":
    main()
