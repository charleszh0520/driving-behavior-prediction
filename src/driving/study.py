"""Common reporting and checkpoint checks for the predeclared visual experiments."""

import json
import statistics
import sys
import tomllib
from pathlib import Path

import torch

from driving.dataset import DrivingDataset
from driving.evaluation import class_ids, evaluate, predict_logits
from driving.fusion import load_visual, save_visual
from driving.state import CLASSES
from driving.training import fit_visual


def settings() -> tuple[dict, dict]:
    study = tomllib.loads(Path("configs/visual.toml").read_text())
    base = tomllib.loads(Path(study.pop("baseline")).read_text())
    selection = study.pop("selection")
    if base["device"] != "cpu":
        raise ValueError("The mini comparison uses CPU")
    return {**base, **study}, selection


def write_report(path: Path, report: dict) -> None:
    if sys.platform == "darwin":
        import resource

        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def summarize(runs: list[dict], key: str = "dev") -> dict:
    summary = {}
    for head in CLASSES:
        summary[head] = {}
        for metric in ("accuracy", "macro_f1_supported", "macro_f1_fixed"):
            values = [r[key][head][metric] for r in runs]
            summary[head][metric] = {
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    return summary


def inventory(data: DrivingDataset) -> dict:
    return {
        h: {label: sum(getattr(w, h) == i for w in data.windows) for i, label in enumerate(names)}
        for h, names in CLASSES.items()
    }


def run_visual(
    train: DrivingDataset,
    dev: DrivingDataset,
    config: dict,
    seed: int,
    mode: str,
    source: dict,
    folder: Path,
    *,
    ablate: bool = False,
) -> dict:
    device = torch.device(config["device"])
    model, run = fit_visual(train, config, seed, device, mode)
    batch_size = config["batch_size"]
    path = folder / f"seed-{seed}" / f"{mode}.pt"
    anchors = [w.anchor_token for w in train.windows]
    metadata = {"seed": seed, "config": config, "source": source, "train_ids": anchors}
    save_visual(path, model, metadata)
    restored, info = load_visual(path, device)
    if info != metadata:
        raise ValueError("Checkpoint metadata changed")
    before = predict_logits(model, dev, batch_size)
    logits = predict_logits(restored, dev, batch_size)
    for h in CLASSES:
        torch.testing.assert_close(before[h], logits[h], rtol=0, atol=0)
    preds = class_ids(logits)
    run.update(
        parameters=sum(p.numel() for p in model.parameters()),
        train_ids=anchors,
        train=evaluate(train, class_ids(predict_logits(restored, train, batch_size))),
        dev=evaluate(dev, preds),
        reload_exact=True,
    )
    if ablate:
        masked = class_ids(predict_logits(restored, dev, batch_size, zero_vision=True))
        run["zero_vision"] = evaluate(dev, masked)
        run["changes"] = {
            h: sum(a != b for a, b in zip(preds[h], masked[h], strict=True)) for h in CLASSES
        }
    with path.with_suffix(".jsonl").open("w") as f:
        for i, w in enumerate(dev.windows):
            row = {"scene": w.scene, "anchor_token": w.anchor_token}
            for h, names in CLASSES.items():
                row[h] = {"true": names[getattr(w, h)], "predicted": names[preds[h][i]]}
                if ablate:
                    row[h]["zero_vision"] = names[masked[h][i]]
            f.write(json.dumps(row) + "\n")
    print(
        folder,
        seed,
        run["updates"],
        *(round(run["dev"][h]["macro_f1_supported"], 4) for h in CLASSES),
    )
    return run
