"""Read and validate the two development-stage splits shared by all experiments."""

import hashlib
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import torch

from driving.dataset import DrivingDataset
from driving.windows import STATE_COLUMNS, WindowConfig


def read_inputs() -> tuple[DrivingDataset, DrivingDataset, dict]:
    local = tomllib.loads(Path("configs/local.toml").read_text())
    split = tomllib.loads(Path("configs/mini_split.toml").read_text())
    root = Path("data/processed") / local["dataset"]
    report = json.loads((root / "report.json").read_text())
    if (
        local["dataset"] != split["version"]
        or report["dataset"] != split["version"]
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
