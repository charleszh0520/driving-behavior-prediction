"""Write train/dev data, audit all split boundaries and leave holdout labels untouched."""

import json
import tomllib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from nuscenes.nuscenes import NuScenes

from driving.dataset import DrivingDataset, make_loader
from driving.splits import SPLITS, validate_split
from driving.trajectory import Observation, read_scene
from driving.windows import (
    LATERAL,
    LONGITUDINAL,
    STATE_COLUMNS,
    Window,
    WindowConfig,
    build_window,
    valid_anchors,
)


def check_identities(scenes: dict[str, list[Observation]]) -> None:
    """Check the entire raw frame inventory, including future label support."""
    seen = set()
    for name, rows in scenes.items():
        for row in rows:
            if row.scene != name:
                raise ValueError("Observation assigned to the wrong scene")
            for field in ("sample_token", "camera_token", "pose_token", "filename"):
                key = (field, getattr(row, field))
                if key in seen:
                    raise ValueError(f"Repeated {field} in raw inventory")
                seen.add(key)


def counts(windows: list[Window]) -> dict:
    def by_class(field: str, labels: tuple[str, ...]) -> dict[str, int]:
        values = Counter(getattr(w, field) for w in windows)
        return {name: values[i] for i, name in enumerate(labels)}

    return {
        "longitudinal": by_class("longitudinal", LONGITUDINAL),
        "lateral": by_class("lateral", LATERAL),
    }


def main() -> None:
    config = tomllib.loads(Path("configs/local.toml").read_text())
    groups = tomllib.loads(Path("configs/mini_split.toml").read_text())
    if config["dataset"] != groups["version"]:
        raise ValueError("Wrong split manifest for this dataset")
    cfg = WindowConfig.from_config(config)
    db = NuScenes(version=config["dataset"], dataroot="data/raw/nuscenes", verbose=False)
    assignment = validate_split(db.scene, groups)
    scenes = {s["name"]: read_scene(db, s, config["camera"]) for s in db.scene}
    check_identities(scenes)
    out = Path("data/processed") / config["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": config["dataset"],
        "camera": config["camera"],
        "seed": config["seed"],
        "settings": asdict(cfg),
        "state_columns": STATE_COLUMNS,
        "splits": {},
    }
    for split in SPLITS:
        examples = []
        per_scene = {}
        candidates = 0
        durations = []
        for name in groups[split]:
            if assignment[name] != split:
                raise ValueError("Split assignment changed")
            rows = scenes[name]
            k = cfg.steps_per_side
            candidates += max(0, len(rows) - 2 * k)
            anchors = list(valid_anchors(rows, cfg))
            per_scene[name] = {"windows": len(anchors)}
            durations.extend(
                (
                    (rows[i].camera_us - rows[i - k].camera_us) / 1e6,
                    (rows[i + k].camera_us - rows[i].camera_us) / 1e6,
                )
                for i in anchors
            )
            if split != "test":
                windows = [build_window(rows, i, cfg) for i in anchors]
                examples.extend(windows)
                per_scene[name].update(counts(windows))
        if not durations:
            raise ValueError(f"No eligible windows in {split}")
        history, future = zip(*durations, strict=True)
        summary = {
            "windows": len(durations),
            "excluded_for_timing": candidates - len(durations),
            "history_s": [min(history), max(history)],
            "future_s": [min(future), max(future)],
            "scenes": per_scene,
        }
        report["splits"][split] = summary
        if split == "test":
            print(f"test: {len(durations)} eligible windows, labels withheld")
            continue
        path = out / f"{split}.jsonl"
        with path.open("w") as stream:
            for window in examples:
                stream.write(json.dumps(asdict(window), allow_nan=False) + "\n")
        summary.update(counts(examples))
        dataset = DrivingDataset.from_jsonl(path)
        if dataset.windows != examples:
            raise ValueError("Window serialization mismatch")
        loader = make_loader(dataset, batch_size=8, shuffle=(split == "train"), seed=config["seed"])
        batch = next(iter(loader))
        print(split, len(dataset), counts(examples), {k: list(x.shape) for k, x in batch.items()})
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
