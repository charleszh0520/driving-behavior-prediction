"""Validate the preregistered mini split using scene and log identities only."""

import json
import tomllib
from collections.abc import Iterable
from pathlib import Path

SPLITS = ("train", "dev", "test")


def validate_split(scenes: Iterable[dict], groups: dict[str, list[str]]) -> dict[str, str]:
    rows = list(scenes)
    by_name = {row["name"]: row for row in rows}
    if len(rows) != len(by_name):
        raise ValueError("Duplicate scene metadata")
    assignment: dict[str, str] = {}
    logs: dict[str, str] = {}
    for split in SPLITS:
        if not groups.get(split):
            raise ValueError(f"Empty split: {split}")
        for name in groups[split]:
            if name not in by_name or name in assignment:
                raise ValueError(f"Unknown or repeated scene: {name}")
            log = by_name[name]["log_token"]
            if logs.setdefault(log, split) != split:
                raise ValueError(f"Source log in multiple splits: {log}")
            assignment[name] = split
    if set(by_name) != set(assignment):
        raise ValueError("Unassigned scene")
    return assignment


def main() -> None:
    with Path("configs/mini_split.toml").open("rb") as stream:
        config = tomllib.load(stream)
    path = Path("data/raw/nuscenes") / config["version"] / "scene.json"
    scenes = json.loads(path.read_text())
    assignment = validate_split(scenes, config)
    for split in SPLITS:
        subset = [row for row in scenes if assignment[row["name"]] == split]
        count = sum(row["nbr_samples"] for row in subset)
        logs = {row["log_token"] for row in subset}
        print(f"{split}: {len(subset)} scenes, {len(logs)} source logs, {count} keyframes")


if __name__ == "__main__":
    main()
