"""Materialize local matched window IDs and the deduplicated front-image request list."""

import json
import tomllib
from dataclasses import asdict
from pathlib import Path

from driving.av2 import pair_logs, validation_blocks, windows_for
from driving.windows import WindowConfig

OUT = Path("data/processed/av2")


def main():
    cfg = tomllib.loads(Path("configs/av2.toml").read_text())
    settings = WindowConfig.from_config(tomllib.loads(Path("configs/local.toml").read_text()))
    pool = json.loads((OUT / "pool.json").read_text())
    evaluation = json.loads((OUT / "evaluation.json").read_text())
    source = json.loads(Path("data/raw/av2/split.json").read_text())
    if (
        list(pool) != source["pool"]
        or list(evaluation) != source["evaluation"]
        or pool.keys() & evaluation.keys()
    ):
        raise ValueError("AV2 split mismatch")
    pairs = pair_logs(pool, windows_for(pool, settings), cfg)
    train = {block[0].scene: pool[block[0].scene] for pair in pairs for block in pair}
    val = validation_blocks(evaluation, windows_for(evaluation, settings), train, cfg)
    records = pool | evaluation
    frames = {f"{log}/{r['ns']}": r for log, data in records.items() for r in data["series"]}
    jobs = {}
    for block in [b for pair in pairs for b in pair] + val:
        for w in block:
            for token in w.camera_tokens:
                row = frames[token]
                log, ns = token.split("/")
                jobs[token] = [log, ns + ".jpg", row["size"], row["etag"], cfg["camera"]]
    if len({job[3] for job in jobs.values()}) != len(jobs):
        raise ValueError("Duplicate image content")
    (OUT / "requests.json").write_text(json.dumps(list(jobs.values())) + "\n")
    (OUT / "design.json").write_text(
        json.dumps({"pairs": pairs, "validation": val}, default=asdict) + "\n"
    )
    print(
        len(pairs),
        "pairs",
        len(val),
        "validation logs",
        len(jobs),
        "images",
        sum(j[2] for j in jobs.values()),
        "bytes",
    )


if __name__ == "__main__":
    main()
