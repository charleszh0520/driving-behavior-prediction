# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow==21.0.0"]
# ///
"""Convert local Feather poses to a compact camera-aligned table without moving the ML lock."""

import json
import re
import tomllib
from pathlib import Path
from xml.etree import ElementTree

from pyarrow import feather


def inspect(folder, step):
    names = [p.text for p in ElementTree.parse(folder / "map.xml").findall("{*}Contents/{*}Key")]
    (city,) = [m.group(1) for s in names if (m := re.search(r"____([A-Z]+)\.npy$", s))]
    poses = feather.read_table(folder / "city_SE3_egovehicle.feather").to_pydict()
    index = {v: i for i, v in enumerate(poses["timestamp_ns"])}
    if len(index) != len(poses["timestamp_ns"]):
        raise ValueError("Duplicate pose")
    frames = {
        int(Path(p.findtext("{*}Key")).stem): p
        for p in ElementTree.parse(folder / "frames.xml").findall("{*}Contents")
    }
    times = sorted(frames)
    series = []
    for t in range(times[0], times[-1] + 1, step):
        key = min(times, key=lambda k: abs(k - t))
        if abs(key - t) > step // 10 or key not in index:
            continue
        item = frames[key]
        i = index[key]
        series.append(
            {
                "ns": key,
                "xyz": [poses[c + "_m"][i] for c in ("tx", "ty", "tz")],
                "rotation": [poses[c][i] for c in ("qw", "qx", "qy", "qz")],
                "size": int(item.findtext("{*}Size")),
                "etag": item.findtext("{*}ETag").strip('"'),
            }
        )
    return {"city": city, "series": series}


def main():
    root = Path("data/raw/av2")
    out = Path("data/processed/av2")
    out.mkdir(exist_ok=True, parents=True)
    splits = json.loads((root / "split.json").read_text())
    cfg = tomllib.loads(Path("configs/av2.toml").read_text())
    for split, logs in splits.items():
        table = {log: inspect(root / log, cfg["period_ms"] * 1_000_000) for log in logs}
        (out / f"{split}.json").write_text(json.dumps(table, allow_nan=False) + "\n")
        print(split, len(table))


if __name__ == "__main__":
    main()
