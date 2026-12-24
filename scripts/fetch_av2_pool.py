"""Download the verified 2 Hz front histories of the 128 AV2 training pool logs."""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from fetch_av2 import BASE, PREFIX, ROOT

POOL = Path("data/processed/av2/pool.json")
CAMERA = "ring_front_center"


def image_inventory():
    config = tomllib.loads(Path("configs/diversity.toml").read_text())
    if hashlib.sha256(POOL.read_bytes()).hexdigest() != config["av2_pool_sha256"]:
        raise ValueError("Unexpected AV2 pool")
    table = json.loads(POOL.read_text())
    jobs = {}
    for log, rec in table.items():
        if not re.fullmatch("[a-f0-9-]{36}", log) or len(rec["series"]) != 32:
            raise ValueError("Unexpected source")
        # Anchors 4..27 observe frames 0..27. Frames 28..31 supply future poses only.
        for row in rec["series"][:-4]:
            name = f"{int(row['ns'])}.jpg"
            if not 0 < row["size"] <= 4_000_000 or not re.fullmatch("[a-f0-9]{32}", row["etag"]):
                raise ValueError("Unexpected camera entry")
            jobs[f"{log}/{name}"] = (row["size"], row["etag"])
    if len(jobs) != 3584 or len(set(jobs.values())) != len(jobs):
        raise ValueError("Missing or repeated frame content")
    return jobs


def matches(path, size, etag):
    return (
        path.is_file()
        and path.stat().st_size == size
        and hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() == etag
    )


def download(name, spec, base):
    path = ROOT / name
    if matches(path, *spec):
        return True
    log, frame = name.split("/")
    url = f"{base}{PREFIX}{log}/sensors/cameras/{CAMERA}/{frame}"
    tmp = path.with_suffix(".jpg.partial")
    if not matches(tmp, *spec):
        subprocess.run(
            [
                "curl",
                "-fs",
                "--max-time",
                "45",
                "--connect-timeout",
                "12",
                "--max-filesize",
                str(spec[0]),
                "-o",
                str(tmp),
                url,
            ],
            check=False,
        )
    if matches(tmp, *spec):
        tmp.replace(path)
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 25))
    args = parser.parse_args()
    jobs = image_inventory()
    start = perf_counter()
    remaining = [key for key, spec in jobs.items() if not matches(ROOT / key, *spec)]
    print("Missing", len(remaining), "of", len(jobs), flush=True)
    for base in [BASE, "https://argoverse.s3.us-east-1.amazonaws.com/", BASE]:
        if not remaining:
            break
        with ThreadPoolExecutor(args.workers) as pool:
            tasks = {pool.submit(download, key, jobs[key], base): key for key in remaining}
            remaining = []
            for i, future in enumerate(as_completed(tasks), 1):
                if not future.result():
                    remaining.append(tasks[future])
                if i % 100 == 0 or i == len(tasks):
                    print(
                        i,
                        "/",
                        len(tasks),
                        "pending retry",
                        len(remaining),
                        f"{perf_counter() - start:.1f}s",
                        flush=True,
                    )
    if remaining:
        raise SystemExit(f"{len(remaining)} incomplete images, first {remaining[0]}")
    print("Verified", len(jobs), "images", sum(v[0] for v in jobs.values()), "bytes")


if __name__ == "__main__":
    main()
