"""Fetch a deterministic slice of the public Argoverse 2 Sensor train split."""

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path("data/raw/av2")
BASE = "https://argoverse.s3.amazonaws.com/"
PREFIX = "datasets/av2/sensor/train/"


def get(url, path, limit, etag=None):
    def valid(p):
        if not p.is_file() or not 0 < p.stat().st_size <= limit:
            return False
        if etag is None:
            return True
        return (
            p.stat().st_size == limit
            and hashlib.md5(p.read_bytes(), usedforsecurity=False).hexdigest() == etag
        )

    if valid(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if etag and tmp.exists() and 0 < tmp.stat().st_size < limit:
        while tmp.stat().st_size < limit:
            start = tmp.stat().st_size
            end = min(start + 16384, limit) - 1
            chunk = subprocess.check_output(
                [
                    "curl",
                    "-fsS",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    "--max-time",
                    "25",
                    "--range",
                    f"{start}-{end}",
                    "--max-filesize",
                    str(end - start + 1),
                    url.replace(
                        "argoverse.s3.amazonaws.com", "argoverse.s3.us-east-1.amazonaws.com"
                    ),
                ]
            )
            if len(chunk) != end - start + 1:
                raise ValueError("Incomplete camera image range")
            with tmp.open("ab") as f:
                f.write(chunk)
        if valid(tmp):
            tmp.replace(path)
            return
    subprocess.run(
        [
            "curl",
            "-fsS",
            "--retry",
            "3",
            "--retry-all-errors",
            "--connect-timeout",
            "20",
            "--max-time",
            "120",
            "--max-filesize",
            str(limit),
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    if not valid(tmp):
        raise ValueError(f"Incorrect size or ETag for {path}")
    tmp.replace(path)


def listing(prefix, path, delimiter=False):
    url = f"{BASE}?list-type=2&prefix={prefix}" + ("&delimiter=/" if delimiter else "")
    get(url, path, 1_000_000)
    xml = ElementTree.parse(path).getroot()
    if xml.findtext("{*}Prefix") != prefix or xml.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Invalid listing for {prefix}")
    return xml


def split_logs(cfg):
    xml = listing(PREFIX, ROOT / "train.xml", True)
    ids = [p.text.rstrip("/").split("/")[-1] for p in xml.findall("{*}CommonPrefixes/{*}Prefix")]
    if (
        len(set(ids)) != 700
        or len(ids) != 700
        or any(not re.fullmatch("[0-9a-f-]{36}", s) for s in ids)
    ):
        raise ValueError("Unexpected AV2 train listing")
    ids.sort(key=lambda s: hashlib.sha256((cfg["salt"] + s).encode()).digest())
    n = cfg["train_pool"]
    return {"pool": ids[:n], "evaluation": ids[n : n + cfg["evaluation"]]}


def index_log(log, camera):
    prefix = PREFIX + log + "/"
    folder = ROOT / log
    poses = "city_SE3_egovehicle.feather"
    get(BASE + prefix + poses, folder / poses, 2_000_000)
    listing(prefix + f"sensors/cameras/{camera}/", folder / "frames.xml")
    listing(prefix + "map/", folder / "map.xml")


def image_job(job):
    log, name, size, etag, camera = job
    if not re.fullmatch("[0-9a-f-]{36}", log) or not re.fullmatch(r"[0-9]+\.jpg", name):
        raise ValueError("Bad camera key")
    if not 0 < size <= 4_000_000:
        raise ValueError("Unexpected image size")
    get(f"{BASE}{PREFIX}{log}/sensors/cameras/{camera}/{name}", ROOT / log / name, size, etag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/av2.toml").read_text())
    groups = split_logs(cfg)
    logs = groups["pool"] + groups["evaluation"]
    camera = cfg["camera"]
    if args.images:
        jobs = json.loads(Path("data/processed/av2/requests.json").read_text())
        if any(j[0] not in logs or j[4] != camera for j in jobs) or len(jobs) > 6000:
            raise ValueError("Unexpected image request")
        work = image_job
    else:
        (ROOT / "split.json").write_text(json.dumps(groups, indent=2) + "\n")
        jobs = logs

        def work(log):
            index_log(log, camera)

    print(f"Fetching {len(jobs)} tasks", flush=True)
    with ThreadPoolExecutor(max_workers=min(12, args.workers)) as pool:
        for i, _ in enumerate(pool.map(work, jobs), 1):
            if i % 25 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
