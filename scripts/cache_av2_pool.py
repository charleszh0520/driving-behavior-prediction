"""Verify all AV2 pool JPEGs and cache their frozen vectors, resuming by log."""

import argparse
import json
from time import monotonic, sleep

import torch
from fetch_av2_pool import ROOT, image_inventory, matches

from driving.av2_features import CACHE, TABLE, cache_id, camera_spec, vector_digest
from driving.features import WEIGHTS, feature_table, load_encoder, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=0, help="Wait for concurrent downloads")
    parser.add_argument("--verify", action="store_true", help="Re-encode one frame from every log")
    args = parser.parse_args()
    torch.set_num_threads(4)
    jobs = image_inventory()
    records = json.loads(TABLE.read_text())
    spec = camera_spec()
    remaining = dict(records)
    digests = {}
    probes = []
    encode = None
    start = monotonic()
    while remaining:
        before = len(remaining)
        for log, rec in list(remaining.items()):
            key, frames = cache_id(spec, log, rec)
            if not all((ROOT / path).is_file() for path in frames.values()):
                continue
            if any(not matches(ROOT / path, *jobs[path]) for path in frames.values()):
                raise ValueError(f"Corrupt JPEG in {log}")
            path = CACHE / f"{key}.npz"
            if encode is None and (not path.exists() or args.verify):
                encode = load_encoder(WEIGHTS, ROOT)
            vectors = feature_table(path, key, frames, encode, batch_size=14)
            digests[log] = vector_digest(vectors)
            token = sorted(frames)[len(digests) % len(frames)]
            probes.append((frames[token], vectors[token]))
            del remaining[log]
            if len(digests) % 8 == 0:
                print(
                    f"Encoded {len(digests)}/{len(records)} logs in {monotonic() - start:.1f}s",
                    flush=True,
                )
        if before == len(remaining):
            if monotonic() - start >= args.wait_seconds:
                raise SystemExit(
                    f"Waiting for {before} incomplete logs. Finish the download and retry."
                )
            sleep(3)
    if args.verify:
        error = 0
        for i in range(0, len(probes), 8):
            batch = probes[i : i + 8]
            actual = encode([path for path, _ in batch])
            expected = torch.stack([v for _, v in batch])
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
            error = max(error, (actual - expected).abs().max().item())
        print("Independent encoding checks", len(probes), "max absolute difference", error)
    manifest = {
        "pool_sha256": sha256(TABLE),
        "encoder": spec,
        "vectors": digests,
        "images": len(jobs),
        "bytes": sum(s for s, _ in jobs.values()),
    }
    (CACHE / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
