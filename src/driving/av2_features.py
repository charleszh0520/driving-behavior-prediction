"""Frozen camera histories for the AV2 training pool, cached one log at a time."""

import hashlib
import json
import tomllib
from pathlib import Path

from driving.av2 import observations
from driving.features import WEIGHTS, encoder_spec, feature_table, historical_frames, sha256
from driving.windows import WindowConfig

CACHE = Path("data/features/av2/pool")
TABLE = Path("data/processed/av2/pool.json")
CAMERA = "ring_front_center"


def camera_spec():
    return {**encoder_spec(WEIGHTS), "dataset": "AV2 Sensor train", "camera": CAMERA}


def cache_id(spec, log, record):
    """The pinned table gives the expected video order, JPEG size and ETag per frame."""
    frames = [[r["ns"], r["size"], r["etag"]] for r in record["series"][:-4]]
    key = hashlib.sha256(json.dumps([spec, log, frames], sort_keys=True).encode()).hexdigest()
    paths = {f"{log}/{t}": f"{log}/{t}.jpg" for t, _, _ in frames}
    if len(paths) != 28:
        raise ValueError("Expected 28 distinct historical frames per AV2 log")
    return key, paths


def vector_digest(table):
    digest = hashlib.sha256()
    for token in sorted(table):
        digest.update(token.encode())
        digest.update(table[token].numpy().tobytes())
    return digest.hexdigest()


def load_pool(rows, pool_digest):
    """Load only verified frozen features. Fail on missing or changed histories."""
    if sha256(TABLE) != pool_digest:
        raise ValueError("Unexpected AV2 pool digest")
    records = json.loads(TABLE.read_text())
    spec = camera_spec()
    info = json.loads((CACHE / "manifest.json").read_text())
    if info["pool_sha256"] != pool_digest or info["encoder"] != spec:
        raise ValueError("Unexpected encoding configuration")
    cfg = WindowConfig.from_config(tomllib.loads(Path("configs/local.toml").read_text()))
    histories = historical_frames(
        rows, {log: observations(log, rec) for log, rec in records.items()}, cfg
    )
    embeddings = {}
    for log, record in records.items():
        key, frames = cache_id(spec, log, record)
        vectors = feature_table(CACHE / f"{key}.npz", key, frames)
        if vector_digest(vectors) != info["vectors"][log]:
            raise ValueError(f"Embedding checksum mismatch for {log}")
        if any(histories.get(t) != path for t, path in frames.items()):
            raise ValueError("History filename mismatch")
        embeddings.update(vectors)
    if len(embeddings) != 3584 or embeddings.keys() != histories.keys():
        raise ValueError("Incomplete AV2 training pool")
    return embeddings, info
