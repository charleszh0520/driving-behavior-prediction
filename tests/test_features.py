"""Exercise cache identity, causal order and fast reuse without any real model."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from driving.dataset import DrivingDataset, make_loader
from driving.features import cache_key, encoder_spec, feature_table, historical_frames
from driving.trajectory import Observation
from driving.windows import WindowConfig, build_window


def example():
    cfg = WindowConfig(2, 2, 4, 0.25, 0.65, 2, 1.0, 10, 1.0)
    rows = [
        Observation(
            "a",
            str(i),
            f"c{9 - i}",
            str(i),
            f"{i}.jpg",
            i * 500000,
            i * 500000,
            i * 500000,
            i,
            0.0,
            0.0,
        )
        for i in range(10)
    ]
    return rows, cfg, [build_window(rows, i, cfg) for i in (4, 5)]


def test_encode_once_read_in_window_order(tmp_path: Path) -> None:
    rows, cfg, windows = example()
    frames = historical_frames(windows, {"a": rows}, cfg)
    calls = []

    def encode(names):
        calls.extend(names)
        return torch.stack([torch.eye(6, 512)[int(name[0])] for name in names])

    path = tmp_path / "features.npz"
    table = feature_table(path, "key", frames, encode, batch_size=4)
    assert sorted(calls) == [f"{i}.jpg" for i in range(6)]
    assert feature_table(path, "key", frames)["c9"].equal(table["c9"])
    with pytest.raises(ValueError, match="Stale"):
        feature_table(path, "new", frames)
    with pytest.raises(ValueError, match="misaligned"):
        feature_table(path, "key", {"other": "0.jpg"})
    data = DrivingDataset(windows, embeddings=table)
    batch = next(iter(make_loader(data, 2, shuffle=False, seed=0)))
    assert batch["state"].shape == (2, 4, 4)
    assert batch["embeddings"].shape == (2, 5, 512)
    assert batch["embeddings"].argmax(dim=-1).tolist() == [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]
    assert not batch["embeddings"].requires_grad


def test_reject_foreign_reordered_future_or_missing_histories() -> None:
    rows, cfg, (a, b) = example()
    for invalid in (
        replace(a, scene="test"),
        replace(a, camera_tokens=a.camera_tokens[::-1]),
        replace(a, camera_tokens=b.camera_tokens, filenames=b.filenames),
        replace(a, filenames=b.filenames),
        b,
    ):
        with pytest.raises(ValueError, match="history"):
            historical_frames([invalid, b], {"a": rows}, cfg)
    with pytest.raises(ValueError, match="Missing"):
        historical_frames([a], {"a": rows}, cfg)


def test_recipe_identity_and_image_invalidation(tmp_path: Path) -> None:
    frame = tmp_path / "image.jpg"
    frame.write_bytes(b"first")
    spec = {"preprocess": "rgb", "weight_sha256": "abc", "embedding": "l2", "dataset": "mini"}
    frames = {"token": frame.name}
    key = cache_key(spec, frames, tmp_path)
    for field in spec:
        assert cache_key({**spec, field: "new"}, frames, tmp_path) != key
    assert cache_key(spec, {"new": frame.name}, tmp_path) != key
    frame.write_bytes(b"second")
    assert cache_key(spec, frames, tmp_path) != key
    with pytest.raises(ValueError, match="checksum"):
        encoder_spec(frame)


@pytest.mark.parametrize("error", ["shape", "nan", "norm", "dtype"])
def test_reject_corrupt_cache(tmp_path: Path, error: str) -> None:
    path = tmp_path / "cache.npz"
    x = np.eye(1, 512, dtype=np.float32)
    bad = {"shape": x[:, :5], "nan": x * np.nan, "norm": x * 2, "dtype": x.astype(float)}
    np.savez(path, tokens=["c"], key="key", features=bad[error])
    with pytest.raises(ValueError, match="finite"):
        feature_table(path, "key", {"c": "a.jpg"})
