"""Causal camera inventory and source isolation for AV2 multimodal selection."""

from dataclasses import replace

import pytest
import torch

from driving.av2_features import cache_id, vector_digest
from driving.dataset import DrivingDataset
from driving.diversity import paired_orders
from driving.study import settings
from driving.windows import Window
from scripts.run_diversity import attach_pool_features


def series():
    return [{"ns": i, "etag": str(i), "size": i + 1} for i in range(32)]


def sample(scene):
    return DrivingDataset(
        [
            Window(
                scene,
                f"{scene}/{i + 4}",
                tuple(f"{scene}/{j}" for j in range(i, i + 5)),
                (),
                [[1.0, i, 0.2, 0.5]] * 4,
                i % 3,
                i % 2,
            )
            for i in range(24)
        ]
    )


def features(data):
    return {t: torch.eye(1, 512)[0] for w in data.windows for t in w.camera_tokens}


def test_cache_tracks_input_identity_and_excludes_forecast_only_images():
    records = series()
    key, paths = cache_id({}, "train", {"series": records})
    assert paths.keys() == features(sample("train")).keys()
    assert paths["train/27"] == "train/27.jpg"
    records[-1]["etag"] = "future"
    assert key == cache_id({}, "train", {"series": records})[0]
    records[27]["etag"] = "history"
    assert key != cache_id({}, "train", {"series": records})[0]
    assert key != cache_id({"model": "other"}, "train", {"series": series()})[0]
    records[1]["ns"] = records[0]["ns"]
    with pytest.raises(ValueError, match="distinct"):
        cache_id({}, "train", {"series": records})


def test_digest_covers_token_to_vector_assignment():
    a, b = torch.eye(2)
    assert vector_digest({"x": a, "y": b}) == vector_digest({"y": b, "x": a})
    assert vector_digest({"x": a, "y": b}) != vector_digest({"x": b, "y": a})


def test_fused_views_are_disjoint_and_preserve_control_orders():
    train, valid = sample("a"), sample("b")
    config, policy = settings()
    policy.update(pilot_size=4, pilot_steps=2, budgets=[8, 16])
    state, _ = paired_orders(train, config, policy, 101, "state")
    attach_pool_features([("0", train, valid)], features(train) | features(valid))
    assert train.embeddings.keys() == features(train).keys()
    assert valid.embeddings.keys() == features(valid).keys()
    assert train[10]["embeddings"].shape == (5, 512)
    fused, _ = paired_orders(train, config, policy, 101, "fused")
    for method in ("random", "diversity"):
        assert state[method] == fused[method]
    valid.windows[0] = replace(valid.windows[0], camera_tokens=train.windows[0].camera_tokens)
    with pytest.raises(ValueError, match="Shared"):
        attach_pool_features([("0", train, valid)], features(train) | features(valid))
